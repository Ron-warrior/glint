//! Hexagon NPU backend for the Poco F6 (Snapdragon 8s Gen 3, HTP v73),
//! through Qualcomm AI Engine Direct (QNN) loaded at runtime with dlopen.
//!
//! Meta's Q4 weights are `(q + off) * scale` with one fp16 scale and a
//! fractional fp16 offset per 256 columns. QNN's integer zero point cannot hold
//! `off` exactly, so the weight nibbles are shifted by 8 in place when staged:
//! `w = q - 8` is a signed INT4 value in [-8, 7], and each 256-column group
//! becomes a symmetric per-channel INT4 MatMul with scale `s[row, group]`.
//! The linear correction `(8 + off) * s * sum(q_activation)` is computed on the
//! CPU in fp32, which keeps Meta's fractional offset exact. Each group is a
//! separate MatMul because QNN HTP v73 supports per-channel, not per-group,
//! INT4 weight scales; a few partial sums are returned in fp16 because HTP
//! matrices accumulate to fp16, and the CPU sums and rescales them in fp32.
//!
//! The QNN graph for a matrix shape is built once with updateable static weight
//! tensors (`QNN_TENSOR_TYPE_UPDATEABLE_STATIC`). Every layer streams its current
//! weights into the graph with `QnnTensor_updateGraphTensors`, so the NPU does
//! not need a 14 GB context binary and the model stays in its `.glint` file.
//! A tuned share of output rows goes to the NPU while the big cores compute the
//! rest concurrently, like the Adreno backend. Single-token decode and the
//! 202k-row LM head stay on the CPU (the LM head alone would need ~700 MB of
//! updateable NPU weight buffers).
//!
//! The QNN libraries are proprietary and not in this repository. Bundle the
//! aarch64-android QNN HTP libraries (`QNN_SDK_ROOT` + `scripts/stage-qnn.sh`)
//! or point `GLINT_QNN_LIB` at `libQnnHtp.so`. Without them the backend reports
//! itself unavailable and the engine stays on the CPU. The HTP backend must
//! support updateable static tensors; if graph creation or a weight update
//! fails, that shape is marked broken and its rows fall back to the CPU.

use crate::config::Config;
use crate::num::{f16_table, f32_to_f16};
use crate::q4::{QActView, Q4, GS};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, OnceLock};

type Handle = *mut c_void;
type ErrHandle = u64;
type Ptr = *mut c_void;

const QNN_SUCCESS: ErrHandle = 0;
const QNN_DATATYPE_FLOAT_16: i32 = 0x0216;
const QNN_DATATYPE_SFIXED_POINT_8: i32 = 0x0308;
const QNN_DATATYPE_BOOL_8: i32 = 0x0508;
const QNN_TENSOR_TYPE_APP_WRITE: i32 = 0;
const QNN_TENSOR_TYPE_APP_READ: i32 = 1;
const QNN_TENSOR_TYPE_NATIVE: i32 = 3;
const QNN_TENSOR_TYPE_UPDATEABLE_STATIC: i32 = 6;
const QNN_TENSORMEMTYPE_RAW: i32 = 0;
const QNN_TENSOR_VERSION_1: u32 = 1;
const QNN_DEFINITION_UNDEFINED: i32 = 0;
const QNN_DEFINITION_DEFINED: i32 = 1;
const QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET: i32 = 3;
const QNN_QUANTIZATION_ENCODING_UNDEFINED: i32 = 0x7fff_ffff;
const QNN_PARAMTYPE_SCALAR: i32 = 0;
const QNN_OPCONFIG_VERSION_1: u32 = 1;

// API version this binding was laid out from (QNN 2.18 core API, SDK 2.25).
// QNN keeps earlier function pointers in the same order when adding new ones.
const QNN_MIN_API_MINOR: u32 = 18;
const IDX_BACKEND_CREATE: usize = 1;
const IDX_CONTEXT_CREATE: usize = 9;
const IDX_CONTEXT_FREE: usize = 14;
const IDX_GRAPH_CREATE: usize = 15;
const IDX_GRAPH_ADD_NODE: usize = 18;
const IDX_GRAPH_FINALIZE: usize = 19;
const IDX_GRAPH_EXECUTE: usize = 21;
const IDX_GRAPH_EXECUTE_ASYNC: usize = 22;
const IDX_CREATE_GRAPH_TENSOR: usize = 24;
const IDX_LOG_CREATE: usize = 25;
const IDX_DEVICE_CREATE: usize = 40;
const IDX_UPDATE_GRAPH_TENSORS: usize = 57;
const IFACE_FN_COUNT: usize = 62;

const ROW_GRID: usize = 64;
const MAX_NPU_ROWS: usize = 100_000;
const BUCKETS: usize = 4;

static ENABLED: AtomicBool = AtomicBool::new(false);
/// Share of rows the NPU takes, in 1/1000.
static SHARE: AtomicU32 = AtomicU32::new(0);
static MIN_T: AtomicU32 = AtomicU32::new(2);
/// matmuls the NPU took part in (for diagnostics)
pub static LAUNCHES: AtomicU64 = AtomicU64::new(0);
static DEBUG: AtomicBool = AtomicBool::new(false);
static STATE: OnceLock<Result<Npu, String>> = OnceLock::new();

// ---------------------------------------------------------------- QNN FFI

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnVersion {
    major: u32,
    minor: u32,
    patch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnApiVersion {
    core: QnnVersion,
    backend: QnnVersion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnScaleOffset {
    scale: f32,
    offset: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnBwAxisScaleOffset {
    bitwidth: u32,
    axis: i32,
    num_elements: u32,
    scales: *const f32,
    offsets: *const i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union QnnQuantUnion {
    scale: QnnScaleOffset,
    bw_axis: QnnBwAxisScaleOffset,
    _pad: [u8; 32],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnQuantizeParams {
    encoding_definition: i32,
    quantization_encoding: i32,
    u: QnnQuantUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnClientBuffer {
    data: *mut c_void,
    data_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
union QnnTensorMem {
    client: QnnClientBuffer,
    mem_handle: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnTensorV1 {
    id: u32,
    name: *const c_char,
    type_: i32,
    data_format: u32,
    data_type: i32,
    quantize_params: QnnQuantizeParams,
    rank: u32,
    dimensions: *mut u32,
    mem_type: i32,
    mem: QnnTensorMem,
}

#[repr(C)]
#[derive(Clone, Copy)]
union QnnTensorUnion {
    v1: QnnTensorV1,
    _pad: [u8; 136],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnTensor {
    version: u32,
    u: QnnTensorUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
union QnnScalarUnion {
    float: f32,
    int32: i32,
    uint32: u32,
    uint64: u64,
    bool8: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnScalar {
    data_type: i32,
    u: QnnScalarUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
union QnnParamUnion {
    scalar: QnnScalar,
    tensor: QnnTensor,
    _pad: [u8; 144],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnParam {
    param_type: i32,
    name: *const c_char,
    u: QnnParamUnion,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnOpConfigV1 {
    name: *const c_char,
    package_name: *const c_char,
    type_name: *const c_char,
    num_params: u32,
    params: *mut QnnParam,
    num_inputs: u32,
    input_tensors: *mut QnnTensor,
    num_outputs: u32,
    output_tensors: *mut QnnTensor,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnOpConfig {
    version: u32,
    v1: QnnOpConfigV1,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnInterface {
    backend_id: u32,
    provider_name: *const c_char,
    api_version: QnnApiVersion,
    funcs: [usize; IFACE_FN_COUNT],
}
unsafe impl Sync for QnnInterface {}

type FnGetProviders = unsafe extern "C" fn(*mut *const *const QnnInterface, *mut u32) -> ErrHandle;
type FnLogCreate = unsafe extern "C" fn(
    Option<unsafe extern "C" fn(*const c_char, i32, u64, *mut c_void)>,
    i32,
    *mut Handle,
) -> ErrHandle;
type FnBackendCreate =
    unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> ErrHandle;
type FnDeviceCreate =
    unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> ErrHandle;
type FnContextCreate =
    unsafe extern "C" fn(Handle, Handle, *const *const c_void, *mut Handle) -> ErrHandle;
type FnContextFree = unsafe extern "C" fn(Handle, Handle) -> ErrHandle;
type FnGraphCreate =
    unsafe extern "C" fn(Handle, *const c_char, *const *const c_void, *mut Handle) -> ErrHandle;
type FnGraphAddNode = unsafe extern "C" fn(Handle, QnnOpConfig) -> ErrHandle;
type FnGraphFinalize = unsafe extern "C" fn(Handle, Handle, Handle) -> ErrHandle;
type FnGraphExecute =
    unsafe extern "C" fn(Handle, *const QnnTensor, u32, *mut QnnTensor, u32, Handle, Handle)
        -> ErrHandle;
type NotifyFn = unsafe extern "C" fn(*mut c_void, u64);
type FnGraphExecuteAsync = unsafe extern "C" fn(
    Handle,
    *const QnnTensor,
    u32,
    *mut QnnTensor,
    u32,
    Handle,
    Handle,
    Option<NotifyFn>,
    *mut c_void,
) -> ErrHandle;
type FnCreateGraphTensor = unsafe extern "C" fn(Handle, *mut QnnTensor) -> ErrHandle;
type FnUpdateGraphTensors =
    unsafe extern "C" fn(Handle, *const *const QnnTensor, u64) -> ErrHandle;

#[derive(Clone, Copy)]
struct Api {
    funcs: *const QnnInterface,
}

impl Api {
    #[inline]
    fn ptr(&self, idx: usize) -> usize {
        unsafe { (*self.funcs).funcs[idx] }
    }
    unsafe fn f<T: Copy>(&self, idx: usize) -> Option<T> {
        let p = self.ptr(idx);
        if p == 0 {
            None
        } else {
            Some(std::mem::transmute_copy(&p))
        }
    }
    fn backend_create(&self) -> Option<FnBackendCreate> {
        unsafe { self.f(IDX_BACKEND_CREATE) }
    }
    fn device_create(&self) -> Option<FnDeviceCreate> {
        unsafe { self.f(IDX_DEVICE_CREATE) }
    }
    fn context_create(&self) -> Option<FnContextCreate> {
        unsafe { self.f(IDX_CONTEXT_CREATE) }
    }
    fn context_free(&self) -> Option<FnContextFree> {
        unsafe { self.f(IDX_CONTEXT_FREE) }
    }
    fn graph_create(&self) -> Option<FnGraphCreate> {
        unsafe { self.f(IDX_GRAPH_CREATE) }
    }
    fn graph_add_node(&self) -> Option<FnGraphAddNode> {
        unsafe { self.f(IDX_GRAPH_ADD_NODE) }
    }
    fn graph_finalize(&self) -> Option<FnGraphFinalize> {
        unsafe { self.f(IDX_GRAPH_FINALIZE) }
    }
    fn graph_execute(&self) -> Option<FnGraphExecute> {
        unsafe { self.f(IDX_GRAPH_EXECUTE) }
    }
    fn graph_execute_async(&self) -> Option<FnGraphExecuteAsync> {
        unsafe { self.f(IDX_GRAPH_EXECUTE_ASYNC) }
    }
    fn create_graph_tensor(&self) -> Option<FnCreateGraphTensor> {
        unsafe { self.f(IDX_CREATE_GRAPH_TENSOR) }
    }
    fn update_graph_tensors(&self) -> Option<FnUpdateGraphTensors> {
        unsafe { self.f(IDX_UPDATE_GRAPH_TENSORS) }
    }
    fn log_create(&self) -> Option<FnLogCreate> {
        unsafe { self.f(IDX_LOG_CREATE) }
    }
}

impl QnnQuantizeParams {
    fn undefined() -> Self {
        QnnQuantizeParams {
            encoding_definition: QNN_DEFINITION_UNDEFINED,
            quantization_encoding: QNN_QUANTIZATION_ENCODING_UNDEFINED,
            u: QnnQuantUnion { _pad: [0; 32] },
        }
    }
    /// Symmetric per-output-row INT4 weights stored unpacked in int8 bytes
    /// (the form HTP accepts: QNN_BwAxisScaleOffset_t with bitwidth 4).
    fn bw_axis_int4(num: u32, scales: *const f32) -> Self {
        QnnQuantizeParams {
            encoding_definition: QNN_DEFINITION_DEFINED,
            quantization_encoding: QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET,
            u: QnnQuantUnion {
                bw_axis: QnnBwAxisScaleOffset {
                    bitwidth: 4,
                    axis: 0,
                    num_elements: num,
                    scales,
                    offsets: std::ptr::null(),
                },
            },
        }
    }
}

impl QnnTensor {
    #[allow(clippy::too_many_arguments)]
    fn new(
        name: *const c_char,
        type_: i32,
        data_type: i32,
        quantize_params: QnnQuantizeParams,
        dims: *mut u32,
        data: *mut c_void,
        data_size: u32,
    ) -> QnnTensor {
        QnnTensor {
            version: QNN_TENSOR_VERSION_1,
            u: QnnTensorUnion {
                v1: QnnTensorV1 {
                    id: 0,
                    name,
                    type_,
                    data_format: 0,
                    data_type,
                    quantize_params,
                    rank: 2,
                    dimensions: dims,
                    mem_type: QNN_TENSORMEMTYPE_RAW,
                    mem: QnnTensorMem {
                        client: QnnClientBuffer { data, data_size },
                    },
                },
            },
        }
    }
    fn set_dims(&mut self, dims: *mut u32, data: *mut c_void, data_size: u32) {
        self.u.v1.dimensions = dims;
        self.u.v1.mem.client.data = data;
        self.u.v1.mem.client.data_size = data_size;
    }
}

impl QnnOpConfig {
    fn new(
        name: *const c_char,
        package: *const c_char,
        type_name: *const c_char,
        params: *mut QnnParam,
        num_params: u32,
        inputs: *mut QnnTensor,
        num_inputs: u32,
        outputs: *mut QnnTensor,
        num_outputs: u32,
    ) -> QnnOpConfig {
        QnnOpConfig {
            version: QNN_OPCONFIG_VERSION_1,
            v1: QnnOpConfigV1 {
                name,
                package_name: package,
                type_name,
                num_params,
                params,
                num_inputs,
                input_tensors: inputs,
                num_outputs,
                output_tensors: outputs,
            },
        }
    }
}

const OP_PACKAGE: *const c_char = c"qti.aisw".as_ptr();
const OP_MATMUL: *const c_char = c"MatMul".as_ptr();
const OP_ADD: *const c_char = c"ElementWiseAdd".as_ptr();
const PARAM_TRANSPOSE_IN1: *const c_char = c"transpose_in1".as_ptr();

unsafe extern "C" fn log_cb(fmt: *const c_char, _level: i32, _ts: u64, _args: *mut c_void) {
    if DEBUG.load(Ordering::Relaxed) && !fmt.is_null() {
        use std::io::Write;
        let _ = writeln!(std::io::stderr(), "[npu] {}", CStr::from_ptr(fmt).to_string_lossy());
    }
}

// ---------------------------------------------------------------- QNN graph

struct Graph {
    handle: Handle,
    n: usize,
    groups: usize,
    buckets: usize,
    /// group-major [g][row][256] unpacked signed INT4 (q - 8) low nibbles
    weights: Vec<u8>,
    /// group-major [g][row] scales (symmetric, zero offset)
    scales: Vec<f32>,
    _names: Vec<Box<CString>>,
    _dims: Vec<Box<[u32; 2]>>,
    _nodes: Vec<Box<CString>>,
    _graph_name: Box<CString>,
    inputs: Vec<QnnTensor>,
    weight_tensors: Vec<QnnTensor>,
    outputs: Vec<QnnTensor>,
}

impl Graph {
    fn new(api: &Api, ctx: Handle, n: usize, k: usize) -> Result<Graph, String> {
        if n == 0 || k == 0 || k % GS != 0 || n % 2 != 0 {
            return Err(format!("unsupported NPU shape {n}x{k}"));
        }
        let groups = k / GS;
        let buckets = groups.min(BUCKETS);
        let weights_len = n * k;
        let mut weights = vec![0u8; weights_len];
        // positive scales keep graph validation happy before real weights arrive
        let scales = vec![1.0f32; groups * n];

        let graph_create = api.graph_create().ok_or("missing graphCreate")?;
        let create_tensor = api.create_graph_tensor().ok_or("missing tensorCreateGraphTensor")?;
        let add_node = api.graph_add_node().ok_or("missing graphAddNode")?;
        let finalize = api.graph_finalize().ok_or("missing graphFinalize")?;

        let mut names: Vec<Box<CString>> = Vec::new();
        let mut dims: Vec<Box<[u32; 2]>> = Vec::new();
        let mut input_tensors = Vec::with_capacity(groups);
        let mut output_tensors = Vec::with_capacity(buckets);
        let mut weight_tensors = Vec::with_capacity(groups);
        let graph_name = Box::new(CString::new(format!("glint_mm_{n}x{k}")).unwrap());
        let mut handle: Handle = std::ptr::null_mut();
        let rc = unsafe {
            graph_create(
                ctx,
                graph_name.as_ptr(),
                std::ptr::null(),
                &mut handle,
            )
        };
        if rc != QNN_SUCCESS || handle.is_null() {
            return Err(format!("graphCreate({n}x{k}) error {rc:#x}"));
        }

        let push_name = |s: String, names: &mut Vec<Box<CString>>| -> *const c_char {
            let b = Box::new(CString::new(s).unwrap());
            let p = b.as_ptr();
            names.push(b);
            p
        };
        let push_dims = |a: [u32; 2], dims: &mut Vec<Box<[u32; 2]>>| -> *mut u32 {
            let b = Box::new(a);
            let p = b.as_ref().as_ptr() as *mut u32;
            dims.push(b);
            p
        };

        // Graph inputs: one FP16 [1, 256] tensor per scale group.
        for g in 0..groups {
            let name = push_name(format!("x_{g}"), &mut names);
            let d = push_dims([1, GS as u32], &mut dims);
            let mut t = QnnTensor::new(
                name,
                QNN_TENSOR_TYPE_APP_WRITE,
                QNN_DATATYPE_FLOAT_16,
                QnnQuantizeParams::undefined(),
                d,
                std::ptr::null_mut(),
                0,
            );
            let rc = unsafe { create_tensor(handle, &mut t) };
            if rc != QNN_SUCCESS {
                return Err(format!("create input tensor error {rc:#x}"));
            }
            input_tensors.push(t);
        }

        // Bucket outputs: APP_READ FP16 [1, n].
        for b in 0..buckets {
            let name = push_name(format!("y_{b}"), &mut names);
            let d = push_dims([1, n as u32], &mut dims);
            let mut t = QnnTensor::new(
                name,
                QNN_TENSOR_TYPE_APP_READ,
                QNN_DATATYPE_FLOAT_16,
                QnnQuantizeParams::undefined(),
                d,
                std::ptr::null_mut(),
                0,
            );
            let rc = unsafe { create_tensor(handle, &mut t) };
            if rc != QNN_SUCCESS {
                return Err(format!("create output tensor error {rc:#x}"));
            }
            output_tensors.push(t);
        }

        // Updateable static weights: signed INT4 per row (unpacked in int8,
        // bitwidth 4), per-row scale.
        let scales_ptr = scales.as_ptr();
        for g in 0..groups {
            let name = push_name(format!("w_{g}"), &mut names);
            let d = push_dims([n as u32, GS as u32], &mut dims);
            let q = QnnQuantizeParams::bw_axis_int4(n as u32, unsafe { scales_ptr.add(g * n) });
            let data = unsafe { weights.as_mut_ptr().add(g * n * GS) };
            let mut t = QnnTensor::new(
                name,
                QNN_TENSOR_TYPE_UPDATEABLE_STATIC,
                QNN_DATATYPE_SFIXED_POINT_8,
                q,
                d,
                data as *mut c_void,
                (n * GS) as u32,
            );
            let rc = unsafe { create_tensor(handle, &mut t) };
            if rc != QNN_SUCCESS {
                return Err(format!("create weight tensor error {rc:#x}"));
            }
            weight_tensors.push(t);
        }

        let bucket_range = |b: usize| -> (usize, usize) {
            (b * groups / buckets, (b + 1) * groups / buckets)
        };

        // MatMul nodes for every group; output goes to the graph output when a
        // bucket holds a single group, else to a native partial sum.
        let mut bucket_terms: Vec<Vec<QnnTensor>> = vec![Vec::new(); buckets];
        let mut bucket_done = vec![false; buckets];
        let mut node_names: Vec<Box<CString>> = Vec::new();
        for g in 0..groups {
            let b = (0..buckets).find(|&b| {
                let (s, e) = bucket_range(b);
                g >= s && g < e
            }).unwrap();
            let (s, e) = bucket_range(b);
            let out = if e - s == 1 {
                bucket_done[b] = true;
                output_tensors[b]
            } else {
                let name = push_name(format!("m_{g}"), &mut names);
                let d = push_dims([1, n as u32], &mut dims);
                let t = QnnTensor::new(
                    name,
                    QNN_TENSOR_TYPE_NATIVE,
                    QNN_DATATYPE_FLOAT_16,
                    QnnQuantizeParams::undefined(),
                    d,
                    std::ptr::null_mut(),
                    0,
                );
                bucket_terms[b].push(t);
                t
            };
            let mut param = QnnParam {
                param_type: QNN_PARAMTYPE_SCALAR,
                name: PARAM_TRANSPOSE_IN1,
                u: QnnParamUnion {
                    scalar: QnnScalar {
                        data_type: QNN_DATATYPE_BOOL_8,
                        u: QnnScalarUnion { bool8: 1 },
                    },
                },
            };
            let mut inputs = [input_tensors[g], weight_tensors[g]];
            let mut outputs = [out];
            let node_name = Box::new(CString::new(format!("mm_{g}")).unwrap());
            let cfg = QnnOpConfig::new(
                node_name.as_ptr(),
                OP_PACKAGE,
                OP_MATMUL,
                &mut param,
                1,
                inputs.as_mut_ptr(),
                inputs.len() as u32,
                outputs.as_mut_ptr(),
                1,
            );
            let rc = unsafe { add_node(handle, cfg) };
            if rc != QNN_SUCCESS {
                return Err(format!("add MatMul node error {rc:#x}"));
            }
            node_names.push(node_name);
        }

        // Reduce each bucket's partial sums with a tree of FP16 adds. The final
        // add writes directly into the bucket's APP_READ tensor.
        for b in 0..buckets {
            if bucket_done[b] {
                continue;
            }
            let mut terms = std::mem::take(&mut bucket_terms[b]);
            let mut step = 0usize;
            while terms.len() > 2 {
                let mut next = Vec::with_capacity(terms.len().div_ceil(2));
                let mut i = 0usize;
                while i + 1 < terms.len() {
                    let name = push_name(format!("s_{b}_{step}_{i}"), &mut names);
                    let d = push_dims([1, n as u32], &mut dims);
                    let out = QnnTensor::new(
                        name,
                        QNN_TENSOR_TYPE_NATIVE,
                        QNN_DATATYPE_FLOAT_16,
                        QnnQuantizeParams::undefined(),
                        d,
                        std::ptr::null_mut(),
                        0,
                    );
                    let mut inputs = [terms[i], terms[i + 1]];
                    let mut outputs = [out];
                    let node_name = Box::new(CString::new(format!("a_{b}_{step}_{i}")).unwrap());
                    let cfg = QnnOpConfig::new(
                        node_name.as_ptr(),
                        OP_PACKAGE,
                        OP_ADD,
                        std::ptr::null_mut(),
                        0,
                        inputs.as_mut_ptr(),
                        2,
                        outputs.as_mut_ptr(),
                        1,
                    );
                    let rc = unsafe { add_node(handle, cfg) };
                    if rc != QNN_SUCCESS {
                        return Err(format!("add sum node error {rc:#x}"));
                    }
                    node_names.push(node_name);
                    next.push(out);
                    i += 2;
                }
                if i < terms.len() {
                    next.push(terms[i]);
                }
                terms = next;
                step += 1;
            }
            if terms.len() != 2 {
                return Err(format!("bucket {b} has {} terms", terms.len()));
            }
            let mut inputs = [terms[0], terms[1]];
            let mut outputs = [output_tensors[b]];
            let node_name = Box::new(CString::new(format!("a_{b}_final")).unwrap());
            let cfg = QnnOpConfig::new(
                node_name.as_ptr(),
                OP_PACKAGE,
                OP_ADD,
                std::ptr::null_mut(),
                0,
                inputs.as_mut_ptr(),
                2,
                outputs.as_mut_ptr(),
                1,
            );
            let rc = unsafe { add_node(handle, cfg) };
            if rc != QNN_SUCCESS {
                return Err(format!("add bucket node error {rc:#x}"));
            }
            node_names.push(node_name);
        }

        let rc = unsafe { finalize(handle, std::ptr::null_mut(), std::ptr::null_mut()) };
        if rc != QNN_SUCCESS {
            return Err(format!("graphFinalize error {rc:#x}"));
        }

        Ok(Graph {
            handle,
            n,
            groups,
            buckets,
            weights,
            scales,
            _names: names,
            _dims: dims,
            _nodes: node_names,
            _graph_name: graph_name,
            inputs: input_tensors,
            weight_tensors,
            outputs: output_tensors,
        })
    }

    /// Stage one matrix's rows [r0, r0+n) into the graph's updateable weight
    /// tensors and apply them through QnnTensor_updateGraphTensors.
    fn update(&mut self, api: &Api, w: &Q4, r0: usize) -> Result<(), String> {
        if w.k != self.groups * GS {
            return Err("k mismatch".into());
        }
        stage_weights(w, r0, self.n, self.groups, &mut self.weights, &mut self.scales);
        let update = api.update_graph_tensors().ok_or("missing tensorUpdateGraphTensors")?;
        let finalize = api.graph_finalize().ok_or("missing graphFinalize")?;
        let mut ptrs: Vec<*const QnnTensor> = Vec::with_capacity(self.groups);
        for g in 0..self.groups {
            ptrs.push(&self.weight_tensors[g] as *const QnnTensor);
        }
        let rc = unsafe { update(self.handle, ptrs.as_ptr(), self.groups as u64) };
        if rc != QNN_SUCCESS {
            return Err(format!("tensorUpdateGraphTensors error {rc:#x}"));
        }
        let rc = unsafe { finalize(self.handle, std::ptr::null_mut(), std::ptr::null_mut()) };
        if rc != QNN_SUCCESS {
            return Err(format!("refinalize error {rc:#x}"));
        }
        Ok(())
    }
}

/// Convert Meta's `(q + off)` codes into signed INT4 `(q - 8)` in QNN's
/// group-major unpacked layout (low nibble of each int8 byte), and its fp16
/// group scales into fp32 scales.
fn stage_weights(
    w: &Q4,
    r0: usize,
    rows: usize,
    groups: usize,
    weights: &mut [u8],
    scales: &mut [f32],
) {
    debug_assert_eq!(w.k, groups * GS);
    debug_assert_eq!(weights.len(), rows * w.k);
    debug_assert_eq!(scales.len(), rows * groups);
    // byte -> two unpacked signed INT4 bytes (q - 8 in the low nibble)
    static PAIR: std::sync::OnceLock<[(u8, u8); 256]> = std::sync::OnceLock::new();
    let pair = PAIR.get_or_init(|| {
        let mut t = [(0u8, 0u8); 256];
        for (b, e) in t.iter_mut().enumerate() {
            let lo = (b as u8) ^ 8;
            let hi = ((b as u8) >> 4) ^ 8;
            *e = (lo & 15, hi & 15);
        }
        t
    });
    let tab = f16_table();
    let row_bytes = w.k / 2;
    for r in 0..rows {
        let wr = r0 + r;
        let src_row = unsafe { std::slice::from_raw_parts(w.packed.add(wr * row_bytes), row_bytes) };
        for g in 0..groups {
            let src = &src_row[g * (GS / 2)..(g + 1) * (GS / 2)];
            // group-major destination for row r, group g
            let dst = &mut weights[(g * rows + r) * GS..(g * rows + r + 1) * GS];
            for (j, &b) in src.iter().enumerate() {
                let (lo, hi) = pair[b as usize];
                dst[2 * j] = lo;
                dst[2 * j + 1] = hi;
            }
            scales[g * rows + r] = tab.get(unsafe { *w.scale.add(wr * groups + g) });
        }
    }
}

/// CPU part of the QNN decomposition: exact fp32 correction for NPU rows.
/// Adds `xs * sum_g s*(8+off)*gsum` into `out` for rows [r0, r0+rows).
#[cfg(test)]
fn add_correction(w: &Q4, a: &QActView, r0: usize, rows: usize, out: &mut [f32]) {
    let tab = f16_table();
    let g = w.k / GS;
    let n = w.n;
    for ti in 0..a.t {
        let xs = a.xs[ti];
        let gs = &a.gsum[ti * g..(ti + 1) * g];
        for rr in 0..rows {
            let row = r0 + rr;
            let mut corr = 0f32;
            for gi in 0..g {
                let s = tab.get(unsafe { *w.scale.add(row * g + gi) });
                let o = tab.get(unsafe { *w.offset.add(row * g + gi) });
                corr += s * (8.0 + o) * gs[gi] as f32;
            }
            out[ti * n + row] = xs * corr;
        }
    }
}

// ---------------------------------------------------------------- backend

struct Wait {
    status: AtomicU64,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Wait {
    fn new() -> Wait {
        Wait { status: AtomicU64::new(u64::MAX), lock: Mutex::new(()), cv: Condvar::new() }
    }
    fn reset(&self) {
        self.status.store(u64::MAX, Ordering::Release);
    }
    fn complete(&self, status: u64) {
        self.status.store(status, Ordering::Release);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cv.notify_all();
    }
    fn wait(&self) -> u64 {
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let s = self.status.load(Ordering::Acquire);
            if s != u64::MAX {
                return s;
            }
            g = self.cv.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

unsafe extern "C" fn notify_cb(param: *mut c_void, status: u64) {
    if !param.is_null() {
        let w = &*(param as *const Wait);
        w.complete(status);
    }
}

struct State {
    ctx: Handle,
    graphs: HashMap<(usize, usize), Graph>,
    failed: HashSet<(usize, usize)>,
    broken: HashSet<(usize, usize)>,
    xbuf: Vec<u16>,
    out_bufs: Vec<Vec<u16>>,
    in_desc: Vec<QnnTensor>,
    out_desc: Vec<QnnTensor>,
    exec_in_dims: Vec<Box<[u32; 2]>>,
    exec_out_dims: Vec<Box<[u32; 2]>>,
    wait: Box<Wait>,
}

pub struct Npu {
    api: Api,
    _lib: Ptr,
    _logger: Handle,
    backend: Handle,
    device: Handle,
    state: Mutex<State>,
    desc: String,
}
unsafe impl Send for Npu {}
unsafe impl Sync for Npu {}

fn dlopen_any(names: &[String]) -> (Ptr, Option<String>) {
    for n in names {
        let Ok(c) = CString::new(n.as_str()) else { continue };
        let h = unsafe { libc::dlopen(c.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if !h.is_null() {
            return (h, Some(n.clone()));
        }
    }
    (std::ptr::null_mut(), None)
}

unsafe fn sym<T: Copy>(lib: Ptr, name: &str) -> Option<T> {
    let c = CString::new(name).ok()?;
    let p = libc::dlsym(lib, c.as_ptr());
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&p))
    }
}

fn lib_candidates() -> Vec<String> {
    let mut v = Vec::new();
    let push = |v: &mut Vec<String>, s: String| {
        if !v.contains(&s) {
            v.push(s);
        }
    };
    if let Ok(p) = std::env::var("GLINT_QNN_LIB") {
        if p.ends_with(".so") || p.contains(".so.") {
            push(&mut v, p);
        } else {
            push(&mut v, format!("{}/libQnnHtp.so", p.trim_end_matches('/')));
        }
    }
    if let Ok(d) = std::env::var("GLINT_QNN_LIB_DIR") {
        push(&mut v, format!("{}/libQnnHtp.so", d.trim_end_matches('/')));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            push(&mut v, dir.join("libQnnHtp.so").to_string_lossy().into_owned());
        }
    }
    push(&mut v, "libQnnHtp.so".into());
    push(&mut v, "/data/local/tmp/libQnnHtp.so".into());
    push(&mut v, "/data/local/tmp/qnn/libQnnHtp.so".into());
    push(&mut v, "/vendor/lib64/libQnnHtp.so".into());
    push(&mut v, "/system/vendor/lib64/libQnnHtp.so".into());
    push(&mut v, "/odm/lib64/libQnnHtp.so".into());
    v
}

fn init() -> Result<Npu, String> {
    if std::env::var_os("GLINT_NO_NPU").is_some() {
        return Err("disabled by GLINT_NO_NPU".into());
    }
    DEBUG.store(std::env::var_os("GLINT_NPU_DEBUG").is_some(), Ordering::Relaxed);
    let (lib, found) = dlopen_any(&lib_candidates());
    if lib.is_null() {
        return Err("no QNN HTP library found (bundle libQnnHtp.so from QNN SDK or set GLINT_QNN_LIB)".into());
    }
    let get_providers: FnGetProviders = unsafe { sym(lib, "QnnInterface_getProviders") }
        .ok_or_else(|| "missing QnnInterface_getProviders".to_string())?;
    let mut providers: *const *const QnnInterface = std::ptr::null();
    let mut count = 0u32;
    let rc = unsafe { get_providers(&mut providers, &mut count) };
    if rc != QNN_SUCCESS || count == 0 || providers.is_null() {
        return Err(format!("QnnInterface_getProviders failed ({rc:#x})"));
    }
    let mut chosen: *const QnnInterface = std::ptr::null();
    for i in 0..count as usize {
        let p = unsafe { *providers.add(i) };
        if p.is_null() {
            continue;
        }
        let iface = unsafe { &*p };
        // QNN_BACKEND_ID_HTP = 6; a single-backend lib may report NULL instead.
        if iface.backend_id == 6 || chosen.is_null() {
            chosen = p;
            if iface.backend_id == 6 {
                break;
            }
        }
    }
    if chosen.is_null() {
        return Err("no QNN interface provider".into());
    }
    let iface = unsafe { &*chosen };
    let ver = iface.api_version.core;
    if ver.major != 2 || ver.minor < QNN_MIN_API_MINOR {
        return Err(format!(
            "QNN API {}.{}.{} is older than 2.{}",
            ver.major, ver.minor, ver.patch, QNN_MIN_API_MINOR
        ));
    }
    let api = Api { funcs: chosen };
    for (idx, name) in [
        (IDX_BACKEND_CREATE, "backendCreate"),
        (IDX_CONTEXT_CREATE, "contextCreate"),
        (IDX_GRAPH_CREATE, "graphCreate"),
        (IDX_GRAPH_ADD_NODE, "graphAddNode"),
        (IDX_GRAPH_FINALIZE, "graphFinalize"),
        (IDX_CREATE_GRAPH_TENSOR, "tensorCreateGraphTensor"),
        (IDX_UPDATE_GRAPH_TENSORS, "tensorUpdateGraphTensors"),
    ] {
        if api.ptr(idx) == 0 {
            return Err(format!("QNN interface missing {name}"));
        }
    }
    if api.ptr(IDX_GRAPH_EXECUTE) == 0 && api.ptr(IDX_GRAPH_EXECUTE_ASYNC) == 0 {
        return Err("QNN interface missing graph execution".into());
    }
    let mut logger: Handle = std::ptr::null_mut();
    if let Some(create_log) = api.log_create() {
        let level = if DEBUG.load(Ordering::Relaxed) { 3 } else { 1 };
        let mut l: Handle = std::ptr::null_mut();
        if unsafe { create_log(Some(log_cb), level, &mut l) } == QNN_SUCCESS {
            logger = l;
        }
    }
    let mut backend: Handle = std::ptr::null_mut();
    let create_backend = api.backend_create().ok_or("missing backendCreate")?;
    let rc = unsafe { create_backend(logger, std::ptr::null(), &mut backend) };
    if rc != QNN_SUCCESS || backend.is_null() {
        return Err(format!("QNN backendCreate error {rc:#x}"));
    }
    let mut device: Handle = std::ptr::null_mut();
    if let Some(create_device) = api.device_create() {
        let rc = unsafe { create_device(logger, std::ptr::null(), &mut device) };
        if rc != QNN_SUCCESS {
            return Err(format!("QNN deviceCreate error {rc:#x}"));
        }
    }
    let create_ctx = api.context_create().ok_or("missing contextCreate")?;
    let mut ctx: Handle = std::ptr::null_mut();
    let rc = unsafe { create_ctx(backend, device, std::ptr::null(), &mut ctx) };
    if rc != QNN_SUCCESS || ctx.is_null() {
        return Err(format!("QNN contextCreate error {rc:#x}"));
    }
    let desc = format!(
        "Hexagon HTP (QNN {}.{}) via {}",
        ver.major,
        ver.minor,
        found.as_deref().unwrap_or("libQnnHtp.so")
    );
    Ok(Npu {
        api,
        _lib: lib,
        _logger: logger,
        backend,
        device,
        state: Mutex::new(State {
            ctx,
            graphs: HashMap::new(),
            failed: HashSet::new(),
            broken: HashSet::new(),
            xbuf: Vec::new(),
            out_bufs: Vec::new(),
            in_desc: Vec::new(),
            out_desc: Vec::new(),
            exec_in_dims: Vec::new(),
            exec_out_dims: Vec::new(),
            wait: Box::new(Wait::new()),
        }),
        desc,
    })
}

impl Npu {
    fn reset_context(&self) -> Result<(), String> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.graphs.clear();
        st.failed.clear();
        st.broken.clear();
        if let Some(free) = self.api.context_free() {
            if !st.ctx.is_null() {
                unsafe { free(st.ctx, std::ptr::null_mut()) };
            }
        }
        st.ctx = std::ptr::null_mut();
        let create = self.api.context_create().ok_or("missing contextCreate")?;
        let mut ctx: Handle = std::ptr::null_mut();
        let rc = unsafe { create(self.backend, self.device, std::ptr::null(), &mut ctx) };
        if rc != QNN_SUCCESS || ctx.is_null() {
            return Err(format!("QNN contextCreate error {rc:#x}"));
        }
        st.ctx = ctx;
        Ok(())
    }

    fn reset_if_ready(&self) -> Result<(), String> {
        // Called only when the share changes, before any job is in flight.
        self.reset_context()
    }
}

/// The NPU, if QNN HTP can be loaded and initialised (initialised once).
pub fn get() -> Option<&'static Npu> {
    STATE.get_or_init(init).as_ref().ok()
}

/// One line describing what was found.
pub fn describe() -> String {
    match STATE.get_or_init(init) {
        Ok(n) => n.desc.clone(),
        Err(e) => format!("unavailable: {e}"),
    }
}

/// Why the NPU is unavailable, or None when it can be used.
pub fn unavailable_reason() -> Option<String> {
    match STATE.get_or_init(init) {
        Ok(_) => None,
        Err(e) => Some(e.clone()),
    }
}

/// Turn the NPU on with a share of each matmul's output rows.
pub fn enable(share: f32) -> bool {
    if share <= 0.0 {
        let was = ENABLED.swap(false, Ordering::Relaxed);
        set_share_raw(0.0);
        if was {
            // Free the HTP weight buffers when the NPU is turned off.
            if let Some(npu) = get() {
                let _ = npu.reset_if_ready();
            }
        }
        return false;
    }
    let Some(npu) = get() else {
        ENABLED.store(false, Ordering::Relaxed);
        return false;
    };
    let new_milli = (share.clamp(0.0, 1.0) * 1000.0) as u32;
    let old_milli = SHARE.load(Ordering::Relaxed);
    let was = ENABLED.swap(true, Ordering::Relaxed);
    SHARE.store(new_milli, Ordering::Relaxed);
    if (!was && new_milli > 0) || old_milli != new_milli {
        // Graphs are tied to a row count; start a fresh context for a new share.
        if let Err(e) = npu.reset_if_ready() {
            if DEBUG.load(Ordering::Relaxed) {
                eprintln!("[npu] reset after share change: {e}");
            }
        }
    }
    true
}

fn set_share_raw(share: f32) {
    SHARE.store((share.clamp(0.0, 1.0) * 1000.0) as u32, Ordering::Relaxed);
}

/// Temporary share change used by the self-test (keeps the graph cache).
pub fn set_share(share: f32) {
    set_share_raw(share);
}

pub fn share() -> f32 {
    if ENABLED.load(Ordering::Relaxed) {
        SHARE.load(Ordering::Relaxed) as f32 / 1000.0
    } else {
        0.0
    }
}

/// Save / restore the NPU switch and share (the tuner changes them while measuring).
pub fn save_state() -> (bool, u32) {
    (ENABLED.load(Ordering::Relaxed), SHARE.load(Ordering::Relaxed))
}

pub fn restore_state(s: (bool, u32)) {
    let cur_enabled = ENABLED.load(Ordering::Relaxed);
    let cur_share = SHARE.load(Ordering::Relaxed);
    ENABLED.store(s.0, Ordering::Relaxed);
    SHARE.store(s.1, Ordering::Relaxed);
    if cur_enabled != s.0 || cur_share != s.1 {
        if let Some(npu) = get() {
            let _ = npu.reset_if_ready();
        }
    }
}

pub fn set_min_t(t: usize) {
    MIN_T.store(t as u32, Ordering::Relaxed);
}

fn split_rows(n: usize, share: f32) -> usize {
    if share >= 0.999 {
        return n;
    }
    let raw = (n as f64 * share as f64) as usize;
    (raw / ROW_GRID) * ROW_GRID
}

fn model_shapes(cfg: &Config) -> Vec<(usize, usize)> {
    let qd = cfg.heads * cfg.head_dim;
    let kvd = cfg.kv_heads * cfg.head_dim;
    let mut v: Vec<(usize, usize)> = vec![
        (qd, cfg.hidden),
        (kvd, cfg.hidden),
        (cfg.hidden, qd),
        (cfg.inter, cfg.hidden),
        (cfg.hidden, cfg.inter),
    ];
    v.retain(|&(n, k)| n > 0 && n <= MAX_NPU_ROWS && k % GS == 0 && split_rows(n, share()) >= ROW_GRID);
    v.sort_unstable();
    v.dedup();
    v
}

/// Extra RAM the updateable HTP weight buffers need for a tuned share.
pub fn reserve_bytes(cfg: &Config, share: f32) -> u64 {
    if share <= 0.0 {
        return 0;
    }
    let qd = cfg.heads * cfg.head_dim;
    let kvd = cfg.kv_heads * cfg.head_dim;
    let mut shapes = vec![
        (qd, cfg.hidden),
        (kvd, cfg.hidden),
        (cfg.hidden, qd),
        (cfg.inter, cfg.hidden),
        (cfg.hidden, cfg.inter),
    ];
    shapes.sort_unstable();
    shapes.dedup();
    let mut total = 0u64;
    for (n, k) in shapes {
        let np = split_rows(n, share);
        if np < ROW_GRID || n > MAX_NPU_ROWS || k % GS != 0 {
            continue;
        }
        let weights = (np * k) as u64;
        let scales = (np * (k / GS) * 4) as u64;
        // process staging + QNN's updateable copy + prepared copy
        total += (weights + scales) * 3;
    }
    total + 32 * 1024 * 1024
}

/// Build all model-shape graphs ahead of the first reply so graph preparation
/// does not stall prompt processing. Existing graphs are kept.
pub fn prewarm(cfg: &Config) -> Result<(), String> {
    let Some(npu) = get() else { return Err(describe()) };
    if share() <= 0.0 {
        return Ok(());
    }
    let mut st = npu.state.lock().unwrap_or_else(|e| e.into_inner());
    let mut errs = Vec::new();
    for (n, k) in model_shapes(cfg) {
        let np = split_rows(n, share());
        if np < ROW_GRID {
            continue;
        }
        let key = (np, k);
        if st.graphs.contains_key(&key) || st.failed.contains(&key) {
            continue;
        }
        match Graph::new(&npu.api, st.ctx, np, k) {
            Ok(g) => {
                st.graphs.insert(key, g);
            }
            Err(e) => {
                if DEBUG.load(Ordering::Relaxed) {
                    eprintln!("[npu] prewarm {np}x{k}: {e}");
                }
                st.failed.insert(key);
                errs.push(e);
            }
        }
    }
    if errs.is_empty() { Ok(()) } else { Err(errs.join("; ")) }
}

// ---------------------------------------------------------------- matmul hook

pub struct Pending {
    state: MutexGuard<'static, State>,
    key: (usize, usize),
    t: usize,
    n: usize,
    n_part: usize,
    r0: usize,
    scale: *const u16,
    offset: *const u16,
    xs: *const f32,
    gsum: *const i32,
}

impl Pending {
    /// Wait for the NPU, add the exact fp32 correction and write rows
    /// [r0, n) of `out`. Returns false if execution failed; the caller then
    /// recomputes those rows on the CPU.
    pub fn finish(self, out: &mut [f32]) -> bool {
        let status = self.state.wait.wait();
        if status != QNN_SUCCESS {
            if DEBUG.load(Ordering::Relaxed) {
                eprintln!("[npu] graphExecute error {status:#x}");
            }
            return false;
        }
        let Some(graph) = self.state.graphs.get(&self.key) else { return false };
        let (buckets, n_part) = (graph.buckets, self.n_part);
        debug_assert_eq!(n_part, graph.n);
        let tab = f16_table();
        let g = graph.groups;
        let n = self.n;
        let r0 = self.r0;
        let t = self.t;
        let xs = unsafe { std::slice::from_raw_parts(self.xs, t) };
        let gsum = unsafe { std::slice::from_raw_parts(self.gsum, t * g) };
        let scales = unsafe { std::slice::from_raw_parts(self.scale, n * g) };
        let offsets = unsafe { std::slice::from_raw_parts(self.offset, n * g) };
        for ti in 0..t {
            let xst = xs[ti];
            let gs = &gsum[ti * g..(ti + 1) * g];
            for rr in 0..n_part {
                let row = r0 + rr;
                let base = row * g;
                let mut corr = 0f32;
                for gi in 0..g {
                    let s = tab.get(scales[base + gi]);
                    let o = tab.get(offsets[base + gi]);
                    corr += s * (8.0 + o) * gs[gi] as f32;
                }
                let mut y = corr;
                for b in 0..buckets {
                    let v = self.state.out_bufs[b][ti * n_part + rr];
                    y += tab.get(v);
                }
                out[ti * n + row] = xst * y;
            }
        }
        true
    }
}

/// Try to run the tail rows [r0, n) of a matmul on the Hexagon NPU. Returns
/// `(r0, pending)`, or None to stay on the CPU.
pub fn split(w: &Q4, a: &QActView) -> Option<(usize, Pending)> {
    let sh = share();
    if sh <= 0.0 || a.t < MIN_T.load(Ordering::Relaxed) as usize || w.k != a.k {
        return None;
    }
    if w.k % GS != 0 || w.n > MAX_NPU_ROWS || a.t > 16 {
        return None;
    }
    let n_part = split_rows(w.n, sh);
    if n_part < ROW_GRID || n_part > w.n {
        return None;
    }
    let r0 = w.n - n_part;
    let key = (n_part, w.k);
    let npu = get()?;
    let mut st = npu.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.ctx.is_null() || st.broken.contains(&key) || st.failed.contains(&key) {
        return None;
    }
    if !st.graphs.contains_key(&key) {
        match Graph::new(&npu.api, st.ctx, n_part, w.k) {
            Ok(g) => {
                st.graphs.insert(key, g);
            }
            Err(e) => {
                if DEBUG.load(Ordering::Relaxed) {
                    eprintln!("[npu] build {n_part}x{}: {e}", w.k);
                }
                st.failed.insert(key);
                return None;
            }
        }
    }
    if let Some(g) = st.graphs.get_mut(&key) {
        if let Err(e) = g.update(&npu.api, w, r0) {
            if DEBUG.load(Ordering::Relaxed) {
                eprintln!("[npu] update {n_part}x{}: {e}", w.k);
            }
            st.broken.insert(key);
            return None;
        }
    }
    let groups = w.k / GS;
    let t = a.t;
    // Activation inputs: deblocked QAct xq -> exact fp16 integer values, one
    // contiguous [t, 256] tensor per scale group.
    if st.xbuf.len() < t * w.k {
        st.xbuf.resize(t * w.k, 0);
    }
    for ti in 0..t {
        let row = &a.xq[ti * w.k..(ti + 1) * w.k];
        for gi in 0..groups {
            let src = &row[gi * GS..(gi + 1) * GS];
            let dst = &mut st.xbuf[(gi * t + ti) * GS..(gi * t + ti + 1) * GS];
            for b in 0..8 {
                for j in 0..16 {
                    dst[b * 32 + 2 * j] = f32_to_f16(src[b * 32 + j] as f32);
                    dst[b * 32 + 2 * j + 1] = f32_to_f16(src[b * 32 + 16 + j] as f32);
                }
            }
        }
    }
    let (buckets, handle, base_inputs, base_outputs) = {
        let graph = st.graphs.get(&key)?;
        (graph.buckets, graph.handle, graph.inputs.clone(), graph.outputs.clone())
    };
    if st.exec_in_dims.len() < groups {
        st.exec_in_dims.resize_with(groups, || Box::new([0u32, 0u32]));
    }
    if st.exec_out_dims.len() < buckets {
        st.exec_out_dims.resize_with(buckets, || Box::new([0u32, 0u32]));
    }
    if st.out_bufs.len() < buckets {
        st.out_bufs.resize_with(buckets, Vec::new);
    }
    for b in 0..buckets {
        st.out_bufs[b].resize(t * n_part, 0);
    }
    st.in_desc.clear();
    st.out_desc.clear();
    for gi in 0..groups {
        let xptr = unsafe { st.xbuf.as_mut_ptr().add(gi * t * GS) };
        let dims = &mut st.exec_in_dims[gi];
        dims[0] = t as u32;
        dims[1] = GS as u32;
        let dptr = dims.as_mut().as_mut_ptr();
        let mut d = base_inputs[gi];
        d.set_dims(dptr, xptr as *mut c_void, (t * GS * 2) as u32);
        st.in_desc.push(d);
    }
    for b in 0..buckets {
        let ptr = st.out_bufs[b].as_mut_ptr();
        let dims = &mut st.exec_out_dims[b];
        dims[0] = t as u32;
        dims[1] = n_part as u32;
        let dptr = dims.as_mut().as_mut_ptr();
        let mut d = base_outputs[b];
        d.set_dims(dptr, ptr as *mut c_void, (t * n_part * 2) as u32);
        st.out_desc.push(d);
    }
    st.wait.reset();
    let wait_ptr = (&*st.wait as *const Wait) as *mut c_void;
    let in_ptr = st.in_desc.as_ptr();
    let out_ptr = st.out_desc.as_mut_ptr();
    let rc = if let Some(exec_async) = npu.api.graph_execute_async() {
        unsafe {
            exec_async(
                handle,
                in_ptr,
                groups as u32,
                out_ptr,
                buckets as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                Some(notify_cb),
                wait_ptr,
            )
        }
    } else {
        let exec = npu.api.graph_execute()?;
        let rc = unsafe {
            exec(
                handle,
                in_ptr,
                groups as u32,
                out_ptr,
                buckets as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        st.wait.complete(rc);
        rc
    };
    if rc != QNN_SUCCESS {
        if DEBUG.load(Ordering::Relaxed) {
            eprintln!("[npu] graphExecute launch error {rc:#x}");
        }
        // bind rc to the wait so a failed async launch is not waited on
        if npu.api.graph_execute_async().is_some() && rc != QNN_SUCCESS {
            st.wait.complete(rc);
        }
        return None;
    }
    LAUNCHES.fetch_add(1, Ordering::Relaxed);
    Some((
        r0,
        Pending {
            state: st,
            key,
            t,
            n: w.n,
            n_part,
            r0,
            scale: w.scale,
            offset: w.offset,
            xs: a.xs.as_ptr(),
            gsum: a.gsum.as_ptr(),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::f32_to_f16;
    use crate::q4::QAct;

    #[test]
    fn ffi_layout_matches_qnn_headers() {
        // Values checked against QNN 2.25 headers with a C compiler.
        assert_eq!(std::mem::size_of::<QnnApiVersion>(), 24);
        assert_eq!(std::mem::size_of::<QnnScaleOffset>(), 8);
        assert_eq!(std::mem::size_of::<QnnBwAxisScaleOffset>(), 32);
        assert_eq!(std::mem::size_of::<QnnQuantizeParams>(), 40);
        assert_eq!(std::mem::size_of::<QnnTensorV1>(), 112);
        assert_eq!(std::mem::size_of::<QnnTensor>(), 144);
        assert_eq!(std::mem::size_of::<QnnScalar>(), 16);
        assert_eq!(std::mem::size_of::<QnnParam>(), 160);
        assert_eq!(std::mem::size_of::<QnnOpConfigV1>(), 72);
        assert_eq!(std::mem::size_of::<QnnOpConfig>(), 80);
        assert_eq!(std::mem::size_of::<QnnInterface>(), 536);
        assert_eq!(std::mem::offset_of!(QnnInterface, funcs), 40);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, quantize_params), 32);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, dimensions), 80);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, mem), 96);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, params), 32);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, input_tensors), 48);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, output_tensors), 64);
    }

    fn scalar_reference(w: &Q4, x: &[f32], t: usize) -> Vec<f32> {
        let mut a = QAct::new();
        a.quantize(x, t, w.k);
        let mut out = vec![0f32; t * w.n];
        let tab = f16_table();
        let g = w.k / GS;
        for ti in 0..t {
            for r in 0..w.n {
                let mut y = 0f32;
                for gi in 0..g {
                    let s = tab.get(unsafe { *w.scale.add(r * g + gi) });
                    let o = tab.get(unsafe { *w.offset.add(r * g + gi) });
                    let mut isum = 0i64;
                    for b in 0..8 {
                        for j in 0..16 {
                            let byte = unsafe { *w.packed.add(r * w.k / 2 + gi * GS / 2 + b * 16 + j) };
                            let even = (byte & 15) as i64;
                            let odd = (byte >> 4) as i64;
                            let xe = a.xq[ti * w.k + gi * GS + b * 32 + j] as i64;
                            let xo = a.xq[ti * w.k + gi * GS + b * 32 + 16 + j] as i64;
                            isum += even * xe + odd * xo;
                        }
                    }
                    y += s * (isum as f32 + o * a.gsum[ti * g + gi] as f32);
                }
                out[ti * w.n + r] = y * a.xs[ti];
            }
        }
        out
    }

    #[test]
    fn staging_and_correction_match_meta_formula() {
        for &(n, k, t) in &[(8usize, 256usize, 3usize), (8, 512, 2)] {
            let mut seed = 0x1234_5678u64;
            let mut rnd = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed
            };
            let packed: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
            let scale: Vec<u16> =
                (0..n * k / GS).map(|_| f32_to_f16(0.002 + (rnd() % 50) as f32 * 1e-4)).collect();
            let offset: Vec<u16> =
                (0..n * k / GS).map(|_| f32_to_f16(-8.0 + (rnd() % 70) as f32 * 0.1)).collect();
            let w = Q4 { n, k, packed: packed.as_ptr(), scale: scale.as_ptr(), offset: offset.as_ptr() };
            let x: Vec<f32> = (0..t * k).map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0).collect();
            let mut a = QAct::new();
            a.quantize(&x, t, k);
            let view = a.view();
            let reference = scalar_reference(&w, &x, t);
            let groups = k / GS;
            let mut staged = vec![0u8; n * k];
            let mut scales = vec![0f32; n * groups];
            stage_weights(&w, 0, n, groups, &mut staged, &mut scales);
            // compute signed INT4 main term from the staged bytes, dot with xq,
            // then add the CPU correction: must match the scalar reference.
            let mut out = vec![0f32; t * n];
            add_correction(&w, &view, 0, n, &mut out);
            for ti in 0..t {
                for r in 0..n {
                    let mut main = 0f32;
                    for g in 0..groups {
                        let mut dot = 0i64;
                        let src = &a.xq[ti * k + g * GS..ti * k + (g + 1) * GS];
                        for c in 0..GS {
                            let xv = |c: usize| -> i64 {
                                let b = c / 32;
                                let off = c % 32;
                                let idx = if off % 2 == 0 { b * 32 + off / 2 } else { b * 32 + 16 + off / 2 };
                                src[idx] as i64
                            };
                            let byte = staged[(g * n + r) * GS + c];
                            let v = (byte & 15) as i8;
                            let v = (if v >= 8 { v - 16 } else { v }) as i64;
                            dot += v * xv(c);
                        }
                        main += scales[g * n + r] * dot as f32;
                    }
                    let y = a.xs[ti] * (main + out[ti * n + r] / a.xs[ti]);
                    assert!(
                        (y - reference[ti * n + r]).abs() <= 1e-4 * reference[ti * n + r].abs().max(1.0),
                        "n={n} k={k} t={ti} r={r}: {y} vs {}",
                        reference[ti * n + r]
                    );
                }
            }
        }
    }

    #[test]
    #[ignore = "needs GLINT_QNN_TEST_LIB pointing at a QNN test library (not in the repo)"]
    fn mock_qnn_end_to_end() {
        let lib = std::env::var("GLINT_QNN_TEST_LIB").expect("GLINT_QNN_TEST_LIB");
        std::env::set_var("GLINT_QNN_LIB", lib);
        let pool = crate::pool::Pool::new(1);
        let (n, k, t) = (128usize, 1280usize, 3usize);
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let packed: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
        let scale: Vec<u16> =
            (0..n * k / GS).map(|_| f32_to_f16(0.002 + (rnd() % 50) as f32 * 1e-4)).collect();
        let offset: Vec<u16> =
            (0..n * k / GS).map(|_| f32_to_f16(-8.0 + (rnd() % 70) as f32 * 0.1)).collect();
        let w = Q4 { n, k, packed: packed.as_ptr(), scale: scale.as_ptr(), offset: offset.as_ptr() };
        let x: Vec<f32> = (0..t * k).map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0).collect();
        let mut a = QAct::new();
        a.quantize(&x, t, k);
        for share in [1.0f32, 0.5] {
            assert!(enable(share), "NPU unavailable: {}", describe());
            let before = LAUNCHES.load(Ordering::Relaxed);
            let mut out = vec![0f32; t * n];
            crate::q4::matmul(&pool, &w, &a, &mut out);
            assert!(LAUNCHES.load(Ordering::Relaxed) > before, "NPU did not launch at share {share}");
            // CPU-only reference (the NPU is bypassed with share 0)
            set_share(0.0);
            let mut cpu = vec![0f32; t * n];
            crate::q4::matmul(&pool, &w, &a, &mut cpu);
            set_share(share);
            let m = cpu.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
            let worst = cpu.iter().zip(&out).map(|(b, q)| (b - q).abs() / m).fold(0f32, f32::max);
            assert!(worst < 5e-3, "NPU relative error {worst:.3e} at share {share}");
        }
    }

    #[test]
    fn signed_nibble_and_split_rows() {
        for q in 0u8..16 {
            let b = q ^ 8;
            let signed = if b & 8 != 0 { b as i8 - 16 } else { b as i8 };
            assert_eq!(signed, q as i8 - 8);
        }
        assert_eq!(split_rows(4096, 0.5), 2048);
        assert_eq!(split_rows(256, 0.25), 64);
        assert_eq!(split_rows(100, 0.5), 0);
        assert_eq!(split_rows(6656, 1.0), 6656);
    }
}
