//! Hexagon NPU backend for the Poco F6 (Snapdragon 8s Gen 3, HTP v73),
//! through Qualcomm AI Engine Direct (QNN) loaded at runtime with dlopen.
//!
//! FFI source of truth: the declarations below were checked against five real
//! Qualcomm QNN header sets from public mirrors (core API version printed by
//! each `QnnCommon.h`):
//!  * 2.18.0: QNN SDK 2.25.0.240728, `qdsp6sw/qualcomm-ai-engine-direct-sdk`
//!    tag/ref `V2.25.0.240728`, `include/QNN/*.h`.
//!  * 2.27.0: `qualcomm/geniex-qairt-plugin` commit `3932b9d84b`,
//!    `qnn-api/include/*.h` (QAIRT 2.36 era).
//!  * 2.34.0: `white-and-dark/qairt` branch `main`, `include/QNN/*.h`
//!    (QAIRT 2.45).
//!  * 2.39.0: `qualcomm/geniex-qairt-plugin` commit `75c0b6d1cd`,
//!    `qnn-api/include/*.h` (QAIRT 2.50).
//!  * 2.40.0: `qualcomm/geniex-qairt-plugin` branch `main` (`cb8556520c`),
//!    `qnn-api/include/*.h` (QAIRT 2.51.0).
//!
//! A gcc probe compiled against all five header sets prints the same used
//! struct sizes/offsets, enum values, tensor types, quantization encodings, op
//! names/parameters and the same first 62 `QNN_INTERFACE_VER_TYPE` field names
//! (the table only appends fields: 62, 68, 72, 75 and 75 pointers). The runtime
//! gate accepts core API 2.18..=2.40; exact API minors that were not fetched
//! (2.19..2.26, 2.28..2.33, 2.35..2.38) rely on this identical prefix and
//! Qualcomm's documented ABI-compatible append-only interface. Libraries older
//! than 2.18 or newer than 2.40 are refused rather than reading an unverified
//! table. Before any QNN call, the backend also
//! asks `QnnProperty_hasCapability` for graph composition and updateable static
//! tensors; if the library does not report both, the backend reports itself
//! unavailable and the engine stays on the CPU/GPU.
//!
//! Meta's Q4 weights are `(q + off) * scale` with one fp16 scale and a
//! fractional fp16 offset per 256 columns. QNN's integer zero point cannot hold
//! `off` exactly, so the weight nibbles are shifted by 8 when staged:
//! `w = q - 8` is a signed INT4 value in [-8, 7] stored unpacked as one byte per
//! weight in the low 4 bits (`QNN_DATATYPE_SFIXED_POINT_8` with `bitwidth = 4`;
//! QNN's `Qnn_BwAxisScaleOffset_t` docs say the low bits are two's complement
//! and upper bits are ignored). Each 256-column group becomes a symmetric
//! per-channel INT4 MatMul with scale `s[row, group]`. The linear correction
//! `(8 + off) * s * sum(q_activation)` is computed on the CPU in fp32, which
//! keeps Meta's fractional offset exact. Each group is a separate MatMul
//! because the HTP op definition is per-channel and not per-group (QNN 2.25
//! docs; HTP acceptance of this graph is unproven); a few partial sums come back
//! in fp16, and the CPU sums and rescales them in fp32.
//!
//! The QNN graph for a matrix shape is built once with updateable static weight
//! tensors (`QNN_TENSOR_TYPE_UPDATEABLE_STATIC`). `QnnTensor_createGraphTensor`
//! docs only document data-at-creation for `QNN_TENSOR_TYPE_STATIC`; this code
//! passes initial weight data with `UPDATEABLE_STATIC`, which is not explicitly
//! documented and is unproven on HTP (the mock expects it). Every layer streams
//! its current weights into the graph with `QnnTensor_updateGraphTensors`
//! followed by `QnnGraph_finalize`, so the NPU does not need a 14 GB context
//! binary and the model stays in its `.glint` file. QNN documentation is in tension here: the
//! 2.25/2.53 supported-capabilities table lists updateable static tensors as
//! supported on the HTP aarch64 target (not on Windows, QNX, QCLINUX, ARM_SIDE
//! or HEXAGON), while the 2.53 supported-API table lists
//! `QnnTensor_updateGraphTensors` as not supported. The backend therefore asks
//! `QnnProperty_hasCapability` for the capability at init, marks a shape broken
//! when its graph build fails, and disables the NPU path when a weight update
//! or execute fails. `split()` then returns None: q4.rs runs all rows of that
//! matmul through its normal CPU/GPU path, and the NPU path is disabled for the
//! rest of the run with the reason kept for `unavailable_reason()`.
//! MatMul execution is synchronous: `split()` calls `QnnGraph_execute` and
//! returns only after it has finished, so the CPU/GPU rows run after the HTP
//! rows, not in parallel with them. The QNN 2.53 supported-API table lists
//! `QnnGraph_executeAsync` as unsupported on the HTP backend, so this binding
//! never calls it. Single-token decode (`a.t < 2`) and the 202k-row LM head
//! stay on the CPU. The LM head has 202,048 rows at 6,656 columns (hidden
//! size): one unpacked `SFIXED_POINT_8` copy is 202,048 x 6,656 = 1,344,831,488
//! bytes (about 1.34 GB) plus 202,048 x 26 x 4 = 21,012,992 bytes (about
//! 20 MiB) of scales, and `reserve_bytes()` counts three copies of weights and
//! scales (process staging, QNN updateable copy, prepared copy).
//!
//! The QNN libraries are proprietary and not in this repository. Bundle the
//! aarch64-android QNN HTP libraries (`QNN_SDK_ROOT` + `scripts/stage-qnn.sh`)
//! or point `GLINT_QNN_LIB` at `libQnnHtp.so` or at the folder that holds it.
//! Without them the backend reports
//! itself unavailable and the engine stays on the CPU/GPU.
//!
//! Nothing here was run against a real `libQnnHtp.so` or on a phone in CI.
//! Tests use an in-process mock of the QNN table; on-device behavior (whether
//! HTP accepts updateable INT4 MatMul tensors and how fast or accurate it is)
//! is unproven until `nputest`, `diag` and the app speed test run on a Poco F6.

use crate::config::Config;
use crate::num::{f16_table, f32_to_f16};
use crate::q4::{QActView, GS, Q4};
use std::collections::{HashMap, HashSet};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};

type Handle = *mut c_void;
type ErrHandle = u64;
type Ptr = *mut c_void;

// Enum and struct values below cite Qualcomm QNN SDK 2.25.0.240728 headers
// (`include/QNN`, core API 2.18.0): QnnTypes.h, QnnCommon.h, QnnInterface.h,
// QnnProperty.h, QnnOpDef.h; see the layout test at the bottom of this file.
const QNN_SUCCESS: ErrHandle = 0;
const QNN_DATATYPE_FLOAT_16: i32 = 0x0216; // QnnTypes.h Qnn_DataType_t
const QNN_DATATYPE_SFIXED_POINT_8: i32 = 0x0308; // QnnTypes.h Qnn_DataType_t
const QNN_DATATYPE_BOOL_8: i32 = 0x0508; // QnnTypes.h Qnn_DataType_t
const QNN_TENSOR_TYPE_APP_WRITE: i32 = 0; // QnnTypes.h Qnn_TensorType_t
const QNN_TENSOR_TYPE_APP_READ: i32 = 1; // QnnTypes.h Qnn_TensorType_t
const QNN_TENSOR_TYPE_NATIVE: i32 = 3; // QnnTypes.h Qnn_TensorType_t
const QNN_TENSOR_TYPE_UPDATEABLE_STATIC: i32 = 6; // QnnTypes.h Qnn_TensorType_t
const QNN_TENSORMEMTYPE_RAW: i32 = 0; // QnnTypes.h Qnn_TensorMemType_t
const QNN_TENSOR_VERSION_1: u32 = 1; // QnnTypes.h Qnn_TensorVersion_t
const QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER: u32 = 0; // QnnTypes.h (DENSE == FLAT_BUFFER == 0)
const QNN_DEFINITION_UNDEFINED: i32 = 0x7fff_ffff; // QnnTypes.h Qnn_Definition_t
const QNN_DEFINITION_DEFINED: i32 = 1; // QnnTypes.h Qnn_Definition_t
const QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET: i32 = 3; // QnnTypes.h
const QNN_QUANTIZATION_ENCODING_UNDEFINED: i32 = 0x7fff_ffff; // QnnTypes.h
const QNN_PARAMTYPE_SCALAR: i32 = 0; // QnnTypes.h Qnn_ParamType_t
const QNN_OPCONFIG_VERSION_1: u32 = 1; // QnnTypes.h Qnn_OpConfigVersion_t
const QNN_LOG_LEVEL_ERROR: i32 = 1; // QnnLog.h QnnLog_Level_t
const QNN_LOG_LEVEL_INFO: i32 = 3; // QnnLog.h QnnLog_Level_t
const QNN_BACKEND_ID_HTP: u32 = 6; // HTP/QnnHtpCommon.h QNN_BACKEND_ID_HTP

// QnnProperty.h capability keys (QNN 2.25, QnnProperty.h):
// QNN_PROPERTY_GROUP_CORE = 1, QNN_PROPERTY_GROUP_BACKEND = CORE + 100,
// QNN_PROPERTY_GROUP_TENSOR = CORE + 500.
const QNN_PROPERTY_BACKEND_SUPPORT_COMPOSITION: u32 = 107; // 1 + 100 + 6
const QNN_PROPERTY_TENSOR_SUPPORT_UPDATEABLE_STATIC_TENSORS: u32 = 506; // 1 + 500 + 5

// Core API versions verified against real headers (see the module comment for
// the exact repositories/commits): 2.18.0 (SDK 2.25), 2.27.0, 2.34.0, 2.39.0
// and 2.40.0 (QAIRT 2.51). A gcc probe printed identical sizes/offsets/enums
// on all five and the same first 62 `QNN_INTERFACE_VER_TYPE` field names
// (62/68/72/75/75 pointers: later tables only append after slot 61). Versions
// outside 2.18..=2.40 are refused in init() instead of reading an unverified
// table; un-fetched minors inside the window rely on the identical prefix
// across the five verified header sets.
const QNN_API_MAJOR: u32 = 2;
const QNN_MIN_API_MINOR: u32 = 18;
const QNN_MAX_VERIFIED_API_MINOR: u32 = 40;
// QnnInterface_ImplementationV2_18_t slot indices (QnnInterface.h, QNN 2.25).
const IDX_PROPERTY_HAS_CAPABILITY: usize = 0;
const IDX_BACKEND_CREATE: usize = 1;
const IDX_CONTEXT_CREATE: usize = 9;
const IDX_CONTEXT_FREE: usize = 14;
const IDX_GRAPH_CREATE: usize = 15;
const IDX_GRAPH_ADD_NODE: usize = 18;
const IDX_GRAPH_FINALIZE: usize = 19;
const IDX_GRAPH_EXECUTE: usize = 21;
const IDX_CREATE_GRAPH_TENSOR: usize = 24;
const IDX_LOG_CREATE: usize = 25;
const IDX_DEVICE_CREATE: usize = 40;
const IDX_UPDATE_GRAPH_TENSORS: usize = 57;
// QnnInterface_ImplementationV2_18_t has 62 function pointers. Later tables
// append slots (75 in QNN 2.40); this binding only reads slots <= 57.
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
struct QnnSparseLayoutHybridCoo {
    num_specified_elements: u32,
    num_sparse_dimensions: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QnnSparseParams {
    type_: u32,
    hybrid_coo: QnnSparseLayoutHybridCoo,
}

// Qnn_TensorV2_t (QnnTypes.h). This module always writes version 1 tensors; the
// V2 layout is here so the union size and the layout test match the header.
#[repr(C)]
#[derive(Clone, Copy)]
struct QnnTensorV2 {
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
    is_dynamic_dimensions: *mut u8,
    sparse_params: QnnSparseParams,
    is_produced: u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
union QnnTensorUnion {
    v1: QnnTensorV1,
    v2: QnnTensorV2,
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

impl QnnScalarUnion {
    /// `Qnn_Scalar_t` for `QNN_DATATYPE_BOOL_8`. Zero every byte first so the
    /// padding in the 8-byte union is deterministic, then set the one field the
    /// C API reads for this data type.
    fn bool8(value: bool) -> Self {
        let mut u: Self = unsafe { std::mem::zeroed() };
        u.bool8 = value as u8;
        u
    }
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
// First parameter is QnnLog_Callback_t (QnnLog.h:91). The real callback takes a
// va_list as its fourth argument; we always pass NULL, which QnnLog.h allows
// (the backend then logs to the default stream), so a log callback is never
// called through this binding. QnnLog_create's second and third parameters are
// QnnLog_Level_t (int) and Qnn_LogHandle_t*.
type FnLogCreate = unsafe extern "C" fn(*mut c_void, i32, *mut Handle) -> ErrHandle;
type FnPropertyHasCapability = unsafe extern "C" fn(u32) -> ErrHandle;
type FnBackendCreate = unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> ErrHandle;
type FnDeviceCreate = unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> ErrHandle;
type FnContextCreate =
    unsafe extern "C" fn(Handle, Handle, *const *const c_void, *mut Handle) -> ErrHandle;
type FnContextFree = unsafe extern "C" fn(Handle, Handle) -> ErrHandle;
type FnGraphCreate =
    unsafe extern "C" fn(Handle, *const c_char, *const *const c_void, *mut Handle) -> ErrHandle;
type FnGraphAddNode = unsafe extern "C" fn(Handle, QnnOpConfig) -> ErrHandle;
type FnGraphFinalize = unsafe extern "C" fn(Handle, Handle, Handle) -> ErrHandle;
type FnGraphExecute = unsafe extern "C" fn(
    Handle,
    *const QnnTensor,
    u32,
    *mut QnnTensor,
    u32,
    Handle,
    Handle,
) -> ErrHandle;
type FnCreateGraphTensor = unsafe extern "C" fn(Handle, *mut QnnTensor) -> ErrHandle;
type FnUpdateGraphTensors = unsafe extern "C" fn(Handle, *const *const QnnTensor, u64) -> ErrHandle;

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
    fn property_has_capability(&self) -> Option<FnPropertyHasCapability> {
        unsafe { self.f(IDX_PROPERTY_HAS_CAPABILITY) }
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
    /// Matches QNN_QUANTIZE_PARAMS_INIT (QnnTypes.h):
    /// encodingDefinition = QNN_DEFINITION_UNDEFINED (0x7FFFFFFF, not 0, which
    /// is QNN_DEFINITION_IMPL_GENERATED), quantizationEncoding =
    /// QNN_QUANTIZATION_ENCODING_UNDEFINED, and a zeroed scaleOffsetEncoding.
    fn undefined() -> Self {
        // Zero the whole struct first: with encoding UNDEFINED the backend must
        // not read the union, but leaving 24 trailing bytes uninitialized is
        // needless. All fields are integers or raw pointers, so all-zero is a
        // valid value (QNN_QUANTIZE_PARAMS_INIT zeroes scaleOffsetEncoding).
        let mut p: QnnQuantizeParams = unsafe { std::mem::zeroed() };
        p.encoding_definition = QNN_DEFINITION_UNDEFINED;
        p.quantization_encoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
        p
    }
    /// Symmetric per-output-row INT4 weights stored unpacked in int8 bytes:
    /// `QNN_BwAxisScaleOffset_t` with bitwidth 4, as laid out by the QNN 2.25
    /// headers. Whether HTP accepts this weight layout is unproven until the
    /// on-device tests run.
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
                    data_format: QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER,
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
    #[allow(clippy::too_many_arguments)]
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

// ---------------------------------------------------------------- QNN graph

// The boxed names and dims keep their heap addresses stable when the Vec grows:
// QNN keeps the pointers until the context is freed.
#[allow(clippy::vec_box)]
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
    /// `gid` is unique within the QNN context. QnnTensor.h:139-141 says a
    /// duplicate tensor name in the graph or parent context is undefined
    /// behaviour, and one context holds several graphs (one per shape), so every
    /// tensor and node name is prefixed with `g{gid}`.
    fn new(api: &Api, ctx: Handle, n: usize, k: usize, gid: u64) -> Result<Graph, String> {
        if n == 0 || k == 0 || !k.is_multiple_of(GS) || n % 2 != 0 {
            return Err(format!("unsupported NPU shape {n}x{k}"));
        }
        let groups = k / GS;
        let buckets = groups.min(BUCKETS);
        let weights_len = n * k;
        let mut weights = vec![0u8; weights_len];
        // positive scales keep graph validation happy before real weights arrive
        let scales = vec![1.0f32; groups * n];

        let graph_create = api.graph_create().ok_or("missing graphCreate")?;
        let create_tensor = api
            .create_graph_tensor()
            .ok_or("missing tensorCreateGraphTensor")?;
        let add_node = api.graph_add_node().ok_or("missing graphAddNode")?;
        let finalize = api.graph_finalize().ok_or("missing graphFinalize")?;

        let mut names: Vec<Box<CString>> = Vec::new();
        let mut dims: Vec<Box<[u32; 2]>> = Vec::new();
        let mut input_tensors = Vec::with_capacity(groups);
        let mut output_tensors = Vec::with_capacity(buckets);
        let mut weight_tensors = Vec::with_capacity(groups);
        let tag = format!("g{gid}");
        let graph_name = Box::new(CString::new(format!("glint_mm_{n}x{k}_{tag}")).unwrap());
        let mut handle: Handle = std::ptr::null_mut();
        let rc = unsafe { graph_create(ctx, graph_name.as_ptr(), std::ptr::null(), &mut handle) };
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
            let name = push_name(format!("{tag}_x_{g}"), &mut names);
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
            let name = push_name(format!("{tag}_y_{b}"), &mut names);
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
        // bitwidth 4; low 4 bits, upper bits ignored per Qnn_BwAxisScaleOffset_t
        // docs), per-row scale. Per the QNN 2.25 HTP Backend Op Definition
        // Supplement (MatMul constraints), HTP MatMul with activation FP16 and
        // weight SFIXED_POINT_8 under BW_AXIS_SCALE_OFFSET quantizes on dim 0
        // ('m' of [m, n]) when transpose_in1 is true; HTP accepting this is
        // unproven on hardware.
        let scales_ptr = scales.as_ptr();
        for g in 0..groups {
            let name = push_name(format!("{tag}_w_{g}"), &mut names);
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

        let bucket_range =
            |b: usize| -> (usize, usize) { (b * groups / buckets, (b + 1) * groups / buckets) };

        // MatMul nodes for every group; output goes to the graph output when a
        // bucket holds a single group, else to a native partial sum.
        let mut bucket_terms: Vec<Vec<QnnTensor>> = vec![Vec::new(); buckets];
        let mut bucket_done = vec![false; buckets];
        let mut node_names: Vec<Box<CString>> = Vec::new();
        for g in 0..groups {
            let b = (0..buckets)
                .find(|&b| {
                    let (s, e) = bucket_range(b);
                    g >= s && g < e
                })
                .unwrap();
            let (s, e) = bucket_range(b);
            let out = if e - s == 1 {
                bucket_done[b] = true;
                output_tensors[b]
            } else {
                let name = push_name(format!("{tag}_m_{g}"), &mut names);
                let d = push_dims([1, n as u32], &mut dims);
                let mut t = QnnTensor::new(
                    name,
                    QNN_TENSOR_TYPE_NATIVE,
                    QNN_DATATYPE_FLOAT_16,
                    QnnQuantizeParams::undefined(),
                    d,
                    std::ptr::null_mut(),
                    0,
                );
                // Every tensor in an opConfig must be registered with the
                // graph first so the backend assigns it an ID (QnnGraph.h,
                // QnnGraph_addNode note; QnnTensor.h createGraphTensor).
                let rc = unsafe { create_tensor(handle, &mut t) };
                if rc != QNN_SUCCESS {
                    return Err(format!("create native sum tensor error {rc:#x}"));
                }
                bucket_terms[b].push(t);
                t
            };
            let mut param = QnnParam {
                param_type: QNN_PARAMTYPE_SCALAR,
                name: PARAM_TRANSPOSE_IN1,
                u: QnnParamUnion {
                    scalar: QnnScalar {
                        data_type: QNN_DATATYPE_BOOL_8,
                        u: QnnScalarUnion::bool8(true),
                    },
                },
            };
            let mut inputs = [input_tensors[g], weight_tensors[g]];
            let mut outputs = [out];
            let node_name = Box::new(CString::new(format!("{tag}_mm_{g}")).unwrap());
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
                    let name = push_name(format!("{tag}_s_{b}_{step}_{i}"), &mut names);
                    let d = push_dims([1, n as u32], &mut dims);
                    let mut out = QnnTensor::new(
                        name,
                        QNN_TENSOR_TYPE_NATIVE,
                        QNN_DATATYPE_FLOAT_16,
                        QnnQuantizeParams::undefined(),
                        d,
                        std::ptr::null_mut(),
                        0,
                    );
                    let rc = unsafe { create_tensor(handle, &mut out) };
                    if rc != QNN_SUCCESS {
                        return Err(format!("create native add tensor error {rc:#x}"));
                    }
                    let mut inputs = [terms[i], terms[i + 1]];
                    let mut outputs = [out];
                    let node_name =
                        Box::new(CString::new(format!("{tag}_a_{b}_{step}_{i}")).unwrap());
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
            let node_name = Box::new(CString::new(format!("{tag}_a_{b}_final")).unwrap());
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
        stage_weights(
            w,
            r0,
            self.n,
            self.groups,
            &mut self.weights,
            &mut self.scales,
        );
        let update = api
            .update_graph_tensors()
            .ok_or("missing tensorUpdateGraphTensors")?;
        let finalize = api.graph_finalize().ok_or("missing graphFinalize")?;
        let mut ptrs: Vec<*const QnnTensor> = Vec::with_capacity(self.groups);
        for t in self.weight_tensors.iter().take(self.groups) {
            ptrs.push(t as *const QnnTensor);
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
        let src_row =
            unsafe { std::slice::from_raw_parts(w.packed.add(wr * row_bytes), row_bytes) };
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
            for (gi, &gsv) in gs.iter().enumerate() {
                let s = tab.get(unsafe { *w.scale.add(row * g + gi) });
                let o = tab.get(unsafe { *w.offset.add(row * g + gi) });
                corr += s * (8.0 + o) * gsv as f32;
            }
            out[ti * n + row] = xs * corr;
        }
    }
}

// ---------------------------------------------------------------- backend

#[allow(clippy::vec_box)] // boxed dims keep stable pointers for QNN descriptors
struct State {
    ctx: Handle,
    /// Monotonic graph id inside this context; prefixes every tensor and node
    /// name so graphs that share a context never reuse a name.
    next_graph_id: u64,
    graphs: HashMap<(usize, usize), Graph>,
    failed: HashSet<(usize, usize)>,
    broken: HashSet<(usize, usize)>,
    /// Set when a QNN call fails at run time (for example a failed
    /// `QnnGraph_execute`). While set, no new NPU matmul is started and the
    /// engine stays on the CPU/GPU path.
    disabled_reason: Option<String>,
    xbuf: Vec<u16>,
    out_bufs: Vec<Vec<u16>>,
    in_desc: Vec<QnnTensor>,
    out_desc: Vec<QnnTensor>,
    exec_in_dims: Vec<Box<[u32; 2]>>,
    exec_out_dims: Vec<Box<[u32; 2]>>,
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
        let Ok(c) = CString::new(n.as_str()) else {
            continue;
        };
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

/// Search order for `libQnnHtp.so`: `GLINT_QNN_LIB` (a `.so` path, or a folder
/// with `libQnnHtp.so` added), then `GLINT_QNN_LIB_DIR` (folder), then the
/// directory of the running binary, then the default relative and phone paths.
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
            push(
                &mut v,
                dir.join("libQnnHtp.so").to_string_lossy().into_owned(),
            );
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

/// Check the core API version against the real QNN headers this binding was
/// verified with: 2.18.0 (SDK 2.25), 2.27.0, 2.34.0, 2.39.0 and 2.40.0
/// (QAIRT 2.51). All five header sets have the same used function-table prefix
/// and the same used layouts, so the 2.18..=2.40 window is accepted.
fn check_api_version(ver: QnnVersion) -> Result<(), String> {
    if ver.major != QNN_API_MAJOR {
        return Err(format!(
            "QNN core API {}.{}.{} is not supported (only {}.{}..{}.{} was verified)",
            ver.major,
            ver.minor,
            ver.patch,
            QNN_API_MAJOR,
            QNN_MIN_API_MINOR,
            QNN_API_MAJOR,
            QNN_MAX_VERIFIED_API_MINOR
        ));
    }
    if ver.minor < QNN_MIN_API_MINOR {
        return Err(format!(
            "QNN core API {}.{}.{} is older than {}.{} (SDK 2.25); upgrade the QNN library",
            ver.major, ver.minor, ver.patch, QNN_API_MAJOR, QNN_MIN_API_MINOR
        ));
    }
    if ver.minor > QNN_MAX_VERIFIED_API_MINOR {
        return Err(format!(
            "QNN core API {}.{}.{} is newer than the newest headers verified here ({}.{}); refusing to guess the function table",
            ver.major, ver.minor, ver.patch, QNN_API_MAJOR, QNN_MAX_VERIFIED_API_MINOR
        ));
    }
    Ok(())
}

/// Ask the backend whether it supports the two APIs this module cannot work
/// without: graph composition and updateable static tensors. QnnProperty.h:
/// QNN_PROPERTY_SUPPORTED == QNN_SUCCESS; anything else means do not run.
fn check_capabilities(api: &Api) -> Result<(), String> {
    let has = api
        .property_has_capability()
        .ok_or("QNN interface missing propertyHasCapability")?;
    for (key, what) in [
        (
            QNN_PROPERTY_BACKEND_SUPPORT_COMPOSITION,
            "graph composition",
        ),
        (
            QNN_PROPERTY_TENSOR_SUPPORT_UPDATEABLE_STATIC_TENSORS,
            "updateable static tensors",
        ),
    ] {
        let rc = unsafe { has(key) };
        if rc != QNN_SUCCESS {
            return Err(format!(
                "QNN HTP does not report {what} (QnnProperty_hasCapability({key:#x}) = {rc:#x})"
            ));
        }
    }
    Ok(())
}

/// Validate a QNN interface provider and bring up the HTP backend objects.
/// This is the post-`dlopen` part of `init()`, split out so the tests can drive
/// the real gates (provider check, API version, required slots, capability
/// check, logCreate, backend/device/context creation) with the mock table.
fn from_interface(iface: &'static QnnInterface, lib: Ptr, found: &str) -> Result<Npu, String> {
    // Only accept an HTP provider. QNN_BACKEND_ID_HTP is 6 (QnnHtpCommon.h);
    // the provider name constant is QNN_HTP_INTERFACE_PROVIDER_NAME.
    let pname = if iface.provider_name.is_null() {
        ""
    } else {
        unsafe { CStr::from_ptr(iface.provider_name) }
            .to_str()
            .unwrap_or("")
    };
    if iface.backend_id != QNN_BACKEND_ID_HTP && pname != "HTP_QTI_AISW" {
        return Err("no QNN HTP interface provider in library".into());
    }
    let ver = iface.api_version.core;
    check_api_version(ver)?;
    let api = Api {
        funcs: iface as *const QnnInterface,
    };
    for (idx, name) in [
        (IDX_BACKEND_CREATE, "backendCreate"),
        (IDX_CONTEXT_CREATE, "contextCreate"),
        (IDX_GRAPH_CREATE, "graphCreate"),
        (IDX_GRAPH_ADD_NODE, "graphAddNode"),
        (IDX_GRAPH_FINALIZE, "graphFinalize"),
        (IDX_GRAPH_EXECUTE, "graphExecute"),
        (IDX_CREATE_GRAPH_TENSOR, "tensorCreateGraphTensor"),
        (IDX_UPDATE_GRAPH_TENSORS, "tensorUpdateGraphTensors"),
    ] {
        if api.ptr(idx) == 0 {
            return Err(format!("QNN interface missing {name}"));
        }
    }
    // Refuse to build graphs unless the backend advertises the APIs this
    // module depends on: graph composition and updateable static tensors.
    check_capabilities(&api)?;
    let mut logger: Handle = std::ptr::null_mut();
    if let Some(create_log) = api.log_create() {
        let level = if DEBUG.load(Ordering::Relaxed) {
            QNN_LOG_LEVEL_INFO
        } else {
            QNN_LOG_LEVEL_ERROR
        };
        let mut l: Handle = std::ptr::null_mut();
        // NULL callback (allowed by QnnLog.h): avoids the va_list callback ABI.
        if unsafe { create_log(std::ptr::null_mut(), level, &mut l) } == QNN_SUCCESS {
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
        "Hexagon HTP (QNN {}.{}.{}) via {}",
        ver.major, ver.minor, ver.patch, found
    );
    Ok(Npu {
        api,
        _lib: lib,
        _logger: logger,
        backend,
        device,
        state: Mutex::new(State {
            ctx,
            next_graph_id: 0,
            graphs: HashMap::new(),
            failed: HashSet::new(),
            broken: HashSet::new(),
            disabled_reason: None,
            xbuf: Vec::new(),
            out_bufs: Vec::new(),
            in_desc: Vec::new(),
            out_desc: Vec::new(),
            exec_in_dims: Vec::new(),
            exec_out_dims: Vec::new(),
        }),
        desc,
    })
}

fn init() -> Result<Npu, String> {
    if std::env::var_os("GLINT_NO_NPU").is_some() {
        return Err("disabled by GLINT_NO_NPU".into());
    }
    DEBUG.store(
        std::env::var_os("GLINT_NPU_DEBUG").is_some(),
        Ordering::Relaxed,
    );
    let (lib, found) = dlopen_any(&lib_candidates());
    if lib.is_null() {
        return Err(
            "no QNN HTP library found (bundle libQnnHtp.so from QNN SDK or set GLINT_QNN_LIB)"
                .into(),
        );
    }
    let get_providers: FnGetProviders = unsafe { sym(lib, "QnnInterface_getProviders") }
        .ok_or_else(|| "missing QnnInterface_getProviders".to_string())?;
    let mut providers: *const *const QnnInterface = std::ptr::null();
    let mut count = 0u32;
    let rc = unsafe { get_providers(&mut providers, &mut count) };
    if rc != QNN_SUCCESS || count == 0 || providers.is_null() {
        return Err(format!("QnnInterface_getProviders failed ({rc:#x})"));
    }
    // Pick the HTP provider; from_interface checks this again so the mock tests
    // exercise the same rejection path.
    let mut chosen: *const QnnInterface = std::ptr::null();
    for i in 0..count as usize {
        let p = unsafe { *providers.add(i) };
        if p.is_null() {
            continue;
        }
        let iface = unsafe { &*p };
        let pname = if iface.provider_name.is_null() {
            ""
        } else {
            unsafe { CStr::from_ptr(iface.provider_name) }
                .to_str()
                .unwrap_or("")
        };
        if iface.backend_id == QNN_BACKEND_ID_HTP || pname == "HTP_QTI_AISW" {
            chosen = p;
            break;
        }
    }
    if chosen.is_null() {
        return Err("no QNN HTP interface provider in library".into());
    }
    // SAFETY: the provider pointer points at static data owned by the loaded
    // QNN library, whose handle is kept in Npu::_lib for the process lifetime.
    let iface: &'static QnnInterface = unsafe { &*chosen };
    from_interface(iface, lib, found.as_deref().unwrap_or("libQnnHtp.so"))
}

impl Npu {
    fn reset_context(&self) -> Result<(), String> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.graphs.clear();
        st.failed.clear();
        st.broken.clear();
        st.disabled_reason = None;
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

/// One line describing what was found. If a run-time QNN failure disabled the
/// NPU path, the recorded reason is appended so logs and `diag` show it.
pub fn describe() -> String {
    match STATE.get_or_init(init) {
        Ok(n) => {
            let st = n.state.lock().unwrap_or_else(|e| e.into_inner());
            match &st.disabled_reason {
                Some(reason) => format!("{} (disabled: {reason})", n.desc),
                None => n.desc.clone(),
            }
        }
        Err(e) => format!("unavailable: {e}"),
    }
}

/// Why the NPU is unavailable, or None when it can be used. After QNN
/// initialised, this returns the recorded runtime failure that disabled the
/// NPU path (for example a failed `QnnGraph_execute`).
pub fn unavailable_reason() -> Option<String> {
    match STATE.get_or_init(init) {
        Ok(npu) => {
            let st = npu.state.lock().unwrap_or_else(|e| e.into_inner());
            st.disabled_reason.clone()
        }
        Err(e) => Some(e.clone()),
    }
}

/// The share is stored in steps of 1/1000, rounded to the nearest step and
/// clamped to [0, 1]. NaN and values <= 0 map to 0. A positive share below
/// 0.0005 rounds to 0, which turns the NPU off: `enable()` then returns false
/// instead of reporting an enabled NPU with a 0.0 share.
fn share_to_milli(share: f32) -> u32 {
    if share.is_nan() || share <= 0.0 {
        0
    } else {
        (share * 1000.0).round().clamp(0.0, 1000.0) as u32
    }
}

/// Turn the NPU on with a share of each matmul's output rows. The share is
/// quantized to steps of 1/1000 (`share_to_milli`); if it rounds to 0 (share
/// below 0.0005, zero or NaN) the NPU is turned off and this returns false.
pub fn enable(share: f32) -> bool {
    let new_milli = share_to_milli(share);
    if new_milli == 0 {
        let was = ENABLED.swap(false, Ordering::Relaxed);
        SHARE.store(0, Ordering::Relaxed);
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
        SHARE.store(0, Ordering::Relaxed);
        return false;
    };
    let old_milli = SHARE.load(Ordering::Relaxed);
    let was = ENABLED.swap(true, Ordering::Relaxed);
    SHARE.store(new_milli, Ordering::Relaxed);
    if !was || old_milli != new_milli {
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
    SHARE.store(share_to_milli(share), Ordering::Relaxed);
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
    (
        ENABLED.load(Ordering::Relaxed),
        SHARE.load(Ordering::Relaxed),
    )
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
    v.retain(|&(n, k)| {
        n > 0 && n <= MAX_NPU_ROWS && k % GS == 0 && split_rows(n, share()) >= ROW_GRID
    });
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
    let Some(npu) = get() else {
        return Err(describe());
    };
    if share() <= 0.0 {
        return Ok(());
    }
    let mut st = npu.state.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(reason) = &st.disabled_reason {
        return Err(reason.clone());
    }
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
        let gid = st.next_graph_id;
        st.next_graph_id += 1;
        match Graph::new(&npu.api, st.ctx, np, k, gid) {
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
    if errs.is_empty() {
        Ok(())
    } else {
        Err(errs.join("; "))
    }
}

// ---------------------------------------------------------------- matmul hook

pub(crate) struct Pending {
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
    /// Add the exact fp32 correction to the NPU partial sums and write rows
    /// [r0, n) of `out`. The false return is a defensive guard only: `split()`
    /// holds the state lock from execute to finish, so under normal operation
    /// this returns true. If it ever returns false, the caller recomputes those
    /// rows on the CPU.
    pub(crate) fn finish(self, out: &mut [f32]) -> bool {
        let Pending {
            mut state,
            key,
            t,
            n,
            n_part,
            r0,
            scale,
            offset,
            xs,
            gsum,
        } = self;
        if state.disabled_reason.is_some() || state.broken.contains(&key) {
            return false;
        }
        if !state.graphs.contains_key(&key) {
            // Defensive only: split_at holds this same state lock until finish,
            // so the graph cannot disappear in normal operation. If it did, the
            // partial sums cannot be trusted; record why and let the caller
            // recompute its rows on the CPU.
            state.disabled_reason = Some(format!(
                "HTP graph {key:?} is not available at finish; NPU disabled"
            ));
            return false;
        }
        let Some(graph) = state.graphs.get(&key) else {
            return false;
        };
        let buckets = graph.buckets;
        debug_assert_eq!(n_part, graph.n);
        let tab = f16_table();
        let g = graph.groups;
        let xs = unsafe { std::slice::from_raw_parts(xs, t) };
        let gsum = unsafe { std::slice::from_raw_parts(gsum, t * g) };
        let scales = unsafe { std::slice::from_raw_parts(scale, n * g) };
        let offsets = unsafe { std::slice::from_raw_parts(offset, n * g) };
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
                for buf in state.out_bufs.iter().take(buckets) {
                    let v = buf[ti * n_part + rr];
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
pub(crate) fn split(w: &Q4, a: &QActView) -> Option<(usize, Pending)> {
    let sh = share();
    if sh.is_nan() || sh <= 0.0 {
        return None;
    }
    let npu = get()?;
    split_at(npu, w, a, sh)
}

fn split_at(npu: &'static Npu, w: &Q4, a: &QActView, sh: f32) -> Option<(usize, Pending)> {
    if sh.is_nan() || sh <= 0.0 || a.t < MIN_T.load(Ordering::Relaxed) as usize || w.k != a.k {
        return None;
    }
    if !w.k.is_multiple_of(GS) || w.n > MAX_NPU_ROWS || a.t > 16 {
        return None;
    }
    let n_part = split_rows(w.n, sh);
    if n_part < ROW_GRID || n_part > w.n {
        return None;
    }
    let r0 = w.n - n_part;
    let key = (n_part, w.k);
    let mut st = npu.state.lock().unwrap_or_else(|e| e.into_inner());
    if st.ctx.is_null()
        || st.disabled_reason.is_some()
        || st.broken.contains(&key)
        || st.failed.contains(&key)
    {
        return None;
    }
    if !st.graphs.contains_key(&key) {
        let gid = st.next_graph_id;
        st.next_graph_id += 1;
        match Graph::new(&npu.api, st.ctx, n_part, w.k, gid) {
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
    let update_res = st.graphs.get_mut(&key)?.update(&npu.api, w, r0);
    if let Err(e) = update_res {
        let msg = format!("HTP weight update ({n_part}x{}) failed: {e}", w.k);
        if DEBUG.load(Ordering::Relaxed) {
            eprintln!("[npu] {msg}");
        }
        st.broken.insert(key);
        // A failed update means this graph cannot take new weights. Disable the
        // NPU path for the rest of the run instead of retrying the failing
        // graph on every matmul. split_at returns None, so q4 runs every row of
        // this matmul through its normal CPU/GPU path.
        st.disabled_reason = Some(msg);
        return None;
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
        (
            graph.buckets,
            graph.handle,
            graph.inputs.clone(),
            graph.outputs.clone(),
        )
    };
    if st.exec_in_dims.len() < groups {
        st.exec_in_dims
            .resize_with(groups, || Box::new([0u32, 0u32]));
    }
    if st.exec_out_dims.len() < buckets {
        st.exec_out_dims
            .resize_with(buckets, || Box::new([0u32, 0u32]));
    }
    if st.out_bufs.len() < buckets {
        st.out_bufs.resize_with(buckets, Vec::new);
    }
    for buf in st.out_bufs.iter_mut().take(buckets) {
        buf.resize(t * n_part, 0);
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
    let in_ptr = st.in_desc.as_ptr();
    let out_ptr = st.out_desc.as_mut_ptr();
    let exec = npu.api.graph_execute()?;
    // Synchronous QnnGraph_execute: the QNN 2.53 supported-API table lists
    // QnnGraph_executeAsync as unsupported on the HTP backend, so it is never
    // called here. The call finishes before `split_at` returns `Pending`, and
    // q4.rs runs its CPU rows only after `split()` returns: the HTP rows and
    // the CPU/GPU rows run one after the other, not in parallel.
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
    if rc != QNN_SUCCESS {
        let msg = format!(
            "HTP graphExecute({n_part}x{}) failed with {rc:#x}; NPU disabled",
            w.k
        );
        if DEBUG.load(Ordering::Relaxed) {
            eprintln!("[npu] {msg}");
        }
        // Do not retry a failing graph on every later matmul. Mark the graph
        // broken, disable the NPU path, and keep the reason for
        // unavailable_reason(). split_at returns None, so q4 runs every row of
        // this matmul through its normal CPU/GPU path.
        st.broken.insert(key);
        st.disabled_reason = Some(msg);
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
    use crate::num::{f16_to_f32, f32_to_f16};
    use crate::q4::QAct;

    // ---------------------------------------------------------------- layout

    #[test]
    fn ffi_layout_matches_qnn_headers() {
        // Header sources checked on 2026-12-31 against five real Qualcomm QNN
        // header sets (public mirrors), not against these Rust structs. Each
        // "API x.y.0" is printed by that set's QnnCommon.h:46-48:
        //  * API 2.18.0: QNN SDK 2.25.0.240728,
        //    qdsp6sw/qualcomm-ai-engine-direct-sdk tag/ref V2.25.0.240728:
        //    https://github.com/qdsp6sw/qualcomm-ai-engine-direct-sdk/blob/V2.25.0.240728/include/QNN/
        //    (HTP headers: .../include/QNN/HTP/)
        //  * API 2.27.0: qualcomm/geniex-qairt-plugin commit 3932b9d84b,
        //    qnn-api/include/ (QAIRT 2.36 era).
        //  * API 2.34.0: white-and-dark/qairt branch main, include/QNN/
        //    (QAIRT 2.45).
        //  * API 2.39.0: qualcomm/geniex-qairt-plugin commit 75c0b6d1cd,
        //    qnn-api/include/ (QAIRT 2.50).
        //  * API 2.40.0: qualcomm/geniex-qairt-plugin branch main (cb8556520c):
        //    https://github.com/qualcomm/geniex-qairt-plugin/blob/main/qnn-api/include/
        //    (QAIRT 2.51.0).
        // Every size/offset below was printed by gcc from all five header sets
        // with a probe compiled as `gcc -I include probe.c` (sizeof, offsetof
        // and the enum/macro values); all five print the same struct
        // sizes/offsets and enum values. QnnInterface_t is 536 bytes at API
        // 2.18 (40 + 62*8); later tables have 68, 72, 75 and 75 pointers, and
        // the first 62 function names in all five tables are identical: new
        // pointers are only appended after slot 61.
        //
        // Qnn_Version_t (QnnTypes.h:235-239) / Qnn_ApiVersion_t (L255-260):
        // three uint32_t each; coreApiVersion at 0, backendApiVersion at 12.
        assert_eq!(std::mem::size_of::<QnnVersion>(), 12);
        assert_eq!(std::mem::size_of::<QnnApiVersion>(), 24);
        assert_eq!(std::mem::offset_of!(QnnApiVersion, backend), 12);
        // Qnn_ScaleOffset_t (QnnTypes.h:339-343): float scale; int32_t offset.
        // Qnn_BwAxisScaleOffset_t (L445-456): uint32_t bitwidth; int32_t axis;
        // uint32_t numElements; float* scales; int32_t* offsets. The doc above
        // L430-444 says the low bits hold the two's complement value and upper
        // bits are ignored; L453-455 says offsets may be NULL for symmetric
        // quantization.
        assert_eq!(std::mem::size_of::<QnnScaleOffset>(), 8);
        assert_eq!(std::mem::offset_of!(QnnScaleOffset, offset), 4);
        assert_eq!(std::mem::size_of::<QnnBwAxisScaleOffset>(), 32);
        assert_eq!(std::mem::offset_of!(QnnBwAxisScaleOffset, bitwidth), 0);
        assert_eq!(std::mem::offset_of!(QnnBwAxisScaleOffset, axis), 4);
        assert_eq!(std::mem::offset_of!(QnnBwAxisScaleOffset, num_elements), 8);
        assert_eq!(std::mem::offset_of!(QnnBwAxisScaleOffset, scales), 16);
        assert_eq!(std::mem::offset_of!(QnnBwAxisScaleOffset, offsets), 24);
        // Qnn_QuantizeParams_t (QnnTypes.h:595-615): Qnn_Definition_t
        // encodingDefinition at 0, Qnn_QuantizationEncoding_t
        // quantizationEncoding at 4, union at 8 (largest 2.18 member is the
        // 32-byte BwAxisScaleOffset) -> size 40.
        assert_eq!(std::mem::size_of::<QnnQuantizeParams>(), 40);
        assert_eq!(
            std::mem::offset_of!(QnnQuantizeParams, encoding_definition),
            0
        );
        assert_eq!(
            std::mem::offset_of!(QnnQuantizeParams, quantization_encoding),
            4
        );
        assert_eq!(std::mem::offset_of!(QnnQuantizeParams, u), 8);
        // Qnn_ClientBuffer_t (QnnTypes.h:676-681): void* data; uint32_t dataSize.
        assert_eq!(std::mem::size_of::<QnnClientBuffer>(), 16);
        assert_eq!(std::mem::offset_of!(QnnClientBuffer, data), 0);
        assert_eq!(std::mem::offset_of!(QnnClientBuffer, data_size), 8);
        // Qnn_TensorV1_t (QnnTypes.h:716-743, field lines 718-742): id, name,
        // type, dataFormat, dataType, quantizeParams, rank, dimensions, memType,
        // union {clientBuf, memHandle}. Qnn_TensorV2_t (L822-865; extra fields
        // isDynamicDimensions L856, sparseParams L859, isProduced L864).
        assert_eq!(std::mem::size_of::<QnnTensorV1>(), 112);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, id), 0);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, name), 8);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, type_), 16);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, data_format), 20);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, data_type), 24);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, quantize_params), 32);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, rank), 72);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, dimensions), 80);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, mem_type), 88);
        assert_eq!(std::mem::offset_of!(QnnTensorV1, mem), 96);
        // Qnn_SparseParams_t (QnnTypes.h:800-807) is 12 bytes.
        assert_eq!(std::mem::size_of::<QnnTensorV2>(), 136);
        assert_eq!(std::mem::size_of::<QnnSparseParams>(), 12);
        assert_eq!(
            std::mem::offset_of!(QnnTensorV2, is_dynamic_dimensions),
            112
        );
        assert_eq!(std::mem::offset_of!(QnnTensorV2, sparse_params), 120);
        assert_eq!(std::mem::offset_of!(QnnTensorV2, is_produced), 132);
        // Qnn_Tensor_t (QnnTypes.h:904-913): version at 0, union v1/v2 at 8.
        assert_eq!(std::mem::size_of::<QnnTensor>(), 144);
        assert_eq!(std::mem::offset_of!(QnnTensor, version), 0);
        assert_eq!(std::mem::offset_of!(QnnTensor, u), 8);
        // Qnn_Scalar_t (QnnTypes.h:276-292): dataType at 0, union at 8, size 16.
        // Qnn_Param_t (L985-997): paramType at 0, name at 8, union at 16, size 160.
        assert_eq!(std::mem::size_of::<QnnScalar>(), 16);
        assert_eq!(std::mem::offset_of!(QnnScalar, data_type), 0);
        assert_eq!(std::mem::offset_of!(QnnScalar, u), 8);
        assert_eq!(std::mem::size_of::<QnnParam>(), 160);
        assert_eq!(std::mem::offset_of!(QnnParam, param_type), 0);
        assert_eq!(std::mem::offset_of!(QnnParam, name), 8);
        assert_eq!(std::mem::offset_of!(QnnParam, u), 16);
        // Qnn_OpConfigV1_t (QnnTypes.h:1014-1033): name, packageName, typeName,
        // numOfParams, params (L1024), numOfInputs, inputTensors (L1028),
        // numOfOutputs, outputTensors (L1032) -> 72 bytes. Qnn_OpConfig_t
        // (L1064-1071): version at 0, v1 union at 8 -> 80 bytes.
        assert_eq!(std::mem::size_of::<QnnOpConfigV1>(), 72);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, name), 0);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, package_name), 8);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, type_name), 16);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, num_params), 24);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, params), 32);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, num_inputs), 40);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, input_tensors), 48);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, num_outputs), 56);
        assert_eq!(std::mem::offset_of!(QnnOpConfigV1, output_tensors), 64);
        assert_eq!(std::mem::size_of::<QnnOpConfig>(), 80);
        assert_eq!(std::mem::offset_of!(QnnOpConfig, version), 0);
        assert_eq!(std::mem::offset_of!(QnnOpConfig, v1), 8);
        // QnnInterface_t (QnnInterface.h:595-608): uint32_t backendId at 0,
        // const char* providerName at 8, Qnn_ApiVersion_t apiVersion at 16,
        // union { QNN_INTERFACE_VER_TYPE = QnnInterface_ImplementationV2_18_t }
        // at 40. Implementation struct (QnnInterface.h:452-527) has 62 function
        // pointers inline: 536 bytes total. Field lines in that struct:
        // propertyHasCapability L453, backendCreate L455, contextCreate L464,
        // contextFree L469, graphCreate L471, graphAddNode L474, graphFinalize
        // L475, graphExecute L477, tensorCreateGraphTensor L481, logCreate
        // L483, deviceCreate L501, tensorUpdateGraphTensors L522.
        assert_eq!(std::mem::size_of::<QnnInterface>(), 536);
        assert_eq!(std::mem::offset_of!(QnnInterface, backend_id), 0);
        assert_eq!(std::mem::offset_of!(QnnInterface, provider_name), 8);
        assert_eq!(std::mem::offset_of!(QnnInterface, api_version), 16);
        assert_eq!(std::mem::offset_of!(QnnInterface, funcs), 40);
        assert_eq!(IFACE_FN_COUNT, 62);
        // Function-pointer byte offsets printed by gcc from QnnInterface.h 2.25.
        // Two pointers per 16 bytes; each index is the position in the 62-entry
        // table above (QnnInterface.h:453-527).
        let slot = |idx: usize| {
            std::mem::offset_of!(QnnInterface, funcs) + idx * std::mem::size_of::<usize>()
        };
        assert_eq!(slot(IDX_PROPERTY_HAS_CAPABILITY), 40); // propertyHasCapability
        assert_eq!(slot(IDX_BACKEND_CREATE), 48); // backendCreate
        assert_eq!(slot(IDX_CONTEXT_CREATE), 112); // contextCreate
        assert_eq!(slot(IDX_CONTEXT_FREE), 152); // contextFree
        assert_eq!(slot(IDX_GRAPH_CREATE), 160); // graphCreate
        assert_eq!(slot(IDX_GRAPH_ADD_NODE), 184); // graphAddNode
        assert_eq!(slot(IDX_GRAPH_FINALIZE), 192); // graphFinalize
        assert_eq!(slot(IDX_GRAPH_EXECUTE), 208); // graphExecute
        assert_eq!(slot(IDX_CREATE_GRAPH_TENSOR), 232); // tensorCreateGraphTensor
        assert_eq!(slot(IDX_LOG_CREATE), 240); // logCreate
        assert_eq!(slot(IDX_DEVICE_CREATE), 360); // deviceCreate
        assert_eq!(slot(IDX_UPDATE_GRAPH_TENSORS), 496); // tensorUpdateGraphTensors

        // QnnInterface.h (QNN SDK 2.25.0.240728, API 2.18.0) L453-526: the 62
        // function pointers of QnnInterface_ImplementationV2_18_t, in header
        // order. Checking the name at each used IDX_* checks the index-to-name
        // mapping against the header, not only against the Rust IDX_* values.
        const IFACE_FN_NAMES: [&str; IFACE_FN_COUNT] = [
            "propertyHasCapability",             // 0 L453
            "backendCreate",                     // 1 L455
            "backendSetConfig",                  // 2
            "backendGetApiVersion",              // 3
            "backendGetBuildId",                 // 4
            "backendRegisterOpPackage",          // 5
            "backendGetSupportedOperations",     // 6
            "backendValidateOpConfig",           // 7
            "backendFree",                       // 8
            "contextCreate",                     // 9 L464
            "contextSetConfig",                  // 10
            "contextGetBinarySize",              // 11
            "contextGetBinary",                  // 12
            "contextCreateFromBinary",           // 13
            "contextFree",                       // 14 L469
            "graphCreate",                       // 15 L471
            "graphCreateSubgraph",               // 16
            "graphSetConfig",                    // 17
            "graphAddNode",                      // 18 L474
            "graphFinalize",                     // 19 L475
            "graphRetrieve",                     // 20
            "graphExecute",                      // 21 L477
            "graphExecuteAsync",                 // 22 L478 (never called: unsupported on HTP)
            "tensorCreateContextTensor",         // 23
            "tensorCreateGraphTensor",           // 24 L481
            "logCreate",                         // 25 L483
            "logSetLogLevel",                    // 26
            "logFree",                           // 27
            "profileCreate",                     // 28
            "profileSetConfig",                  // 29
            "profileGetEvents",                  // 30
            "profileGetSubEvents",               // 31
            "profileGetEventData",               // 32
            "profileGetExtendedEventData",       // 33
            "profileFree",                       // 34
            "memRegister",                       // 35
            "memDeRegister",                     // 36
            "deviceGetPlatformInfo",             // 37
            "deviceFreePlatformInfo",            // 38
            "deviceGetInfrastructure",           // 39
            "deviceCreate",                      // 40 L501
            "deviceSetConfig",                   // 41
            "deviceGetInfo",                     // 42
            "deviceFree",                        // 43
            "signalCreate",                      // 44
            "signalSetConfig",                   // 45
            "signalTrigger",                     // 46
            "signalFree",                        // 47
            "errorGetMessage",                   // 48
            "errorGetVerboseMessage",            // 49
            "errorFreeVerboseMessage",           // 50
            "graphPrepareExecutionEnvironment",  // 51
            "graphReleaseExecutionEnvironment",  // 52
            "graphGetProperty",                  // 53
            "contextValidateBinary",             // 54
            "contextCreateFromBinaryWithSignal", // 55
            "contextCreateFromBinaryListAsync",  // 56
            "tensorUpdateGraphTensors",          // 57 L522
            "tensorUpdateContextTensors",        // 58
            "contextGetBinarySectionSize",       // 59
            "contextGetBinarySection",           // 60
            "contextApplyBinarySection",         // 61 L526
        ];
        assert_eq!(
            IFACE_FN_NAMES[IDX_PROPERTY_HAS_CAPABILITY],
            "propertyHasCapability"
        );
        assert_eq!(IFACE_FN_NAMES[IDX_BACKEND_CREATE], "backendCreate");
        assert_eq!(IFACE_FN_NAMES[IDX_CONTEXT_CREATE], "contextCreate");
        assert_eq!(IFACE_FN_NAMES[IDX_CONTEXT_FREE], "contextFree");
        assert_eq!(IFACE_FN_NAMES[IDX_GRAPH_CREATE], "graphCreate");
        assert_eq!(IFACE_FN_NAMES[IDX_GRAPH_ADD_NODE], "graphAddNode");
        assert_eq!(IFACE_FN_NAMES[IDX_GRAPH_FINALIZE], "graphFinalize");
        assert_eq!(IFACE_FN_NAMES[IDX_GRAPH_EXECUTE], "graphExecute");
        assert_eq!(
            IFACE_FN_NAMES[IDX_CREATE_GRAPH_TENSOR],
            "tensorCreateGraphTensor"
        );
        assert_eq!(IFACE_FN_NAMES[IDX_LOG_CREATE], "logCreate");
        assert_eq!(IFACE_FN_NAMES[IDX_DEVICE_CREATE], "deviceCreate");
        assert_eq!(
            IFACE_FN_NAMES[IDX_UPDATE_GRAPH_TENSORS],
            "tensorUpdateGraphTensors"
        );
        // The unused async execute slot is present in the header but never
        // called: the QNN 2.53 supported-API table lists graphExecuteAsync as
        // unsupported on HTP.
        assert_eq!(IFACE_FN_NAMES[22], "graphExecuteAsync");
        let unique: HashSet<&str> = IFACE_FN_NAMES.iter().copied().collect();
        assert_eq!(unique.len(), IFACE_FN_COUNT);

        // Enum values printed by gcc from QnnTypes.h (2.25):
        // Qnn_DataType_t L48-92: FLOAT_16 L67, SFIXED_POINT_8 L73, BOOL_8 L85.
        assert_eq!(QNN_DATATYPE_FLOAT_16, 0x0216);
        assert_eq!(QNN_DATATYPE_SFIXED_POINT_8, 0x0308);
        assert_eq!(QNN_DATATYPE_BOOL_8, 0x0508);
        // Qnn_TensorType_t L117-151: APP_WRITE L119, APP_READ L121, NATIVE L127,
        // UPDATEABLE_STATIC L136.
        assert_eq!(QNN_TENSOR_TYPE_APP_WRITE, 0);
        assert_eq!(QNN_TENSOR_TYPE_APP_READ, 1);
        assert_eq!(QNN_TENSOR_TYPE_NATIVE, 3);
        assert_eq!(QNN_TENSOR_TYPE_UPDATEABLE_STATIC, 6);
        // Qnn_TensorMemType_t L663-670 (RAW L665); Qnn_TensorVersion_t
        // L892-899 (V1 L894); Qnn_OpConfigVersion_t L1054-1059 (V1 L1056).
        assert_eq!(QNN_TENSORMEMTYPE_RAW, 0);
        assert_eq!(QNN_TENSOR_VERSION_1, 1);
        assert_eq!(QNN_OPCONFIG_VERSION_1, 1);
        // Qnn_TensorDataFormat_t is uint32_t (QnnTypes.h:658);
        // QNN_TENSOR_DATA_FORMAT_DENSE 0 (L633), FLAT_BUFFER alias (L634).
        assert_eq!(QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER, 0);
        // Qnn_Definition_t (QnnTypes.h:166-173): IMPL_GENERATED L168 = 0,
        // DEFINED L170 = 1, UNDEFINED L172 = 0x7FFFFFFF.
        assert_eq!(QNN_DEFINITION_DEFINED, 1);
        assert_eq!(QNN_DEFINITION_UNDEFINED, 0x7fff_ffff);
        // Qnn_ParamType_t L156-161: SCALAR L157 = 0.
        assert_eq!(QNN_PARAMTYPE_SCALAR, 0);
        // Qnn_QuantizationEncoding_t L307-332: SCALE_OFFSET 0 (L310),
        // AXIS_SCALE_OFFSET 1 (L314), BW_SCALE_OFFSET 2 (L317),
        // BW_AXIS_SCALE_OFFSET 3 (L320), UNDEFINED 0x7FFFFFFF (L331).
        assert_eq!(QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET, 3);
        assert_eq!(QNN_QUANTIZATION_ENCODING_UNDEFINED, 0x7fff_ffff);
        let q = QnnQuantizeParams::undefined();
        // QNN_QUANTIZE_PARAMS_INIT (QnnTypes.h:619-626): encodingDefinition =
        // QNN_DEFINITION_UNDEFINED, quantizationEncoding =
        // QNN_QUANTIZATION_ENCODING_UNDEFINED, zeroed scaleOffsetEncoding.
        assert_eq!(q.encoding_definition, 0x7fff_ffff); // QNN_QUANTIZE_PARAMS_INIT
        assert_eq!(q.quantization_encoding, 0x7fff_ffff);
        // QnnCommon.h: QNN_SUCCESS L68 = 0, Qnn_ErrorHandle_t L124 = uint64_t,
        // Qnn_Handle_t L130 = void*. QNN_PROPERTY_SUPPORTED = QNN_SUCCESS
        // (QnnProperty.h:565) and QNN_PROPERTY_NOT_SUPPORTED =
        // QNN_COMMON_ERROR_NOT_SUPPORTED = 1000 (QnnProperty.h:567,
        // QnnCommon.h:187; value printed by gcc).
        assert_eq!(QNN_SUCCESS, 0);
        // QNN_COMMON_ERROR_NOT_SUPPORTED = 1000 (QnnCommon.h:187); the mock
        // uses the same value for QNN_PROPERTY_NOT_SUPPORTED.
        assert_eq!(MOCK_NOT_SUPPORTED, 1000);
        // HTP/QnnHtpCommon.h:22 QNN_BACKEND_ID_HTP 6; L25
        // QNN_HTP_INTERFACE_PROVIDER_NAME "HTP_QTI_AISW".
        assert_eq!(QNN_BACKEND_ID_HTP, 6);
        // QnnLog.h: QnnLog_Level_t L62-73, ERROR L65 = 1, INFO L67 = 3;
        // QnnLog_Callback_t L91 takes a va_list (this module passes NULL).
        assert_eq!(QNN_LOG_LEVEL_ERROR, 1);
        assert_eq!(QNN_LOG_LEVEL_INFO, 3);
        // QnnProperty.h: GROUP_CORE L35 = 1, GROUP_BACKEND L45 = CORE + 100,
        // GROUP_TENSOR L326 = CORE + 500; COMPOSITION L69 = BACKEND + 6 = 107;
        // TENSOR_SUPPORT_UPDATEABLE_STATIC_TENSORS L353 = TENSOR + 5 = 506;
        // QnnProperty_Key_t L554 = uint32_t.
        assert_eq!(QNN_PROPERTY_BACKEND_SUPPORT_COMPOSITION, 107);
        assert_eq!(QNN_PROPERTY_TENSOR_SUPPORT_UPDATEABLE_STATIC_TENSORS, 506);
        // QnnOpDef.h:25 QNN_OP_PACKAGE_NAME_QTI_AISW "qti.aisw"; L508
        // QNN_OP_MAT_MUL "MatMul"; L510 QNN_OP_MAT_MUL_PARAM_TRANSPOSE_IN1
        // "transpose_in1"; L194 QNN_OP_ELEMENT_WISE_ADD "ElementWiseAdd".
        unsafe {
            assert_eq!(CStr::from_ptr(OP_PACKAGE).to_bytes(), b"qti.aisw");
            assert_eq!(CStr::from_ptr(OP_MATMUL).to_bytes(), b"MatMul");
            assert_eq!(CStr::from_ptr(OP_ADD).to_bytes(), b"ElementWiseAdd");
            assert_eq!(
                CStr::from_ptr(PARAM_TRANSPOSE_IN1).to_bytes(),
                b"transpose_in1"
            );
        }
        // Version window checked against the five real header sets: 2.18
        // (SDK 2.25), 2.27, 2.34, 2.39 and 2.40 (QAIRT 2.51). The gate accepts
        // the whole 2.18..=2.40 range because the used prefix is identical in
        // all five.
        // QnnInterface.h:645 QnnInterface_getProviders(const QnnInterface_t***,
        // uint32_t*). QnnTensor.h createGraphTensor docs (L118-157) require
        // NULL data at creation for APP_WRITE/APP_READ/NATIVE; static data
        // tensors carry data at creation. updateGraphTensors docs (L161-166)
        // say updates take effect only after QnnGraph_finalize().
        assert_eq!(
            (QNN_API_MAJOR, QNN_MIN_API_MINOR, QNN_MAX_VERIFIED_API_MINOR),
            (2, 18, 40)
        );
    }

    // ---------------------------------------------------------------- QNN mock

    const MOCK_NOT_SUPPORTED: ErrHandle = 1000; // QNN_PROPERTY_NOT_SUPPORTED (QnnProperty.h, QNN 2.25)

    #[derive(Default)]
    struct MockState {
        next_id: u32,
        next_graph: usize,
        graphs: HashMap<usize, MockGraph>,
        graph_creates: usize,
        add_nodes: usize,
        update_calls: usize,
        updated_tensors: usize,
        exec_calls: usize,
        backend_creates: usize,
        log_creates: usize,
        log_callback_null: bool,
        context_frees: usize,
        /// Every tensor name created in this mock "context". QnnTensor.h:139-141
        /// makes a duplicate name in a context undefined behaviour.
        tensor_names: HashSet<String>,
        /// Every graph name created in this mock "context".
        graph_names: HashSet<String>,
        fail_next_execute: bool,
        errors: Vec<String>,
    }

    #[derive(Default)]
    struct MockGraph {
        tensors: HashMap<u32, MockTensor>,
        node_names: HashSet<String>,
        nodes: Vec<MockNode>,
        finalized: bool,
        finalized_count: usize,
        update_calls: usize,
        updated_tensors: usize,
        exec_calls: usize,
        last_t: usize,
        last_inputs: usize,
        last_outputs: usize,
    }

    struct MockTensor {
        qnn: QnnTensor,
        #[allow(dead_code)]
        name: String,
        typ: i32,
        dims: Vec<u32>,
        #[allow(dead_code)]
        dtype: i32,
    }
    // Test-only: the raw pointers inside QnnTensor point at buffers owned by
    // the test and are used under the global mock mutex.
    unsafe impl Send for MockTensor {}

    struct MockNode {
        type_name: String,
        #[allow(dead_code)]
        package: String,
        inputs: Vec<u32>,
        outputs: Vec<u32>,
        transpose_in1: bool,
    }

    static MOCK: OnceLock<Mutex<MockState>> = OnceLock::new();
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    /// Serialize tests that touch the global mock state, `SHARE` or `LAUNCHES`.
    fn serial() -> MutexGuard<'static, ()> {
        TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn mock_lock() -> MutexGuard<'static, MockState> {
        MOCK.get_or_init(|| {
            Mutex::new(MockState {
                next_id: 100,
                next_graph: 0x4000,
                ..Default::default()
            })
        })
        .lock()
        .unwrap_or_else(|e| e.into_inner())
    }

    fn finish_mock(s: &mut MockState, r: Result<(), String>) -> ErrHandle {
        match r {
            Ok(()) => QNN_SUCCESS,
            Err(e) => {
                s.errors.push(e);
                1
            }
        }
    }

    fn q_id(t: &QnnTensor) -> u32 {
        unsafe { t.u.v1.id }
    }

    fn q_type(t: &QnnTensor) -> i32 {
        unsafe { t.u.v1.type_ }
    }

    fn q_dtype(t: &QnnTensor) -> i32 {
        unsafe { t.u.v1.data_type }
    }

    fn q_dims(t: &QnnTensor) -> Vec<u32> {
        unsafe {
            let v = t.u.v1;
            if v.dimensions.is_null() || v.rank == 0 {
                Vec::new()
            } else {
                std::slice::from_raw_parts(v.dimensions, v.rank as usize).to_vec()
            }
        }
    }

    fn q_buf(t: &QnnTensor) -> (*mut c_void, u32) {
        unsafe {
            let v = t.u.v1;
            (v.mem.client.data, v.mem.client.data_size)
        }
    }

    fn q_name(t: &QnnTensor) -> String {
        unsafe {
            let v = t.u.v1;
            if v.name.is_null() {
                String::new()
            } else {
                CStr::from_ptr(v.name).to_string_lossy().into_owned()
            }
        }
    }

    /// (definition, encoding, bitwidth, axis, num_elements, scales, offsets)
    fn q_quant(t: &QnnTensor) -> (i32, i32, u32, i32, u32, *const f32, *const i32) {
        unsafe {
            let q = t.u.v1.quantize_params;
            let b = q.u.bw_axis;
            (
                q.encoding_definition,
                q.quantization_encoding,
                b.bitwidth,
                b.axis,
                b.num_elements,
                b.scales,
                b.offsets,
            )
        }
    }

    fn tensor_type_in(g: &MockGraph, id: u32) -> i32 {
        g.tensors.get(&id).map(|t| t.typ).unwrap_or(-1)
    }

    fn cstr_or_empty(p: *const c_char) -> String {
        if p.is_null() {
            String::new()
        } else {
            unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() }
        }
    }

    unsafe extern "C" fn mock_property_has_capability(key: u32) -> ErrHandle {
        if key == QNN_PROPERTY_BACKEND_SUPPORT_COMPOSITION
            || key == QNN_PROPERTY_TENSOR_SUPPORT_UPDATEABLE_STATIC_TENSORS
        {
            QNN_SUCCESS
        } else {
            MOCK_NOT_SUPPORTED
        }
    }

    unsafe extern "C" fn mock_property_unsupported(_key: u32) -> ErrHandle {
        MOCK_NOT_SUPPORTED
    }

    unsafe extern "C" fn mock_backend_create(
        logger: Handle,
        config: *const *const c_void,
        out: *mut Handle,
    ) -> ErrHandle {
        // from_interface passes a NULL logger or the 0x3001 handle from
        // mock_log_create, and a NULL config list.
        if out.is_null()
            || !config.is_null()
            || !(logger.is_null() || logger == 0x3001usize as Handle)
        {
            return 1;
        }
        let mut s = mock_lock();
        s.backend_creates += 1;
        unsafe { *out = 0x1001usize as Handle };
        QNN_SUCCESS
    }

    unsafe extern "C" fn mock_device_create(
        logger: Handle,
        config: *const *const c_void,
        out: *mut Handle,
    ) -> ErrHandle {
        if out.is_null()
            || !config.is_null()
            || !(logger.is_null() || logger == 0x3001usize as Handle)
        {
            return 1;
        }
        unsafe { *out = 0x1002usize as Handle };
        QNN_SUCCESS
    }

    unsafe extern "C" fn mock_context_create(
        backend: Handle,
        device: Handle,
        config: *const *const c_void,
        out: *mut Handle,
    ) -> ErrHandle {
        // The handle checks prove contextCreate gets the handles returned by
        // backendCreate/deviceCreate, not swapped or NULL handles.
        if out.is_null()
            || !config.is_null()
            || backend != 0x1001usize as Handle
            || device != 0x1002usize as Handle
        {
            return 1;
        }
        unsafe { *out = 0x2001usize as Handle };
        QNN_SUCCESS
    }

    unsafe extern "C" fn mock_context_free(context: Handle, profile: Handle) -> ErrHandle {
        if context != 0x2001usize as Handle || !profile.is_null() {
            return 1;
        }
        let mut s = mock_lock();
        s.context_frees += 1;
        QNN_SUCCESS
    }

    unsafe extern "C" fn mock_log_create(
        callback: *mut c_void,
        level: i32,
        out: *mut Handle,
    ) -> ErrHandle {
        if out.is_null() || !(level == QNN_LOG_LEVEL_ERROR || level == QNN_LOG_LEVEL_INFO) {
            return 1;
        }
        let mut s = mock_lock();
        s.log_creates += 1;
        s.log_callback_null = callback.is_null();
        unsafe { *out = 0x3001usize as Handle };
        QNN_SUCCESS
    }

    unsafe extern "C" fn mock_graph_create(
        context: Handle,
        name: *const c_char,
        config: *const *const c_void,
        out: *mut Handle,
    ) -> ErrHandle {
        let cname = cstr_or_empty(name);
        if name.is_null()
            || cname.is_empty()
            || out.is_null()
            || !config.is_null()
            || context != 0x2001usize as Handle
        {
            return 1;
        }
        let mut s = mock_lock();
        if !s.graph_names.insert(cname) {
            return 1;
        }
        let key = s.next_graph;
        s.next_graph += 1;
        s.graph_creates += 1;
        s.graphs.insert(key, MockGraph::default());
        unsafe { *out = key as Handle };
        QNN_SUCCESS
    }

    unsafe extern "C" fn mock_create_graph_tensor(
        graph: Handle,
        tensor: *mut QnnTensor,
    ) -> ErrHandle {
        let mut s = mock_lock();
        let r = create_graph_tensor_inner(&mut s, graph as usize, tensor);
        finish_mock(&mut s, r)
    }

    fn create_graph_tensor_inner(
        s: &mut MockState,
        gkey: usize,
        tensor: *mut QnnTensor,
    ) -> Result<(), String> {
        if tensor.is_null() {
            return Err("createGraphTensor: null tensor".into());
        }
        let t = unsafe { *tensor };
        if t.version != QNN_TENSOR_VERSION_1 {
            return Err(format!("createGraphTensor: tensor version {}", t.version));
        }
        let data_format = unsafe { t.u.v1.data_format };
        if data_format != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER {
            return Err(format!(
                "createGraphTensor: tensor data format {data_format}"
            ));
        }
        let name = q_name(&t);
        if name.is_empty() {
            return Err("tensor without name".into());
        }
        let typ = q_type(&t);
        let dtype = q_dtype(&t);
        let dims = q_dims(&t);
        let rank = unsafe { t.u.v1.rank };
        if rank != 2 || dims.len() != 2 || dims[0] == 0 || dims[1] == 0 {
            return Err(format!("tensor {name}: bad rank/dims {rank} {dims:?}"));
        }
        let (data, data_size) = q_buf(&t);
        let mem_type = unsafe { t.u.v1.mem_type };
        if mem_type != QNN_TENSORMEMTYPE_RAW {
            return Err(format!("tensor {name}: mem type {mem_type}"));
        }
        match typ {
            QNN_TENSOR_TYPE_APP_WRITE | QNN_TENSOR_TYPE_APP_READ | QNN_TENSOR_TYPE_NATIVE => {
                if dtype != QNN_DATATYPE_FLOAT_16 {
                    return Err(format!("tensor {name}: dtype {dtype:#x}"));
                }
                if !data.is_null() || data_size != 0 {
                    return Err(format!("tensor {name}: non-null data at creation"));
                }
                let (def, enc, ..) = q_quant(&t);
                if def != QNN_DEFINITION_UNDEFINED || enc != QNN_QUANTIZATION_ENCODING_UNDEFINED {
                    return Err(format!(
                        "tensor {name}: quantize params def {def:#x} enc {enc:#x}, expected QNN_QUANTIZE_PARAMS_INIT"
                    ));
                }
            }
            QNN_TENSOR_TYPE_UPDATEABLE_STATIC => {
                // NOTE: QnnTensor.h:131-141 documents data-at-creation only for
                // QNN_TENSOR_TYPE_STATIC and lists NATIVE/APP_READ/APP_WRITE/NULL
                // as NULL-data; UPDATEABLE_STATIC is not mentioned. The code
                // passes initial weight data (non-null) and this mock requires
                // it; whether HTP accepts that is unproven on hardware.
                if dtype != QNN_DATATYPE_SFIXED_POINT_8 {
                    return Err(format!("weight {name}: dtype {dtype:#x}"));
                }
                let (def, enc, bw, axis, num, scales, offsets) = q_quant(&t);
                if def != QNN_DEFINITION_DEFINED
                    || enc != QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET
                    || bw != 4
                    || axis != 0
                    || num != dims[0]
                    || scales.is_null()
                    || !offsets.is_null()
                {
                    return Err(format!(
                        "weight {name}: bad quant params def={def:#x} enc={enc:#x} bw={bw} axis={axis} num={num}"
                    ));
                }
                if data.is_null() || data_size != dims[0] * dims[1] {
                    return Err(format!(
                        "weight {name}: data size {data_size}, expected {}",
                        dims[0] * dims[1]
                    ));
                }
            }
            other => return Err(format!("tensor {name}: unexpected type {other}")),
        }
        // QnnTensor.h:139-141: a duplicate tensor name in the graph or parent
        // context is undefined behaviour. Names are context-wide, so track them
        // in MockState and reject any duplicate.
        if s.tensor_names.contains(&name) {
            return Err(format!("tensor {name}: duplicate tensor name in context"));
        }
        s.tensor_names.insert(name.clone());
        let id = s.next_id;
        s.next_id += 1;
        let mut t = t;
        unsafe {
            t.u.v1.id = id;
            *tensor = t;
        }
        let g = s
            .graphs
            .get_mut(&gkey)
            .ok_or("createGraphTensor: bad graph handle")?;
        g.tensors.insert(
            id,
            MockTensor {
                qnn: t,
                name,
                typ,
                dims,
                dtype,
            },
        );
        Ok(())
    }

    unsafe extern "C" fn mock_add_node(graph: Handle, cfg: QnnOpConfig) -> ErrHandle {
        let mut s = mock_lock();
        let r = add_node_inner(&mut s, graph as usize, cfg);
        finish_mock(&mut s, r)
    }

    fn add_node_inner(s: &mut MockState, gkey: usize, cfg: QnnOpConfig) -> Result<(), String> {
        if cfg.version != QNN_OPCONFIG_VERSION_1 {
            return Err("addNode: op config version".into());
        }
        let v = cfg.v1;
        let name = cstr_or_empty(v.name);
        let package = cstr_or_empty(v.package_name);
        let type_name = cstr_or_empty(v.type_name);
        if name.is_empty() || package != "qti.aisw" {
            return Err(format!("node {name}: package {package:?}"));
        }
        if v.num_inputs != 2
            || v.num_outputs != 1
            || v.input_tensors.is_null()
            || v.output_tensors.is_null()
        {
            return Err(format!("node {name}: bad tensor counts"));
        }
        let inputs: Vec<u32> = (0..v.num_inputs as usize)
            .map(|i| q_id(unsafe { &*v.input_tensors.add(i) }))
            .collect();
        let out_id = q_id(unsafe { &*v.output_tensors });
        let mut transpose_in1 = false;
        match type_name.as_str() {
            "MatMul" => {
                if v.num_params != 1 || v.params.is_null() {
                    return Err(format!("node {name}: MatMul needs transpose_in1"));
                }
                let p = unsafe { &*v.params };
                if p.param_type != QNN_PARAMTYPE_SCALAR {
                    return Err(format!("node {name}: param type {}", p.param_type));
                }
                let pname = cstr_or_empty(p.name);
                if pname != "transpose_in1" {
                    return Err(format!("node {name}: MatMul param {pname:?}"));
                }
                let (dt, val) = unsafe { (p.u.scalar.data_type, p.u.scalar.u.bool8) };
                if dt != QNN_DATATYPE_BOOL_8 || val != 1 {
                    return Err(format!(
                        "node {name}: transpose_in1 dtype {dt:#x} value {val}"
                    ));
                }
                transpose_in1 = true;
            }
            "ElementWiseAdd" => {
                if v.num_params != 0 {
                    return Err(format!("node {name}: Add has params"));
                }
            }
            other => return Err(format!("unexpected op {other}")),
        }
        let g = s.graphs.get_mut(&gkey).ok_or("addNode: bad graph")?;
        if g.finalized {
            return Err(format!("node {name}: graph already finalized"));
        }
        for &id in inputs.iter().chain(std::iter::once(&out_id)) {
            if !g.tensors.contains_key(&id) {
                return Err(format!("node {name}: tensor id {id} not registered"));
            }
        }
        let ot = tensor_type_in(g, out_id);
        match type_name.as_str() {
            "MatMul" => {
                let at = tensor_type_in(g, inputs[0]);
                if at != QNN_TENSOR_TYPE_APP_WRITE && at != QNN_TENSOR_TYPE_NATIVE {
                    return Err(format!("node {name}: bad activation type {at}"));
                }
                let wt = tensor_type_in(g, inputs[1]);
                if wt != QNN_TENSOR_TYPE_UPDATEABLE_STATIC {
                    return Err(format!(
                        "node {name}: weight type {wt} is not updateable static"
                    ));
                }
                if ot != QNN_TENSOR_TYPE_NATIVE && ot != QNN_TENSOR_TYPE_APP_READ {
                    return Err(format!("node {name}: bad output type {ot}"));
                }
            }
            "ElementWiseAdd" => {
                let a = tensor_type_in(g, inputs[0]);
                let b = tensor_type_in(g, inputs[1]);
                if a != QNN_TENSOR_TYPE_NATIVE || b != QNN_TENSOR_TYPE_NATIVE {
                    return Err(format!("node {name}: Add inputs must be native ({a}, {b})"));
                }
                if ot != QNN_TENSOR_TYPE_NATIVE && ot != QNN_TENSOR_TYPE_APP_READ {
                    return Err(format!("node {name}: bad output type {ot}"));
                }
            }
            _ => {}
        }
        if !g.node_names.insert(name.clone()) {
            return Err(format!("node {name}: duplicate node name"));
        }
        g.nodes.push(MockNode {
            type_name,
            package,
            inputs,
            outputs: vec![out_id],
            transpose_in1,
        });
        s.add_nodes += 1;
        Ok(())
    }

    unsafe extern "C" fn mock_graph_finalize(
        graph: Handle,
        _profile: Handle,
        _signal: Handle,
    ) -> ErrHandle {
        let mut s = mock_lock();
        let r = finalize_inner(&mut s, graph as usize);
        finish_mock(&mut s, r)
    }

    fn finalize_inner(s: &mut MockState, gkey: usize) -> Result<(), String> {
        let g = s.graphs.get_mut(&gkey).ok_or("finalize: bad graph")?;
        if g.nodes.is_empty() {
            return Err("finalize: graph has no nodes".into());
        }
        g.finalized = true;
        g.finalized_count += 1;
        Ok(())
    }

    unsafe extern "C" fn mock_update_graph_tensors(
        graph: Handle,
        tensors: *const *const QnnTensor,
        num: u64,
    ) -> ErrHandle {
        let mut s = mock_lock();
        let r = update_inner(&mut s, graph as usize, tensors, num);
        finish_mock(&mut s, r)
    }

    fn update_inner(
        s: &mut MockState,
        gkey: usize,
        tensors: *const *const QnnTensor,
        num: u64,
    ) -> Result<(), String> {
        if tensors.is_null() || num == 0 {
            return Err("update: no tensors".into());
        }
        let g = s.graphs.get_mut(&gkey).ok_or("update: bad graph")?;
        if !g.finalized {
            return Err("update: graph not finalized first".into());
        }
        for i in 0..num as usize {
            let p = unsafe { *tensors.add(i) };
            if p.is_null() {
                return Err("update: null tensor".into());
            }
            let t = unsafe { *p };
            if t.version != QNN_TENSOR_VERSION_1 {
                return Err(format!("update: tensor version {}", t.version));
            }
            let v1 = unsafe { t.u.v1 };
            if v1.data_format != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER
                || v1.data_type != QNN_DATATYPE_SFIXED_POINT_8
                || v1.mem_type != QNN_TENSORMEMTYPE_RAW
            {
                return Err(format!(
                    "update: tensor format {:#x} dtype {:#x} mem type {}",
                    v1.data_format, v1.data_type, v1.mem_type
                ));
            }
            let id = v1.id;
            let name = q_name(&t);
            let Some(entry) = g.tensors.get_mut(&id) else {
                return Err(format!("update: unknown tensor id {id}"));
            };
            if entry.typ != QNN_TENSOR_TYPE_UPDATEABLE_STATIC {
                return Err(format!("update: tensor {id} is type {}", entry.typ));
            }
            if name != entry.name {
                return Err(format!("update: tensor {id} name changed"));
            }
            if q_dims(&t) != entry.dims {
                return Err(format!("update: tensor {id} dims changed"));
            }
            let (def, enc, bw, axis, n, scales, offsets) = q_quant(&t);
            if def != QNN_DEFINITION_DEFINED
                || enc != QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET
                || bw != 4
                || axis != 0
                || n != entry.dims[0]
                || scales.is_null()
                || !offsets.is_null()
            {
                return Err(format!("update: tensor {id} bad quant params"));
            }
            let (data, size) = q_buf(&t);
            if data.is_null() || size != entry.dims[0] * entry.dims[1] {
                return Err(format!("update: tensor {id} bad data buffer"));
            }
            entry.qnn = t;
            g.updated_tensors += 1;
        }
        // QnnTensor.h:161-166: updates take effect only after QnnGraph_finalize().
        // Clear finalized so execute rejects a graph that was updated but not
        // re-finalized.
        g.finalized = false;
        g.update_calls += 1;
        s.update_calls += 1;
        s.updated_tensors += num as usize;
        Ok(())
    }

    unsafe extern "C" fn mock_graph_execute(
        graph: Handle,
        inputs: *const QnnTensor,
        n_in: u32,
        outputs: *mut QnnTensor,
        n_out: u32,
        _profile: Handle,
        _signal: Handle,
    ) -> ErrHandle {
        let mut s = mock_lock();
        if s.fail_next_execute {
            s.fail_next_execute = false;
            return 1;
        }
        let r = execute_inner(&mut s, graph as usize, inputs, n_in, outputs, n_out);
        finish_mock(&mut s, r)
    }

    #[allow(clippy::too_many_arguments)]
    fn store_output(
        tensors: &HashMap<u32, MockTensor>,
        out_map: &HashMap<u32, (*mut u16, usize)>,
        intermediates: &mut HashMap<u32, Vec<f32>>,
        written: &mut HashSet<u32>,
        out_id: u32,
        y: &[f32],
        t: usize,
        cols: usize,
    ) -> Result<(), String> {
        let meta = tensors
            .get(&out_id)
            .ok_or_else(|| format!("execute: unknown output {out_id}"))?;
        if y.len() != t * cols {
            return Err(format!("execute: output {out_id} size"));
        }
        if let Some(&(ptr, _)) = out_map.get(&out_id) {
            if meta.typ != QNN_TENSOR_TYPE_APP_READ {
                return Err(format!("execute: {out_id} is not APP_READ"));
            }
            for (i, &v) in y.iter().enumerate() {
                // All tensors in this module are FLOAT_16.
                unsafe { *ptr.add(i) = f32_to_f16(v) };
            }
            written.insert(out_id);
        } else {
            if meta.typ != QNN_TENSOR_TYPE_NATIVE {
                return Err(format!("execute: {out_id} is not NATIVE"));
            }
            intermediates.insert(out_id, y.to_vec());
        }
        Ok(())
    }

    /// Execution descriptors must be V1, flat-buffer, FP16, raw-memory tensors.
    fn check_exec_tensor(t: &QnnTensor, what: &str) -> Result<(), String> {
        if t.version != QNN_TENSOR_VERSION_1 {
            return Err(format!("execute: {what} tensor version {}", t.version));
        }
        let v = unsafe { t.u.v1 };
        if v.data_format != QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER
            || v.data_type != QNN_DATATYPE_FLOAT_16
            || v.mem_type != QNN_TENSORMEMTYPE_RAW
        {
            return Err(format!(
                "execute: {what} tensor format {:#x} dtype {:#x} mem type {}",
                v.data_format, v.data_type, v.mem_type
            ));
        }
        Ok(())
    }

    fn execute_inner(
        s: &mut MockState,
        gkey: usize,
        inputs: *const QnnTensor,
        n_in: u32,
        outputs: *mut QnnTensor,
        n_out: u32,
    ) -> Result<(), String> {
        if inputs.is_null() || outputs.is_null() || n_in == 0 || n_out == 0 {
            return Err("execute: null io".into());
        }
        // Batch size t from the first input; every tensor in this module uses
        // the graph's batch dimension (created with 1) multiplied by t.
        let first = unsafe { &*inputs };
        let d0 = q_dims(first);
        if d0.len() != 2 {
            return Err("execute: input rank".into());
        }
        let t = d0[0] as usize;
        let gs = GS as u32;
        if t == 0 || d0[1] != gs {
            return Err(format!("execute: bad input shape {d0:?}"));
        }
        let g = s.graphs.get_mut(&gkey).ok_or("execute: bad graph")?;
        if !g.finalized || g.update_calls == 0 {
            return Err("execute: graph not finalized and updated".into());
        }
        let mut in_map: HashMap<u32, (*const u16, usize)> = HashMap::new();
        for i in 0..n_in as usize {
            let tensor = unsafe { &*inputs.add(i) };
            check_exec_tensor(tensor, "input")?;
            let id = q_id(tensor);
            let meta = g
                .tensors
                .get(&id)
                .ok_or_else(|| format!("execute: unknown input id {id}"))?;
            if meta.typ != QNN_TENSOR_TYPE_APP_WRITE {
                return Err(format!("execute: input {id} type {}", meta.typ));
            }
            let dims = q_dims(tensor);
            if dims != vec![t as u32, gs] {
                return Err(format!("execute: input {id} dims {dims:?}"));
            }
            let (data, size) = q_buf(tensor);
            if data.is_null() || size != (t as u32) * gs * 2 {
                return Err(format!("execute: input {id} buffer"));
            }
            if in_map
                .insert(id, (data as *const u16, gs as usize))
                .is_some()
            {
                return Err(format!("execute: duplicate input id {id}"));
            }
        }
        let mut out_map: HashMap<u32, (*mut u16, usize)> = HashMap::new();
        let mut n_part: Option<usize> = None;
        for i in 0..n_out as usize {
            let tensor = unsafe { &*outputs.add(i) };
            check_exec_tensor(tensor, "output")?;
            let id = q_id(tensor);
            let meta = g
                .tensors
                .get(&id)
                .ok_or_else(|| format!("execute: unknown output id {id}"))?;
            if meta.typ != QNN_TENSOR_TYPE_APP_READ {
                return Err(format!("execute: output {id} type {}", meta.typ));
            }
            let dims = q_dims(tensor);
            if dims.len() != 2 || dims[0] as usize != t {
                return Err(format!("execute: output {id} dims {dims:?}"));
            }
            let np = *n_part.get_or_insert(dims[1] as usize);
            if dims[1] as usize != np {
                return Err(format!("execute: output {id} width mismatch"));
            }
            let (data, size) = q_buf(tensor);
            if data.is_null() || size != (t as u32) * dims[1] * 2 {
                return Err(format!("execute: output {id} buffer"));
            }
            if out_map.insert(id, (data as *mut u16, np)).is_some() {
                return Err(format!("execute: duplicate output id {id}"));
            }
        }
        let n_part = n_part.unwrap_or(0);
        let mut intermediates: HashMap<u32, Vec<f32>> = HashMap::new();
        let mut written: HashSet<u32> = HashSet::new();
        for node in g.nodes.iter() {
            match node.type_name.as_str() {
                "MatMul" => {
                    let x_id = node.inputs[0];
                    let w_id = node.inputs[1];
                    let x: Vec<f32> = if let Some(&(ptr, cols)) = in_map.get(&x_id) {
                        (0..t * cols)
                            .map(|i| f16_to_f32(unsafe { *ptr.add(i) }))
                            .collect()
                    } else if let Some(v) = intermediates.get(&x_id) {
                        v.clone()
                    } else {
                        return Err(format!("execute: no value for activation {x_id}"));
                    };
                    if x.len() != t * GS {
                        return Err("execute: activation width".into());
                    }
                    let wmeta = g
                        .tensors
                        .get(&w_id)
                        .ok_or("execute: missing weight tensor")?;
                    if wmeta.typ != QNN_TENSOR_TYPE_UPDATEABLE_STATIC
                        || wmeta.dtype != QNN_DATATYPE_SFIXED_POINT_8
                        || wmeta.dims.len() != 2
                        || wmeta.dims[1] != gs
                    {
                        return Err("execute: bad weight tensor".into());
                    }
                    let rows = wmeta.dims[0] as usize;
                    if rows != n_part {
                        return Err(format!(
                            "execute: weight rows {rows} != output width {n_part}"
                        ));
                    }
                    let (def, enc, bw, axis, num, scales, offsets) = q_quant(&wmeta.qnn);
                    if def != QNN_DEFINITION_DEFINED
                        || enc != QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET
                        || bw != 4
                        || axis != 0
                        || num as usize != rows
                        || scales.is_null()
                        || !offsets.is_null()
                    {
                        return Err("execute: bad weight quant params".into());
                    }
                    let (wdata, wsize) = q_buf(&wmeta.qnn);
                    if wdata.is_null() || wsize != (rows * GS) as u32 {
                        return Err("execute: bad weight buffer".into());
                    }
                    let wbytes =
                        unsafe { std::slice::from_raw_parts(wdata as *const u8, rows * GS) };
                    let wscales = unsafe { std::slice::from_raw_parts(scales, rows) };
                    let mut y = vec![0f32; t * rows];
                    for ti in 0..t {
                        for j in 0..rows {
                            let sv_scale = wscales[j];
                            let wrow = &wbytes[j * GS..(j + 1) * GS];
                            let xrow = &x[ti * GS..(ti + 1) * GS];
                            let mut acc = 0f32;
                            for c in 0..GS {
                                // Unpacked signed INT4 in the low 4 bits of an
                                // int8 container (Qnn_BwAxisScaleOffset_t docs).
                                let nib = (wrow[c] & 15) as i8;
                                let sv = if nib >= 8 { nib - 16 } else { nib };
                                acc += xrow[c] * (sv as f32) * sv_scale;
                            }
                            // HTP returns fp16 tensors.
                            y[ti * rows + j] = f16_to_f32(f32_to_f16(acc));
                        }
                    }
                    store_output(
                        &g.tensors,
                        &out_map,
                        &mut intermediates,
                        &mut written,
                        node.outputs[0],
                        &y,
                        t,
                        rows,
                    )?;
                }
                "ElementWiseAdd" => {
                    let mut a: Vec<Vec<f32>> = Vec::new();
                    for &id in node.inputs.iter() {
                        let v: Vec<f32> = if let Some(v) = intermediates.get(&id) {
                            v.clone()
                        } else if let Some(&(ptr, cols)) = in_map.get(&id) {
                            (0..t * cols)
                                .map(|i| f16_to_f32(unsafe { *ptr.add(i) }))
                                .collect()
                        } else {
                            return Err(format!("execute: no value for add input {id}"));
                        };
                        if let Some(prev) = a.first() {
                            if prev.len() != v.len() {
                                return Err(format!(
                                    "execute: add shape mismatch inputs {:?}: {} vs {}",
                                    node.inputs,
                                    prev.len(),
                                    v.len()
                                ));
                            }
                        }
                        if v.len() != t * GS && v.len() != t * n_part {
                            return Err(format!(
                                "execute: add input width inputs {:?}: {} (t {t}, n_part {n_part})",
                                node.inputs,
                                v.len()
                            ));
                        }
                        a.push(v);
                    }
                    if a[0].len() != t * n_part || a[1].len() != t * n_part {
                        return Err("execute: add operands are not output-width".into());
                    }
                    let mut y = vec![0f32; a[0].len()];
                    for i in 0..y.len() {
                        y[i] = f16_to_f32(f32_to_f16(a[0][i] + a[1][i]));
                    }
                    store_output(
                        &g.tensors,
                        &out_map,
                        &mut intermediates,
                        &mut written,
                        node.outputs[0],
                        &y,
                        t,
                        n_part,
                    )?;
                }
                other => return Err(format!("execute: unexpected node {other}")),
            }
        }
        if written.len() != out_map.len() {
            return Err(format!(
                "execute: wrote {} of {} graph outputs",
                written.len(),
                out_map.len()
            ));
        }
        g.exec_calls += 1;
        g.last_t = t;
        g.last_inputs = n_in as usize;
        g.last_outputs = n_out as usize;
        s.exec_calls += 1;
        Ok(())
    }

    fn iface_with_version(
        funcs: [usize; IFACE_FN_COUNT],
        backend_id: u32,
        provider: &'static CStr,
        core: (u32, u32, u32),
    ) -> &'static QnnInterface {
        Box::leak(Box::new(QnnInterface {
            backend_id,
            provider_name: provider.as_ptr(),
            api_version: QnnApiVersion {
                core: QnnVersion {
                    major: core.0,
                    minor: core.1,
                    patch: core.2,
                },
                backend: QnnVersion {
                    major: 5,
                    minor: 25,
                    patch: 0,
                },
            },
            funcs,
        }))
    }

    fn iface_from_funcs(
        funcs: [usize; IFACE_FN_COUNT],
        backend_id: u32,
        provider: &'static CStr,
    ) -> &'static QnnInterface {
        iface_with_version(funcs, backend_id, provider, (2, 18, 0))
    }

    fn mock_funcs() -> [usize; IFACE_FN_COUNT] {
        let mut funcs = [0usize; IFACE_FN_COUNT];
        funcs[IDX_PROPERTY_HAS_CAPABILITY] =
            (mock_property_has_capability as unsafe extern "C" fn(u32) -> ErrHandle) as usize;
        funcs[IDX_BACKEND_CREATE] = (mock_backend_create
            as unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> ErrHandle)
            as usize;
        funcs[IDX_CONTEXT_CREATE] = (mock_context_create
            as unsafe extern "C" fn(Handle, Handle, *const *const c_void, *mut Handle) -> ErrHandle)
            as usize;
        funcs[IDX_CONTEXT_FREE] =
            (mock_context_free as unsafe extern "C" fn(Handle, Handle) -> ErrHandle) as usize;
        funcs[IDX_GRAPH_CREATE] = (mock_graph_create
            as unsafe extern "C" fn(
                Handle,
                *const c_char,
                *const *const c_void,
                *mut Handle,
            ) -> ErrHandle) as usize;
        funcs[IDX_GRAPH_ADD_NODE] =
            (mock_add_node as unsafe extern "C" fn(Handle, QnnOpConfig) -> ErrHandle) as usize;
        funcs[IDX_GRAPH_FINALIZE] = (mock_graph_finalize
            as unsafe extern "C" fn(Handle, Handle, Handle) -> ErrHandle)
            as usize;
        funcs[IDX_GRAPH_EXECUTE] = (mock_graph_execute
            as unsafe extern "C" fn(
                Handle,
                *const QnnTensor,
                u32,
                *mut QnnTensor,
                u32,
                Handle,
                Handle,
            ) -> ErrHandle) as usize;
        funcs[IDX_CREATE_GRAPH_TENSOR] = (mock_create_graph_tensor
            as unsafe extern "C" fn(Handle, *mut QnnTensor) -> ErrHandle)
            as usize;
        funcs[IDX_LOG_CREATE] = (mock_log_create
            as unsafe extern "C" fn(*mut c_void, i32, *mut Handle) -> ErrHandle)
            as usize;
        funcs[IDX_DEVICE_CREATE] = (mock_device_create
            as unsafe extern "C" fn(Handle, *const *const c_void, *mut Handle) -> ErrHandle)
            as usize;
        funcs[IDX_UPDATE_GRAPH_TENSORS] = (mock_update_graph_tensors
            as unsafe extern "C" fn(Handle, *const *const QnnTensor, u64) -> ErrHandle)
            as usize;
        funcs
    }

    fn mock_api() -> Api {
        Api {
            funcs: iface_from_funcs(mock_funcs(), QNN_BACKEND_ID_HTP, c"HTP_QTI_AISW"),
        }
    }

    /// Bring up the mock Npu through the real `from_interface()` gates, not by
    /// hand-building the state. This exercises provider selection, the API
    /// version gate, required slots, the capability check, logCreate (NULL
    /// callback), backendCreate, deviceCreate and contextCreate in every e2e run.
    fn mock_npu(api: Api) -> &'static Npu {
        let iface: &'static QnnInterface = unsafe { &*api.funcs };
        Box::leak(Box::new(
            from_interface(iface, std::ptr::null_mut(), "mock HTP").expect("mock from_interface"),
        ))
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
                            let byte =
                                unsafe { *w.packed.add(r * w.k / 2 + gi * GS / 2 + b * 16 + j) };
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

    fn check_tail(w: &Q4, x: &[f32], t: usize, r0: usize, out: &[f32], label: &str) {
        let reference = scalar_reference(w, x, t);
        let m = reference.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-6);
        let mut worst = 0f32;
        for ti in 0..t {
            for r in r0..w.n {
                let d = (out[ti * w.n + r] - reference[ti * w.n + r]).abs() / m;
                if d > worst {
                    worst = d;
                }
            }
        }
        assert!(
            worst < 5e-3,
            "{label}: relative error {worst:.3e} >= 5e-3 for rows {r0}..{}",
            w.n
        );
    }

    fn make_q4(n: usize, k: usize, seed: u64) -> (Vec<u8>, Vec<u16>, Vec<u16>, Q4) {
        let mut seed = seed;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let packed: Vec<u8> = (0..n * k / 2).map(|_| rnd() as u8).collect();
        let scale: Vec<u16> = (0..n * k / GS)
            .map(|_| f32_to_f16(0.002 + (rnd() % 50) as f32 * 1e-4))
            .collect();
        let offset: Vec<u16> = (0..n * k / GS)
            .map(|_| f32_to_f16(-8.0 + (rnd() % 70) as f32 * 0.1))
            .collect();
        let w = Q4 {
            n,
            k,
            packed: packed.as_ptr(),
            scale: scale.as_ptr(),
            offset: offset.as_ptr(),
        };
        (packed, scale, offset, w)
    }

    // ---------------------------------------------------------------- tests

    #[test]
    fn api_version_and_capability_gates() {
        let _serial = serial();
        let ok = |major: u32, minor: u32| {
            check_api_version(QnnVersion {
                major,
                minor,
                patch: 0,
            })
        };
        assert!(ok(2, 18).is_ok()); // oldest verified: API 2.18 (SDK 2.25)
        assert!(ok(2, 27).is_ok()); // verified header set (QAIRT 2.36 era)
        assert!(ok(2, 34).is_ok()); // verified header set (QAIRT 2.45)
        assert!(ok(2, 39).is_ok()); // verified header set (QAIRT 2.50)
        assert!(ok(2, 25).is_ok()); // un-fetched minor inside the window
        assert!(ok(2, 40).is_ok()); // newest verified: API 2.40
        assert!(ok(2, 17).is_err()); // older than API 2.18 (SDK 2.25)
        assert!(ok(3, 18).is_err()); // major must be 2
        let e = ok(2, 41).unwrap_err(); // newer than headers verified here
        assert!(
            e.contains("newer than the newest headers"),
            "unexpected: {e}"
        );

        // A backend that reports no capabilities must be refused before any
        // graph/context call is attempted.
        let mut funcs = [0usize; IFACE_FN_COUNT];
        funcs[IDX_PROPERTY_HAS_CAPABILITY] =
            (mock_property_unsupported as unsafe extern "C" fn(u32) -> ErrHandle) as usize;
        let api = Api {
            funcs: iface_from_funcs(funcs, QNN_BACKEND_ID_HTP, c"HTP_QTI_AISW"),
        };
        let e = check_capabilities(&api).unwrap_err();
        assert!(
            e.contains("does not report graph composition"),
            "unexpected: {e}"
        );
    }

    #[test]
    fn init_gates_from_interface() {
        let _serial = serial();
        *mock_lock() = MockState {
            next_id: 100,
            next_graph: 0x4000,
            ..Default::default()
        };
        let mock = || iface_from_funcs(mock_funcs(), QNN_BACKEND_ID_HTP, c"HTP_QTI_AISW");

        // A non-HTP provider is refused before any QNN object is created.
        let cpu = iface_with_version(mock_funcs(), 1, c"CPU_QTI_AISW", (2, 18, 0));
        let e = from_interface(cpu, std::ptr::null_mut(), "mock")
            .err()
            .expect("non-HTP provider must be refused");
        assert!(e.contains("no QNN HTP interface provider"), "{e}");
        assert_eq!(mock_lock().backend_creates, 0);

        // API versions outside the 2.18..=2.40 window verified against the five
        // real header sets are refused.
        let old = iface_with_version(
            mock_funcs(),
            QNN_BACKEND_ID_HTP,
            c"HTP_QTI_AISW",
            (2, 17, 0),
        );
        let e = from_interface(old, std::ptr::null_mut(), "mock")
            .err()
            .expect("API 2.17 must be refused");
        assert!(e.contains("older than"), "{e}");
        let new = iface_with_version(
            mock_funcs(),
            QNN_BACKEND_ID_HTP,
            c"HTP_QTI_AISW",
            (2, 41, 0),
        );
        let e = from_interface(new, std::ptr::null_mut(), "mock")
            .err()
            .expect("API 2.41 must be refused");
        assert!(e.contains("newer than the newest headers"), "{e}");
        assert_eq!(mock_lock().backend_creates, 0);

        // A backend that reports no capabilities is refused before backendCreate.
        let mut funcs = mock_funcs();
        funcs[IDX_PROPERTY_HAS_CAPABILITY] =
            (mock_property_unsupported as unsafe extern "C" fn(u32) -> ErrHandle) as usize;
        let e = from_interface(
            iface_from_funcs(funcs, QNN_BACKEND_ID_HTP, c"HTP_QTI_AISW"),
            std::ptr::null_mut(),
            "mock",
        )
        .err()
        .expect("missing capability must be refused");
        assert!(e.contains("does not report graph composition"), "{e}");
        assert_eq!(mock_lock().backend_creates, 0);

        // A required function-table slot with a zero pointer is refused.
        let mut funcs = mock_funcs();
        funcs[IDX_UPDATE_GRAPH_TENSORS] = 0;
        let e = from_interface(
            iface_from_funcs(funcs, QNN_BACKEND_ID_HTP, c"HTP_QTI_AISW"),
            std::ptr::null_mut(),
            "mock",
        )
        .err()
        .expect("missing required slot must be refused");
        assert!(e.contains("tensorUpdateGraphTensors"), "{e}");
        assert_eq!(mock_lock().backend_creates, 0);
        {
            let s = mock_lock();
            assert_eq!(s.log_creates, 0);
            assert!(s.errors.is_empty(), "mock errors: {:?}", s.errors);
        }

        // A complete mock interface passes the real gates; logCreate is called
        // with a NULL callback and the returned logger is passed on.
        let npu = from_interface(mock(), std::ptr::null_mut(), "mock HTP")
            .expect("complete mock interface");
        assert!(npu.desc.contains("QNN 2.18.0") && npu.desc.contains("mock HTP"));
        {
            let s = mock_lock();
            assert_eq!(s.log_creates, 1);
            assert!(s.log_callback_null);
            assert_eq!(s.backend_creates, 1);
            assert!(s.errors.is_empty(), "mock errors: {:?}", s.errors);
        }
        let st = npu.state.lock().unwrap_or_else(|e| e.into_inner());
        assert_eq!(st.ctx, 0x2001usize as Handle);
        assert!(st.disabled_reason.is_none());
        assert!(st.graphs.is_empty());
    }

    #[test]
    fn mock_qnn_end_to_end() {
        let _serial = serial();
        *mock_lock() = MockState {
            next_id: 100,
            next_graph: 0x4000,
            ..Default::default()
        };
        let api = mock_api();
        assert!(check_api_version(QnnVersion {
            major: 2,
            minor: 18,
            patch: 0
        })
        .is_ok());
        assert!(check_capabilities(&api).is_ok());
        let npu = mock_npu(api);

        // 128 output rows (two row groups of 64), 10 scale groups of 256 so
        // buckets hold 2 or 3 groups: this exercises the MatMul partial sums,
        // the intermediate sum tensors and the final ElementWiseAdd.
        // share 0.5 -> 64 rows on "NPU" (tail rows 64..128), share 1.0 -> all 128.
        let (n, k, t) = (128usize, 2560usize, 3usize);
        let (_p1, _s1, _o1, w1) = make_q4(n, k, 0x1111_2222_3333_4444);
        let (_p2, _s2, _o2, w2) = make_q4(n, k, 0x9999_8888_7777_6666);
        let mut seed = 0xABCD_EF01_2345_6789u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let x: Vec<f32> = (0..t * k)
            .map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0)
            .collect();
        let mut a = QAct::new();
        a.quantize(&x, t, k);
        let av = a.view();
        let before = LAUNCHES.load(Ordering::Relaxed);

        // 1) Graph build + weight update + sync execute on the 64-row graph.
        let (r0, pending) = match split_at(npu, &w1, &av, 0.5) {
            Some(v) => v,
            None => panic!(
                "split at 0.5 returned None; mock errors: {:?}",
                mock_lock().errors
            ),
        };
        assert_eq!(r0, 64);
        let mut out = vec![f32::NAN; t * n];
        assert!(pending.finish(&mut out));
        for ti in 0..t {
            for r in 0..r0 {
                assert!(
                    out[ti * n + r].is_nan(),
                    "CPU row {r} was written by the NPU"
                );
            }
        }
        check_tail(&w1, &x, t, r0, &out, "share 0.5 first");
        assert_eq!(LAUNCHES.load(Ordering::Relaxed), before + 1);

        // 2) Same shape, new layer weights: exercises the update path on the
        // existing graph (tensorUpdateGraphTensors + refinalize).
        let (r0b, pending) = split_at(npu, &w2, &av, 0.5).expect("split update");
        assert_eq!(r0b, 64);
        let mut out2 = vec![f32::NAN; t * n];
        assert!(pending.finish(&mut out2));
        check_tail(&w2, &x, t, r0b, &out2, "share 0.5 updated weights");

        assert_eq!(LAUNCHES.load(Ordering::Relaxed), before + 2);

        // 3) Tail case with a non-zero row offset and a new batch size: n=192,
        // share 0.5 -> 96 rows rounded down to 64 NPU rows, so r0=128. This
        // reuses the 64-row graph key and stages only rows 128..192. t=2 also
        // exercises a different execution batch on the same graph.
        let (n3, t3) = (192usize, 2usize);
        let (_p3, _s3, _o3, w3) = make_q4(n3, k, 0x5555_AAAA_1111_2222);
        let x3: Vec<f32> = (0..t3 * k)
            .map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0)
            .collect();
        let mut a3 = QAct::new();
        a3.quantize(&x3, t3, k);
        let av3 = a3.view();
        let (r0t, pending) = match split_at(npu, &w3, &av3, 0.5) {
            Some(v) => v,
            None => panic!(
                "tail split returned None; mock errors: {:?}",
                mock_lock().errors
            ),
        };
        assert_eq!(r0t, 128);
        let mut outt = vec![f32::NAN; t3 * n3];
        assert!(pending.finish(&mut outt));
        for ti in 0..t3 {
            for r in 0..r0t {
                assert!(
                    outt[ti * n3 + r].is_nan(),
                    "CPU row {r} was written by the NPU (tail case)"
                );
            }
        }
        check_tail(&w3, &x3, t3, r0t, &outt, "n=192 tail t=2");
        assert_eq!(LAUNCHES.load(Ordering::Relaxed), before + 3);

        // 4) share 1.0 -> all rows on the NPU, separate graph key (128 x 2560).
        let (r0c, pending) = split_at(npu, &w1, &av, 1.0).expect("split at 1.0");
        assert_eq!(r0c, 0);
        let mut out3 = vec![f32::NAN; t * n];
        assert!(pending.finish(&mut out3));
        check_tail(&w1, &x, t, 0, &out3, "share 1.0");
        assert_eq!(LAUNCHES.load(Ordering::Relaxed), before + 4);

        {
            let s = mock_lock();
            assert!(s.errors.is_empty(), "mock errors: {:?}", s.errors);
            assert_eq!(s.graph_creates, 2);
            // Per graph: 10 MatMuls + 6 ElementWiseAdd (2 buckets have 2 groups,
            // 2 buckets have 3 groups -> 2 intermediate adds + 4 final adds).
            assert_eq!(s.add_nodes, 32);
            assert_eq!(s.update_calls, 4);
            assert_eq!(s.updated_tensors, 40); // 10 weight tensors per update
            assert_eq!(s.exec_calls, 4);
            assert_eq!(s.log_creates, 1);
            assert!(s.log_callback_null);
            assert_eq!(s.backend_creates, 1);
            let g64 = s
                .graphs
                .values()
                .find(|g| {
                    g.tensors
                        .values()
                        .any(|t| t.typ == QNN_TENSOR_TYPE_APP_READ && t.dims[1] == 64)
                })
                .expect("64-row graph");
            assert_eq!(g64.finalized_count, 4); // build + 3 weight updates
            assert_eq!(g64.update_calls, 3);
            assert_eq!(g64.updated_tensors, 30); // 3 updates x 10 weight tensors
            assert_eq!(g64.exec_calls, 3);
            assert_eq!(g64.last_t, 2); // the n=192 t=2 tail case ran last
            assert_eq!(g64.last_inputs, 10); // one input per scale group
            assert_eq!(g64.last_outputs, 4); // one output per bucket
                                             // The mock really saw the graph the engine claims to build: 10
                                             // MatMul nodes (transpose_in1=true, activation x updateable weight)
                                             // and 6 ElementWiseAdd nodes.
            let matmuls: Vec<&MockNode> = g64
                .nodes
                .iter()
                .filter(|n| n.type_name == "MatMul")
                .collect();
            assert_eq!(matmuls.len(), 10);
            assert!(matmuls.iter().all(|n| n.transpose_in1));
            assert_eq!(
                g64.nodes
                    .iter()
                    .filter(|n| n.type_name == "ElementWiseAdd")
                    .count(),
                6
            );
            // Tensor descriptors created for the 64-row graph.
            let by_type = |typ: i32| -> Vec<&MockTensor> {
                g64.tensors.values().filter(|t| t.typ == typ).collect()
            };
            let inputs = by_type(QNN_TENSOR_TYPE_APP_WRITE);
            assert_eq!(inputs.len(), 10);
            for t in &inputs {
                assert_eq!(t.dims, vec![1, 256]);
                assert_eq!(t.dtype, QNN_DATATYPE_FLOAT_16);
            }
            let outputs = by_type(QNN_TENSOR_TYPE_APP_READ);
            assert_eq!(outputs.len(), 4);
            for t in &outputs {
                assert_eq!(t.dims, vec![1, 64]);
                assert_eq!(t.dtype, QNN_DATATYPE_FLOAT_16);
            }
            assert_eq!(by_type(QNN_TENSOR_TYPE_NATIVE).len(), 12); // 10 sums + 2 tree adds
            let weights = by_type(QNN_TENSOR_TYPE_UPDATEABLE_STATIC);
            assert_eq!(weights.len(), 10);
            let mut weight_data_ptrs = HashSet::new();
            let mut weight_scale_ptrs = HashSet::new();
            for t in &weights {
                assert_eq!(t.dims, vec![64, 256]);
                assert_eq!(t.dtype, QNN_DATATYPE_SFIXED_POINT_8);
                let (def, enc, bw, axis, num, scales, offsets) = q_quant(&t.qnn);
                assert_eq!(def, QNN_DEFINITION_DEFINED);
                assert_eq!(enc, QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET);
                assert_eq!((bw, axis, num), (4, 0, 64));
                assert!(!scales.is_null() && offsets.is_null());
                let (data, size) = q_buf(&t.qnn);
                assert_eq!(size, 64 * 256);
                weight_data_ptrs.insert(data as usize);
                weight_scale_ptrs.insert(scales as usize);
            }
            // Each scale group has its own weight buffer and scale slice.
            assert_eq!(weight_data_ptrs.len(), 10);
            assert_eq!(weight_scale_ptrs.len(), 10);
            let g128 = s
                .graphs
                .values()
                .find(|g| {
                    g.tensors
                        .values()
                        .any(|t| t.typ == QNN_TENSOR_TYPE_APP_READ && t.dims[1] == 128)
                })
                .expect("128-row graph");
            assert_eq!(g128.finalized_count, 2); // build + 1 weight update
            assert_eq!(g128.update_calls, 1);
            assert_eq!(g128.updated_tensors, 10);
            assert_eq!(g128.exec_calls, 1);
            assert_eq!(g128.nodes.len(), 16);
            let weights128 = g128
                .tensors
                .values()
                .filter(|t| t.typ == QNN_TENSOR_TYPE_UPDATEABLE_STATIC)
                .collect::<Vec<_>>();
            assert_eq!(weights128.len(), 10);
            assert!(weights128.iter().all(|t| t.dims == vec![128, 256]));
        }

        // 5) A failed QnnGraph_execute returns None, so q4.rs runs every row
        // through its normal CPU/GPU path (no launch counted).
        mock_lock().fail_next_execute = true;
        let launches = LAUNCHES.load(Ordering::Relaxed);
        assert!(split_at(npu, &w1, &av, 0.5).is_none());
        assert_eq!(LAUNCHES.load(Ordering::Relaxed), launches);
        {
            let s = mock_lock();
            assert!(s.errors.is_empty(), "mock errors: {:?}", s.errors);
            assert_eq!(s.exec_calls, 4); // failed execute is not counted by the mock either
            assert_eq!(s.update_calls, 5); // the weight update before the failed execute did run
        }
        // The failed execute disabled the NPU path with a recorded reason. A
        // later matmul with the same or another shape returns None without
        // touching QNN again (no graph build, update or execute).
        {
            let st = npu.state.lock().unwrap_or_else(|e| e.into_inner());
            let reason = st.disabled_reason.as_deref().unwrap_or("");
            assert!(
                reason.contains("graphExecute(64x2560)") && reason.contains("0x1"),
                "unexpected disabled reason: {reason:?}"
            );
            assert!(st.broken.contains(&(64, 2560)));
        }
        let (upd_after, exec_after) = {
            let s = mock_lock();
            (s.update_calls, s.exec_calls)
        };
        assert!(split_at(npu, &w2, &av, 0.5).is_none());
        assert!(split_at(npu, &w1, &av, 0.5).is_none());
        {
            let s = mock_lock();
            assert_eq!(s.update_calls, upd_after);
            assert_eq!(s.exec_calls, exec_after);
            assert!(s.errors.is_empty(), "mock errors: {:?}", s.errors);
        }

        // 6) Single-token decode (t < MIN_T) stays on the CPU without touching QNN.
        let mut a1 = QAct::new();
        a1.quantize(&x[..k], 1, k);
        let (tensors_before, exec_before) = {
            let s = mock_lock();
            (s.updated_tensors, s.exec_calls)
        };
        assert!(split_at(npu, &w1, &a1.view(), 0.5).is_none());
        {
            let s = mock_lock();
            assert_eq!(s.updated_tensors, tensors_before);
            assert_eq!(s.exec_calls, exec_before);
        }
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
            let scale: Vec<u16> = (0..n * k / GS)
                .map(|_| f32_to_f16(0.002 + (rnd() % 50) as f32 * 1e-4))
                .collect();
            let offset: Vec<u16> = (0..n * k / GS)
                .map(|_| f32_to_f16(-8.0 + (rnd() % 70) as f32 * 0.1))
                .collect();
            let w = Q4 {
                n,
                k,
                packed: packed.as_ptr(),
                scale: scale.as_ptr(),
                offset: offset.as_ptr(),
            };
            let x: Vec<f32> = (0..t * k)
                .map(|_| ((rnd() % 2001) as f32 - 1000.0) / 300.0)
                .collect();
            let mut a = QAct::new();
            a.quantize(&x, t, k);
            let view = a.view();
            let reference = scalar_reference(&w, &x, t);
            let groups = k / GS;
            let mut staged = vec![0u8; n * k];
            let mut scales = vec![0f32; n * groups];
            stage_weights(&w, 0, n, groups, &mut staged, &mut scales);
            // Compute the signed INT4 main term from the staged bytes, dot with
            // xq, then add the CPU correction: must match the scalar reference.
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
                                let idx = if off % 2 == 0 {
                                    b * 32 + off / 2
                                } else {
                                    b * 32 + 16 + off / 2
                                };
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
                        (y - reference[ti * n + r]).abs()
                            <= 1e-4 * reference[ti * n + r].abs().max(1.0),
                        "n={n} k={k} t={ti} r={r}: {y} vs {}",
                        reference[ti * n + r]
                    );
                }
            }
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

    #[test]
    fn share_rounding_is_consistent() {
        let _serial = serial();
        // Shares are stored in steps of 1/1000 and rounded to the nearest step.
        // NaN, negative, zero and values below 0.0005 map to 0 = NPU off.
        assert_eq!(share_to_milli(0.0), 0);
        assert_eq!(share_to_milli(-0.3), 0);
        assert_eq!(share_to_milli(f32::NAN), 0);
        assert_eq!(share_to_milli(0.0004), 0);
        assert_eq!(share_to_milli(0.0005), 1);
        assert_eq!(share_to_milli(0.0009), 1);
        assert_eq!(share_to_milli(0.3), 300);
        assert_eq!(share_to_milli(0.9994), 999);
        assert_eq!(share_to_milli(0.9995), 1000);
        assert_eq!(share_to_milli(1.0), 1000);
        assert_eq!(share_to_milli(2.0), 1000);
        assert_eq!(share_to_milli(f32::INFINITY), 1000);
        let saved = SHARE.swap(0, Ordering::Relaxed);
        set_share_raw(0.0004);
        assert_eq!(SHARE.load(Ordering::Relaxed), 0);
        set_share_raw(0.0005);
        assert_eq!(SHARE.load(Ordering::Relaxed), 1);
        set_share_raw(0.9996);
        assert_eq!(SHARE.load(Ordering::Relaxed), 1000);
        set_share_raw(0.3);
        assert_eq!(SHARE.load(Ordering::Relaxed), 300);
        SHARE.store(saved, Ordering::Relaxed);
    }
}
