//! CPU topology for big.LITTLE phones. On the Snapdragon 8s Gen 3 (Poco F6)
//! that is 1x Cortex-X4 + 4x Cortex-A720 ("big", compute) and 3x Cortex-A520
//! ("little", I/O). Compute threads are kept on the big cores, the flash
//! streaming threads on the little ones, so they never fight for a core.
//!
//! Android (HyperOS) can limit an app with a cgroup CPU quota (`cpu.max`,
//! e.g. 4 cores' worth of CPU time). Rust's `available_parallelism()` then
//! reports 4 even though the app may run on all 8 CPUs (the quota only limits
//! total CPU time per second; it does not remove any core). So the topology is
//! read from `/sys/devices/system/cpu/online` and the thread affinity mask.

use std::sync::OnceLock;

pub struct Topology {
    /// compute cores, highest capacity first
    pub big: Vec<usize>,
    /// other cores (I/O), highest capacity first
    pub little: Vec<usize>,
    /// every usable core, highest capacity first (big, then little)
    pub all: Vec<usize>,
}

fn read_num(path: String) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

fn parse_list(s: &str) -> Vec<usize> {
    let mut out = Vec::new();
    for part in s.trim().split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (a, b) = match p.split_once('-') {
            Some((a, b)) => (a.trim().parse::<usize>(), b.trim().parse::<usize>()),
            None => (p.parse::<usize>(), p.parse::<usize>()),
        };
        if let (Ok(a), Ok(b)) = (a, b) {
            for c in a..=b.min(8192) {
                out.push(c);
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

fn online_cpus() -> Vec<usize> {
    let mut v = std::fs::read_to_string("/sys/devices/system/cpu/online")
        .map(|s| parse_list(&s))
        .unwrap_or_default();
    if v.is_empty() {
        if let Ok(rd) = std::fs::read_dir("/sys/devices/system/cpu") {
            for e in rd.flatten() {
                if let Some(c) = e
                    .file_name()
                    .to_str()
                    .and_then(|s| s.strip_prefix("cpu"))
                    .and_then(|s| s.parse::<usize>().ok())
                {
                    v.push(c);
                }
            }
        }
    }
    if v.is_empty() {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        v = (0..n).collect();
    }
    v.sort_unstable();
    v.dedup();
    v
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn pin(cpus: &[usize]) -> bool {
    if std::env::var_os("GLINT_NO_PIN").is_some() || cpus.is_empty() {
        return false;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        let mut any = false;
        for &c in cpus {
            if c < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(c, &mut set);
                any = true;
            }
        }
        if !any {
            return false;
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
    }
}
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn pin(_: &[usize]) -> bool {
    false
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn affinity() -> Vec<usize> {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Vec::new();
        }
        (0..libc::CPU_SETSIZE as usize)
            .filter(|&c| libc::CPU_ISSET(c, &set))
            .collect()
    }
}
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn affinity() -> Vec<usize> {
    Vec::new()
}

pub fn topology() -> &'static Topology {
    static T: OnceLock<Topology> = OnceLock::new();
    T.get_or_init(|| {
        let online = online_cpus();
        // Make sure the calling thread may use every online CPU the cgroup
        // allows: a thread's affinity can be narrower than its cpuset (and
        // Rust's available_parallelism is often capped by a CPU-time quota).
        pin(&online);
        let mut allowed = affinity();
        if allowed.is_empty() {
            allowed = online.clone();
        }
        let mut usable: Vec<usize> = online.iter().copied().filter(|c| allowed.contains(c)).collect();
        if usable.is_empty() {
            usable = allowed.clone();
        }
        usable.sort_unstable();
        usable.dedup();
        // Capacities: prefer cpu_capacity (present on phones), else max clock.
        let caps_c: Vec<Option<u64>> = usable
            .iter()
            .map(|&c| read_num(format!("/sys/devices/system/cpu/cpu{c}/cpu_capacity")))
            .collect();
        let use_c = !usable.is_empty() && caps_c.iter().all(|x| x.is_some());
        let caps_f: Vec<Option<u64>> = if use_c {
            Vec::new()
        } else {
            usable
                .iter()
                .map(|&c| {
                    read_num(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq"))
                        .or_else(|| read_num(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_max_freq")))
                })
                .collect()
        };
        let use_f = !use_c && !usable.is_empty() && caps_f.iter().all(|x| x.is_some());
        let mut caps: Vec<(usize, u64)> = usable
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let cap = if use_c {
                    caps_c[i].unwrap()
                } else if use_f {
                    caps_f[i].unwrap()
                } else {
                    1024
                };
                (c, cap)
            })
            .collect();
        let max = caps.iter().map(|x| x.1).max().unwrap_or(1);
        caps.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let mut big: Vec<usize> = caps.iter().filter(|x| x.1 * 10 >= max * 7).map(|x| x.0).collect();
        let little: Vec<usize> = caps.iter().filter(|x| x.1 * 10 < max * 7).map(|x| x.0).collect();
        if big.is_empty() {
            big = caps.iter().map(|x| x.0).collect();
        }
        let all: Vec<usize> = caps.iter().map(|x| x.0).collect();
        Topology { big, little, all }
    })
}

/// Every usable CPU, highest capacity first (X4, A720s, then A520s).
pub fn scheduling_order() -> Vec<usize> {
    topology().all.clone()
}

pub fn pin_current_to_cpu(cpu: usize) {
    pin(&[cpu]);
}

/// Pin the calling thread to the best core, once (the pool's caller thread).
pub fn pin_caller_best() {
    thread_local! {
        static PINNED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if std::env::var_os("GLINT_NO_PIN").is_some() {
        return;
    }
    PINNED.with(|p| {
        if !p.get() {
            if let Some(&cpu) = topology().all.first() {
                if pin(&[cpu]) {
                    p.set(true);
                }
            }
        }
    });
}

pub fn pin_current_to_big() {
    pin(&topology().big);
}
pub fn pin_current_to_all() {
    pin(&topology().all);
}
pub fn pin_current_to_little() {
    if !topology().little.is_empty() {
        pin(&topology().little);
    }
}

/// Default compute threads: one per big core.
pub fn default_threads() -> usize {
    topology().big.len().max(1)
}

pub fn describe() -> String {
    let t = topology();
    let mut b = t.big.clone();
    b.sort_unstable();
    let mut l = t.little.clone();
    l.sort_unstable();
    format!("big cores {b:?}, little cores {l:?}")
}
