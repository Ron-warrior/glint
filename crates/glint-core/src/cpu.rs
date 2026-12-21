//! CPU topology for big.LITTLE phones. On the Snapdragon 8s Gen 3 (Poco F6)
//! that is 1x Cortex-X4 + 4x Cortex-A720 ("big", compute) and 3x Cortex-A520
//! ("little", I/O). Compute threads are kept on the big cores, the flash
//! streaming threads on the little ones, so they never fight for a core.

use std::sync::OnceLock;

pub struct Topology {
    pub big: Vec<usize>,
    pub little: Vec<usize>,
}

fn read_num(path: String) -> Option<u64> {
    std::fs::read_to_string(path).ok()?.trim().parse().ok()
}

pub fn topology() -> &'static Topology {
    static T: OnceLock<Topology> = OnceLock::new();
    T.get_or_init(|| {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
        let mut caps: Vec<(usize, u64)> = Vec::new();
        for c in 0..n.max(1) {
            let cap = read_num(format!("/sys/devices/system/cpu/cpu{c}/cpu_capacity"))
                .or_else(|| read_num(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/cpuinfo_max_freq")))
                .unwrap_or(1024);
            caps.push((c, cap));
        }
        let max = caps.iter().map(|x| x.1).max().unwrap_or(1);
        let mut big: Vec<usize> = caps.iter().filter(|x| x.1 * 10 >= max * 7).map(|x| x.0).collect();
        let mut little: Vec<usize> = caps.iter().filter(|x| x.1 * 10 < max * 7).map(|x| x.0).collect();
        if big.is_empty() {
            big = (0..n).collect();
        }
        if little.is_empty() {
            little = big.clone();
        }
        big.sort();
        little.sort();
        Topology { big, little }
    })
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn pin(cpus: &[usize]) {
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        for &c in cpus {
            libc::CPU_SET(c, &mut set);
        }
        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
    }
}
#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn pin(_: &[usize]) {}

pub fn pin_current_to_big() {
    if std::env::var_os("GLINT_NO_PIN").is_none() {
        pin(&topology().big);
    }
}
pub fn pin_current_to_all() {
    if std::env::var_os("GLINT_NO_PIN").is_none() {
        let t = topology();
        let mut all: Vec<usize> = t.big.iter().chain(t.little.iter()).copied().collect();
        all.sort();
        all.dedup();
        pin(&all);
    }
}
pub fn pin_current_to_little() {
    if std::env::var_os("GLINT_NO_PIN").is_none() {
        pin(&topology().little);
    }
}

/// Default compute threads: one per big core.
pub fn default_threads() -> usize {
    topology().big.len().max(1)
}

pub fn describe() -> String {
    let t = topology();
    format!("big cores {:?}, little cores {:?}", t.big, t.little)
}
