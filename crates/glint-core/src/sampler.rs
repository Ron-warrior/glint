//! Sampling (temperature, top-k, top-p) with a small xorshift RNG, plus the
//! sparse target distributions speculative rejection sampling needs.

#[derive(Clone, Debug)]
pub struct SamplerCfg {
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
}
impl Default for SamplerCfg {
    fn default() -> Self {
        // Meta's recommended settings for Muse Glimmer 1.5
        SamplerCfg { temperature: 1.0, top_k: 64, top_p: 0.95, seed: 0x9E3779B97F4A7C15 }
    }
}

pub struct Sampler {
    pub cfg: SamplerCfg,
    state: u64,
    idx: Vec<u32>,
}

impl Sampler {
    pub fn new(cfg: SamplerCfg) -> Sampler {
        let mut s = if cfg.seed == 0 { 1 } else { cfg.seed };
        // mix in time so separate requests differ unless a seed is forced
        if std::env::var_os("GLINT_FIXED_SEED").is_none() {
            s ^= std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
            if s == 0 {
                s = 1;
            }
        }
        Sampler { cfg, state: s, idx: Vec::new() }
    }
    pub fn greedy(&self) -> bool {
        self.cfg.temperature <= 0.0 || self.cfg.top_k == 1
    }
    pub fn uniform(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 40) as f32) / ((1u64 << 24) as f32)
    }

    /// The sampling distribution after temperature / top-k / top-p, sparse,
    /// highest probability first.
    pub fn dist(&mut self, logits: &[f32]) -> Vec<(u32, f32)> {
        if self.greedy() {
            return vec![(argmax(logits), 1.0)];
        }
        let k = self.cfg.top_k.clamp(1, logits.len());
        let mut idx = std::mem::take(&mut self.idx);
        idx.clear();
        idx.extend(0..logits.len() as u32);
        idx.select_nth_unstable_by(k - 1, |a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap());
        let mut top: Vec<u32> = idx[..k].to_vec();
        self.idx = idx;
        top.sort_unstable_by(|a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap());
        let t = self.cfg.temperature;
        let m = logits[top[0] as usize];
        let mut probs: Vec<f32> = top.iter().map(|&i| ((logits[i as usize] - m) / t).exp()).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= sum);
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (i, p) in probs.iter().enumerate() {
            if cum >= self.cfg.top_p {
                cut = i;
                break;
            }
            cum += p;
        }
        let cut = cut.max(1);
        let total: f32 = probs[..cut].iter().sum();
        top[..cut].iter().zip(&probs[..cut]).map(|(&i, &p)| (i, p / total)).collect()
    }

    pub fn pick(&mut self, dist: &[(u32, f32)]) -> u32 {
        let total: f32 = dist.iter().map(|x| x.1).sum();
        let r = self.uniform() * total;
        let mut acc = 0.0;
        for &(i, p) in dist {
            acc += p;
            if r < acc {
                return i;
            }
        }
        dist.last().map(|x| x.0).unwrap_or(0)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.greedy() {
            return argmax(logits);
        }
        let d = self.dist(logits);
        self.pick(&d)
    }
}

pub fn argmax(x: &[f32]) -> u32 {
    let mut b = 0;
    for i in 1..x.len() {
        if x[i] > x[b] {
            b = i;
        }
    }
    b as u32
}
