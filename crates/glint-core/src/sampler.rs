//! Sampling (temperature, top-k, top-p) with a small xorshift RNG.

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
        let s = if cfg.seed == 0 { 1 } else { cfg.seed };
        Sampler { cfg, state: s, idx: Vec::new() }
    }
    fn next_f32(&mut self) -> f32 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        ((self.state >> 40) as f32) / ((1u64 << 24) as f32)
    }
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.cfg.temperature <= 0.0 || self.cfg.top_k == 1 {
            return argmax(logits);
        }
        let k = self.cfg.top_k.clamp(1, logits.len());
        // partial selection of the top-k logits
        let mut idx = std::mem::take(&mut self.idx);
        idx.clear();
        idx.extend(0..logits.len() as u32);
        let kth = k - 1;
        idx.select_nth_unstable_by(kth, |a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap());
        let top: Vec<u32> = idx[..k].to_vec();
        let mut top = top;
        self.idx = idx;
        top.sort_unstable_by(|a, b| logits[*b as usize].partial_cmp(&logits[*a as usize]).unwrap());
        let t = self.cfg.temperature;
        let m = logits[top[0] as usize];
        let mut probs: Vec<f32> = top.iter().map(|&i| ((logits[i as usize] - m) / t).exp()).collect();
        let sum: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|p| *p /= sum);
        // top-p
        let mut cum = 0.0;
        let mut cut = probs.len();
        for (i, p) in probs.iter().enumerate() {
            cum += p;
            if cum >= self.cfg.top_p {
                cut = i + 1;
                break;
            }
        }
        let total: f32 = probs[..cut].iter().sum();
        let r = self.next_f32() * total;
        let mut acc = 0.0;
        for i in 0..cut {
            acc += probs[i];
            if r < acc {
                return top[i];
            }
        }
        top[cut - 1]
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
