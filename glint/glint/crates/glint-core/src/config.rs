//! Text-model hyper-parameters for Muse Glimmer (read from HF config.json).

use serde_json::Value;

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub inter: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub sliding_window: usize,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub softcap: f32,
    /// per layer: true = sliding-window attention (with RoPE), false = global NoPE
    pub sliding: Vec<bool>,
    /// per layer RoPE theta, 0 = no positional embedding (NoPE)
    pub rope_theta: Vec<f32>,
    pub bos: u32,
    pub eos: Vec<u32>,
}

impl Config {
    pub fn from_hf(v: &Value) -> Result<Config, String> {
        let t = if v.get("text_config").is_some() { &v["text_config"] } else { v };
        let g = |k: &str| t[k].as_f64().ok_or(format!("missing {k}"));
        let gu = |k: &str| t[k].as_u64().map(|x| x as usize).ok_or(format!("missing {k}"));
        let layers = gu("num_hidden_layers")?;
        let sliding: Vec<bool> = t["layer_types"]
            .as_array()
            .ok_or("layer_types")?
            .iter()
            .map(|x| x.as_str() == Some("sliding_attention"))
            .collect();
        let rope_theta: Vec<f32> = t["layer_rope_theta"]
            .as_array()
            .ok_or("layer_rope_theta")?
            .iter()
            .map(|x| x.as_f64().unwrap_or(0.0) as f32)
            .collect();
        if sliding.len() != layers || rope_theta.len() != layers {
            return Err("layer arrays length mismatch".into());
        }
        let eos = match &v.get("eos_token_id").or(t.get("eos_token_id")) {
            Some(Value::Array(a)) => a.iter().map(|x| x.as_u64().unwrap() as u32).collect(),
            Some(x) => vec![x.as_u64().unwrap_or(200001) as u32],
            None => vec![200001],
        };
        Ok(Config {
            hidden: gu("hidden_size")?,
            inter: gu("intermediate_size")?,
            layers,
            heads: gu("num_attention_heads")?,
            kv_heads: gu("num_key_value_heads")?,
            head_dim: gu("head_dim")?,
            vocab: gu("vocab_size")?,
            sliding_window: gu("sliding_window")?,
            rms_eps: g("rms_norm_eps")? as f32,
            post_norm_eps: g("post_norm_eps")? as f32,
            qk_scale_factor: g("qk_scale_factor")? as f32,
            output_multiplier: g("output_multiplier")? as f32,
            softcap: g("final_logit_softcapping")? as f32,
            sliding,
            rope_theta,
            bos: t["bos_token_id"].as_u64().unwrap_or(200000) as u32,
            eos,
        })
    }

    pub fn to_json(&self) -> Value {
        serde_json::json!({
            "hidden_size": self.hidden, "intermediate_size": self.inter,
            "num_hidden_layers": self.layers, "num_attention_heads": self.heads,
            "num_key_value_heads": self.kv_heads, "head_dim": self.head_dim,
            "vocab_size": self.vocab, "sliding_window": self.sliding_window,
            "rms_norm_eps": self.rms_eps, "post_norm_eps": self.post_norm_eps,
            "qk_scale_factor": self.qk_scale_factor, "output_multiplier": self.output_multiplier,
            "final_logit_softcapping": self.softcap,
            "layer_types": self.sliding.iter().map(|s| if *s {"sliding_attention"} else {"full_attention"}).collect::<Vec<_>>(),
            "layer_rope_theta": self.rope_theta,
            "bos_token_id": self.bos, "eos_token_id": self.eos,
        })
    }
}
