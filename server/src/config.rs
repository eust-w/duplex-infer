//! What a model is like, from its config.json.
use std::path::Path;

use serde::Deserialize;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}: {1}")]
    Io(String, std::io::Error),
    #[error("config.json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("weights: {0}")]
    Weights(#[from] safetensors::SafeTensorError),
    #[error("{0} is not supported yet")]
    Unsupported(String),
    #[error("the checkpoint has no tensor {0}")]
    Missing(String),
    #[error("{name} has {found} numbers, and not {expected}")]
    Shape { name: String, found: usize, expected: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Qwen2,
    Qwen3,
    Llama,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Rope {
    Default,
    Linear { factor: f32 },
    Llama3 { factor: f32, low: f32, high: f32, original: f32 },
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub family: Family,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f64,
    pub rope_theta: f32,
    pub rope: Rope,
    pub max_position: usize,
    pub tie_embeddings: bool,
}

#[derive(Deserialize)]
struct Stored {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: Option<usize>,
    head_dim: Option<usize>,
    rms_norm_eps: f64,
    rope_theta: Option<f32>,
    #[serde(alias = "rope_scaling")]
    rope_parameters: Option<StoredRope>,
    max_position_embeddings: usize,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    use_sliding_window: bool,
    quantization_config: Option<serde_json::Value>,
}

#[derive(Deserialize, Default)]
struct StoredRope {
    #[serde(alias = "type")]
    rope_type: Option<String>,
    rope_theta: Option<f32>,
    factor: Option<f32>,
    low_freq_factor: Option<f32>,
    high_freq_factor: Option<f32>,
    original_max_position_embeddings: Option<f32>,
    partial_rotary_factor: Option<f32>,
}

impl ModelConfig {
    pub fn read(dir: &Path) -> Result<Self, Error> {
        let path = dir.join("config.json");
        let text = std::fs::read_to_string(&path).map_err(|e| Error::Io(path.display().to_string(), e))?;
        Self::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Self, Error> {
        let c: Stored = serde_json::from_str(text)?;
        let family = match c.model_type.as_str() {
            "qwen2" => Family::Qwen2,
            "qwen3" => Family::Qwen3,
            "llama" => Family::Llama,
            other => return Err(Error::Unsupported(format!("model_type {other:?}"))),
        };
        if c.use_sliding_window {
            return Err(Error::Unsupported("sliding window attention".into()));
        }
        if c.quantization_config.is_some() {
            return Err(Error::Unsupported("a quantized checkpoint".into()));
        }
        let r = c.rope_parameters.unwrap_or_default();
        if r.partial_rotary_factor.is_some_and(|f| f != 1.0) {
            return Err(Error::Unsupported("rotation of a part of each head".into()));
        }
        let need = |x: Option<f32>, name| x.ok_or_else(|| Error::Unsupported(format!("rope scaling without {name}")));
        let rope = match r.rope_type.as_deref().unwrap_or("default") {
            "default" => Rope::Default,
            "linear" => Rope::Linear { factor: need(r.factor, "factor")? },
            "llama3" => Rope::Llama3 {
                factor: need(r.factor, "factor")?,
                low: need(r.low_freq_factor, "low_freq_factor")?,
                high: need(r.high_freq_factor, "high_freq_factor")?,
                original: need(r.original_max_position_embeddings, "original_max_position_embeddings")?,
            },
            other => return Err(Error::Unsupported(format!("rope scaling {other:?}"))),
        };
        Ok(Self {
            family,
            vocab_size: c.vocab_size,
            hidden_size: c.hidden_size,
            intermediate_size: c.intermediate_size,
            layers: c.num_hidden_layers,
            heads: c.num_attention_heads,
            kv_heads: c.num_key_value_heads.unwrap_or(c.num_attention_heads),
            head_dim: c.head_dim.unwrap_or(c.hidden_size / c.num_attention_heads),
            rms_eps: c.rms_norm_eps,
            rope_theta: c.rope_theta.or(r.rope_theta).unwrap_or(10000.0),
            rope,
            max_position: c.max_position_embeddings,
            tie_embeddings: c.tie_word_embeddings,
        })
    }

    /// How fast each pair of a head's dimensions turns. In single precision, as in the programs models are trained with.
    pub fn frequencies(&self) -> Vec<f32> {
        let turn = |i: usize| 1.0 / self.rope_theta.powf((2 * i) as f32 / self.head_dim as f32);
        let scale = |inv: f32| match self.rope {
            Rope::Default => inv,
            Rope::Linear { factor } => inv / factor,
            Rope::Llama3 { factor, low, high, original } => {
                let wave = 2.0 * std::f32::consts::PI / inv;
                let blend = ((original / wave - low) / (high - low)).clamp(0.0, 1.0);
                inv * (blend + (1.0 - blend) / factor)
            }
        };
        (0..self.head_dim / 2).map(turn).map(scale).collect()
    }
}
