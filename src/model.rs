use crate::gguf::GgufFile;
use std::error;

// for consistency and easy to use too
type Result<T> = std::result::Result<T, Box<dyn error::Error>>;

#[derive(Debug)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_freq_base: f32
}

impl ModelConfig {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let sarch = gguf.get_str("general.architecture")?;
        let arch = sarch.to_string();
        let n_layers = gguf.get_u32(&format!("{}.block_count", sarch))? as usize;
        let d_model = gguf.get_u32(&format!("{}.embedding_length", sarch))? as usize;
        let d_ff = gguf.get_u32(&format!("{}.feed_forward_length", sarch))? as usize;
        let n_heads = gguf.get_u32(&format!("{}.attention.head_count", sarch))? as usize;
        let n_kv_heads = gguf.get_u32(&format!("{}.attention.head_count_kv", sarch))
            .ok()
            .unwrap_or(n_heads as u32) as usize;
        let head_dim = gguf.get_u32(&format!("{}.attention.key_length", sarch))
            .ok()
            .unwrap_or((d_model / n_heads) as u32) as usize;
        let max_seq_len = gguf.get_u32(&format!("{}.context_length", sarch))? as usize;
        let tensor_weights = gguf.tensors.get("token_embd.weight").ok_or("missing token_embd.weight")?;
        let vocab_size = usize::try_from(tensor_weights.dims[1])?;
        let rms_norm_eps = gguf.get_f32(&format!("{}.attention.layer_norm_rms_epsilon", arch))?;
        let rope_freq_base = gguf.get_f32(&format!("{}.rope.freq_base", arch))
            .ok()
            .unwrap_or(10000.0_f32);
        Ok(Self {
            arch,
            n_layers,
            d_model,
            d_ff,
            n_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            vocab_size,
            rms_norm_eps,
            rope_freq_base
        })
    }
}
