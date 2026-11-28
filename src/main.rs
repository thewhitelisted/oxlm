mod gguf;
mod model;

fn main() {
    let model = gguf::open("models/smollm2-135m-f32.gguf").unwrap();

    println!("model tensor count: {}", model.tensor_count);
    println!("model metadata key-value count: {}", model.metadata_kv_count);
    println!("model metadata keys: {:#?}\n", model.metadata.keys());
    println!("model data offset: {}", model.data_offset);
    println!("token embed weight: {:?}", model.tensors.get("token_embd.weight"));
    println!("output weight: {:?}", model.tensors.get("output.weight"));
    let config = model::ModelConfig::from_gguf(&model).unwrap();

    println!("arch: {}", config.arch);
    println!("layers: {}", config.n_layers);
    println!("hidden: {}", config.d_model);
    println!("heads: {}", config.n_heads);
    println!("kv heads: {}", config.n_kv_heads);
    println!("head dim: {}", config.head_dim);
    println!("vocab size: {}", config.vocab_size);
    println!("eps: {}", config.rms_norm_eps);
    println!("RoPE base: {:.1}", config.rope_freq_base)
}
