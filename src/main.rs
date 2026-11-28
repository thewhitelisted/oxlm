mod gguf;

fn main() {
    let model = gguf::open("models/smollm2-135m-f32.gguf").unwrap();

    println!("model tensor count: {}", model.tensor_count);
    println!("model metadata key-value count: {}", model.metadata_kv_count);
    println!("model metadata keys: {:#?}\n", model.metadata.keys());
    println!("model data offset: {}", model.data_offset);
    println!("token embed weight: {:?}", model.tensors.get("token_embd.weight"));
    println!("output weight: {:?}", model.tensors.get("output.weight"));
}
