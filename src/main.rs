mod gguf;

fn main() {
    let model = gguf::open("models/smollm2-135m-f32.gguf").unwrap();
    println!("{}", model.version);
}
