from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import argparse
from pathlib import Path
import json

# const for continuity
PROMPT = "The capital of France is"
GREEDY_PROMPTS = [
    "The lighthouse keeper knew the foghorn had been decommissioned for ten years, yet at midnight it sounded three times.",
    "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n\t# Merge all overlapping (start, end) intervals and return them sorted.",
    "A train leaves Station A at 9:00 AM traveling at 60 km/h. A second train leaves Station A on the same track at 10:30 AM traveling at 90 km/h. Solve step by step: at what time does the second train catch up to the first?"
]

# helper function that creates hooks
def make_hook(name, activations):
    def hook(module, args, output):
        if isinstance(output, tuple):
            tensor = output[0]
        else:
            tensor = output
        activations[name] = tensor[0].detach().cpu().contiguous()
    return hook

def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, default="models/smollm2-135m-hf")
    parser.add_argument("--out-dir", type=Path, default=Path("./oracle_dumps"))

    args = parser.parse_args()

    # load models on float32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32, attn_implementation="eager")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model.eval()

    print(f"Loaded {args.model} with dtype={next(model.parameters()).dtype}")

    # tokenize the prompt
    tokenized_prompt = tokenizer(PROMPT, return_tensors="pt")

    # define activations and handles
    activations = {}
    handles = []
    handles.append(model.model.embed_tokens.register_forward_hook(make_hook("embd", activations)))
    for i, layer in enumerate(model.model.layers):
        handles.append(layer.input_layernorm.register_forward_hook(make_hook(f"blk.{i}.attn_norm", activations)))
        handles.append(layer.self_attn.v_proj.register_forward_hook(make_hook(f"blk.{i}.v", activations)))
        handles.append(layer.self_attn.register_forward_hook(make_hook(f"blk.{i}.attn_out", activations)))
        handles.append(layer.post_attention_layernorm.register_forward_hook(make_hook(f"blk.{i}.ffn_norm", activations)))
        handles.append(layer.mlp.register_forward_hook(make_hook(f"blk.{i}.ffn_out", activations)))
        handles.append(layer.register_forward_hook(make_hook(f"blk.{i}.out", activations)))
    handles.append(model.model.norm.register_forward_hook(make_hook("output_norm", activations)))

    with torch.no_grad():
        outputs = model(input_ids=tokenized_prompt["input_ids"], use_cache=False)
    for handle in handles:
        handle.remove()
    activations["logits"] = outputs.logits[0].detach().cpu().contiguous()

    # create output dir
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tensors_meta = {}

    # for each tensor, create a bin file and a record
    for name, tensor in activations.items():
        filename = f"{name}.bin"
        tensor.numpy().astype("<f4").tofile(args.out_dir / filename)
        tensors_meta[name] = {"file": filename, "shape": list(tensor.shape)}

    print(f"Wrote {len(activations.keys())} tensors to {args.out_dir}")

    # write to manifest
    manifest = {
        "prompt": PROMPT,
        "input_ids": tokenized_prompt["input_ids"][0].tolist(),
        "tensors": tensors_meta
    }
    with open(args.out_dir / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote manifest to {args.out_dir / 'manifest.json'}")

    # run on greedy prompts as well
    greedy_results = []
    with torch.no_grad():
        for prompt in GREEDY_PROMPTS:
            tokenized = tokenizer(prompt, return_tensors="pt")
            prompt_ids = tokenized["input_ids"][0].tolist()
            ids = list(prompt_ids)

            # generate 32 greedy tokens via manual loop 
            # (i could use generate but it's more one-to-one with the rust impl)
            for i in range(32):
                tensor = torch.tensor([ids], dtype=torch.long)
                out = model(input_ids=tensor, use_cache=False)
                last_logit = out.logits[0, -1]
                next_token = last_logit.argmax().item()
                ids.append(next_token)

            # append result to list
            generated_ids = ids[len(prompt_ids):]
            result = {
                "prompt": prompt,
                "prompt_ids": prompt_ids,
                "generated_ids": generated_ids,
                "full_ids": ids
            }
            greedy_results.append(result)
            print(f"Prompt: \n{tokenizer.decode(ids)}")

    with open(args.out_dir / "greedy.json", "w") as f:
        json.dump(greedy_results, f, indent=2)

if __name__ == "__main__":
    main()