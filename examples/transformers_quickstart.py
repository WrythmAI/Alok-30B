"""Alok-30B Unified 4-Mode Reasoning Dial Quickstart (Hugging Face transformers)."""
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForMultimodalLM

MODEL_ID = "WrythmAI/Alok-30B"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Alok-30B with configurable reasoning_effort.")
    parser.add_argument("--effort", choices=["off", "low", "medium", "high"], default="low")
    parser.add_argument(
        "--prompt",
        default="Implement an O(log n) Lazy Segment Tree in Python supporting range_add and range_max.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    )
    messages = [{"role": "user", "content": args.prompt}]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, reasoning_effort=args.effort
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=args.max_new_tokens, temperature=0.6, top_p=0.95)
    print(tokenizer.decode(outputs[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
