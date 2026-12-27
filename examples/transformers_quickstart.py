"""Wrythm AI :: Alok-30B v2.0 Transformers Quickstart (4-Mode Reasoning Ladder)."""
import argparse
import re
import torch
from transformers import AutoModelForMultimodalLM, AutoTokenizer

MODEL_ID = "WrythmAI/Alok-30B"
EOS_IDS = [200001, 200008]


def split_channels(raw: str) -> tuple[str, str]:
    ms = re.search(r"to=self<\|message\|>(.*?)(?:<\|eom\|>|<\|eot\|>|<\|start\|>|$)", raw, re.S)
    mu = re.search(r"to=user<\|message\|>(.*?)(?:<\|eot\|>|<\|end_of_text\|>|$)", raw, re.S)
    return (ms.group(1).strip() if ms else ""), (mu.group(1).strip() if mu else raw.strip())


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Alok-30B v2.0 via Hugging Face Transformers.")
    ap.add_argument("--model", default=MODEL_ID)
    ap.add_argument("--effort", choices=["off", "low", "medium", "high"], default="high")
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument(
        "--prompt",
        default="Write an O(log n) Python LazySegmentTree supporting range_add(l, r, val) and range_max(l, r).",
    )
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForMultimodalLM.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map="auto", attn_implementation="sdpa"
    ).eval()

    p_str = tok.apply_chat_template(
        [{"role": "user", "content": args.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        reasoning_effort=args.effort,
    )
    inputs = tok(p_str, return_tensors="pt").to(model.device)
    pl = inputs["input_ids"].shape[1]

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=0.95,
            top_k=64,
            repetition_penalty=1.0,
            eos_token_id=EOS_IDS,
            pad_token_id=tok.pad_token_id,
        )
    thought, answer = split_channels(tok.decode(out[0, pl:], skip_special_tokens=False))
    if thought:
        print(f"=== REASONING ({args.effort}) ===\n{thought}\n")
    print(f"=== ANSWER ===\n{answer}")


if __name__ == "__main__":
    main()
