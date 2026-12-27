"""Wrythm AI :: Alok-30B v2.0 OpenAI-Compatible Streaming Client (vLLM / SGLang / llama.cpp)."""
import argparse
from openai import OpenAI


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream responses from Alok-30B with 4-mode reasoning.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="Alok-30B")
    ap.add_argument("--effort", choices=["off", "low", "medium", "high"], default="high")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--prompt", default="Prove concisely why p^2 - 1 is divisible by 24 for every prime p > 3.")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    stream = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": args.prompt}],
        stream=True,
        temperature=1.0,
        top_p=0.95,
        max_tokens=args.max_tokens,
        extra_body={"top_k": 64, "repeat_penalty": 1.0, "chat_template_kwargs": {"reasoning_effort": args.effort}},
    )
    in_thought = False
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = chunk.choices[0].delta
        rc = getattr(delta, "reasoning_content", None)
        if rc:
            if not in_thought:
                print(f"[thinking:{args.effort}] ", end="", flush=True)
                in_thought = True
            print(rc, end="", flush=True)
        if delta.content:
            if in_thought:
                print("\n\n[answer]\n", end="", flush=True)
                in_thought = False
            print(delta.content, end="", flush=True)
    print()


if __name__ == "__main__":
    main()
