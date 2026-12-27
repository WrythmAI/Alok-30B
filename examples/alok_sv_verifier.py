"""Wrythm AI :: Alok-SV Native Self-Verified Best-of-N Inference Reference."""
import argparse
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI


def extract_boxed(text: str) -> str:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return ""
    i, depth, out = idx + 7, 1, []
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        if depth > 0:
            out.append(text[i])
        i += 1
    return "".join(out).strip()


def generate_candidate(client: OpenAI, model: str, prompt: str, seed: int, max_tokens: int) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=1.0,
        top_p=0.95,
        max_tokens=max_tokens,
        seed=seed,
        extra_body={"top_k": 64, "repeat_penalty": 1.0, "chat_template_kwargs": {"reasoning_effort": "high"}},
    )
    return (resp.choices[0].message.content or "").strip()


def critique_candidate(client: OpenAI, model: str, prompt: str, candidate: str) -> bool:
    audit = (
        "Audit the following candidate solution for strict correctness, edge cases, and constraint compliance.\n\n"
        f"TASK:\n{prompt}\n\nCANDIDATE:\n{candidate[:3000]}\n\n"
        "Conclude strictly with `VERDICT: PASS` or `VERDICT: FAIL`."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": audit}],
        temperature=0.0,
        max_tokens=384,
        extra_body={"chat_template_kwargs": {"reasoning_effort": "low"}},
    )
    m = re.findall(r"VERDICT:\s*(PASS|FAIL)", (resp.choices[0].message.content or "").upper())
    return bool(m and m[-1] == "PASS")


def main() -> None:
    ap = argparse.ArgumentParser(description="Alok-SV Self-Verified Best-of-N Inference.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="Alok-30B")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--prompt", required=True)
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    with ThreadPoolExecutor(max_workers=args.n) as ex:
        cands = list(ex.map(lambda k: generate_candidate(client, args.model, args.prompt, 1000 + k * 97, args.max_tokens), range(args.n)))

    boxed = [extract_boxed(c) for c in cands]
    non_empty = [b for b in boxed if b]
    if non_empty:
        win_ans, votes = Counter(non_empty).most_common(1)[0]
        print(f"[Alok-SV] Consensus winner ({votes}/{args.n} votes): \\boxed{{{win_ans}}}\n")
        print(cands[boxed.index(win_ans)])
        return

    with ThreadPoolExecutor(max_workers=args.n) as ex:
        verdicts = list(ex.map(lambda c: critique_candidate(client, args.model, args.prompt, c), cands))
    win_idx = verdicts.index(True) if True in verdicts else 0
    print(f"[Alok-SV] Critic verdicts={verdicts} -> branch #{win_idx}\n")
    print(cands[win_idx])


if __name__ == "__main__":
    main()
