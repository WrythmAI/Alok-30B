"""Wrythm AI :: Alok-30B v2.0 Interactive CLI Chat with Live 4-Mode & Reasoning Toggle."""
import argparse
from openai import OpenAI


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive terminal chat for Alok-30B.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="Alok-30B")
    ap.add_argument("--effort", choices=["off", "low", "medium", "high"], default="medium")
    ap.add_argument("--show-thinking", action="store_true")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    effort, show_th, history = args.effort, args.show_thinking, []
    print(f"Alok-30B CLI ({args.base_url}) | mode={effort} | show_thinking={show_th}")
    print("Commands: /mode off|low|medium|high, /think, /clear, /quit\n")

    while True:
        try:
            text = input(f"[{effort}] you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/clear":
            history.clear()
            print("Cleared.\n")
            continue
        if text == "/think":
            show_th = not show_th
            print(f"show_thinking -> {show_th}\n")
            continue
        if text.startswith("/mode "):
            m = text.split(maxsplit=1)[1].strip()
            if m in ("off", "low", "medium", "high"):
                effort = m
                print(f"Mode -> {effort}\n")
            else:
                print("Valid modes: off | low | medium | high\n")
            continue

        history.append({"role": "user", "content": text})
        stream = client.chat.completions.create(
            model=args.model,
            messages=history,
            stream=True,
            temperature=1.0,
            top_p=0.95,
            max_tokens=4096,
            extra_body={"top_k": 64, "repeat_penalty": 1.0, "chat_template_kwargs": {"reasoning_effort": effort}},
        )
        ans, in_th, printed_ans = [], False, False
        for chunk in stream:
            if not chunk.choices:
                continue
            d = chunk.choices[0].delta
            rc = getattr(d, "reasoning_content", None)
            if rc and show_th:
                if not in_th:
                    print("[thinking] ", end="", flush=True)
                    in_th = True
                print(rc, end="", flush=True)
            if d.content:
                if not printed_ans:
                    print(("\n\nalok> " if in_th else "alok> "), end="", flush=True)
                    printed_ans = True
                ans.append(d.content)
                print(d.content, end="", flush=True)
        print("\n")
        history.append({"role": "assistant", "content": "".join(ans)})


if __name__ == "__main__":
    main()
