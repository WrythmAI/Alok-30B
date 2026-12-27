"""Wrythm AI :: Alok-30B v2.0 Multi-Turn Tool Calling Reference (AST-Safe)."""
import argparse
import ast
import json
import math
import operator
from openai import OpenAI

OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
    ast.Pow: operator.pow, ast.UAdd: operator.pos, ast.USub: operator.neg,
}
FUNCS = {k: getattr(math, k) for k in ("sqrt", "sin", "cos", "tan", "log", "exp", "factorial", "gcd")}
FUNCS["abs"] = abs
CONSTS = {"pi": math.pi, "e": math.e}

TOOLS = [{
    "type": "function",
    "function": {
        "name": "eval_numeric",
        "description": "Safely evaluate a mathematical expression (arithmetic, sqrt, gcd, factorial, trig).",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "e.g. sqrt(2025) + gcd(1071, 462)"}},
            "required": ["expression"],
        },
    },
}]


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in CONSTS:
        return CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
        return OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCS:
        return FUNCS[node.func.id](*(_eval_node(a) for a in node.args))
    raise ValueError(f"Unsupported expression element: {type(node).__name__}")


def safe_eval_numeric(expr: str) -> str:
    return str(_eval_node(ast.parse(expr, mode="eval").body))


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-turn tool calling with Alok-30B.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Alok-30B")
    ap.add_argument("--effort", choices=["off", "low", "medium", "high"], default="medium")
    ap.add_argument("--prompt", default="Use eval_numeric to compute sqrt(2025) + gcd(1071, 462) and explain the result.")
    args = ap.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="EMPTY")
    messages = [{"role": "user", "content": args.prompt}]
    for _ in range(4):
        resp = client.chat.completions.create(
            model=args.model,
            messages=messages,
            tools=TOOLS,
            temperature=1.0,
            top_p=0.95,
            max_tokens=2048,
            extra_body={"top_k": 64, "repeat_penalty": 1.0, "chat_template_kwargs": {"reasoning_effort": args.effort}},
        )
        msg = resp.choices[0].message
        messages.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            print(msg.content)
            return
        for tc in msg.tool_calls:
            fn_args = json.loads(tc.function.arguments)
            res = safe_eval_numeric(fn_args["expression"]) if tc.function.name == "eval_numeric" else "Unknown tool"
            print(f"[tool] {tc.function.name}({fn_args}) -> {res}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": res})


if __name__ == "__main__":
    main()
