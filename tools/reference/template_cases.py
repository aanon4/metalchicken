"""Chat-template cases for a real model: standard conversations rendered by
transformers' apply_chat_template, for DenseModelTests' template check.

    .venv/bin/python -I tools/reference/template_cases.py MODEL_DIR OUT.json

MODEL_DIR is a checkpoint or converted folder (its tokenizer files and
chat template are read; no model code). The date strftime_now gives is
fixed (NOW), as the Swift side renders with the same time. Cases the
template refuses are recorded with their error, not their text: ours must
refuse them too. Writes
    {"now": seconds, "cases": [{"name", "messages", "tools", "options",
                                "addGenerationPrompt", "text" | "error"}]}
"""
import datetime
import json
import sys
from pathlib import Path

import transformers.utils.chat_template_utils as ctu
from transformers import AutoTokenizer

NOW = datetime.datetime(2026, 12, 27, 12, 0, 0)


class FixedDate(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW


ctu.datetime = FixedDate   # strftime_now reads datetime.now()

WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string",
                   "enum": ["c", "f"]}}, "required": ["city"]}}}
CALL = {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}

CASES = [
    ("user", [{"role": "user", "content": "Hello!"}], None, {}),
    ("system", [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}], None, {}),
    ("turns", [{"role": "user", "content": "What is 2 + 2?"}, {"role": "assistant", "content": "4."},
               {"role": "user", "content": "And 3 + 3?"}], None, {}),
    ("tools", [{"role": "user", "content": "Weather in Paris?"}], [WEATHER], {}),
    ("call and result", [{"role": "user", "content": "Weather in Paris?"},
                         {"role": "assistant", "content": "", "tool_calls": [CALL]},
                         {"role": "tool", "tool_call_id": "call_1", "name": "get_weather", "content": "18 C, sunny"}],
     [WEATHER], {}),
    ("reasoning", [{"role": "user", "content": "Think: 17 * 3?"},
                   {"role": "assistant", "content": "51.", "reasoning_content": "17 * 3 = 51"},
                   {"role": "user", "content": "Now 17 * 4?"}], None, {}),
    ("effort high", [{"role": "user", "content": "Prove it."}], None, {"reasoning_effort": "high"}),
    ("effort bad", [{"role": "user", "content": "Prove it."}], None, {"reasoning_effort": "extreme"}),
    ("unicode", [{"role": "user", "content": "Café 日本語 🐔 \"quotes\" \\ back"}], None, {}),
    ("no prompt", [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."}], None,
     {"add_generation_prompt": False}),
]


def main(model_dir, out):
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=False)
    cases = []
    for name, messages, tools, options in CASES:
        opts = dict(options)
        add = opts.pop("add_generation_prompt", True)
        case = {"name": name, "messages": messages, "tools": tools, "options": opts, "addGenerationPrompt": add}
        try:
            case["text"] = tok.apply_chat_template(messages, tools=tools, tokenize=False,
                                                   add_generation_prompt=add, **opts)
        except Exception as e:   # the template refuses it (raise_exception, bad input)
            case["error"] = f"{type(e).__name__}: {e}"
        cases.append(case)
    Path(out).write_text(json.dumps({"now": NOW.timestamp(), "cases": cases}, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out}: {sum('text' in c for c in cases)} rendered, {sum('error' in c for c in cases)} refused")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
