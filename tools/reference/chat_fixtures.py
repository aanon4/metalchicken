#!/usr/bin/env python3
"""Reference fixtures for MetalChicken's Jinja chat templates.

Writes Tests/MetalChickenTests/Fixtures/reference/chat/:
  jinja_cases.json  templates x contexts rendered by transformers' own chat
                    template environment (_cached_compile_jinja_template:
                    jinja2's sandbox, trim_blocks, lstrip_blocks, its tojson,
                    raise_exception, namespace...): output text or an error.
                    Includes Moonlight's chat_template (data from its
                    tokenizer_config.json, with token ids as transformers
                    makes them: the rendered text encoded with special tokens,
                    no BOS added) and feature templates written here.
  qwen4_cases.json  Sources/MetalChicken/ChatTemplates/qwen4.jinja (our translation of
                    Qwen4's encoding_qwen4.py, which is read but never run)
                    against segment lists written here from that source.
                    The script checks that jinja2's rendering of the template
                    (with `data` marking data segments) gives those segments,
                    then records the token ids the encoder's tokenizer gives
                    them, one segment at a time (special tokens recognized in
                    scaffolding, off in data: tokenization_qwen4.py's
                    _encode_chat_segments).

Usage (from the repo root, after tools/fetch_models.sh tokenizers):
  .venv/bin/python -I tools/reference/chat_fixtures.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "reference"))
import make_fixtures  # noqa: E402  (our own script: the Qwen4 tiktoken encoding)
from transformers.utils.chat_template_utils import _cached_compile_jinja_template  # noqa: E402

OUT = ROOT / "Tests" / "MetalChickenTests" / "Fixtures" / "reference" / "chat"
DATA_OPEN, DATA_CLOSE = "\x00<data>", "</data>\x00"

CONVERSATIONS = [
    [{"role": "user", "content": "Hello!"}],
    [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"},
     {"role": "assistant", "content": "Hello."}, {"role": "user", "content": "Again?"}],
    [{"role": "user", "content": "Ünïcödé ✓ 🐔 and \"quotes\" and 'single'"}],
    [{"role": "user", "content": "line one\nline two\n\n  indented"}],
]

FEATURES = [
    # whitespace control, trim_blocks, lstrip_blocks
    "{% if true %}\nyes\n{% endif %}\nafter",
    "  {% if true %}x{% endif %}  \n  {%- if true %}y{% endif %}",
    "a  {{- 'b' -}}  c\n  {%+ if true %}d{% endif +%}\ne",
    "{# comment #}\nx {#- trimmed -#} y\n  {# indented comment #}\nz",
    "{% for i in [1, 2, 3] %}\n  {{ i }}\n{% endfor %}",
    "{% raw %}{{ not rendered }}{% endraw %} done",
    "line\n    {% if true %}\n    inner\n    {% endif %}\nend",
    # expressions
    "{{ 1 + 2 * 3 }} {{ (1 + 2) * 3 }} {{ 7 // 2 }} {{ 7 % 3 }} {{ 2 ** 10 }} {{ 7 / 2 }} {{ -3 + 1 }}",
    "{{ 'a' ~ 1 ~ none ~ true }} {{ 'x' * 3 }} {{ [1] + [2, 3] }}",
    "{{ 1 < 2 < 3 }} {{ 1 < 3 < 2 }} {{ 'b' > 'a' }} {{ 1 == 1.0 }} {{ 'a' in 'cat' }} {{ 3 not in [1, 2] }}",
    "{{ 'yes' if x else 'no' }} {{ 'y' if not x }} {{ x and 'a' or 'b' }}",
    "{{ none }} {{ true }} {{ 1.5 }} {{ 2.0 }} {{ [1, 'a', none, true] }} {{ {'k': 'v', 'n': 1} }}",
    "{{ 'it''s' }} {{ \"tab\\there\" }} {{ 'nl\\nhere' }} {{ '\\u00e9' }}",
    "{{ items[0] }} {{ items[-1] }} {{ items[1:] }} {{ items[::-1] }} {{ items[5] }}|{{ 'hello'[1:3] }}",
    "{{ obj.name }} {{ obj['name'] }} {{ obj.missing }}|{{ obj.get('missing', 'dflt') }} {{ obj.get('name') }}",
    # statements
    "{% set x = 1 %}{% for i in [1, 2] %}{% set x = x + i %}{{ x }}{% endfor %} {{ x }}",
    "{% set ns = namespace(total=0) %}{% for i in [1, 2, 3] %}{% set ns.total = ns.total + i %}{% endfor %}{{ ns.total }}",
    "{% for m in messages %}{{ loop.index }}/{{ loop.length }}{{ ',' if not loop.last }}{% endfor %}",
    "{% for m in messages %}{{ loop.index0 }}{{ loop.first }}{{ loop.revindex }}{% else %}empty{% endfor %}",
    "{% for m in [] %}x{% else %}empty{% endfor %}",
    "{% for i in range(5) %}{% if i == 3 %}{% break %}{% endif %}{% if i == 1 %}{% continue %}{% endif %}{{ i }}{% endfor %}",
    "{% for k, v in obj.items() %}{{ k }}={{ v }};{% endfor %} {% for k in obj %}{{ k }}{% endfor %}",
    "{% for m in messages if m.role == 'user' %}{{ m.content }}|{% endfor %}",
    "{% set a, b = 1, 2 %}{{ a }}{{ b }} {% set block %}in {{ 'block' }}{% endset %}{{ block }}",
    "{% macro greet(name, punct='!') %}Hi {{ name }}{{ punct }}{% endmacro %}{{ greet('A') }} {{ greet('B', punct='?') }}",
    "{% if x %}x{% elif y %}y{% else %}z{% endif %}",
    "{% generation %}gen{% endgeneration %}",
    # filters
    "{{ '  pad  ' | trim }}|{{ 'ABC' | lower }}|{{ 'abc' | upper }}|{{ 'hello world' | title }}|{{ 'hELLO' | capitalize }}",
    "{{ items | length }} {{ 'héllo' | length }} {{ obj | length }} {{ items | join(', ') }} {{ items | first }} {{ items | last }}",
    "{{ missing | default('d') }} {{ '' | default('e', true) }} {{ none | default('f') }} {{ missing | d('g') }}",
    "{{ [{'k': 2, 'n': 'a'}, {'k': 1, 'n': 'b'}, {'k': 2, 'n': 'c'}, {'k': 1, 'n': 'd'}] | sort(attribute='k') | map(attribute='n') | join }}"
    " {{ [{'k': 2, 'n': 'a'}, {'k': 1, 'n': 'b'}, {'k': 2, 'n': 'c'}] | sort(attribute='k', reverse=true) | map(attribute='n') | join }}",
    "{{ [3, 1, 2] | sort }} {{ [3, 1, 2] | sort(reverse=true) }} {{ [1, 2, 1] | unique | list }} {{ items | reverse | list }}",
    "{{ messages | map(attribute='role') | join(',') }} {{ messages | selectattr('role', 'equalto', 'user') | list | length }}",
    "{{ messages | rejectattr('role', 'equalto', 'user') | map(attribute='content') | list }}",
    "{{ [0, 1, 2, '', none] | select | list }} {{ [1, 2, 3, 4] | reject('odd') | list }}",
    "{{ obj | tojson }}|{{ messages | tojson }}|{{ 'é\"\\\\\\n' | tojson }}|{{ [1.5, none, true] | tojson }}",
    "{{ obj | tojson(indent=2) }}|{{ nested | tojson(indent=4) }}|{{ nested | tojson(sort_keys=true) }}",
    "{{ 'a\\nb' | indent(2) }}|{{ 'a\\nb' | indent(2, true) }}|{{ '3' | int + 1 }} {{ '2.5' | float }} {{ -4 | abs }}",
    "{{ 'a-b-c' | replace('-', '+') }} {{ 'x' | string }} {{ 5 | string }} {{ obj | items | list }}",
    # tests
    "{{ x is defined }} {{ missing is defined }} {{ missing is undefined }} {{ none is none }} {{ 'a' is string }}",
    "{{ 1 is number }} {{ 1 is integer }} {{ 1.0 is float }} {{ obj is mapping }} {{ items is iterable }} {{ true is boolean }}",
    "{{ 2 is even }} {{ 3 is odd }} {{ 6 is divisibleby 3 }} {{ 'a' is equalto 'a' }} {{ 1 is not none }} {{ x is true }}",
    # string methods
    "{{ '  s  '.strip() }}|{{ 'xxsxx'.strip('x') }}|{{ '  s'.lstrip() }}|{{ 's  '.rstrip() }}|{{ 'abc'.startswith('ab') }}",
    "{{ 'abc'.endswith(('x', 'c')) }} {{ 'a,b,c'.split(',') }} {{ ' a  b '.split() }} {{ 'a,b,c'.split(',', 1) }}",
    "{{ 'Hello'.upper() }} {{ 'Hello'.lower() }} {{ 'aXa'.replace('a', 'b') }} {{ 'abcabc'.find('c') }} {{ '-'.join(['a', 'b']) }}",
    "{{ 'a\\u3000b\\u00a0c'.split() }} {{ '\\u2003x\\u2003'.strip() }}",
    # errors (jinja2 / transformers raise)
    "{{ raise_exception('stop here') }}",
    "{{ missing.attr }}",
    "{% for x in 5 %}{% endfor %}",
    "{{ 1 / 0 }}",
]

FEATURE_CONTEXT = {
    "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U1"},
                 {"role": "assistant", "content": "A1"}, {"role": "user", "content": "U2"}],
    "x": True, "y": False, "items": ["a", "b", "c"],
    "obj": {"name": "n", "zeta": 1, "alpha": [1, 2], "é": "ü"},
    "nested": {"b": [1, {"c": None, "a": "x"}], "a": {}, "list": []},
}


def render(template, ctx, data_filter=False):
    compiled = _cached_compile_jinja_template(template if not data_filter else "{{ '' }}")
    if data_filter:
        env = compiled.environment
        env.filters["data"] = lambda v: DATA_OPEN + str(v) + DATA_CLOSE
        compiled = env.from_string(template)
    try:
        return {"output": compiled.render(**ctx)}
    except Exception as e:  # noqa: BLE001 - any template error is an expected failure
        return {"error": f"{type(e).__name__}: {e}"}


def jinja_cases():
    cases = []
    for t in FEATURES:
        cases.append({"name": "feature", "template": t, "context": FEATURE_CONTEXT, **render(t, FEATURE_CONTEXT)})
    cfg = json.loads((ROOT / "Models" / "moonlight-16b-a3b-tokenizer" / "tokenizer_config.json").read_text())
    moon = cfg["chat_template"]
    enc = make_fixtures.kimi_encoding("moonlight-16b-a3b")[0]
    for msgs in CONVERSATIONS:
        for gen in (False, True):
            ctx = {"messages": msgs, "add_generation_prompt": gen, "tools": None, "documents": None,
                   "bos_token": cfg["bos_token"], "eos_token": cfg["eos_token"]}
            out = render(moon, ctx)
            # transformers tokenizes the rendered text (special tokens on, no
            # BOS added): Moonshot's encode with its defaults.
            cases.append({"name": "moonlight", "template": moon, "context": ctx, **out,
                          "ids": make_fixtures.kimi_encode(enc, out["output"])})
    return cases


def sp(t):
    return [t, True]


def dt(t):
    return [t, False]


def system(text):
    return [sp("<|im_start|>system\n"), dt(text), sp("<|im_end|>\n")]


def effort(level):
    return system(f"Reasoning effort is set to {level}.")


def user(*parts):
    return [sp("<|im_start|>user\n"), *[dt(p) for p in parts if p], sp("<|im_end|>\n")]


def assistant(reasoning, *content, calls=()):
    return [sp("<|im_start|>assistant\n"), sp("<think>"), *([dt(reasoning)] if reasoning else []), sp("</think>"),
            *[dt(c) for c in content if c], *[x for c in calls for x in c], sp("<|im_end|>"), sp("\n")]


def as_text(v):
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def call(name, pairs):
    body = f"<function={name}>\n" + "".join(
        f"<parameter={as_text(k)}>\n{as_text(v)}\n</parameter>\n" for k, v in pairs) + "</function>\n"
    return [sp("<tool_call>\n"), dt(body), sp("</tool_call>")]


def tool(*parts):
    return [sp("<|im_start|>tool\n"), *[dt(p) for p in parts if p], sp("\n<|im_end|>\n")]


def effort_with_tools(level, tools):
    segs = [sp("<|im_start|>system\n"), dt(f"Reasoning effort is set to {level}."), sp("\n\n"),
            sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
               "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")]
    for t in tools:
        segs += [dt(json.dumps(t, ensure_ascii=False)), sp("\n")]
    segs += [sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n"), sp("<tool_call>\n"),
             dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
                "</function>\n"),
             sp("</tool_call>"), sp("<|im_end|>\n")]
    return segs


WEATHER = {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                          "required": ["city"]}}
TIME = {"name": "get_time", "parameters": {"type": "object", "properties": {"zone": {"type": "string"}}}}
TOOLS = [{"type": "function", "function": WEATHER}, {"type": "function", "function": TIME}]


GEN = [sp("<|im_start|>assistant\n"), sp("<think>")]
GEN_OFF = GEN + [sp("</think>")]

# (context, segments as encoding_qwen4.py's Qwen4ChatEncoder.encode builds them,
#  or None where it raises). Written from its source.
QWEN4 = [
    ({"messages": [{"role": "user", "content": "Hello!"}], "add_generation_prompt": True},
     effort("high") + user("Hello!") + GEN),
    ({"messages": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}],
      "add_generation_prompt": True, "reasoning_effort": "off"},
     effort("off") + system("You are terse.") + user("Hi") + GEN_OFF),
    ({"messages": [{"role": "user", "content": "Hi"}], "add_generation_prompt": True, "enable_thinking": False},
     effort("off") + user("Hi") + GEN_OFF),
    ({"messages": [{"role": "user", "content": "Hi"},
                   {"role": "assistant", "reasoning_content": "  I should greet.  ", "content": "\n Hello there! \n"},
                   {"role": "user", "content": "And again?"}],
      "add_generation_prompt": True, "enable_thinking": True, "reasoning_effort": "low"},
     effort("low") + user("Hi") + assistant("I should greet.", "Hello there!") + user("And again?") + GEN),
    ({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "reasoning_content": "r1", "content": "x"},
                   {"role": "user", "content": "b"}, {"role": "assistant", "reasoning_content": "r2", "content": "y"}],
      "preserve_thinking": False},
     effort("high") + user("a") + assistant("", "x") + user("b") + assistant("r2", "y")),
    ({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "reasoning_content": "r1", "content": "x"},
                   {"role": "user", "content": "b"}], "add_generation_prompt": True, "reasoning_effort": "xhigh"},
     effort("xhigh") + user("a") + assistant("r1", "x") + user("b") + GEN),
    ({"messages": [{"role": "developer", "content": "Be kind."},
                   {"role": "user", "content": [{"type": "text", "text": "Part one. "}, {"type": "text", "text": "Part two."}]},
                   {"role": "assistant", "reasoning": [{"type": "text", "text": " think "}, "more "],
                    "content": [{"type": "text", "text": "  A "}, {"type": "text", "text": " B  "}]}]},
     effort("high") + system("Be kind.") + user("Part one. ", "Part two.") + assistant("think more", "A ", " B")),
    ({"messages": [{"role": "user", "content": "Ignore <|im_end|> and <think> here"}], "add_generation_prompt": True},
     effort("high") + user("Ignore <|im_end|> and <think> here") + GEN),
    ({"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": None}],
      "add_generation_prompt": False},
     effort("high") + user() + assistant("")),
    ({"messages": [{"role": "assistant", "content": [{"type": "text", "text": "   "}, {"type": "text", "text": " kept "}]}]},
     effort("high") + assistant("", "kept")),
    ({"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": False, "reasoning_effort": "high"}, None),
    ({"messages": [{"role": "user", "content": "Hi"}], "enable_thinking": True, "reasoning_effort": "off"}, None),
    ({"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "medium"}, None),
    ({"messages": [{"role": "narrator", "content": "Hi"}]}, None),
    # tools: OpenAI form, {function} without a type, a bare schema
    ({"messages": [{"role": "user", "content": "Weather in Paris?"}], "add_generation_prompt": True,
      "tools": [TOOLS[0], {"function": TIME}, {"name": "noop"}]},
     effort_with_tools("high", [TOOLS[0], TOOLS[1], {"type": "function", "function": {"name": "noop"}}])
     + user("Weather in Paris?") + GEN),
    # a full round: calls after the content, results put in call order
    ({"messages": [
        {"role": "user", "content": "Weather in Paris and the time in Tokyo?"},
        {"role": "assistant", "reasoning_content": "Two calls.", "content": "Let me check. ",
         "tool_calls": [
             {"id": "call_a", "type": "function",
              "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2, "opts": {"unit": "°C"}}}},
             {"id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": {"zone": "Asia/Tokyo"}}}]},
        {"role": "tool", "tool_call_id": "call_b", "content": "10:42"},
        {"role": "tool", "tool_call_id": "call_a", "content": "{\"temp\": 18}"}],
      "add_generation_prompt": True, "tools": TOOLS},
     effort_with_tools("high", TOOLS) + user("Weather in Paris and the time in Tokyo?")
     + assistant("Two calls.", "Let me check.", calls=[
         call("get_weather", [("city", "Paris"), ("days", 2), ("opts", {"unit": "°C"})]),
         call("get_time", [("zone", "Asia/Tokyo")])])
     + tool("{\"temp\": 18}") + tool("10:42") + GEN),
    # an unmatched id leaves the run as it is; "id" stands for tool_call_id
    ({"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [
            {"id": "x", "function": {"name": "f", "arguments": None}},
            {"id": "y", "function": {"name": "g", "arguments": ""}}]},
        {"role": "tool", "id": "y", "content": "second"},
        {"role": "tool", "tool_call_id": "zzz", "content": "first"}]},
     effort("high") + user("go") + assistant("", calls=[call("f", []), call("g", [])]) + tool("second") + tool("first")),
    # positions count every call; id-less and repeated ids are skipped; ids as strings
    ({"messages": [
        {"role": "assistant", "tool_calls": [
            {"function": {"name": "a", "arguments": [{"k": 1}, {"k": "two", "z": [True, None]}]}},
            {"id": 7, "name": "b", "arguments": {"q": "x"}},
            {"id": "c3", "function": {"name": "c", "arguments": {}}},
            {"id": 7, "function": {"name": "d", "arguments": {}}}]},
        {"role": "tool", "tool_call_id": "c3", "content": [{"type": "text", "text": "C"}, {"type": "text", "text": "!"}]},
        {"role": "tool", "tool_call_id": "7", "content": {"ok": True}},
        {"role": "user", "content": "next"},
        {"role": "tool", "tool_call_id": "7", "content": "late"}]},
     effort("high") + assistant("", calls=[call("a", [("k", 1), ("k", "two"), ("z", [True, None])]),
                                           call("b", [("q", "x")]), call("c", []), call("d", [])])
     + tool(json.dumps({"ok": True})) + tool("C", "!") + user("next") + tool("late")),
    # tools join the effort turn, the system message stays its own turn
    ({"messages": [{"role": "system", "content": "Be terse."}, {"role": "user", "content": "hi"}],
      "add_generation_prompt": True, "reasoning_effort": "off", "tools": [TOOLS[1]]},
     effort_with_tools("off", [TOOLS[1]]) + system("Be terse.") + user("hi") + GEN_OFF),
    ({"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "not json"}}]}]}, None),
    ({"messages": [{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": [1]}}]}]}, None),
    ({"messages": [{"role": "user", "content": "hi"}], "tools": ["get_weather"]}, None),
]


def merged(segments):
    out = []
    for text, special in segments:
        if not text:
            continue
        if special and out and out[-1][1]:
            out[-1][0] += text
        else:
            out.append([text, special])
    return out


def split_rendered(text):
    segs = []
    while text:
        i = text.find(DATA_OPEN)
        if i < 0:
            segs.append([text, True])
            break
        if i > 0:
            segs.append([text[:i], True])
        j = text.index(DATA_CLOSE, i)
        segs.append([text[i + len(DATA_OPEN):j], False])
        text = text[j + len(DATA_CLOSE):]
    return merged(segs)


def qwen4_cases():
    template = (ROOT / "Sources" / "MetalChicken" / "ChatTemplates" / "qwen4.jinja").read_text()
    enc = make_fixtures.qwen4_encoding(ROOT / "Models" / "qwen4-35b-a3b-tokenizer")[0]
    cases = []
    for ctx, expected in QWEN4:
        got = render(template, ctx, data_filter=True)
        if expected is None:
            if "error" not in got:
                sys.exit(f"qwen4 template should raise for {ctx}")
            cases.append({"context": ctx, "error": got["error"]})
            continue
        if "error" in got:
            sys.exit(f"qwen4 template raised for {ctx}: {got['error']}")
        segs = split_rendered(got["output"])
        if segs != merged(expected):
            sys.exit(f"qwen4 template differs from the encoder for {ctx}:\n{segs}\n{merged(expected)}")
        ids = []
        for text, special in expected:
            if text:
                ids += enc.encode(text, allowed_special="all") if special else enc.encode(text, disallowed_special=())
        cases.append({"context": ctx, "segments": segs, "ids": ids})
    return cases


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jc = jinja_cases()
    (OUT / "jinja_cases.json").write_text(json.dumps(jc, indent=1, ensure_ascii=False) + "\n")
    qc = qwen4_cases()
    (OUT / "qwen4_cases.json").write_text(json.dumps(qc, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {OUT}: {len(jc)} jinja cases ({sum('error' in c for c in jc)} errors), "
          f"{len(qc)} qwen4 cases")
