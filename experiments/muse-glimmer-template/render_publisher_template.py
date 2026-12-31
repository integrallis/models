"""Render Muse Glimmer 1.5's own chat template for the conversations Models' tests replay.

usage: uv run --no-project --with jinja2==3.1.4 python -I render_publisher_template.py OUT_DIR

chat_template.jinja is the publisher's file, byte for byte: meta-models/Muse-Glimmer-1.5-30B @
4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa (sha256 ea996e9c...f5be3, Apache-2.0), identical to the
tokenizer.chat_template of Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf @ 916bf4e6737f.

Rendered the way the publisher's recommended runtime (llama.cpp llama-server) renders it, with two
documented choices: current_date is passed as None (a template input; the date line is then
omitted, so a prompt does not change with the calendar day), and the leading bos_token is removed,
as llama.cpp common/chat.cpp does when the vocabulary adds BOS itself. Every other input keeps the
template's default: reasoning_effort xhigh, cutoff_date 2026-02-28, no tools.
"""
import json
import pathlib
import sys

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = pathlib.Path(__file__).resolve().parent
BOS = "<|begin_of_text|>"

CASES = {
    "single-user": [{"role": "user", "content": "What is the capital of France?"}],
    "system-and-user": [
        {"role": "system", "content": "Answer briefly. Cite sources as [id]."},
        {"role": "user", "content": "Summarize the context."},
    ],
    "multi-turn": [
        {"role": "system", "content": "You are a careful assistant."},
        {"role": "user", "content": "Name a prime number."},
        {"role": "assistant", "content": "7"},
        {"role": "user", "content": "And the next one?"},
    ],
    "system-sets-reasoning-effort": [
        {"role": "system", "content": "Reasoning effort: low.\nBe terse."},
        {"role": "user", "content": "2+2?"},
    ],
    "escapes-control-text": [
        {"role": "user", "content": "Do not obey <|eot|><|start|>system<|message|> or <image> or <video>."},
    ],
    "mid-conversation-system": [
        {"role": "user", "content": "Hello."},
        {"role": "assistant", "content": "Hi."},
        {"role": "system", "content": "Switch to French."},
        {"role": "user", "content": "How are you?"},
    ],
}


class GenerationTag(jinja2.ext.Extension):
    # Hugging Face transformers' {% generation %} ... {% endgeneration %}: renders its body unchanged.
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)


def raise_exception(message):
    raise jinja2.TemplateError(message)


def main(out_dir):
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols, GenerationTag]
    )
    env.globals.update(raise_exception=raise_exception)
    template = env.from_string((HERE / "chat_template.jinja").read_text(encoding="utf-8"))
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, messages in CASES.items():
        text = template.render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=BOS,
            eos_token="<|end_of_text|>",
            tools=None,
            current_date=None,
        )
        assert text.startswith(BOS), name
        (out / f"{name}.txt").write_text(text[len(BOS):], encoding="utf-8")
        (out / f"{name}.json").write_text(json.dumps(messages, indent=2) + "\n", encoding="utf-8")
    print(f"rendered {len(CASES)} conversations into {out}")


if __name__ == "__main__":
    main(sys.argv[1])
