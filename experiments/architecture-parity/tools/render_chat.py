"""Render one user turn with the artifact's own GGUF chat template, outside Models.

usage: uv run --with jinja2==3.1.4 render_chat.py MODEL.gguf QUESTION.txt OUT.txt
Writes nothing and exits 3 when the GGUF carries no tokenizer.chat_template.
"""
import datetime, struct, sys
import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

def metadata(path, keys):
    out = {}
    with open(path, "rb") as f:
        def rd(n): return f.read(n)
        def u32(): return struct.unpack("<I", rd(4))[0]
        def u64(): return struct.unpack("<Q", rd(8))[0]
        def s(): return rd(u64()).decode("utf-8")
        sizes = {0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
        fmts = {0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}
        def val(t):
            if t == 8: return s()
            if t == 9:
                et = u32(); n = u64()
                if et == 8: return [s() for _ in range(n)]
                f.seek(sizes[et] * n, 1); return None
            return struct.unpack(fmts[t], rd(sizes[t]))[0]
        assert rd(4) == b"GGUF"; u32(); u64(); nkv = u64()
        for _ in range(nkv):
            k = s(); t = u32(); v = val(t)
            if k in keys: out[k] = v
    return out

model, question, output = sys.argv[1:4]
meta = metadata(model, {"tokenizer.chat_template", "tokenizer.ggml.tokens",
                        "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"})
template = meta.get("tokenizer.chat_template")
if not template:
    sys.exit(3)
tokens = meta.get("tokenizer.ggml.tokens") or []
def tok(key):
    i = meta.get(key)
    return tokens[i] if i is not None and i < len(tokens) else ""
def raise_exception(message): raise jinja2.TemplateError(message)

class GenerationTag(jinja2.ext.Extension):
    # Hugging Face transformers' {% generation %} ... {% endgeneration %}: marks assistant spans
    # for masking and renders its body unchanged.
    tags = {"generation"}
    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.Scope(body, lineno=lineno)

env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                    extensions=[jinja2.ext.loopcontrols, GenerationTag])
env.globals.update(raise_exception=raise_exception,
                   strftime_now=lambda fmt: datetime.date(2026, 11, 30).strftime(fmt))
text = env.from_string(template).render(
    messages=[{"role": "user", "content": open(question, encoding="utf-8").read().strip()}],
    add_generation_prompt=True, bos_token=tok("tokenizer.ggml.bos_token_id"),
    eos_token=tok("tokenizer.ggml.eos_token_id"), tools=None)
open(output, "w", encoding="utf-8").write(text)
