import struct, sys, urllib.request
def fetch(url, n=12_000_000):
    req = urllib.request.Request(url, headers={"Range": f"bytes=0-{n-1}"})
    with urllib.request.urlopen(req, timeout=60) as r: return r.read()
def parse(b, want=("general.architecture","tokenizer.ggml.model","tokenizer.ggml.pre","general.file_type")):
    o=0
    def u32():
        nonlocal o; v=struct.unpack_from("<I",b,o)[0]; o+=4; return v
    def u64():
        nonlocal o; v=struct.unpack_from("<Q",b,o)[0]; o+=8; return v
    def s():
        nonlocal o; n=u64(); v=b[o:o+n].decode("utf-8","replace"); o+=n; return v
    sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    def val(t):
        nonlocal o
        if t==8: return s()
        if t==9:
            et=u32(); n=u64()
            if et==8:
                for _ in range(n): s()
            else: o+=sizes[et]*n
            return f"[array {n}]"
        fmt={0:"<B",1:"<b",2:"<H",3:"<h",4:"<I",5:"<i",6:"<f",7:"<?",10:"<Q",11:"<q",12:"<d"}[t]
        v=struct.unpack_from(fmt,b,o)[0]; o+=sizes[t]; return v
    assert b[:4]==b"GGUF"; o=4; ver=u32(); nt=u64(); nkv=u64(); out={}
    for _ in range(nkv):
        try:
            k=s(); t=u32(); v=val(t)
        except struct.error:
            out["(truncated)"]=True; break
        if k in want or k.endswith(".expert_count"): out[k]=v
    return out
for url in sys.argv[1:]:
    try: print(url.split("/resolve/")[0].split("huggingface.co/")[1], parse(fetch(url)))
    except Exception as e: print(url, "ERROR", type(e).__name__, e)
