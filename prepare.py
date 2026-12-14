# SPDX-License-Identifier: MIT
"""Build a relocation-safe index for the two pinned GGUF files."""
from pathlib import Path
import hashlib
import math
import struct
import zlib
from gguf_reader import GGUFReader, tokenizer

REV = "1add221a5ea6c047fcf1eaaf2d247939d7cf8849"
FILES = {
    "LFM3-VL-2B-QAD-Q4_0.gguf": "621c455376cb96a20891697deb9975c6fb47dd5ea98ed3ad1f3b7e8f24f0b1e6",
    "mmproj-LFM3-VL-2B-Q8_0.gguf": "c5c5b58d544a18da919172d2d0368090ea1a4a351b6feb7f8a326a264a5918ab",
}
out = Path("build")
ROPE_CONTEXT = 4096


def fetch():
    import subprocess
    Path("models").mkdir(exist_ok=True)
    for name, digest in FILES.items():
        path = Path("models") / name
        if path.exists():
            continue
        tmp = path.with_suffix(".part")
        url = f"https://huggingface.co/LiquidAI/LFM3-VL-2B-GGUF/resolve/{REV}/{name}"
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", tmp, url], check=True)
        with tmp.open("rb") as f:
            if sha(f) != digest:
                raise ValueError(f"Unexpected download for {name}")
        tmp.replace(path)


def sha(f):
    h = hashlib.sha256()
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
    return h.hexdigest()


def layers(g, base, vision):
    for i in range(14 if vision else 24):
        prefix = ("v." if vision else "") + f"blk.{i}."
        def w(name):
            return base + g.data_start + g.tensors[prefix + name + ".weight"].offset
        names = dict(pre="ln1" if vision else "attn_norm",
                     fn="ln2" if vision else "ffn_norm",
                     gate="ffn_gate", up="ffn_up", down="ffn_down")
        if not vision:
            names.update(post="post_attention_norm", fp="post_ffw_norm")
        if prefix + "attn_q.weight" in g.tensors:
            names.update(q="attn_q", k="attn_k", v="attn_v", qn="attn_q_norm",
                         kn="attn_k_norm", o="attn_out" if vision else "attn_output")
            if not vision:
                names.update(ag="attn_gate")
        elif vision:
            names.update(cin="conv2d_in_proj", conv="conv2d_spatial", o="conv2d_out_proj")
        else:
            names.update(cin="shortconv.in_proj", conv="shortconv.conv", o="shortconv.out_proj")
        fields = [f".{k}={w(v)}" for k, v in names.items()]
        if not vision and g.metadata["lfm3.attention.sliding_window_pattern"][i]:
            fields.append(".sliding=1")
        yield "    {" + ", ".join(fields) + "},\n"


def prepare():
    out.mkdir(exist_ok=True)
    header = [f"#define ROPE_CONTEXT {ROPE_CONTEXT}\n"]
    crc = 0
    with (out/"vlm.tmp").open("wb") as blob:
        for idx, (name, digest) in enumerate(FILES.items()):
            base = blob.tell()
            with (Path("models")/name).open("rb") as f:
                if sha(f) != digest:
                    raise ValueError(f"Expected official GGUF at revision {REV}: {name}")
                f.seek(0)
                g = GGUFReader(f)
                if not idx:
                    (out/"tokenizer.bin").write_bytes(tokenizer(g))
                label = "visual" if idx else "language"
                header.append(f"static const Layer {label}[] = {{\n")
                header.extend(layers(g, base, idx))
                header.append("};\n")
                for key, t in g.tensors.items():
                    if "blk." not in key:
                        header.append(f"#define {key.upper().replace('.', '_')} {base+g.data_start+t.offset}u\n")
                f.seek(0)
                for data in iter(lambda: f.read(1 << 20), b""):
                    crc = zlib.crc32(data, crc)
                    blob.write(data)
        header.append(f"#define MODEL_SIZE {blob.tell()}u\n#define MODEL_CRC {crc}u\n")
    with (out/"rope.bin").open("wb") as f:
        for count, pairs, base in ((ROPE_CONTEXT,64,1e6),(ROPE_CONTEXT,64,1e4),(32,16,1e6)):
            for p in range(count):
                for j in range(pairs):
                    a = p * base**(-j/pairs)
                    f.write(struct.pack("<ff", math.cos(a), math.sin(a)))
    (out/"vlm.tmp").replace(out/"vlm.bin")
    (out/"model.h").write_text("".join(header))


if __name__ == "__main__":
    import sys
    fetch() if sys.argv[1:] == ["fetch"] else prepare()
