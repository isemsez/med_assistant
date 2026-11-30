"""Build the chat model file from Ollama's MedGemma 1.5 4B download: one
pass, three changes, no third-party package.

The file the app ships (engine/models/medgemma1.5-4b-q4km-text-only.gguf) is
made from the pinned download (deploy/internal/chat-model-pin.txt) by:

  1. dropping the vision tower - every tensor named v.* or mm.*: the pinned
     llama.cpp refuses a file whose tensors are not all the language model's;
  2. adding one metadata key the engine requires (layer_norm_rms_epsilon);
  3. renaming two word-list entries back to <think> and </think>: the library
     replaced them with the stock "unused" names, while the app's templates,
     every regression row and the example chats were made with <think>/</think>.

Nothing else is touched: metadata order, tensor order, tensor bytes and the
alignment padding are reproduced as they are. The caller checks the result's
sha256 against the pin, so a changed download or a changed writer can never
ship silently.

    python -I deploy/internal/scripts/make_chat_model.py --src <download.gguf> --out <model.gguf>

Standard library only; runs on the embedded runtime (python\\python.exe -I).
"""

import argparse
import os
import struct
import sys
from pathlib import Path

DROP_PREFIXES = ("v.", "mm.")
ADD_KEY = "gemma3.attention.layer_norm_rms_epsilon"
ADD_VALUE = 1e-6
TOKENS_KEY = "tokenizer.ggml.tokens"
RENAME_TOKENS = {100: "<think>", 101: "</think>"}

GGUF_VERSION = 3
(UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY,
 UINT64, INT64, DOUBLE) = range(13)
_SCALAR = {UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h",
           UINT32: "<I", INT32: "<i", FLOAT32: "<f", UINT64: "<Q",
           INT64: "<q", DOUBLE: "<d"}
# ggml tensor types: elements per block, bytes per block (a tensor's size on
# disk is nelements / block * bytes)
GGML_TYPES = {
    0: (1, 4),     # F32
    1: (1, 2),     # F16
    2: (32, 18),   # Q4_0
    3: (32, 20),   # Q4_1
    6: (32, 22),   # Q5_0
    7: (32, 24),   # Q5_1
    8: (32, 34),   # Q8_0
    9: (32, 36),   # Q8_1
    10: (256, 84),   # Q2_K
    11: (256, 110),  # Q3_K
    12: (256, 144),  # Q4_K
    13: (256, 176),  # Q5_K
    14: (256, 210),  # Q6_K
    15: (256, 292),  # Q8_K
    16: (256, 66),   # IQ2_XXS
    17: (256, 74),   # IQ2_XS
    18: (256, 98),   # IQ3_XXS
    19: (256, 50),   # IQ1_S
    20: (32, 18),    # IQ4_NL
    21: (256, 110),  # IQ3_S
    22: (256, 82),   # IQ2_S
    23: (256, 136),  # IQ4_XS
    24: (1, 1),      # I8
    25: (1, 2),      # I16
    26: (1, 4),      # I32
    27: (1, 8),      # I64
    28: (1, 8),      # F64
    29: (256, 56),   # IQ1_M
    30: (1, 2),      # BF16
}
CHUNK = 16 << 20


def _align_up(n, alignment):
    return (n + alignment - 1) // alignment * alignment


class _Reader:
    """Sequential little-endian reader that tracks its position."""

    def __init__(self, f):
        self.f = f
        self.pos = 0

    def take(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise EOFError
        self.pos += n
        return b

    def unpack(self, fmt):
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))

    def string(self):
        (n,) = self.unpack("<Q")
        return self.take(n).decode("utf-8")

    def value(self, vtype):
        if vtype in _SCALAR:
            return self.unpack(_SCALAR[vtype])[0]
        if vtype == BOOL:
            return self.take(1) != b"\x00"
        if vtype == STRING:
            return self.string()
        if vtype == ARRAY:
            item_type, n = self.unpack("<IQ")
            return (item_type, [self.value(item_type) for _ in range(n)])
        raise ValueError(f"unsupported metadata value type {vtype}")


def _write_value(out, vtype, value):
    if vtype == STRING:
        b = value.encode("utf-8")
        out.write(struct.pack("<Q", len(b)))
        out.write(b)
    elif vtype == BOOL:
        out.write(b"\x01" if value else b"\x00")
    else:
        out.write(struct.pack(_SCALAR[vtype], value))


def _write_kv(out, key, vtype, value):
    _write_value(out, STRING, key)
    out.write(struct.pack("<I", vtype))
    if vtype == ARRAY:
        item_type, items = value
        out.write(struct.pack("<IQ", item_type, len(items)))
        for item in items:
            _write_value(out, item_type, item)
    else:
        _write_value(out, vtype, value)


def nbytes(dims, gtype):
    if gtype not in GGML_TYPES:
        raise SystemExit(f"unknown tensor type {gtype}: extend GGML_TYPES")
    block, size = GGML_TYPES[gtype]
    n = 1
    for d in dims:
        n *= d
    if n % block:
        raise SystemExit(f"tensor of type {gtype} with {n} elements: not a "
                         f"whole number of {block}-element blocks")
    return n // block * size


class Tensor:
    def __init__(self, name, dims, gtype, offset):
        self.name, self.dims, self.gtype, self.offset = name, dims, gtype, offset
        self.size = nbytes(dims, gtype)


def read_header(f):
    """(kvs, tensors, alignment, data_start) of a GGUF v3 file: kvs as
    [(key, vtype, value)], tensors as [Tensor] in file order."""
    r = _Reader(f)
    if r.take(4) != b"GGUF":
        raise SystemExit("not a GGUF file")
    version, n_tensors, n_kv = r.unpack("<IQQ")
    if version != GGUF_VERSION:
        raise SystemExit(f"GGUF version {version}: only version 3 is supported")
    kvs = []
    for _ in range(n_kv):
        key = r.string()
        (vtype,) = r.unpack("<I")
        kvs.append((key, vtype, r.value(vtype)))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        (n_dims,) = r.unpack("<I")
        dims = list(r.unpack("<" + "Q" * n_dims)) if n_dims else []
        gtype, offset = r.unpack("<IQ")
        tensors.append(Tensor(name, dims, gtype, offset))
    alignment = next((v for k, _, v in kvs if k == "general.alignment"), 32)
    return kvs, tensors, alignment, _align_up(r.pos, alignment)


def _check_layout(tensors, alignment):
    """The offsets must follow the file's own packing rule; this is also
    what proves the size table right for every tensor of this file."""
    running = 0
    for t in tensors:
        if t.offset != running:
            raise SystemExit(f"tensor {t.name}: offset {t.offset} where the "
                             f"packing rule puts {running}")
        running = _align_up(t.offset + t.size, alignment)


def _patched_kvs(kvs):
    """Metadata as written out: the architecture first and the rest in file
    order, the two word-list entries renamed, the required key appended."""
    arch = next((v for k, _, v in kvs if k == "general.architecture"), None)
    if arch is None:
        raise SystemExit("general.architecture missing")
    out = []
    renamed = []
    added = 0
    for key, vtype, value in kvs:
        if key == "general.architecture":
            continue
        if key == TOKENS_KEY:
            item_type, items = value
            for i, name in RENAME_TOKENS.items():
                if i >= len(items):
                    raise SystemExit(f"{TOKENS_KEY} has no entry {i}")
                if items[i] != name:
                    renamed.append((i, items[i], name))
                    items[i] = name
            value = (item_type, items)
        out.append((key, vtype, value))
        # compared as the 32 bits stored on disk: a float32 read back is not
        # == to the decimal it was written from
        if key == ADD_KEY and struct.pack("<f", value) != struct.pack("<f", ADD_VALUE):
            raise SystemExit(f"{ADD_KEY} is {value!r}, expected {ADD_VALUE!r}")
    if ADD_KEY not in [k for k, _, _ in out]:
        out.append((ADD_KEY, FLOAT32, ADD_VALUE))
        added = 1
    return [("general.architecture", STRING, arch)] + out, renamed, added


def make(src, out):
    """Write `out` from the GGUF `src`; returns a short report dict."""
    src, out = Path(src), Path(out)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with open(src, "rb") as f:
            kvs, tensors, alignment, data_start = read_header(f)
            _check_layout(tensors, alignment)
            kept = [t for t in tensors if not t.name.startswith(DROP_PREFIXES)]
            kvs_out, renamed, added = _patched_kvs(kvs)
            with open(tmp, "wb") as g:
                g.write(b"GGUF" + struct.pack("<IQQ", GGUF_VERSION, len(kept),
                                              len(kvs_out)))
                for kv in kvs_out:
                    _write_kv(g, *kv)
                running = 0
                for t in kept:
                    _write_value(g, STRING, t.name)
                    g.write(struct.pack("<I", len(t.dims)))
                    g.write(struct.pack("<" + "Q" * len(t.dims), *t.dims))
                    g.write(struct.pack("<IQ", t.gtype, running))
                    running = _align_up(running + t.size, alignment)
                g.write(b"\x00" * (_align_up(g.tell(), alignment) - g.tell()))
                for t in kept:
                    f.seek(data_start + t.offset)
                    left = t.size
                    while left:
                        chunk = f.read(min(CHUNK, left))
                        if not chunk:
                            raise EOFError
                        g.write(chunk)
                        left -= len(chunk)
                    g.write(b"\x00" * (_align_up(g.tell(), alignment) - g.tell()))
        os.replace(tmp, out)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"dropped": len(tensors) - len(kept), "kept": len(kept),
            "renamed": renamed, "added": added, "bytes": out.stat().st_size}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", required=True, help="the downloaded GGUF")
    ap.add_argument("--out", required=True, help="the text-only model to write")
    args = ap.parse_args(argv)
    r = make(args.src, args.out)
    print(f"written: {args.out} ({r['bytes']} bytes)")
    print(f"  tensors dropped : {r['dropped']} ({'/'.join(DROP_PREFIXES)}*)")
    print(f"  tensors kept    : {r['kept']}")
    print(f"  key added       : {ADD_KEY} = {ADD_VALUE!r}" if r["added"]
          else f"  key already there: {ADD_KEY}")
    for i, old, new in r["renamed"]:
        print(f"  token {i}: {old} -> {new}")
    if not r["renamed"]:
        print(f"  tokens already named: {RENAME_TOKENS}")


if __name__ == "__main__":
    main()
