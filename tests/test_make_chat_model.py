"""The chat model builder (deploy/internal/scripts/make_chat_model.py): one
pass over Ollama's download that drops the vision tensors, adds one metadata
key and renames two word-list entries, reproducing the file layout exactly.
The real download is 3.3 GB, so these tests run the same code on a tiny GGUF
written by an independent writer; the setup button checks the real result's
sha256 against its pin."""

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(
        name[:-3], REPO / "deploy" / "internal" / "scripts" / name)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mcm = load_script("make_chat_model.py")
STRING, ARRAY = mcm.STRING, mcm.ARRAY
_UINT32, _INT32, _UINT64, _INT64, _FLOAT32, _DOUBLE = (mcm.UINT32, mcm.INT32,
                                                       mcm.UINT64, mcm.INT64,
                                                       mcm.FLOAT32, mcm.DOUBLE)
_SCALARS = {_UINT32: "<I", _INT32: "<i", _UINT64: "<Q", _INT64: "<q",
            _FLOAT32: "<f", _DOUBLE: "<d"}


def enc(value, vtype):
    if vtype == STRING:
        b = value.encode("utf-8")
        return struct.pack("<Q", len(b)) + b
    if vtype == mcm.BOOL:
        return b"\x01" if value else b"\x00"
    if vtype == ARRAY:
        item_type, items = value
        return (struct.pack("<IQ", item_type, len(items))
                + b"".join(enc(i, item_type) for i in items))
    return struct.pack(_SCALARS[vtype], value)


def kv_bytes(key, vtype, value):
    return enc(key, STRING) + struct.pack("<I", vtype) + enc(value, vtype)


def gguf(path, kvs, tensors, bad_offset=None, align=32):
    """An independent GGUF v3 writer: tensors as (name, dims, gtype,
    payload). bad_offset=(index, value) writes one tensor offset that breaks
    the file's own packing rule."""
    up = lambda n: (n + align - 1) // align * align
    head = (b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
            + b"".join(kv_bytes(*kv) for kv in kvs))
    infos, off = b"", 0
    for i, (name, dims, gtype, payload) in enumerate(tensors):
        infos += (enc(name, STRING) + struct.pack("<I", len(dims))
                  + struct.pack("<" + "Q" * len(dims), *dims)
                  + struct.pack("<IQ", gtype,
                                bad_offset[1] if bad_offset and bad_offset[0] == i
                                else off))
        off = up(off + len(payload))
    data_start = up(len(head) + len(infos))
    out = bytearray(head + infos)
    out += b"\x00" * (data_start - len(out))
    for name, dims, gtype, payload in tensors:
        out += payload
        out += b"\x00" * ((align - len(out) % align) % align)
    Path(path).write_bytes(bytes(out))
    return data_start


TOKENS = (["<pad>", "<eos>", "<bos>"] + [f"tok{i}" for i in range(97)]
          + ["<unused94>", "<unused95>", "<unused96>"])
KVS = [
    ("general.name", STRING, "x"),               # deliberately before the architecture
    ("general.architecture", STRING, "gemma3"),
    ("general.alignment", _UINT32, 32),
    ("general.file_type", _UINT32, 15),
    ("tokenizer.ggml.tokens", ARRAY, (STRING, TOKENS)),
    ("tokenizer.ggml.token_type", ARRAY, (_INT32, [1] * len(TOKENS))),
    ("some.flag", mcm.BOOL, True),
    ("some.count", _UINT64, 2 ** 40),
    ("some.neg", _INT32, -5),
    ("some.ratio", _DOUBLE, 0.25),
    ("some.float", _FLOAT32, 0.5),
]
# (name, dims, ggml type, payload): kept, dropped, kept, dropped, kept; the
# 210-byte tensors leave 14 bytes of alignment padding after them
T1 = ("blk.0.attn_v.weight", [256], 14, bytes(range(210)))
T2 = ("v.enc.blk.0.attn_q.weight", [256], 12, b"\xaa" * 144)
T3 = ("blk.0.attn_norm.weight", [8], 0, b"\x01" * 32)
T4 = ("mm.1.weight", [256], 14, b"\xbb" * 210)
T5 = ("token_embd.weight", [256], 14, b"\xcc" * 210)


class TestMake(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.src = self.tmp / "download.gguf"
        gguf(self.src, KVS, [T1, T2, T3, T4, T5])
        self.out = self.tmp / "model.gguf"

    def tearDown(self):
        self._tmp.cleanup()

    def test_vision_dropped_key_added_tokens_renamed(self):
        r = mcm.make(self.src, self.out)
        self.assertEqual((r["dropped"], r["kept"], r["added"]), (2, 3, 1))
        self.assertEqual(r["renamed"], [(100, "<unused94>", "<think>"),
                                        (101, "<unused95>", "</think>")])
        with open(self.out, "rb") as f:
            self.assertEqual(f.read(4), b"GGUF")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            self.assertEqual((version, n_tensors, n_kv), (3, 3, len(KVS) + 1))
            f.seek(0)
            kvs, tensors, alignment, data_start = mcm.read_header(f)
            # the architecture first, the rest in file order, the new key last
            self.assertEqual(kvs[0], ("general.architecture", STRING, "gemma3"))
            self.assertEqual(kvs[1], ("general.name", STRING, "x"))
            self.assertEqual(kvs[-1][0], mcm.ADD_KEY)
            self.assertEqual(struct.pack("<f", kvs[-1][2]),
                             struct.pack("<f", 1e-6))
            self.assertEqual([k for k, _, _ in kvs[2:-1]],
                             [k for k, _, _ in KVS[2:]])
            tokens = next(v[1] for k, _, v in kvs if k == mcm.TOKENS_KEY)
            self.assertEqual(tokens[100:103], ["<think>", "</think>", "<unused96>"])
            self.assertEqual(len(tokens), len(TOKENS))
            # every other value survives bit for bit
            for (k, t, v), (k2, t2, v2) in zip(KVS[2:], kvs[2:-1]):
                if k == mcm.TOKENS_KEY:
                    continue
                self.assertEqual((k, t, enc(v, t)), (k2, t2, enc(v2, t2)))
            # tensors: kept in order at offsets the packing rule gives them
            self.assertEqual([(t.name, t.dims, t.gtype, t.offset) for t in tensors],
                             [(T1[0], [256], 14, 0), (T3[0], [8], 0, 224),
                              (T5[0], [256], 14, 256)])
            self.assertEqual(alignment, 32)
            f.seek(data_start)
            body = f.read()
        self.assertEqual(body[:210], T1[3])
        self.assertEqual(body[224:256], T3[3])
        self.assertEqual(body[256:466], T5[3])
        # padding after the 210-byte tensors is zero, to the next 32-byte line
        self.assertEqual(body[210:224], b"\x00" * 14)
        self.assertEqual(body[466:480], b"\x00" * 14)
        self.assertEqual(len(body), 480, "nothing after the last padded tensor")
        self.assertEqual(self.out.stat().st_size, data_start + 480)

    def test_rewriting_the_result_changes_nothing(self):
        mcm.make(self.src, self.out)
        again = self.tmp / "again.gguf"
        r = mcm.make(self.out, again)
        self.assertEqual((r["dropped"], r["added"], r["renamed"]), (0, 0, []))
        self.assertEqual(again.read_bytes(), self.out.read_bytes())

    def test_no_temp_file_is_left_behind(self):
        mcm.make(self.src, self.out)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()),
                         ["download.gguf", "model.gguf"])

    def test_broken_layout_is_refused(self):
        bad = self.tmp / "bad.gguf"
        gguf(bad, KVS, [T1, T2, T3, T4, T5], bad_offset=(3, 999))
        with self.assertRaises(SystemExit):
            mcm.make(bad, self.out)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_name("model.gguf.tmp").exists())

    def test_a_different_value_of_the_key_is_refused(self):
        other = self.tmp / "other.gguf"
        gguf(other, KVS + [(mcm.ADD_KEY, _FLOAT32, 0.5)], [T1])
        with self.assertRaises(SystemExit):
            mcm.make(other, self.out)

    def test_not_a_gguf_or_another_version(self):
        junk = self.tmp / "junk.gguf"
        junk.write_bytes(b"NOPE" + b"\x00" * 64)
        with self.assertRaises(SystemExit):
            mcm.make(junk, self.out)
        v2 = self.tmp / "v2.gguf"
        v2.write_bytes(b"GGUF" + struct.pack("<IQQ", 2, 0, 0))
        with self.assertRaises(SystemExit):
            mcm.make(v2, self.out)


class TestSizeTable(unittest.TestCase):
    def test_block_sizes_of_the_types_the_model_uses(self):
        # Q4_K: 256 elements in 144 bytes; Q6_K: 256 in 210; F32: 4 bytes each
        self.assertEqual(mcm.nbytes([2560, 1024], 12), 10 * 144 * 1024)
        self.assertEqual(mcm.nbytes([2560, 1024], 14), 10 * 210 * 1024)
        self.assertEqual(mcm.nbytes([2560], 0), 2560 * 4)
        with self.assertRaises(SystemExit):
            mcm.nbytes([100], 12)       # not whole blocks
        with self.assertRaises(SystemExit):
            mcm.nbytes([4], 99)         # a type outside the table


if __name__ == "__main__":
    unittest.main()
