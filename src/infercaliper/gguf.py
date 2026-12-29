"""Bounded little-endian GGUF v2/v3 inspection, without loading tensor data."""

import hashlib
import math
import struct
from pathlib import Path
from typing import BinaryIO

from .config import InferCaliperError
from .core import InferenceConfiguration, ModelProfile

Scalar = str | int | float | bool
FORMATS = "BbHhIif?xxQqd"
# ggml type -> elements and stored bytes per block
BLOCKS = {
    0: (1, 4),
    1: (1, 2),
    2: (32, 18),
    3: (32, 20),
    6: (32, 22),
    7: (32, 24),
    8: (32, 34),
    10: (256, 84),
    11: (256, 110),
    12: (256, 144),
    13: (256, 176),
    14: (256, 210),
    15: (256, 292),
    30: (1, 2),
}
QUANT = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    32: "BF16",
}


def require(ok: bool) -> None:
    if not ok:
        raise ValueError


class Reader:
    def __init__(self, file: BinaryIO):
        self.file = file
        self.items = 0

    def read(self, n: int) -> bytes:
        require(self.file.tell() + n <= 256 << 20)
        data = self.file.read(n)
        require(len(data) == n)
        return data

    def uint(self, n: int = 4) -> int:
        return int.from_bytes(self.read(n), "little")

    def string(self, limit: int = 1 << 20) -> str:
        n = self.uint(8)
        require(n <= limit)
        return self.read(n).decode("utf8")

    def scalar(self, t: int) -> Scalar:
        if t == 8:
            return self.string()
        require(t < len(FORMATS) and t != 9)
        fmt = "<" + FORMATS[t]
        v: Scalar = struct.unpack(fmt, self.read(struct.calcsize(fmt)))[0]
        require(not isinstance(v, float) or math.isfinite(v))
        return v

    def parse(self, size: int) -> tuple[str, int, dict[str, Scalar]]:
        require(self.read(4) == b"GGUF" and self.uint() in (2, 3))
        tensors, count = self.uint(8), self.uint(8)
        require(0 < tensors <= 200000 and count <= 65536)
        meta: dict[str, Scalar] = {}
        keys = set()
        arrays = set()
        for _ in range(count):
            key = self.string(1024)
            require(key not in keys)
            keys.add(key)
            t = self.uint()
            if t == 9:
                subtype, n = self.uint(), self.uint(8)
                self.items += n
                require(self.items <= 4000000 and subtype < 13 and subtype != 9)
                for _ in range(n):
                    self.scalar(subtype)
                arrays.add(key)
                if key == "tokenizer.ggml.tokens":
                    meta["vocabulary_size"] = n
            else:
                value = self.scalar(t)
                if key.endswith(
                    (
                        ".block_count",
                        ".embedding_length",
                        ".context_length",
                        ".head_count",
                        ".head_count_kv",
                        ".key_length",
                        ".value_length",
                        ".feed_forward_length",
                    )
                ) or key in (
                    "general.architecture",
                    "general.name",
                    "general.file_type",
                    "general.alignment",
                    "general.quantization_version",
                    "tokenizer.ggml.model",
                    "tokenizer.ggml.pre",
                    "tokenizer.ggml.bos_token_id",
                    "tokenizer.ggml.eos_token_id",
                    "split.count",
                ):
                    require(not isinstance(value, str) or len(value) <= 4096)
                    meta[key] = value
        arch = meta.get("general.architecture")
        if not isinstance(arch, str) or not arch.strip():
            raise ValueError
        align = meta.get("general.alignment", 32)
        if type(align) != int or not 1 <= align <= 4096 or align & (align - 1):
            raise ValueError
        if meta.get("split.count", 1) != 1:
            raise InferCaliperError("Use a single, unsplit GGUF.")
        if arrays.intersection(
            {arch + ".attention.head_count", arch + ".attention.head_count_kv"}
        ):
            meta["variable_heads"] = True
        params = 0
        ranges = []
        names = set()
        for _ in range(tensors):
            name = self.string(64)
            require(bool(name) and name not in names)
            names.add(name)
            rank = self.uint()
            require(1 <= rank <= 4)
            dims = [self.uint(8) for _ in range(rank)]
            kind, offset = self.uint(), self.uint(8)
            if kind not in BLOCKS:
                raise InferCaliperError(
                    f"Unsupported GGUF tensor type {kind}. Use a supported quantization."
                )
            block, width = BLOCKS[kind]
            require(min(dims) > 0 and dims[0] % block == 0 and offset % align == 0)
            elements = math.prod(dims)
            params += elements
            ranges.append((offset, offset + elements // block * width))
        end = 0
        for start, stop in sorted(ranges):
            require(start >= end)
            end = stop
        require((self.file.tell() + align - 1) // align * align + end <= size)
        ft = meta.get("general.file_type")
        if type(ft) == int:
            meta["quantization"] = QUANT.get(ft, f"file type {ft}")
        return arch, params, meta


class GGUF:
    def inspect(self, path: Path) -> ModelProfile:
        try:
            if not path.is_file():
                raise OSError
            size = path.stat().st_size
            with path.open("rb") as f:
                arch, count, meta = Reader(f).parse(size)
                f.seek(0)
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            return ModelProfile(
                path.resolve(), digest, arch, size, count, tuple(meta.items())
            )
        except OSError:
            raise InferCaliperError(
                "Cannot read local GGUF. Check path and permissions."
            ) from None
        except ValueError:
            raise InferCaliperError(
                "Invalid, truncated or unsupported GGUF. Check the file digest and use little-endian v2/v3."
            ) from None


def estimate(model: ModelProfile, c: InferenceConfiguration) -> dict[str, int | None]:
    m = dict(model.metadata)
    a = model.architecture
    result: dict[str, int | None] = {
        "weights": model.size,
        "kv": None,
        "buffers": None,
        "cpu": None,
        "gpu": None,
    }

    def field(key: str, default: int = 0) -> int:
        v = m.get(a + "." + key, default)
        return v if type(v) == int and v > 0 else 0

    layers, width, heads = (
        field("block_count"),
        field("embedding_length"),
        field("attention.head_count"),
    )
    kv = field("attention.head_count_kv", heads)
    if (
        a not in {"llama", "mistral", "qwen2", "gemma"}
        or m.get("variable_heads")
        or not min(layers, width, heads, kv)
        or width % heads
        or heads % kv
    ):
        return result
    k = field("attention.key_length", width // heads)
    v = field("attention.value_length", width // heads)
    if not k or not v:
        return result
    cache = 2 * layers * kv * (k + v) * ((c.context + 255) // 256 * 256)
    buffers = (256 << 20) + 4 * min(c.context, 512) * (8 * width + heads * c.context)
    # Conservative admission: allow a full mapped host copy and uneven layer sizes.
    total = model.size + cache
    gpu = (
        (total * min(layers, c.gpu_layers + 1) // layers + buffers)
        if c.gpu_layers
        else 0
    )
    result.update(
        kv=cache, buffers=buffers, cpu=(total + buffers) * 5 // 4, gpu=gpu * 5 // 4
    )
    return result
