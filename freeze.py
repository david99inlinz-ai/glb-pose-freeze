"""Convert a self-contained static GLB to dense, weighted position and normal streams."""

import argparse
import json
import math
import os
from pathlib import Path
import struct
import sys
import tempfile

from vec3 import read_vec3

MAX_BYTES = 256 * 1024 * 1024
MAX_ROWS = 2_000_000
XYZ = struct.Struct("<3f")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "duplicate JSON key")
        result[key] = value
    return result


def read_glb(raw):
    require(isinstance(raw, bytes) and 28 <= len(raw) <= MAX_BYTES, "invalid GLB size")
    require(struct.unpack_from("<4sII", raw) == (b"glTF", 2, len(raw)), "expected a GLB 2.0 header")
    size, tag = struct.unpack_from("<I4s", raw, 12)
    split = 20 + size
    require(tag == b"JSON" and size % 4 == 0 and split + 8 <= len(raw), "expected JSON chunk")
    length, tag = struct.unpack_from("<I4s", raw, split)
    require(tag == b"BIN\0" and length % 4 == 0 and split + 8 + length == len(raw),
            "expected exactly one BIN chunk")
    doc = json.loads(raw[20:split].decode("utf-8"), object_pairs_hook=unique)
    require(isinstance(doc, dict) and doc["asset"]["version"] == "2.0", "expected glTF 2.0")
    for field in ("animations", "skins", "extensionsUsed", "extensionsRequired", "extensions"):
        require(field not in doc, f"unsupported {field}")
    for field in ("buffers", "bufferViews", "accessors", "meshes"):
        require(isinstance(doc[field], list) and doc[field], f"missing {field}")
    require(len(doc["buffers"]) == 1 and "uri" not in doc["buffers"][0], "need one embedded buffer")
    require(not any("uri" in image for image in doc.get("images", [])), "external images unsupported")
    used = doc["buffers"][0]["byteLength"]
    require(type(used) is int and used > 0 and 0 <= length - used < 4, "BIN length mismatch")
    require(not any(raw[split+8+used:]), "invalid BIN padding")
    return doc, raw[split+8:split+8+used]


def weights(values, count):
    require(isinstance(values, list) and len(values) == count, "wrong number of weights")
    require(all(type(x) in (int, float) and math.isfinite(x) for x in values), "invalid weight")
    return tuple(float(v) for v in values)


def poses(doc):
    instances = [[] for _ in doc["meshes"]]
    for node in doc.get("nodes", []):
        require("skin" not in node and "extensions" not in node, "unsupported node")
        if "mesh" in node:
            index = node["mesh"]
            require(type(index) is int and 0 <= index < len(instances), "invalid mesh reference")
            instances[index].append(node)
        else:
            require("weights" not in node, "node weights without a mesh")
    for mesh, nodes in zip(doc["meshes"], instances):
        require("extensions" not in mesh and mesh["primitives"], "unsupported or empty mesh")
        sizes = {len(p.get("targets", [])) for p in mesh["primitives"]}
        require(len(sizes) == 1, "inconsistent target counts")
        count = sizes.pop()
        if count and isinstance(mesh.get("extras"), dict):
            mesh["extras"].pop("targetNames", None)
        default = weights(mesh.pop("weights", [0.0] * count), count)
        effective = {weights(n.pop("weights"), count) if "weights" in n else default for n in nodes}
        require(len(effective) <= 1, "different node poses share a mesh")
        yield mesh["primitives"], next(iter(effective), default)


def dense(doc, data, rows, template=None):
    data.extend(b"\0" * (-len(data) % 4))
    offset = len(data)
    lo = [math.inf] * 3
    hi = [-math.inf] * 3
    for row in rows:
        require(all(math.isfinite(v) for v in row), "nonfinite vector")
        encoded = XYZ.pack(*row)
        data.extend(encoded)
        for k, value in enumerate(XYZ.unpack(encoded)):
            lo[k] = min(lo[k], value)
            hi[k] = max(hi[k], value)
    require(len(data) <= MAX_BYTES, "expanded buffer exceeds limit")
    view = {"buffer": 0, "byteOffset": offset, "byteLength": len(data) - offset}
    doc["bufferViews"].append(view)
    result = {"bufferView": len(doc["bufferViews"]) - 1, "componentType": 5126,
              "type": "VEC3", "count": len(rows), "min": lo, "max": hi}
    if template is not None:
        for key in ("name", "extras"):
            if key in template:
                result[key] = template[key]
    return result


def transform(doc, binary):
    out = bytearray(binary)
    original = list(doc["accessors"])
    cache = {}
    budget = MAX_ROWS

    def reserve(n):
        nonlocal budget
        require(type(n) is int and 0 < n <= budget, "vector row budget exceeded")
        budget -= n

    def vectors(index):
        require(type(index) is int and 0 <= index < len(original), "invalid vector reference")
        if index not in cache:
            reserve(original[index]["count"])
            cache[index] = read_vec3(doc, binary, index)
        return cache[index]

    replacements = {}
    edits = []
    for index, item in enumerate(original):
        require("extensions" not in item, "accessor extensions unsupported")
        if "sparse" in item or "bufferView" not in item:
            replacements[index] = vectors(index)

    for primitives, effective in poses(doc):
        for primitive in primitives:
            require(primitive.get("mode", 4) == 4 and "extensions" not in primitive,
                    "only unextended triangles supported")
            attributes = primitive["attributes"]
            require("POSITION" in attributes and "TANGENT" not in attributes,
                    "POSITION required and TANGENT unsupported")
            targets = primitive.pop("targets", [])
            require(isinstance(targets, list), "expected a list of targets")
            for target in targets:
                require(isinstance(target, dict) and target and
                        set(target) <= {"POSITION", "NORMAL"} and set(target) <= set(attributes),
                        "unsupported target or missing base attribute")
            count = len(vectors(attributes["POSITION"]))
            for key in ("POSITION", "NORMAL"):
                if key not in attributes:
                    continue
                base = vectors(attributes[key])
                require(len(base) == count, "base attribute count mismatch")
                deltas = [(w, vectors(t[key])) for w, t in zip(effective, targets) if key in t]
                require(all(len(delta) == count for _, delta in deltas), "target count mismatch")
                if not deltas:
                    continue
                reserve(count)
                blended = []
                for i, row in enumerate(base):
                    value = tuple(math.fsum([row[k]] + [w * dv[i][k] for w, dv in deltas])
                                  for k in range(3))
                    if key == "NORMAL":
                        size = math.hypot(*value)
                        require(math.isfinite(size) and size > 0, "undefined blended normal")
                        value = tuple(x / size for x in value)
                    blended.append(value)
                edits.append((attributes, key, blended))
    for index, decoded in replacements.items():
        doc["accessors"][index] = dense(doc, out, decoded, original[index])
    for attributes, key, rows in edits:
        attributes[key] = len(doc["accessors"])
        doc["accessors"].append(dense(doc, out, rows))
    doc["buffers"][0]["byteLength"] = len(out)
    out.extend(b"\0" * (-len(out) % 4))
    header = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode("utf-8")
    header += b" " * (-len(header) % 4)
    size = 28 + len(header) + len(out)
    require(size <= MAX_BYTES, "expanded GLB exceeds limit")
    return (struct.pack("<4sIII4s", b"glTF", 2, size, len(header), b"JSON") +
            header + struct.pack("<I4s", len(out), b"BIN\0") + bytes(out))


def freeze_glb(raw: bytes) -> bytes:
    try:
        return transform(*read_glb(raw))
    except (IndexError, KeyError, AttributeError, TypeError, OverflowError, RecursionError, struct.error) as exc:
        raise ValueError("inconsistent or unsupported GLB data") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path, help="new file, never overwrites")
    args = parser.parse_args()
    try:
        with args.input.open("rb") as handle:
            result = freeze_glb(handle.read(MAX_BYTES + 1))
        with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as tmp:
            name = tmp.name
            try:
                tmp.write(result)
                tmp.flush()
                os.fsync(tmp.fileno())
                tmp.close()
                os.link(name, args.output)
            finally:
                tmp.close()
                os.unlink(name)
        print(json.dumps({"output_bytes": len(result)}))
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
