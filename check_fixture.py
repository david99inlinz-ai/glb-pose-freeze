import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from test_freeze import build_fixture, unpack_glb, vectors

PIN = "39d740bd2f2260c01cb4f509ce2c3694e37b063cdafbd57f9c6adede845150bf"


def required_fields(path):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != PIN:
        raise ValueError("use the pinned gltf3d.blood from REPRO.md")
    text = raw.decode()
    block = text.split("priv struct GlbAccessor {", 1)[1].split("}", 1)[0]
    required = set()
    for item in re.split(r"[,\n]", block):
        if ":" not in item:
            continue
        name, type_name = map(str.strip, item.split(":", 1))
        if "=" not in type_name and not type_name.startswith("Option<"):
            required.add(name)
    assert required == {"bufferView", "count", "componentType", "type"}
    return required


def missing(document, fields):
    return [(i, sorted(fields - row.keys())) for i, row in enumerate(document["accessors"])
            if fields - row.keys()]


def verify(upstream=None):
    fields = required_fields(upstream) if upstream else {"bufferView", "count", "componentType", "type"}
    raw = build_fixture()
    doc, _ = unpack_glb(raw)
    assert missing(doc, fields) == [(1, ["bufferView"])]
    print("Before: valid JSON, accessor 1 lacks bufferView under the pinned field contract.")
    with tempfile.TemporaryDirectory() as root:
        src = Path(root) / "source.glb"
        dest = Path(root) / "static.glb"
        src.write_bytes(raw)
        command = [sys.executable, "-B", str(Path(__file__).with_name("freeze.py")), str(src), str(dest)]
        subprocess.run(command, capture_output=True, timeout=20, check=True)
        converted = dest.read_bytes()
        after, binary = unpack_glb(converted)
        assert not missing(after, fields)
        assert all("sparse" not in item for item in after["accessors"])
        assert "targets" not in after["meshes"][0]["primitives"][0]
        actual = vectors(after, binary, "POSITION")
        expected = [(2*i+x, y, z) for i in range(27) for x,y,z in ((0,0,1),(1,0,0),(0,1,0))]
        assert actual == expected
        assert subprocess.run(command, capture_output=True, timeout=20).returncode == 2
        assert src.read_bytes() == raw and dest.read_bytes() == converted
    print("After: required fields present, 27 changed rows and 54 unchanged rows verified.")
    print("This checks a source declaration and the converter, not the upstream engine.")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("run without -O or -OO")
    parser = argparse.ArgumentParser(description="Check a generated GLB and its static equivalent.")
    parser.add_argument("--upstream", type=Path, help="optional pinned gltf3d.blood, read as text only")
    verify(parser.parse_args().upstream)
