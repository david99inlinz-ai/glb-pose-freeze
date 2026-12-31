import json
import math
import struct
import unittest

from freeze import freeze_glb


def pack_glb(doc, payload):
    meta = json.dumps(doc, ensure_ascii=True, separators=(",", ":")).encode("ascii")
    meta += b" " * (-len(meta) % 4)
    binary = bytes(payload) + b"\0" * (-len(payload) % 4)
    chunks = (struct.pack("<I4s", len(meta), b"JSON") + meta +
              struct.pack("<I4s", len(binary), b"BIN\0") + binary)
    return struct.pack("<4sII", b"glTF", 2, 12 + len(chunks)) + chunks


def unpack_glb(raw):
    magic, version, size = struct.unpack_from("<4sII", raw)
    if (magic, version, size) != (b"glTF", 2, len(raw)):
        raise AssertionError("invalid GLB header")
    chunks = []
    offset = 12
    while offset < len(raw):
        length, tag = struct.unpack_from("<I4s", raw, offset)
        offset += 8
        if length % 4 or offset + length > len(raw):
            raise AssertionError("invalid chunk length")
        chunks.append((tag, raw[offset:offset + length]))
        offset += length
    if [tag for tag, _ in chunks] != [b"JSON", b"BIN\0"]:
        raise AssertionError("expected a JSON chunk followed by a BIN chunk")
    doc = json.loads(chunks[0][1])
    declared = doc["buffers"][0]["byteLength"]
    blob = chunks[1][1]
    if not 0 <= len(blob) - declared <= 3:
        raise AssertionError("invalid embedded buffer length")
    return doc, blob[:declared]


def add_view(doc, binary, data, *, stride=None):
    binary.extend(b"\0" * (-len(binary) % 4))
    view = {"buffer": 0, "byteOffset": len(binary), "byteLength": len(data)}
    if stride is not None:
        view["byteStride"] = stride
    doc["bufferViews"].append(view)
    binary.extend(data)
    return len(doc["bufferViews"]) - 1


def add_accessor(doc, item):
    doc["accessors"].append(item)
    return len(doc["accessors"]) - 1


def fixture(*, triangles=1, sparse_type=5121, strided=False, weights=(0.5,),
            targets=((0.0, 0.0, 2.0),), normals=False, normal_only=False, overrides=()):
    doc = {"asset":{"version":"2.0"}, "buffers":[{}], "bufferViews":[], "accessors":[],
           "meshes":[], "nodes":[{"mesh":0,"name":"fixture"}], "scenes":[{"nodes":[0]}], "scene":0}
    binary = bytearray()
    positions = [(float(2*n+dx), float(dy), 0.0)
                 for n in range(triangles) for dx,dy in ((0,0),(1,0),(0,1))]
    raw = bytearray()
    for xyz in positions:
        if strided:
            raw.extend(struct.pack("<f", -987.0))
        raw.extend(struct.pack("<3f", *xyz))
    pos_view = add_view(doc,binary,raw,stride=16 if strided else None)
    pos = add_accessor(doc, {"bufferView":pos_view, "byteOffset":4 if strided else 0,
                            "componentType":5126, "type":"VEC3", "count":len(positions),
                            "min":[0,0,0], "max":[2*triangles-1,1,0]})
    prim = {"attributes":{"POSITION":pos}, "mode":4}
    if normals:
        view = add_view(doc,binary,struct.pack("<3f",0,0,1)*len(positions))
        prim["attributes"]["NORMAL"] = add_accessor(doc, {"bufferView":view,"componentType":5126,
                                                         "type":"VEC3","count":len(positions)})
    mesh = {"primitives":[prim]}
    doc["meshes"].append(mesh)
    if weights is not None:
        mesh["weights"] = list(weights)
    for delta in targets:
        field = "NORMAL" if normal_only else "POSITION"
        ids = [3*i for i in range(triangles)]
        fmt = {5121:"B",5123:"H",5125:"I"}[sparse_type]
        indices = add_view(doc,binary,struct.pack("<"+fmt*len(ids),*ids))
        values = add_view(doc,binary,struct.pack("<3f",*delta)*len(ids))
        acc = {"componentType":5126,"type":"VEC3","count":len(positions),
               "min":[min(0,d) for d in delta],"max":[max(0,d) for d in delta],
               "sparse":{"count":len(ids),"indices":{"bufferView":indices,"componentType":sparse_type},
                         "values":{"bufferView":values}}}
        prim.setdefault("targets",[]).append({field:add_accessor(doc,acc)})
    for i, override in enumerate(overrides):
        if i:
            doc["nodes"].append({"mesh":0,"name":f"fixture-{i}"})
            doc["scenes"][0]["nodes"].append(i)
        if override is not None:
            doc["nodes"][i]["weights"] = list(override)
    doc["buffers"][0]["byteLength"] = len(binary)
    return pack_glb(doc,binary)


def build_fixture():
    return fixture(triangles=27)


def vectors(doc, binary, field):
    attr = doc["meshes"][0]["primitives"][0]["attributes"][field]
    acc = doc["accessors"][attr]
    if (acc["componentType"],acc["type"]) != (5126,"VEC3") or "sparse" in acc:
        raise AssertionError("expected dense FLOAT VEC3 " + field)
    view = doc["bufferViews"][acc["bufferView"]]
    if view["buffer"] != 0:
        raise AssertionError("unexpected buffer")
    offset = view.get("byteOffset",0) + acc.get("byteOffset",0)
    stride = view.get("byteStride",12)
    end = view.get("byteOffset",0) + view["byteLength"]
    if offset + (acc["count"]-1)*stride + 12 > end or end > len(binary):
        raise AssertionError("accessor exceeds its buffer view")
    return [struct.unpack_from("<3f",binary,offset+i*stride) for i in range(acc["count"])]


def mutate(raw, change):
    doc, payload = unpack_glb(raw)
    binary = bytearray(payload)
    change(doc, binary)
    doc["buffers"][0]["byteLength"] = len(binary)
    return pack_glb(doc,binary)


class FreezeTests(unittest.TestCase):
    def frozen(self, raw):
        doc, blob = unpack_glb(freeze_glb(raw))
        for acc in doc["accessors"]:
            self.assertNotIn("sparse",acc)
            self.assertIn("bufferView",acc)
        for mesh in doc["meshes"]:
            self.assertNotIn("weights",mesh)
            for prim in mesh["primitives"]:
                self.assertNotIn("targets",prim)
        for node in doc["nodes"]:
            self.assertNotIn("weights",node)
        return doc, blob

    def test_eighty_one_rows_sparse_implicit_zero_baseline(self):
        raw = build_fixture()
        before, _ = unpack_glb(raw)
        target = before["meshes"][0]["primitives"][0]["targets"][0]["POSITION"]
        self.assertEqual(before["accessors"][target]["sparse"]["count"],27)
        self.assertNotIn("bufferView",before["accessors"][target])
        doc, blob = self.frozen(raw)
        expected = [(2*i+dx,dy,z) for i in range(27) for dx,dy,z in ((0,0,1),(1,0,0),(0,1,0))]
        self.assertEqual(vectors(doc,blob,"POSITION"),expected)
        attrs = doc["meshes"][0]["primitives"][0]["attributes"]
        self.assertEqual(doc["accessors"][attrs["POSITION"]]["min"],[0,0,0])
        self.assertEqual(doc["accessors"][attrs["POSITION"]]["max"],[53,1,1])
        self.assertEqual(doc["nodes"][0]["mesh"],0)

    def test_absent_weights_default_to_zero(self):
        doc,blob = self.frozen(fixture(weights=None))
        self.assertEqual(vectors(doc,blob,"POSITION"),[(0,0,0),(1,0,0),(0,1,0)])

    def test_strided_base_with_explicit_accessor_offset(self):
        doc,blob = self.frozen(fixture(triangles=2,strided=True,targets=((-2,0,0),)))
        self.assertEqual(vectors(doc,blob,"POSITION"),
                         [(-1,0,0),(1,0,0),(0,1,0),(1,0,0),(3,0,0),(2,1,0)])
        attr = doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
        self.assertEqual(doc["accessors"][attr]["min"],[-1,0,0])

    def test_sparse_indices_with_all_three_unsigned_component_types(self):
        for component in (5121,5123,5125):
            with self.subTest(component=component):
                doc,blob = self.frozen(fixture(triangles=2,sparse_type=component))
                self.assertEqual([z for x,y,z in vectors(doc,blob,"POSITION")],[1,0,0,1,0,0])

    def test_normal_only_target_normalizes_after_weighting(self):
        doc,blob = self.frozen(fixture(normals=True,normal_only=True,targets=((0,1,-1),)))
        normals = vectors(doc,blob,"NORMAL")
        for actual,expect in zip(normals[0],(0,1/math.sqrt(2),1/math.sqrt(2))):
            self.assertAlmostEqual(actual,expect,places=6)
        self.assertEqual(normals[1:],[(0,0,1)]*2)
        self.assertEqual(vectors(doc,blob,"POSITION"),[(0,0,0),(1,0,0),(0,1,0)])

    def test_shared_mesh_equivalent_node_overrides_and_fallback(self):
        for overrides,z in [(((1,), (1,)),2), ((None,(0.5,)),1)]:
            with self.subTest(overrides=overrides):
                doc,blob = self.frozen(fixture(overrides=overrides))
                self.assertEqual([node["mesh"] for node in doc["nodes"]],[0,0])
                self.assertEqual([node["name"] for node in doc["nodes"]],["fixture","fixture-1"])
                self.assertEqual(vectors(doc,blob,"POSITION")[0],(0,0,z))

    def test_shared_mesh_conflicting_pose_is_rejected(self):
        with self.assertRaises(ValueError):
            freeze_glb(fixture(overrides=(None,(1,))))

    def test_multiple_targets_combine_into_one_pose(self):
        doc,blob = self.frozen(fixture(weights=(0.5,0.25),targets=((4,0,0),(0,8,-4))))
        self.assertEqual(vectors(doc,blob,"POSITION"),[(2,2,-1),(1,0,0),(0,1,0)])
        acc=doc["accessors"][doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
        self.assertEqual((acc["min"],acc["max"]),([0,0,-1],[2,2,0]))

    def test_ordinary_indexed_triangle_preserves_index_stream_and_transform(self):
        def indexed(doc,binary):
            view=add_view(doc,binary,struct.pack("<3H",0,1,2))
            idx=add_accessor(doc,{"bufferView":view,"componentType":5123,"type":"SCALAR","count":3})
            doc["meshes"][0]["primitives"][0]["indices"]=idx
            doc["nodes"][0]["translation"]=[3,2,1]
        doc,blob=self.frozen(mutate(fixture(weights=None,targets=()),indexed))
        self.assertEqual(doc["nodes"][0]["translation"],[3,2,1])
        prim=doc["meshes"][0]["primitives"][0]
        acc=doc["accessors"][prim["indices"]]
        self.assertEqual((acc["count"],acc["componentType"],acc["type"]),(3,5123,"SCALAR"))
        view=doc["bufferViews"][acc["bufferView"]]
        offset=view.get("byteOffset",0)+acc.get("byteOffset",0)
        self.assertEqual(struct.unpack_from("<3H",blob,offset),(0,1,2))
        self.assertEqual(vectors(doc,blob,"POSITION"),[(0,0,0),(1,0,0),(0,1,0)])

    def test_unsupported_features_fail_instead_of_silent_passthrough(self):
        def animated(doc,binary):
            view=add_view(doc,binary,struct.pack("<2f",0,1))
            times=add_accessor(doc,{"type":"SCALAR","componentType":5126,"count":2,"bufferView":view,
                                    "min":[0],"max":[1]})
            view=add_view(doc,binary,struct.pack("<6f",0,0,0,1,0,0))
            values=add_accessor(doc,{"type":"VEC3","componentType":5126,"count":2,"bufferView":view})
            doc["animations"]=[{"samplers":[{"input":times,"output":values}],
                                "channels":[{"sampler":0,"target":{"node":0,"path":"translation"}}]}]
        def skinned(doc,binary):
            doc["nodes"].append({"name":"joint"})
            doc["scenes"][0]["nodes"].append(1)
            doc["skins"]=[{"joints":[1]}]
            doc["nodes"][0]["skin"]=0
            attrs=doc["meshes"][0]["primitives"][0]["attributes"]
            for field,component,data in [("JOINTS_0",5121,bytes(12)),
                                         ("WEIGHTS_0",5126,struct.pack("<4f",1,0,0,0)*3)]:
                view=add_view(doc,binary,data)
                attrs[field]=add_accessor(doc,{"type":"VEC4","componentType":component,"count":3,"bufferView":view})
        def tangent(doc,binary):
            attrs=doc["meshes"][0]["primitives"][0]["attributes"]
            view=add_view(doc,binary,struct.pack("<4f",1,0,0,1)*3)
            attrs["TANGENT"]=add_accessor(doc,{"type":"VEC4","componentType":5126,"count":3,"bufferView":view})
            target=doc["meshes"][0]["primitives"][0]["targets"][0]
            target["TANGENT"]=target["POSITION"]
        def extended(doc,_):
            doc["extensionsUsed"]=["KHR_materials_unlit"]
            doc["materials"]=[{"extensions":{"KHR_materials_unlit":{}}}]
            doc["meshes"][0]["primitives"][0]["material"]=0
        def extra_buffer(doc,_):
            doc["buffers"].append({"byteLength":1,"uri":"data:application/octet-stream;base64,AA=="})
        for change in (animated, skinned, tangent, extended, extra_buffer):
            with self.subTest(feature=change.__name__), self.assertRaises(ValueError):
                freeze_glb(mutate(fixture(normals=True),change))


if __name__ == "__main__":
    unittest.main()
