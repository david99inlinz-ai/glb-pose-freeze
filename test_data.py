import struct
import unittest

from freeze import freeze_glb
from test_freeze import add_view, fixture, mutate, unpack_glb, vectors


def explicit_base(doc, data):
    base = b"".join(struct.pack("<4f", 99, 0, 0, z) for z in (10, 4, 6))
    view = add_view(doc, data, base, stride=16)
    doc["accessors"][1].update(bufferView=view, byteOffset=4, min=[0,0,2], max=[0,0,6])


class DataChecks(unittest.TestCase):
    def test_sparse_override_replaces_instead_of_adding_to_the_strided_base(self):
        src = mutate(fixture(), explicit_base)
        doc, blob = unpack_glb(freeze_glb(src))
        self.assertEqual(vectors(doc, blob, "POSITION"), [(0,0,1),(1,0,2),(0,1,3)])

    def test_sparse_sub_offsets(self):
        def offset(doc, data):
            sparse = doc["accessors"][1]["sparse"]
            a = add_view(doc, data, struct.pack("<HH", 90, 2))
            b = add_view(doc, data, struct.pack("<4f", -13, 0, 0, 2))
            sparse["indices"].update(bufferView=a, byteOffset=2)
            sparse["values"].update(bufferView=b, byteOffset=4)
        doc, blob = unpack_glb(freeze_glb(mutate(fixture(sparse_type=5123), offset)))
        self.assertEqual(vectors(doc, blob, "POSITION"), [(0,0,0),(1,0,0),(0,1,1)])

    def test_sparse_order_even_when_weight_is_zero(self):
        for pair in ((0,0), (2,1), (0,6)):
            def change(doc, data):
                view = doc["accessors"][1]["sparse"]["indices"]["bufferView"]
                start = doc["bufferViews"][view]["byteOffset"]
                data[start:start+2] = bytes(pair)
            with self.subTest(pair=pair), self.assertRaises(ValueError):
                freeze_glb(mutate(fixture(triangles=2, weights=(0,)), change))

    def test_static_result_no_longer_advertises_morph_names(self):
        def names(doc, data):
            doc["meshes"][0]["extras"] = {"targetNames":["tilt"], "other":123}
        frozen = freeze_glb(mutate(fixture(), names))
        doc, _ = unpack_glb(frozen)
        self.assertEqual(doc["meshes"][0]["extras"], {"other":123})
        self.assertEqual(freeze_glb(frozen), frozen)

    def test_bad_inputs_are_not_accepted_as_static(self):
        def only_offset(doc, data):
            doc["accessors"][1]["byteOffset"] = 0
        def wrong_count(doc, data):
            doc["accessors"][1]["count"] = 4
        def invalid_weight(doc, data):
            doc["meshes"][0]["weights"] = [True]
        for edit in (only_offset, wrong_count, invalid_weight):
            with self.subTest(edit=edit.__name__), self.assertRaises(ValueError):
                freeze_glb(mutate(fixture(), edit))
        with self.assertRaises(ValueError):
            freeze_glb(fixture()[:-4])


if __name__ == "__main__":
    unittest.main()
