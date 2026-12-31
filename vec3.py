"""Read one core glTF 2.0 FLOAT VEC3 numeric accessor from an embedded buffer."""

import math
import struct


_VEC = struct.Struct("<fff")
_INDICES = {5121: struct.Struct("<B"), 5123: struct.Struct("<H"), 5125: struct.Struct("<I")}
_LIMIT = 1_000_000


def _object(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if "extensions" in value:
        raise ValueError(f"{label} extensions are unsupported")
    return value


def _uint(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _entry(items, index, label):
    index = _uint(index, f"{label} index")
    if not isinstance(items, list) or index >= len(items):
        raise ValueError(f"{label} index is outside its array")
    return _object(items[index], label)


def _region(doc, item, count, width, alignment, buffer_size, *, packed):
    view = _entry(doc.get("bufferViews"), item.get("bufferView"), "bufferView")
    if _uint(view.get("buffer"), "bufferView.buffer") != 0:
        raise ValueError("only buffer 0 is supported")
    start = _uint(view.get("byteOffset", 0), "bufferView.byteOffset")
    length = _uint(view.get("byteLength"), "bufferView.byteLength")
    if not length or start + length > buffer_size:
        raise ValueError("bufferView extends outside the declared buffer or is empty")
    if packed and ("target" in view or "byteStride" in view):
        raise ValueError("sparse bufferViews must have neither target nor byteStride")
    if "target" in view and _uint(view["target"], "bufferView.target") not in (34962, 34963):
        raise ValueError("unsupported bufferView.target")
    stride = _uint(view.get("byteStride", width), "byteStride")
    if "byteStride" in view and (stride < width or stride > 252 or stride % 4):
        raise ValueError("invalid VEC3 byteStride")
    offset = _uint(item.get("byteOffset", 0), "byteOffset")
    if offset % alignment or (start + offset) % alignment:
        raise ValueError("misaligned component offset")
    if offset + (count - 1) * stride + width > length:
        raise ValueError("data extends outside its bufferView")
    return start + offset, stride


def _vector(data, offset):
    x, y, z = _VEC.unpack_from(data, offset)
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise ValueError("nonfinite FLOAT in VEC3 data")
    return x, y, z


def _check_bounds(accessor, vectors):
    for key, reduce_axis in (("min", min), ("max", max)):
        if key not in accessor:
            continue
        declared = accessor[key]
        if not isinstance(declared, list) or len(declared) != 3:
            raise ValueError(f"{key} must contain three numbers")
        for axis, number in enumerate(declared):
            if type(number) not in (float, int):
                raise ValueError(f"{key} must contain numbers")
            try:
                rounded = struct.unpack("<f", struct.pack("<f", number))[0]
            except (OverflowError, struct.error) as exc:
                raise ValueError(f"{key} is outside FLOAT range") from exc
            if not math.isfinite(rounded) or rounded != reduce_axis(v[axis] for v in vectors):
                raise ValueError(f"{key} does not match decoded values")


def read_vec3(doc: dict, binary: bytes, index: int) -> list[tuple[float, float, float]]:
    """Return the resolved rows. Invalid or unsupported accessor input raises ValueError."""
    _object(doc, "document")
    for key in ("extensionsRequired", "extensionsUsed"):
        if key in doc and doc[key] != []:
            raise ValueError(f"{key} is unsupported")
    if not isinstance(binary, bytes):
        raise ValueError("binary must be bytes")
    buffers = doc.get("buffers")
    if not isinstance(buffers, list) or len(buffers) != 1:
        raise ValueError("expected exactly one embedded buffer")
    buffer = _object(buffers[0], "buffer")
    if "uri" in buffer:
        raise ValueError("only embedded buffers are supported")
    size = _uint(buffer.get("byteLength"), "buffer.byteLength")
    if size == 0 or len(binary) not in (size, size + (-size % 4)) or any(binary[size:]):
        raise ValueError("embedded buffer length or padding differs from its declaration")

    accessor = _entry(doc.get("accessors"), index, "accessor")
    if accessor.get("type") != "VEC3" or _uint(accessor.get("componentType"), "componentType") != 5126:
        raise ValueError("expected FLOAT VEC3")
    if accessor.get("normalized", False) is not False:
        raise ValueError("normalized FLOAT is unsupported")
    count = _uint(accessor.get("count"), "accessor.count")
    if not 1 <= count <= _LIMIT:
        raise ValueError(f"accessor.count must be between 1 and {_LIMIT}")
    if "bufferView" in accessor:
        start, stride = _region(doc, accessor, count, 12, 4, size, packed=False)
        result = [_vector(binary, start + i * stride) for i in range(count)]
    else:
        if "byteOffset" in accessor:
            raise ValueError("byteOffset requires a base bufferView")
        result = [(0.0, 0.0, 0.0)] * count

    if "sparse" in accessor:
        sparse = _object(accessor["sparse"], "sparse")
        changed = _uint(sparse.get("count"), "sparse.count")
        if not 1 <= changed <= count:
            raise ValueError("invalid sparse count")
        indices = _object(sparse.get("indices"), "sparse.indices")
        values = _object(sparse.get("values"), "sparse.values")
        component = _uint(indices.get("componentType"), "sparse.indices.componentType")
        unpacker = _INDICES.get(component)
        if unpacker is None:
            raise ValueError("unsupported sparse index componentType")
        pos, step = _region(doc, indices, changed, unpacker.size, unpacker.size, size, packed=True)
        data_pos, data_step = _region(doc, values, changed, 12, 4, size, packed=True)
        previous = -1
        for row in range(changed):
            dest = unpacker.unpack_from(binary, pos + row * step)[0]
            if not previous < dest < count:
                raise ValueError("sparse indices must be strictly increasing and within the accessor")
            result[dest] = _vector(binary, data_pos + row * data_step)
            previous = dest
    _check_bounds(accessor, result)
    return result
