# Static format regression

[Bloodshot issue 1256](https://github.com/anomalyco/bloodshot/issues/1256) reports a valid GLB being rejected as invalid JSON. Its Windows reproduction and the original export are evidence from the reporter. The [upstream proposal](https://github.com/anomalyco/bloodshot/pull/1258) addresses native support.

## Source evidence

The pinned [accessor declaration](https://github.com/anomalyco/bloodshot/blob/78bab21877f5a845ae6ff08d9bc53a455de41bc7/src/geometry/io/gltf3d.blood#L31-L37) requires an unsigned `bufferView` field. Its [JSON decoder](https://github.com/anomalyco/bloodshot/blob/78bab21877f5a845ae6ff08d9bc53a455de41bc7/src/geometry/io/gltf3d.blood#L238-L244) maps a structure decoding failure to an invalid JSON message. The [stream reader](https://github.com/anomalyco/bloodshot/blob/78bab21877f5a845ae6ff08d9bc53a455de41bc7/src/geometry/io/gltf3d.blood#L76-L86) also rejects sparse data on consumed streams. The [mesh and node declarations](https://github.com/anomalyco/bloodshot/blob/78bab21877f5a845ae6ff08d9bc53a455de41bc7/src/geometry/io/gltf3d.blood#L39-L62) do not carry the target arrays or weights, so simply filling in a zero base would leave a separate problem for nonzero poses.

The glTF 2.0 specification permits [implicit zero initialization](https://github.com/KhronosGroup/glTF/blob/af88c0b9fedcdbf3357edf47b1155fa0d3a7c1e0/specification/2.0/Specification.adoc#L1144-L1150) and defines [sparse replacement](https://github.com/KhronosGroup/glTF/blob/af88c0b9fedcdbf3357edf47b1155fa0d3a7c1e0/specification/2.0/Specification.adoc#L1425-L1504). This converter materializes those values and applies static weights before any downstream import.

## Reproduce locally

```sh
python -B check_fixture.py
python -B check_fixture.py --upstream /path/to/gltf3d.blood
```

Both commands generate synthetic GLB bytes from numeric tables, run the actual converter CLI and independently unpack the output. The optional argument reads the [pinned source](https://github.com/anomalyco/bloodshot/blob/78bab21877f5a845ae6ff08d9bc53a455de41bc7/src/geometry/io/gltf3d.blood) as plain text and extracts the required accessor fields. Its LF-normalized SHA-256 is `39d740bd2f2260c01cb4f509ce2c3694e37b063cdafbd57f9c6adede845150bf`. No upstream program is executed.

The synthetic input has 81 base positions and 27 sparse replacements at rows 0, 3, …, 78. Its second accessor has no base view. The JSON parsed successfully, but the input failed the pinned required-field check. Each selected row has a displacement of (0, 0, 2) with weight 0.5.

After conversion, every accessor passed the field check. The final positions had 27 rows with Z=1 and 54 with Z=0, and bounds [0, 0, 0] to [53, 1, 1]. Repeating the command on the same output name was rejected. The source and existing output remained byte-identical.

Fifteen unit tests cover offsets, strides, sparse index widths, nonzero explicit bases, multiple targets, normals, instance conflicts, zero weights and unsupported inputs. A separate run also compared 500 synthetic weighted tables against independent sums and confirmed byte stability on a second conversion.

## Scope and credit

The comparison establishes a **field mismatch and a tested data conversion**. Native Bloodshot, Blender and the reporter's files were not run. Compatibility with a specific renderer remains unverified. No upstream code was changed. The converter was independently written. The referenced project is copyright 2026 Anomaly under [MIT](https://github.com/anomalyco/bloodshot/blob/78bab21877f5a845ae6ff08d9bc53a455de41bc7/LICENSE).
