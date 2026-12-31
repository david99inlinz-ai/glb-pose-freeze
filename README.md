# GLB Pose Freeze

Convert a self-contained glTF 2.0 binary mesh to a static GLB. The converter resolves sparse positions and normals, applies one set of morph weights per mesh, and writes the resulting values into dense float arrays. It runs offline with Python 3.11+ and uses only the standard library.

This helps when a consumer requires a base buffer view on every accessor, or reads the base mesh and ignores its shape weights. The conversion is deliberately lossy. Keep the original for future edits.

## Use

```sh
python -B freeze.py original.glb static.glb
python -B -m unittest -v test_freeze test_data
python -B check_fixture.py
```

The output must be a new filename in an existing directory on a filesystem with hard-link support. The program stages the result next to that file and refuses to overwrite it. Success prints the number of bytes written. Rejected inputs and file errors exit 2.

```python
from freeze import freeze_glb

converted_bytes = freeze_glb(original_bytes)
```

## Supported data

- Exactly one JSON chunk followed by one embedded BIN chunk, with indexed or unindexed triangle primitives. Work on known valid inputs. This utility checks the numeric streams it uses and does not replace full glTF validation.
- POSITION and optional NORMAL use finite FLOAT VEC3 rows. Sparse rows use packed unsigned 8-, 16- or 32-bit indices in strictly increasing order. A supplied base can be interleaved. An omitted base starts at zero.
- Sparse values **replace** the selected rows of the accessor. Each resulting morph delta is then multiplied by its weight and **added** to the base mesh. Blended normals are normalized. Position bounds are computed from the final 32-bit values.
- Node weights override mesh weights. Missing weights default to zero. All instances of a shared mesh must agree on their effective weights. Conflicts are rejected so a pose cannot silently replace another.
- The original BIN bytes are retained and dense streams are appended. Other references, such as index streams and node transforms, remain in place. Target lists, weights and obsolete mesh target names are removed. Unused arrays may remain, so the result can grow. This process does not scrub embedded source data.

## Limits

The input and output are each limited to 256 MiB. A single decoded vector stream is limited to 1,000,000 rows, with 2,000,000 rows across cached and blended vectors. Python object memory can substantially exceed file size.

No external resources are loaded. External buffers or images, declared extensions, non-triangle modes, skinning, animation and tangents are unsupported. Sparse data outside the supported FLOAT VEC3 subset is rejected. Zero-length blended normals are rejected. No renderer is included.

See [reproduction and verification](REPRO.md) and [MIT terms](LICENSE).
