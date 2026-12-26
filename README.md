# Abiss
Affinity based image segmentation system, implementing algorithm described in https://arxiv.org/abs/2106.10795

See [decoding goals](goal.md) for the scope of this fork.

## Build and test

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DEXTRACT_SIZE=ON
cmake --build build -j 2
ctest --test-dir build --output-on-failure
```

## Decode a float16 HDF5 volume

Use `scripts/decode_packed.py` with NumPy and h5py for a single global
watershed and max-score merge. The input dataset `main` must have shape
`(3, X, Y, Z)`. Each channel stores the affinity to the next voxel along
X, Y or Z at the source voxel. The output is a new file with XYZ `uint64`
labels in `main`.

```sh
python scripts/decode_packed.py raw_x1_ch0-1-2.h5 labels.h5 \
    --binary build/ws_packed --scratch /tmp --threads 4 \
    --high 0.8 --low 0.66 --size 2000000 --merge 0.3 --dust 0
```

For masked predictions, add `--mask mask.h5` with an XYZ dataset named
`main`, or `--qc-tiles DIR` for the 27 packed XYZ masks `000.qc` through
`222.qc` on the NISB grid. Both mask the source of each edge. To decode
a cutout, add `--crop X Y Z NX NY NZ`. The cutout has closed boundaries.

Choose `0 <= low < high <= 1`. Foreground requires an incident score
above `low`. Edges at or above `high` always connect. A pair with score
above `merge` can merge if either component is smaller than `size`.
Set `--size 0` to keep watershed basins.

Use disk-backed scratch. The decoder stages six bytes per voxel (72.9 GB
for 3000 × 3000 × 1350) plus a packed run index and merge files. Lower
`--slab-depth` to reduce HDF5 staging memory and `--threads` to reduce
concurrent plane buffers. Neither setting splits the global watershed.
Graph and queue memory depend on the data. The packed path supports fewer
than 2³¹ basin IDs and strong component IDs, and up to 2³² − 1 region pairs.

## Choosing label widths

Use `ws` for 32-bit basin IDs. Its high bit marks finished voxels. The
number of basins must stay below that bit, even when a chunk contains more
than 2³¹ voxels. Use `ws64` for more basins at a cost of four extra bytes
per voxel. Both binaries choose queue and graph index widths independently.

For standalone decoding, append `--seg-dtype=uint32` to either command to
halve the size of the raw label file. For example, this writes two segmentations
using the same watershed and region graph.

```sh
build/ws param.txt aff.raw 0.95 0.05 20 0 crop max 0.2 0.4 --seg-dtype=uint32
```

The default is `uint64`. Keep it for the chunk pipeline, which reads 64-bit
labels. Faces, counts, and graph IDs stay 64-bit. If the offset plus the
largest compact label exceeds the selected width, the command exits with
code 3 before writing that threshold. Earlier outputs remain valid.

## Nucleus instance guidance

ABISS can use an optional nucleus instance mask to constrain agglomeration. Set
`NUC_PATH` in the pipeline JSON to an instance volume. `NUC_RATIO` gives its
`[z,y,x]` downsample factor relative to `AFF_RESOLUTION`, and `NUC_OFFSET` gives
its `[z,y,x]` low-resolution voxel offset; their defaults are `[1,1,1]` and
`[0,0,0]`. A high-resolution coordinate `q` maps to
`(q + ratio // 2) // ratio + offset` on each axis. ABISS reads those source
voxels and upsamples with nearest-neighbour selection, so instance ids are
never interpolated. The aligned spatial cutout must exactly match the
watershed cutout after upsampling. Input values must be integers in
`[0, 0xFFFFFFFF]`; they are written to `nuc.raw` as `uint32`. Zero is
background and every nonzero value is an instance id.

The PyTC chunk runner can insert competitive soma growth between the globally
remapped watershed and agglomeration:

```json
{
  "NUC_PATH": "/shared/nucleus_instances.h5::main",
  "NUC_RATIO": [4, 8, 8],
  "NUC_OFFSET": [0, 0, 0],
  "NUC_VOXEL_SIZE_ZYX_NM": [20, 9, 9],
  "NUC_COMPETITION_MANIFEST": "/shared/run/nucleus_competition/manifest.json"
}
```

The stage scans nucleus-to-watershed membership, identifies watershed ids that
contain substantial mass from multiple instances, and competitively floods
only groups of physically contacting nuclei. Far-apart nuclei sharing an id
are reported as likely neurite bridges and left untouched; a soma flood should
not invent a boundary in distant neuropil. The watershed volume remains
immutable. Pooled territory arrays are written beside the manifest and
overlaid consistently by every atomic RAG cutout, avoiding a dense copy of the
watershed layer.

Relevant optional settings are `NUC_MIN_SHARE` (default `0.02`),
`NUC_CONTACT_UM` (default `8`), `NUC_COMPETITION_MARGIN_UM` (default `5`),
and `NUC_COMPETITION_FACTOR` (default `4`). An explicit high-resolution
`NUC_COMPETITION_MARGIN_ZYX` overrides the isotropic physical margin.
Generated territory ids occupy the
reserved range beginning at `2^60`, disjoint from ABISS's native watershed-id
namespace below `2^57`; a targeted object outside that native namespace aborts
rather than risking a collision. The sparse manifest and territory files must
be on storage visible to every agglomeration worker.

Upgrade note: do not mix chunks produced by pre-nucleus and nucleus-aware
binaries in one hierarchy. The merge stage expects every child to provide the
new nucleus sidecar, even when nucleus guidance is disabled. Restart the
pipeline or regenerate all child chunks after upgrading.

Two extraction settings are read from the environment:

* `ABISS_NUC_DOMINANCE` is the minimum dominant-id fraction. It must be finite
  and in `(0.5, 1.0]`; the default is `0.6`.
* `ABISS_NUC_MIN_TAGGED` is the minimum number of tagged voxels needed for a
  supervoxel to carry usable nucleus evidence; the default is `50`.

Each cluster carries one of three fixed-width records:

* `NONE`: no usable evidence, with `count == 0` and `total == 0`.
* `PROPER`: a dominant nonzero id, its supporting `count`, and the `total`
  usable tagged voxels.
* `CONFLICT`: tagged evidence has no dominant id, with `count == 0`.

Extraction and every record join preserve Closure:
`PROPER => count * dominance_den >= dominance_num * total`, and
`state != PROPER => count == 0`. Joins use exact integer comparisons and
checked 64-bit addition.

The implemented contract is:

> **Invariant D.** No merge performed by agglomeration (1) joins two clusters
> whose recorded dominant nucleus ids differ, (2) joins a CONFLICT cluster to
> a cluster carrying a recorded dominant id, or (3) joins two CONFLICT
> clusters.

The nucleus veto is applied at every affinity. Clause 3 can over-segment:
adjacent CONFLICT clusters stay separate even when their edge would otherwise
merge. It is retained because joining already-mixed clusters compounds
contamination.

Invariant D is deliberately weaker than tracking every identity. Minority
identities are not retained: `A: 99 id1 + 1 id2 -> PROPER id1` and
`B: 99 id1 + 1 id3 -> PROPER id1` may merge, thereby joining identities 2 and
3. A `60 id1 + 40 id2` supervoxel is PROPER id1 at the default ratio, while
any supervoxel below `ABISS_NUC_MIN_TAGGED` becomes NONE however mixed.

**Bound C applies only to recorded usable evidence.** In a PROPER cluster,
`total - count <= (1 - dominance_ratio) * total`. It does not bound the
cluster's actual minority voxels: sub-floor supervoxels contribute real mass
that the record intentionally omits.

Extraction reports `nuc: conflict_sv`, `nuc: minority_sv`,
`nuc: subfloor_sv`, and `nuc: subfloor_voxels`. Hierarchy stages also report
conflicting record collisions. These counters indicate whether identity-set
tracking or a future pre-watershed nucleus cut is warranted. Rejected edges
are written to `nuc_cuts.data` and archived as
`nuc_rejected_edges_<chunk>.log`.

Two corruption tripwires abort instead of continuing: merge propagation
rechecks the same nucleus predicate enforced by the veto, and nucleus voxel
counts abort on 64-bit overflow.

Raw nucleus interiors can remain separated from cytoplasm by the nuclear
envelope in affinity predictions. Competitive growth handles a fused
watershed object only when the object actually contains seeds from each
nucleus. For the hard agglomeration veto, an instance-specific perinuclear
shell is still useful when raw interiors do not tag soma fragments strongly
enough to pass `ABISS_NUC_MIN_TAGGED`.

Competitive growth refines a fused watershed object; it does not force all
fragments carrying the same nucleus id to merge. The ordinary affinity RAG
still decides which compatible fragments attach to each separated soma, while
the nucleus records veto every later merge between different identities.

## Portable CPU units

`scripts/abiss_tasks` exports a deterministic CPU graph and runs it standalone.
A host can also call the same Python worker once per ready unit. The legacy
batch scripts remain available. The worker never starts a batch, provisions a
machine, updates a Redis flag or writes into a shared output volume.

### Run an existing PyTC parameter file locally

Use Linux, Python 3.10+, the ABISS native build dependencies and the Python
dependencies used in the Dockerfile, including chunk-iterator, cloud-volume,
zstandard, h5py, numpy and scikit-image. Native units use GNU Parallel, taskset,
zstd, tar and a local filesystem. Use paths without whitespace for native work.
Build all targets from this checkout with size extraction enabled.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DEXTRACT_SIZE=ON
cmake --build build -j 2 --target ws ws2 ws3 acme meme agg assort split_remap size_map
export PYTHONPATH="$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
python -m abiss_tasks plan params.json plan.json --build build --memory-mib 4096
python -m abiss_tasks run plan.json local-run
python -m abiss_tasks verify plan.json local-run
ABISS_TEST_BUILD="$PWD/build" python -m pytest -q tests/test_portable_units.py
```

Use the resolved ABISS JSON from PyTC. Set integer XYZ `BBOX` (half open),
`CHUNK_SIZE`, `AFF_PATH`, and explicit `WS_HIGH_THRESHOLD`, `WS_LOW_THRESHOLD`,
`WS_SIZE_THRESHOLD`, `WS_DUST_THRESHOLD`, `AGG_THRESHOLD` and
`REMAP_SIZE_MAP_THRESHOLD`. Set `NUC_PATH` and the transform and physical voxel
size described above to include competition. Omit `NUC_PATH` to skip it.
`--replay` starts at an existing uint64 `WS_PATH` and ends at the competition
manifest. Replay needs both affinity and nuclei and no native build.
Use a new plan filename and run directory each time.

Use trusted immutable absolute local inputs. Scalar HDF5 arrays are ZYX and
affinities are CZYX, with optional `::dataset` suffix. File inputs are hashed
at planning and validation. Directory inputs require an authoritative
`manifest.json` at their root. The worker relies on that identity and the
immutability of the members. The plan pins parameters, scripts and native
executables. Use the same Python environment and external tools throughout.
Only non-overlapping mean agglomeration with the standard build is supported.
Ground truth, cleft outputs, adjusted affinity writes and chunked aggregation
exports are excluded. The per-worker memory estimate is caller supplied.

### Contract for a host

- Call `abiss_tasks.validate(spec)` before dispatch. Keep the task definitions
  and inputs immutable. Run one call per process at a time. Each task declares
  its `id`, `needs`, group, CPU slots and memory estimate. The planner uses the
  native chunk iterator, all ancestor slices, and the positive XYZ halo.
- Call `execute(spec, task, inputs, directory)` with a fresh absolute path.
  Map each prerequisite ID to its committed `directory` and `result`. Call
  `verify(spec, task, inputs, directory, result)` before committing the result.
  Re-verify on resume. A receipt binds the inputs, plan, output hashes, elapsed
  time and process high-water marks. Keep all committed directories intact.
- `remap` produces disjoint Fortran-order XYZ uint64 cores and, with nuclei,
  exact sorted integer support triples together. Counting clips nearest-neighbor
  support to real source bounds in Z slabs of 16, with a fail-closed cap of
  one million distinct pairs per core. The scan reduces complete coverage
  before computing shares. Its verified count expands the flood template into
  `flood.0` through `flood.(count-1)`. Add `index` to each child and append their
  IDs to the join's prerequisites. Zero produces a direct scan-to-merge edge.
- The merge validates territories and gates mean. The portable final remap
  also fetches slices for minted owners and retains completed IDs without
  remap pairs, so a missing size cannot silently discard an isolated owner.
  The final task publishes `seg.cores.json` and `size.cores.json`. Read them
  with `volume_backends.open_volume(path)[x0:x1, y0:y1, z0:z1]`. The last
  dimension is the single channel. The indexes refer to immutable raw files
  and require the same filesystem paths. Budget disk for uncompressed labels,
  attempts and intermediate archives. There is no garbage collector.

The standalone runner traverses the graph serially. The integration tests
cover small generated inputs. Large-volume parity, memory limits enforced by
a container, and object-store execution require separate validation.
