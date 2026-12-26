# ABISS decoding goals

Turn predicted voxel affinities into instance labels on CPUs, from a single
crop to a volume larger than RAM. A researcher should be able to tune a
decoder on one region, measure false merges and splits on a held-out region,
then run the same settings across chunks.

## What belongs here

- Read the requested cutout directly from HDF5, Zarr, or precomputed storage.
  Keep the XYZ negative-neighbor affinity convention consistent across formats.
- Reuse one watershed and region graph across merge thresholds. Keep max,
  mean, and percentile scoring available for experiments.
- Use 32-bit indices where their range permits. Global IDs stay 64-bit across
  chunk faces and remaps. Nucleus repair can mint IDs starting at 2⁶⁰.
- With nucleus guidance, keep conflicting recorded identities separate,
  including at chunk seams.
- Let a local runner or a host execute and verify the same CPU units. The host
  owns scheduling, retries, and provisioning. Training and model selection
  live outside this repo.

## What counts as an improvement

For a memory change, hold the input, chunking, thresholds, and worker count
fixed. Compare peak resident memory and elapsed time on both fragmented and
smooth inputs. Compare labels, graph scores, counts, and remaps as well.
A smaller label file alone says nothing about peak memory.

For a change that affects segmentation, show the failure on a small input.
For new heuristics, report held-out quality and keep the baseline reproducible.

The fork history records the reasons for these choices in `add70b9` and
`91e182f` for inputs, `d7f0721` and `6aca398` for sweeps, `312bf54` and
`452efa5` for nuclei, `f6881cd` and `6e3f970` for memory, and `fe42b99`
for portable execution.
