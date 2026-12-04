# Retire superseded external checkpoints

Recorded: 2026-12-04T11:38:04-08:00 (America/Los_Angeles).

The owner approved retiring superseded published weights along with older
training and benchmark snapshots. Removing 1,217 physical checkpoint
allocations freed 466.5 GiB on the external SSD. The external project now
occupies 2.265 TiB, of which 1,683.4 GiB is arrays and 450.7 GiB is TIFF/DNG
images. [Measured storage breakdown](../docs/storage.md#december-4-external-checkpoint-retirement).

The ledger records all 2,109 retired regular filenames and 624 file symlinks.
It identifies 42 chart entries whose exact checkpoint would need to be
supplied for a fresh run. The prior scores, crop comparisons, training
receipts and relocation inventories remain evidence for those entries.
The four release weights, shared encoder, Quality training checkpoint and
parent, both paired 50k endpoints, and the 14 local fixed inputs passed
SHA256 checks before and after retirement.
[Receipt and affected chart entries](../docs/results/checkpoint-retirement-20261204.json) ·
[Per-file retirement ledger](../docs/results/checkpoint-retirement-20261204-files.json.gz).
