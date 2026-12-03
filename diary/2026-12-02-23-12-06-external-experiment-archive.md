# Reclaim the internal SSD and verify the external experiment archive

Recorded: 2026-12-02T23:12:06-08:00 (America/Los_Angeles).

The checkout occupied 1.33 TiB on the internal SSD, with 10.8 GiB available
on that filesystem. Removing 50 generated test-fixture directories, clearing
the project uv download cache and retiring the release smoke-test environment
reclaimed scratch space. The release checkout, lockfile and test logs remain.

The external archive serves 331,254 historical filenames through the checkout.
Identical payloads among the local candidates accounted for 118.2 GiB of
duplicate content. Consolidating existing external experiment outputs also
recovered 84.0 GiB on that drive. The final source audit located the bark and
fur observations in historical input folders. Both observations are back on
the internal SSD under all six original hard-linked names. All twelve fixed
source hashes matched.

Local project allocation closed at 58.7 GiB. The main SSD had 1.27 TiB free
and the external SSD had 96.5 GiB free. The offline Quality CLI produced a
16-bit TIFF from the externally cached weights. All 33 storage, qualitative,
release and history tests passed.
[Workstation layout and new-run guidance](../docs/storage.md) ·
[Allocation, checksum evidence and verification](../docs/results/storage-maintenance-20261202.json).
