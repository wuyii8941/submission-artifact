# Gpu dynamic size 16bit

- **Status:** Fixed upstream
- **Affected build:** 2.22.0-dev20260503; GPU XLA, 16-bit elements and odd-sized input
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

GPU XLA corrupts dynamic output dimensions for odd-sized 16-bit buffers; unique, boolean_mask and dynamic_partition are ONE report.

## Upstream confirmation

The upstream fix has landed. The three affected APIs share one dynamic-size mechanism and count once. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

adapted from upstream standalone section. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/tensorflow/bug_034_gpu_dynamic_size_16bit
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
