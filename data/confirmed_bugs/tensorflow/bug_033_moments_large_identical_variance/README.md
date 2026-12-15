# Moments large identical variance

- **Status:** Fixed upstream
- **Affected build:** 2.22.0-dev20260429; CPU XLA, float32
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

moments returns variance 1048576 rather than zero for three identical float32 values 1e10 under XLA.

## Upstream confirmation

The upstream fix has landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

adapted from upstream standalone section. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/tensorflow/bug_033_moments_large_identical_variance
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
