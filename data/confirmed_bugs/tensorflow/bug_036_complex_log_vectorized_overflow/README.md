# Complex log vectorized overflow

- **Status:** Acknowledged; no landed fix counted
- **Affected build:** 2.22.0-dev20260508; vectorized complex64/complex128
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

Vectorized complex log returns NaN for large finite magnitudes while scalar and XLA paths remain finite.

## Upstream confirmation

Upstream has acknowledged or reproduced the report. A proposed or approved fix is not counted as landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

adapted from upstream standalone section. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/tensorflow/bug_036_complex_log_vectorized_overflow
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
