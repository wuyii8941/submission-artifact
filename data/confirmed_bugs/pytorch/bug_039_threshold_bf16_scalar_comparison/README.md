# Threshold bf16 scalar comparison

- **Status:** Acknowledged; no landed fix counted
- **Affected build:** 2.13.0.dev20260521+cu126; CUDA bf16 on sm_86
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

threshold compares a bf16 input against a scalar threshold at the wrong precision and returns the wrong forward value.

## Upstream confirmation

Upstream has acknowledged or reproduced the report. A proposed or approved fix is not counted as landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream issue body. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_039_threshold_bf16_scalar_comparison
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
