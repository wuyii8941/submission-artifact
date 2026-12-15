# Dynamic linear interpolation float64

- **Status:** Acknowledged; no landed fix counted
- **Affected build:** 2.16.0.dev20261125+cu132 / 2.16.0.dev20261130+cu132; CUDA float64
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

Dynamic 1-D linear interpolation computes the scale in float32 before widening to float64, producing an error about 2.76e-4 in a near-zero output.

## Upstream confirmation

Upstream has acknowledged or reproduced the report. A proposed or approved fix is not counted as landed. The developer provided A100 before/after results; the fix PR remains open. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream issue body. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_034_dynamic_linear_interpolation_float64
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
