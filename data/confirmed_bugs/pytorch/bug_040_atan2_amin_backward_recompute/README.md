# Atan2 amin backward recompute

- **Status:** Acknowledged; no landed fix counted
- **Affected build:** 2.13.0.dev20260608+cpu and 2.11.0+cpu; CPU float32
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

atan2 followed by amin loses gradients when forward and backward rematerialization differ in floating-point bits.

## Upstream confirmation

Upstream has acknowledged or reproduced the report. A proposed or approved fix is not counted as landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream issue body. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_040_atan2_amin_backward_recompute
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
