# Empty complex tanhshrink

- **Status:** Acknowledged; no landed fix counted
- **Affected build:** 2.16.0.dev20261125+cu132; CPU or CUDA, empty complex64 requires_grad=True
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

tanhshrink on an empty complex tensor fails in the fake/meta view dtype stride check.

## Upstream confirmation

Upstream has acknowledged or reproduced the report. A proposed or approved fix is not counted as landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream self contained followup. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_041_empty_complex_tanhshrink
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
