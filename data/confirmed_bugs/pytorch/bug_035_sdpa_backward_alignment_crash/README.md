# Sdpa backward alignment crash

- **Status:** Fixed upstream
- **Affected build:** 2.13.0.dev20260501+cu126; CUDA memory-efficient SDPA, head_dim=33
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

Memory-efficient SDPA backward lowering crashes when a stride-zero tangent reaches an attention alignment constraint.

## Upstream confirmation

The upstream fix has landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

promoted local artifact candidate. Source: `data/confirmed_bugs/pytorch/_uncounted/bug_025_sdpa_backward_crash/minimal_repro.py`. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_035_sdpa_backward_alignment_crash
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
