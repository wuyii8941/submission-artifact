# Multilabel margin padding

- **Status:** Fixed upstream
- **Affected build:** 2.13.0.dev20260520+cu126; CUDA
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

multilabel_margin_loss mishandles the -1 target stop marker, corrupting both forward loss and backward gradients.

## Upstream confirmation

The upstream fix has landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream issue body. A matching local reduced reproducer was located. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_038_multilabel_margin_padding
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
