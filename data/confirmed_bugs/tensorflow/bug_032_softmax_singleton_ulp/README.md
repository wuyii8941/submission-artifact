# Softmax singleton ulp

- **Status:** Fixed upstream
- **Affected build:** 2.22.0-dev20260421; CPU vectorized softmax
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

softmax on a singleton axis returns one floating-point spacing below exactly one in the vectorized path.

## Upstream confirmation

The upstream fix has landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

promoted local artifact candidate. Source: `data/confirmed_bugs/tensorflow/_uncounted/tf_softmax_size1_ulp/minimal_repro_v2.py`. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/tensorflow/bug_032_softmax_singleton_ulp
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
