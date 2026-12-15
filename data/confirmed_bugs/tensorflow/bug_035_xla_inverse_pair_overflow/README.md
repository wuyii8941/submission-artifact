# Xla inverse pair overflow

- **Status:** Fixed upstream
- **Affected build:** 2.22.0-dev20260429; TensorFlow XLA
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

XLA inverse-pair algebraic simplification bypasses intermediate overflow in log(exp(x)) and sqrt(x*x).

## Upstream confirmation

The upstream fix has landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream issue body. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/tensorflow/bug_035_xla_inverse_pair_overflow
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
