# Addcdiv graphbreak stale scalar

- **Status:** Fixed upstream
- **Affected build:** 2.13.0.dev20260520+cu126; CUDA, .item() graph break in a loop
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

In-place addcdiv_/addcmul_ reuse a stale scalar across loop iterations after an item() graph break.

## Upstream confirmation

The upstream fix has landed. A maintainer verified the original CUDA reproducer on main with zero maximum error. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream issue body. A matching local reduced reproducer was located. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_037_addcdiv_graphbreak_stale_scalar
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
