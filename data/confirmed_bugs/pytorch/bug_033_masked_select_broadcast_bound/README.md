# Masked select broadcast bound

- **Status:** Fixed upstream
- **Affected build:** 2.16.0.dev20261125+cu132 / 2.16.0.dev20261130+cu132; CPU
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

FakeTensor bounds masked_select output by the unbroadcast input length 10 although the broadcast mask can select 30 elements.

## Upstream confirmation

The upstream fix has landed. The fix commit was checked to be an ancestor of upstream main on 2026-12-15. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

upstream issue body. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_033_masked_select_broadcast_bound
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
