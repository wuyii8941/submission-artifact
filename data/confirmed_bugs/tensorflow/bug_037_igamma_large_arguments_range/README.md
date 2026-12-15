# Igamma large arguments range

- **Status:** Acknowledged; no landed fix counted
- **Affected build:** 2.22.0-dev20260421; float32
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

igamma/igammac exceed [0, 1] for large arguments; upstream reproduced float32, then the stale bot closed the report without a fix.

## Upstream confirmation

Upstream has acknowledged or reproduced the report. A proposed or approved fix is not counted as landed. The stale bot closure is unrelated to correctness or fix acceptance. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

promoted local artifact candidate. Source: `data/confirmed_bugs/tensorflow/_uncounted/tf_igamma_overflow/repro.py`. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/tensorflow/bug_037_igamma_large_arguments_range
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
