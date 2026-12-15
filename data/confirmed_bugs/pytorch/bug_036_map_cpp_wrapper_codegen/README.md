# Map cpp wrapper codegen

- **Status:** Fixed upstream
- **Affected build:** 2.13.0.dev20260501+cu126; CUDA, fullgraph=True
- **Evidence checked:** 2026-12-16

## Expected and actual behavior

Higher-order map in forward inference generates invalid C++ wrapper code and fails to compile.

## Upstream confirmation

The upstream fix has landed. Tracker identifiers remain anonymized consistently with this review artifact.

## Reproducer and provenance

promoted local artifact candidate. Source: `data/confirmed_bugs/pytorch/_uncounted/bug_030_map_cpp_wrapper_codegen/minimal_repro.py`. This catalog update does not establish raw campaign-run attribution or claim a fresh execution on the latest framework build.

```bash
tools/run_repro.sh data/confirmed_bugs/pytorch/bug_036_map_cpp_wrapper_codegen
```

Use the affected version above. Inspect printed values and exceptions: exit zero alone does not prove equality, and an unrelated setup failure is not a reproduction.
