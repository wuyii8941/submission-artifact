# bf16 round-trip cast elided during fusion

`minimal_repro.py` extracts the executable reduction from the existing local
`issue_draft.md`; the saved original programs remain unchanged. The previously
missing canonical script prevented the dispatcher from choosing a reproducer.
This extraction is a source/dispatch repair, not a new runtime verification.
