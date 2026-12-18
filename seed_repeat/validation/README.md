# Validation experiments

Concise index of the verification experiments behind the seed-2026 and seed-repeat
root-cause results. Raw receipts/logs are copied where small; paths inside copied
files refer to the original analysis tree.

## PyTorch

| check | scope | result | files |
|---|---|---|---|
| Catalog review, 2026-12-08 | seed 2026 catalog (M/N ids) | 5 excluded (M52, M57, M61, M62, M63, reasons in `../pytorch/RESULTS.md`); 5 reclassified as previously reported (M48 #207239, M53 #203795, M68 #206723, N06 #119883, N07 #82230); main union 68 -> 63 (47 known / 16 new); main+ablation union 75 -> 70 (52/18). Table 3 and `pytorch/rootcauses.json` use this basis. | `pytorch/catalog_review_20261208.json`, `.py` |
| Issue-draft review, 2026-12-04 | 24 drafts M45–M68 | 23/24 core phenomena reproduced independently on two builds (17 crash after eager passes, 6 silent wrong value/dtype/grad); M63 only eager semantics verified; M48 exact duplicate of #207239; 4 condensed drafts reproduced verbatim. | `pytorch/issue_review_20261204.md`, `pytorch/controls/`, `pytorch/controls.py`, `pytorch/boundary.py` |
| Unsubmitted-candidate review, 2026-12-05 | 12 main+ablation candidates; 9 replayed | 7 reproduced candidates with no matching public report (M47, M52, M59, M60, N02, N05, N07), each with a passing control; 5 others dispositioned (M48, N06, M62, M57, M63). | `pytorch/unsubmitted_review_20261205/` |
| Dedup audit | all seed-repeat adjudications | 0 duplicated case ids; 0 cross-catalogue assignments; 0 local clusters matching a catalogue rule; 0 identical-message crash clusters; 1 near-duplicate family split by an embedded shape/stride/arg name (S068/S069). | `pytorch/dedup_audit.md`, `pytorch/audit_dedup.py` |
| S335 split | 5,831 cases under S335 | 9 keys by raw error text: 5,823 cases whose nvcc diagnostic was truncated out of the saved tail + 8 keys with 1 case each. Evidence-capture defect, not a root cause. | `pytorch/s335_split.md`, `pytorch/s335_split.py` |
| Rule-cascade re-derivation | seed-repeat candidates, all arms | Rules reproduce seed-2026 gold decisions for B 420/481 (29 unmatched) and D 386/483 (84 unmatched); mismatches are mostly reject-reason labels. Re-derived 3-seed root counts (pre-12/08 catalog exclusions, supplementary): A 7, B 25, C 42, D 45, OAT 5; union A–D+OAT 62, incl. WhiteFox 68. | `pytorch/rule_cascade/` (`validate_main.txt`, `ROOTCAUSES_PT_ABCDOAT.md`) |

## TVM

| check | scope | result | files |
|---|---|---|---|
| Issue review, 2026-12-15 | 36 seed-2026 drafts on TVM main 3102b6a2 | 72 exact replays + 36 stage checks + 27 controls = 135 runs; 26/26 active drafts still fail; 26 native controls match eager; archived T02 now passes; T12c still fails. | `tvm/seed_2026_issue_review_20261215/` (`final_verification.json`, `results.json`, `controls.json`) |
| OATest repeat evidence review, 2026-12-10 | OATest seed 173 / 941 candidates | seed 173: 102 representatives checked, 15 pass replay + well-formed, 4 historical-classifier hit classes; seed 941: 89, 8, 2. 1 Gradient representative per seed excluded (scalar-float precondition violated); OA4/#20499-family representatives kept (5 and 1); the rest pending precondition / failure-stage check. Independent root count not settled; classification hits are leads only. | `tvm/oatest_evidence_review_20261210/` |
| OATest input-contract controls | cases 5835, 7206 (2 rounds) | original fails (5835: `Map[K, ffi.Array]` -> `Map<str, ir.IntImm]` TypeError; 7206: matmul reduction-length ValueError); input corrected to the pass contract passes both. | `tvm/oatest_evidence_review_20261210/input_contract_round1.json`, `round2.json` |
| F30 seed controls, 2026-12-11 | tvm_C_s173173 case 518; tvm_C_s941941 case 4342 | unchanged: `tvm_compile` crash `can only hash CPU tensor`; with imported CUDA tensor constants copied to CPU only (`host_constant`): pass. 2/2. | `tvm/f30_seed_controls_20261211/` |
| Scalar / pow controls, 2026-12-10 | TVM scalar ops | `square` int8, `square` float32 and `multiply` int8 legalize; `power` int8×int8 and int8×1 raise `power only applies to float`; int8 base with float32 exponent legalizes. | `tvm/tvm_scalar_controls_20261210/` |
| Seed-repeat evidence files | frontend, T13, F30, OATest representatives | Frontend crash cases checked against F15/F13/F16/F45/T35 (per-group counts in `case_evidence_frontend.json`); T13 declarations present in alert + both replays for 714/699/98/105/122/145/108/76 cases per group; T13 partial mechanism review (tvm_C_s173173): 129 screened hits, 122 confirmed, 7 not verified. | `tvm/evidence/` |
