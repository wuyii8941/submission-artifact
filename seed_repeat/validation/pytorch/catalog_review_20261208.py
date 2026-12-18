"""Reconcile the seed-2026 PyTorch catalog with the three filing batches."""
import json
from pathlib import Path


AUDIT = Path(__file__).resolve().parent
MAIN = AUDIT.parent
ABLATION = MAIN.parents[1] / "ablation"
EXCLUDED = {
    "M52": "Dynamic backward reproduces. No control separates the TypedExpr conversion failure from issue 208298.",
    "M57": "The trigger supplies a Python scalar where torch.add documents a Tensor input. The documented form passes.",
    "M61": "Issue 208279 is an indirect-dependency variant of the existing constant-folding guard from PR 173444.",
    "M62": "Dynamic complex convolution backward reproduces CantSplit. No control separates it from the existing range-splitting reports.",
    "M63": "Archived observations exist. The independent check verified eager padding only and did not establish the compiled result.",
}
PRIOR = {
    "M48": "https://github.com/pytorch/pytorch/issues/207239",
    "M53": "https://github.com/pytorch/pytorch/pull/203795",
    "M68": "https://github.com/pytorch/pytorch/pull/206723",
    "N06": "https://github.com/pytorch/pytorch/issues/119883",
    "N07": "https://github.com/pytorch/pytorch/issues/82230",
}


def read(path):
    return json.loads(path.read_text())


def reconcile():
    main = read(MAIN / "rootcauses_main.json")
    ablation = read(ABLATION / "rc_sets.json")
    extra = read(ABLATION / "rootcause/work/new_rcs.json")
    classes = {case["id"]: case["class"] for case in main["root_causes"]}
    classes.update({key: case["klass"] for key, case in extra.items()})
    receipts = {}
    for batch, name in enumerate(("receipts.json", "public_readback.json", "public_readback.json"), 1):
        for row in read(AUDIT / f"upstream_batch_{batch}" / name):
            key = row["id"]
            if key.isdecimal():
                key = "M" + key
            assert key in classes and key not in receipts
            receipts[key] = row["url"]

    # Reconcile every originally class-2 entry, including the ablation-only cases.
    filing = {}
    for key, klass in classes.items():
        # N06 had already switched to class 1 in the December 5 ablation export.
        if klass != 2 and key not in receipts and key not in PRIOR:
            continue
        if key in receipts:
            filing[key] = {"status": "filed", "issue": receipts[key]}
        elif key in EXCLUDED:
            filing[key] = {"status": "excluded", "reason": EXCLUDED[key]}
        elif key in PRIOR:
            filing[key] = {"status": "previously_reported", "upstream": PRIOR[key]}
        else:
            raise ValueError(f"Unaccounted filing candidate {key}")

    def summarize(ids):
        ids = set(ids)
        retained = sorted(ids - EXCLUDED.keys())
        known = [k for k in retained if k in PRIOR or classes[k] == 1]
        new = sorted(set(retained) - set(known))
        return dict(original=len(ids), excluded=sorted(ids & EXCLUDED.keys()), retained=len(retained),
                    prior_count=len(known), no_prior_match_count=len(new), prior_ids=known, no_prior_match_ids=new)

    main_sets = {arm: set(row["rcs"]) for arm, row in main["per_arm"].items()}
    abl_sets = {arm: set(row["ids"]) for arm, row in ablation.items()}
    assert all(main_sets[k] == abl_sets[k] for k in main_sets.keys() & abl_sets.keys())
    all_main = set.union(*main_sets.values())
    all_cases = all_main.union(*abl_sets.values())
    assert all_cases == set(classes)
    return {
        "seed": main["seed"],
        "scope": "Apply documented case decisions to the original catalog. Retained IDs inherit prior assessments. No fresh mechanism-by-mechanism certification.",
        "excluded_from_independent_count": EXCLUDED,
        "reclassified_as_previously_reported": PRIOR,
        "original_class_2_filing_dispositions": filing,
        "receipt_counts": {"filed": len(receipts), "without_filing": len(filing) - len(receipts), "pending": 0},
        "main": {k: summarize(v) for k, v in main_sets.items()},
        "ablation": {k: summarize(v) for k, v in abl_sets.items()},
        "main_union": summarize(all_main),
        "main_and_ablation_union": summarize(all_cases),
    }


if __name__ == "__main__":
    print(json.dumps(reconcile(), indent=2))
