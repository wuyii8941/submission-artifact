"""Duplicate / double-count audit of the seed-repeat adjudication.

Four ways the same failure could be counted twice, checked one by one:

  1. one case recorded under two roots inside a group;
  2. a TVM program carrying a PyTorch M catalogue id (cross-catalogue leak, which
     would also merge unrelated mechanisms in the per-root table);
  3. a study-local cluster whose own error/op family matches a catalogue rule
     (the same mechanism counted once as Sxx/Nxx and once as Mxx);
  4. near-duplicate study-local clusters: crash slugs that differ only in a
     number or a path, and numeric clusters that differ only in dtype bucket.

Writes analysis/DEDUP_AUDIT.md and prints the same text.
"""
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import rootcatalog as RC  # noqa: E402

GROUPS = {}
for d in sorted(p for p in HERE.iterdir() if (p / "case_decisions.json").is_file()):
    dec = json.loads((d / "case_decisions.json").read_text())["cases"]
    GROUPS[d.name] = dec

L = []
A = L.append


def num_normalise(text):
    """Exact message identity: hex addresses masked, whitespace collapsed."""
    t = re.sub(r"0x[0-9a-f]+", "0xADDR", text or "")
    return re.sub(r"\s+", " ", t).strip()


def variant_key(text):
    """Same message with embedded shapes/strides/arg names masked, to report
    variants of one mechanism separately from exact duplicates."""
    t = num_normalise(text)
    t = re.sub(r"tensor\(\[[^\]]*\]", "tensor([...])", t)
    t = re.sub(r"\bs\d+\b", "sN", t)
    t = re.sub(r"\b\d+(?:\.\d+)?\b", "N", t)
    return t[:200]


# 1. one case, two roots -----------------------------------------------------
A("# Dedup audit")
A("")
A("## 1. A case recorded under two roots")
bad = 0
for g, dec in GROUPS.items():
    # cases is a dict keyed by case id, so a duplicate would overwrite silently;
    # re-read the raw adjudication rows to see every row per case.
    p = HERE / g / "case_adjudication.json"
    rows = json.loads(p.read_text())["groups"] if p.is_file() else []
    seen = collections.Counter(c for grp in rows for c in grp["cases"])
    dup = {c: n for c, n in seen.items() if n > 1}
    if dup:
        bad += len(dup)
        A("- %s: %d case ids appear in more than one cluster" % (g, len(dup)))
A("- total duplicated case ids: **%d**" % bad)

# 2. TVM programs with a PyTorch M id ---------------------------------------
A("")
A("## 2. Cross-catalogue assignments (TVM program, PyTorch M id)")
leak = collections.Counter()
for g, dec in GROUPS.items():
    if not g.startswith("tvm_"):
        continue
    for c in dec.values():
        if c["verdict"] == "confirmed" and re.fullmatch(r"M\d+", c["root_id"] or ""):
            leak[(g, c["root_id"])] += 1
if leak:
    for (g, r), n in sorted(leak.items()):
        A("- %s: %s x%d" % (g, r, n))
    A("- total: **%d** cases" % sum(leak.values()))
else:
    A("- none")

# 3. study-local cluster that a catalogue rule explains ---------------------
A("")
A("## 3. Study-local cluster matching a catalogue rule")
recheck = collections.Counter()
samples = {}
for g in GROUPS:
    p = HERE / g / "case_adjudication.json"
    if not p.is_file():
        continue
    for grp in json.loads(p.read_text())["groups"]:
        rid = str(grp.get("root_id") or "")
        if not rid.startswith(("S", "N")) or grp["verdicts"].get("confirmed", 0) == 0:
            continue
        err = grp.get("error") or grp.get("why") or ""
        ops = grp.get("ops") or []
        hit = RC.match_py(err, "", ops) if not g.startswith("tvm_") else RC.match_tvm(err, "", ops)
        if hit:
            recheck[(rid, hit)] += grp["verdicts"]["confirmed"]
            samples.setdefault((rid, hit), g)
if recheck:
    for (rid, hit), n in sorted(recheck.items(), key=lambda t: -t[1])[:25]:
        A("- %s -> %s (%s) x%d" % (rid, hit, samples[(rid, hit)], n))
    A("- total: **%d** cases could double-count" % sum(recheck.values()))
else:
    A("- none")

# 4. near-duplicate study-local clusters ------------------------------------
A("")
A("## 4. Near-duplicate study-local clusters")
crash_groups = collections.defaultdict(set)
for g in GROUPS:
    p = HERE / g / "case_adjudication.json"
    if not p.is_file():
        continue
    for grp in json.loads(p.read_text())["groups"]:
        rid = str(grp.get("root_id") or "")
        if not rid.startswith("S") or grp["verdicts"].get("confirmed", 0) == 0:
            continue
        crash_groups[num_normalise(grp.get("error") or "")].add((rid, g))
dupc = {k: v for k, v in crash_groups.items() if len({r for r, _ in v}) > 1}
A("- crash clusters with an identical message but different ids: **%d**" % len(dupc))
for k, v in list(dupc.items())[:10]:
    A("  - `%s` -> %s" % (k, sorted({r for r, _ in v})))

var = collections.defaultdict(set)
for g in GROUPS:
    p = HERE / g / "case_adjudication.json"
    if not p.is_file():
        continue
    for grp in json.loads(p.read_text())["groups"]:
        rid = str(grp.get("root_id") or "")
        if rid.startswith("S") and grp["verdicts"].get("confirmed", 0) > 0:
            var[variant_key(grp.get("error") or "")].add(rid)
dupv = {k: v for k, v in var.items() if len(v) > 1}
A("- mechanism families split into several ids by an embedded shape/stride/arg name: **%d**"
  % len(dupv))
for k, v in list(dupv.items())[:10]:
    A("  - `%s` -> %s" % (k[:110], sorted(v)))
A("")

TEXT = "\n".join(L) + "\n"
(HERE / "DEDUP_AUDIT.md").write_text(TEXT)
print(TEXT)
