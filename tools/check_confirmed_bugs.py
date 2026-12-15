#!/usr/bin/env python3
"""Check the frozen paper86 + 13 + 3 inventory without importing frameworks."""
import ast
import collections
import hashlib
import json
from pathlib import Path


def check():
    root = Path(__file__).resolve().parents[1]
    base = root / 'data/confirmed_bugs'
    catalog = json.loads((base / 'catalog.json').read_text())
    entries = catalog['entries']
    expected = {'pytorch': 41, 'tensorflow': 37, 'iree': 7, 'tvm': 17}
    assert len(entries) == catalog['catalog_entries'] == 102
    assert dict(collections.Counter(e['stack'] for e in entries)) == expected == catalog['per_stack']
    assert dict(collections.Counter(e['cohort'] for e in entries)) == {'paper86': 86, 'additions13': 13, 'additions3': 3}
    paths = [e['path'] for e in entries]
    assert len(set(paths)) == len(paths), 'Duplicate catalog path'
    actual = {str(p.relative_to(root)) for s in expected for p in (base / s).glob('bug_*') if p.is_dir()}
    assert set(paths) == actual, ('Inventory/directory mismatch', set(paths) ^ actual)
    for e in entries:
        directory = root / e['path']
        assert e['path'] == 'data/confirmed_bugs/{}/{}'.format(e['stack'], e['bug'])
        assert '_uncounted' not in directory.parts
        script = root / e['reproducer']
        assert script.parent == directory and script.is_file(), str(script)
        # Mirror the documented dispatcher precedence, rather than just checking existence.
        candidates = [directory / n for n in ['minimal_repro.py', 'repro.py', 'reproducer.py', 'reproduce.py'] if (directory / n).is_file()]
        if not candidates:
            candidates = list(directory.glob('*.py'))
            assert len(candidates) == 1
        assert candidates[0] == script, 'Dispatcher selects a different script: ' + e['path']
        assert hashlib.sha256(script.read_bytes()).hexdigest() == e['reproducer_sha256'], str(script)
        if e['cohort'] != 'paper86':
            ast.parse(script.read_text(), filename=str(script))
            assert (directory / 'README.md').is_file()
            assert e['status'] in ('fixed', 'acknowledged')
            assert e['fixed'] == (e['status'] == 'fixed')
    duplicates = [e for e in entries if 'duplicate_of' in e]
    assert len(duplicates) == catalog['known_duplicate_reports'] == 1
    for e in duplicates:
        assert e['duplicate_of'] in paths and e['path'] != e['duplicate_of']
        assert e['status'] == 'duplicate_report' and not e['fixed']
    assert len(entries) - len(duplicates) == catalog['reports_after_known_duplicate_exclusion'] == 101
    additions = [e for e in entries if e['cohort'] != 'paper86']
    assert sum(e['fixed'] for e in additions) == 10
    assert sum(e['fixed'] for e in additions if e['cohort'] == 'additions13') == 8
    frozen = json.loads((root / 'rebuttal/bug_fix_status_20260924.json').read_text())
    original = {(e['stack'], e['bug']) for e in frozen['bugs']}
    assert len(original) == 86
    assert original == {(e['stack'], e['bug']) for e in entries if e['cohort'] == 'paper86'}
    status = json.loads((root / 'rebuttal/bug_fix_status.json').read_text())
    assert status['catalog_entries'] == 102 and status['confirmed_nonduplicate_reports'] == 101
    assert {(b['stack'], b['bug']) for b in status['bugs']} == {(e['stack'], e['bug']) for e in entries}
    assert len(status['bugs']) == 102
    by_id = {(e['stack'], e['bug']): e for e in entries}
    for b in status['bugs']:
        e = by_id[(b['stack'], b['bug'])]
        assert all(b[k] == e[k] for k in ['fixed', 'status', 'status_as_of', 'cohort'])
    fixed = collections.Counter(e['stack'] for e in entries if e['fixed'])
    names = {'pytorch': 'PyTorch', 'tensorflow': 'TF/XLA', 'iree': 'IREE', 'tvm': 'TVM'}
    assert {**{names[s]: n for s, n in fixed.items()}, 'total': sum(fixed.values())} == status['fixed']
    print('OK: 102 catalog entries = 86 + 13 + 3; per stack: PT 41, TF/XLA 37, IREE 7, TVM 17.')
    print('Known duplicate reports: 1; reports after excluding it: 101 (not a full root re-audit).')
    print('Additions: 10 fixed, 6 acknowledged. Paths, dispatch, hashes, syntax and status snapshots agree.')


if __name__ == '__main__':
    check()
