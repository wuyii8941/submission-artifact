#!/usr/bin/env python3
"""Check the current report and retained historical corpus without frameworks."""
import ast
import collections
import hashlib
import json
from pathlib import Path


def check_historical():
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
    status = json.loads((root / 'rebuttal/bug_fix_status_20261216.json').read_text())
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
    return catalog


def check():
    root = Path(__file__).resolve().parents[1]
    historical = check_historical()
    report = json.loads((root / 'confirmed-bugs/status.json').read_text())
    entries = report['entries']
    assert report['as_of']=='2026-12-19' and report['timezone']=='Asia/Tokyo'
    assert len(entries)==113 and len({e['id'] for e in entries})==113
    assert len({e['source_path'] for e in entries})==113
    expected = {'pytorch':(39,39,0,28,7,4,11), 'tensorflow':(35,33,2,28,2,3,7),
                'tvm':(32,32,0,26,6,0,10), 'iree':(7,2,5,2,0,0,5)}
    def totals(group):
        return (len(group),sum(e['fixed'] for e in group),sum(not e['fixed'] for e in group),
                sum(e['fix_basis']=='fix_record' for e in group),
                sum(e['fix_basis']=='pr_in_progress' for e in group),
                sum(e['fix_basis']=='closed_unmerged_pr' for e in group),
                sum(e['github_issue_state']=='open' for e in group))
    keys=['total','fixed','open','fix_record','pr_in_progress','closed_unmerged_pr','github_open']
    for stack,wanted in expected.items():
        assert totals([e for e in entries if e['stack']==stack])==wanted
        assert tuple(report['counts'][stack][k] for k in keys)==wanted
    assert totals(entries)==(113,106,7,84,15,7,33)
    assert totals([e for e in entries if e['stack']!='iree'])==(106,104,2,82,15,7,28)
    for group_name,group in [('all',entries),('three_stacks',[e for e in entries if e['stack']!='iree'])]:
        assert totals(group)==tuple(report['counts'][group_name][k] for k in keys)
    assert round(106/113*100,1)==report['fixed_rate_percent']==93.8
    assert 'pytorch/pytorch#208113' not in {e['id'] for e in entries}
    assert 'pytorch/pytorch#208279' not in {e['id'] for e in entries}
    snapshot=json.loads((root/'confirmed-bugs/upstream_snapshot.json').read_text())
    live={(e['repo'],e['issue']):e for e in snapshot['issues']}
    assert len(live)==len(snapshot['issues'])==106
    prs={(p['repo'],p['n']):p for p in snapshot['prs']}
    for e in entries:
        assert e['fixed']==(e['status']=='Fixed')==(e['fix_basis']!='none')
        assert (root/e['source_path']).is_dir()
        assert e['source_path'].startswith(('data/confirmed_bugs/','confirmed-bugs/sources/'))
        if e['stack']!='iree':
            actual=live[(e['repository'],e['issue_number'])]
            assert actual['author']=='wuyii8941' and actual['state']==e['github_issue_state']
        if e['fix_basis'] in ['pr_in_progress','closed_unmerged_pr']:
            actual_prs=[prs[(p['repo'],p['number'])] for p in e['fix_prs']]
            if e['fix_basis']=='pr_in_progress': assert any(p['state']=='open' for p in actual_prs)
            else: assert actual_prs and all(p['state']=='closed' and p['merged'] is False for p in actual_prs)
        if e['reproducer']:
            script=root/e['reproducer']
            assert script.is_file() and hashlib.sha256(script.read_bytes()).hexdigest()==e['reproducer_sha256']
            if e['source_kind']=='copied_existing_reproducer': ast.parse(script.read_text())
        else:
            assert e['source_kind']=='upstream_source_record_only'
            assert '未打包独立复现脚本' in (root/e['source_path']/'README.md').read_text()
    old_paths={e['path'] for e in historical['entries']}
    current_paths={e['source_path'] for e in entries}
    assert len(old_paths & current_paths)==93
    assert len(current_paths-old_paths)==20
    assert {e['path'] for e in report['excluded_historical_sources']}==old_paths-current_paths
    raw=[line.split('|') for line in (root/'confirmed-bugs/records.tsv').read_text().splitlines() if line and not line.startswith('#')]
    assert len(raw)==113
    assert collections.Counter(e['comparison_change'] for e in entries)=={'added':5,'reclassified':11,'retained':97}
    assert report['previous_user_audit']['fixed']+5+11==106
    mirror=json.loads((root/'rebuttal/bug_fix_status.json').read_text())
    assert mirror['catalog_entries']==113 and mirror['fixed']['total']==106 and mirror['open']['total']==7
    assert mirror['fix_basis_counts']=={'fix_record':84,'pr_in_progress':15,'closed_unmerged_pr':7}
    assert {e['issue'] for e in mirror['bugs']}=={e['id'] for e in entries}
    by_id={e['id']:e for e in entries}
    for e in mirror['bugs']:
        other=by_id[e['issue']]
        assert all(e[k]==other[k] for k in ['fixed','status','fix_basis','github_issue_state'])
    # Every table entry must link to a local source; row-level IDs occur once.
    page=(root/'confirmed-bugs/README.md').read_text()
    for e in entries:
        assert page.count(']('+e['issue_url']+') |')==1,e['id']
        assert '](../{}/)'.format(e['source_path']) in page
    print('OK: 113 reports; Fixed 106, Open 7; 84 fix records + 15 ongoing PRs + 7 closed/unmerged PR groups.')
    print('Stacks: PT 39, TF/XLA 35, TVM 32, IREE 7; GitHub-open issues: 33; Fixed share: 93.8%.')
    print('106 live issue records, all PR-class groups, aliases, source paths, hashes and mirror agree.')
    print('Historical 102-entry corpus is preserved; 93 sources reused and 20 source indexes added. No framework replay claimed.')


if __name__ == '__main__':
    check()
