#!/usr/bin/env python3
"""Build the Dec 19 status appendix from the supplied row-level audit."""
import collections
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'confirmed-bugs'
REPOS = {'pytorch': 'pytorch/pytorch', 'tensorflow': 'tensorflow/tensorflow',
         'xla': 'openxla/xla', 'tvm': 'apache/tvm', 'iree': 'iree-org/iree'}
NAMES = {'pytorch': 'PyTorch / Inductor', 'tensorflow': 'TensorFlow / XLA',
         'tvm': 'TVM', 'iree': 'IREE（沿用）'}
BASIS = {'fix_record': '有修复记录', 'pr_in_progress': 'PR 进行中',
         'closed_unmerged_pr': '仅有已关闭未合并 PR', 'none': '待核实修复'}
POLICY = ('已有修复提交、合并记录或上游明确确认修复的报告，连同曾有对应代码修复 PR 的报告，均计为 Fixed。'
          '进行中的 PR 包括草稿；因清理积压、长期无活动等原因关闭且未合并的代码修复 PR 也计入。'
          '仅有文档改动、无关引用、明确否认的报告和重复项不单独计数。')
NEW_SOURCES = {
 ('pytorch', 207883): 'bug_042_integer_fmod_negative_divisor',
 ('pytorch', 208559): 'bug_043_constant_folding_symbolic_insertion',
 ('pytorch', 208560): 'bug_044_dynamic_var_backward_zero_division',
 ('tensorflow', 117287): 'bug_038_cpu_sort_nan_position',
 ('tensorflow', 116944): 'bug_039_complex_sin_cos_overflow',
 ('tvm', 19570): 'bug_018_onnx_resize_noninteger_coordinates',
 ('tvm', 19517): 'bug_019_dlight_nonlast_axis_reduction',
 ('tvm', 19524): 'bug_020_conv_transpose_output_padding',
 ('tvm', 19576): 'bug_021_adjust_matmul_order',
 ('tvm', 19578): 'bug_022_zero_length_matmul_reduction',
 ('tvm', 19689): 'bug_023_affine_grid_3d',
 ('tvm', 19690): 'bug_024_affine_grid_align_corners',
 ('tvm', 19693): 'bug_025_nms_single_element_input',
 ('tvm', 19694): 'bug_026_conv_transpose_dilation_layout',
 ('tvm', 19695): 'bug_027_dropout_inference_codegen',
 ('tvm', 21227): 'bug_028_squeeze_dynamic_dimensions',
 ('tvm', 21230): 'bug_029_clamp_symbolic_scalar',
 ('tvm', 21231): 'bug_030_max_pool3d_default_stride',
 ('tvm', 21232): 'bug_031_gemv_extra_broadcast_loop',
 ('tvm', 21233): 'bug_032_duplicate_scalar_shape_parameter',
}
PREFIX_REPOS = {'xla': 'openxla/xla', 'tirx': 'apache/tvm-tirx',
                'torchmlir': 'llvm/torch-mlir', 'llvm': 'llvm/llvm-project'}
COMMITS = {
179561:'24c273c4',179931:'eb06bf6c',180164:'af24caa7',180221:'bdec947c',181512:'6cc67177',
181584:'e4dd9bde',182012:'c004e2dc',182217:'462c7e03',182766:'1521e057',183017:'c7bf8ab9',
183018:'d4a7c4cb',183250:'d1d96569',183986:'bf8ea888',183987:'186212ea',184081:'e8fdac84',
184088:'33403281',184089:'6f3a71dc',184100:'be61313f',184222:'3ba0ebb8',184410:'6bd86471',
184415:'8fdef8bb',184416:'1f6b4453',185464:'86d94a23',185472:'78b98dad',207881:'6421330e',
207888:'cb17fd29',41122:'9b21f50d',42732:'6a6c5cb3',116933:'53369cfc',116943:'7400d13d',
116945:'cfa54990',117287:'e2c7deec',117962:'62a368aa',118674:'d86e9721',118701:'2df58eec',119380:'e54cb5e4',
}
SPECIAL_EVIDENCE = {
 ('tensorflow',118034): [('Eigen 修复已引入 master','https://github.com/tensorflow/tensorflow/pull/130062#issuecomment-7844243800')],
 ('tensorflow',117546): [('上游确认已合入','https://github.com/tensorflow/tensorflow/pull/125286#issuecomment-5393964291')],
 ('tensorflow',119477): [('上游确认已合入','https://github.com/tensorflow/tensorflow/pull/122823#issuecomment-5045211744')],
 ('tensorflow',117807): [('上游复测','https://github.com/tensorflow/tensorflow/issues/117807#issuecomment-7692107804')],
 ('tensorflow',116436): [('上游复测','https://github.com/tensorflow/tensorflow/issues/116436#issuecomment-5514489761')],
 ('pytorch',185382): [('维护者确认修复','https://github.com/pytorch/pytorch/issues/185382#issuecomment-5547516923')],
 ('pytorch',206385): [('维护者接手','https://github.com/pytorch/pytorch/issues/206385#issuecomment-7216383629')],
 ('tensorflow',116934): [('上游复现','https://github.com/tensorflow/tensorflow/issues/116934#issuecomment-5814163407')],
}
AUTO_CLOSED = {116934,117547,116944,116436,117546,117862,119477}
OLD_OUTSIDE = {
 ('pytorch','005'):180771,('pytorch','006'):180772,('pytorch','017'):183988,
 ('pytorch','021'):184101,('pytorch','027'):184992,
 ('tensorflow','003'):117319,('tensorflow','012'):118645,
 ('tensorflow','015'):119428,('tensorflow','018'):118644,
}


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def summarize(entries):
    return dict(total=len(entries), fixed=sum(e['fixed'] for e in entries),
                open=sum(not e['fixed'] for e in entries),
                fix_record=sum(e['fix_basis']=='fix_record' for e in entries),
                pr_in_progress=sum(e['fix_basis']=='pr_in_progress' for e in entries),
                closed_unmerged_pr=sum(e['fix_basis']=='closed_unmerged_pr' for e in entries),
                github_open=sum(e['github_issue_state']=='open' for e in entries))


def table_row(name, s):
    return '| '+name+' | '+' | '.join(str(s[k]) for k in ['total','fixed','open','fix_record','pr_in_progress','closed_unmerged_pr','github_open'])+' |\n'


def build():
    legacy = json.loads((ROOT/'data/confirmed_bugs/catalog.json').read_text())
    snapshot = json.loads((OUT/'upstream_snapshot.json').read_text())
    live = {(r['repo'],r['issue']):r for r in snapshot['issues']}
    prs_live = {(r['repo'],r['n']):r for r in snapshot['prs']}
    rows = [dict(zip(['stack','issue','summary','basis','github_state','source','prs','change'], line.split('|')))
            for line in (OUT/'records.tsv').read_text().splitlines() if line and not line.startswith('#')]
    entries = []
    for row in rows:
        original_stack = row['stack']
        stack = 'tensorflow' if original_stack=='xla' else original_stack
        number = int(row['issue'])
        repo = REPOS[original_stack]
        issue_url = 'https://github.com/{}/issues/{}'.format(repo,number)
        report = live.get((repo,number))
        if stack!='iree':
            assert report and report['state']==row['github_state'] and report['author']=='wuyii8941', (repo,number)
        candidates = [e for e in legacy['entries'] if e['stack']==stack and e['bug'].startswith('bug_'+row['source'])]
        is_new = (stack,number) in NEW_SOURCES
        if is_new:
            source = Path('confirmed-bugs/sources')/stack/NEW_SOURCES[(stack,number)]
            source_dir = ROOT/source
            source_dir.mkdir(parents=True, exist_ok=True)
            bundled = sorted(source_dir.glob('*.py'))
            source_kind = 'copied_existing_reproducer' if bundled else 'upstream_source_record_only'
            batch = {'account':'账号历史','candidate':'仓库候选','history':'历史补录','december':'12 月新增'}[row['source']]
            # These source records deliberately do not invent a minimized program.
            source_readme = '# '+row['summary']+'\n\n'
            source_readme += '这是 2026-12-19 状态附录中的来源记录，目录名沿用匿名编号形式。\n\n'
            source_readme += '统计状态为 '+('Fixed' if row['basis']!='none' else 'Open')+'，依据类别：'+BASIS[row['basis']]+'。\n'
            source_readme += 'Fixed 使用附录明确给出的宽口径；该标签不表示修复一定已合入或本次重新执行过用例。\n\n'
            if bundled:
                source_readme += '本目录复现程序复制自已有仓库候选；本次只检查来源和语法，没有重新执行。\n\n'
            else:
                source_readme += '本目录未打包独立复现脚本。上游原始报告及修复关联由状态附录提供；没有根据问题描述重建程序或补写实验归属。\n\n'
            source_readme += '原始实验运行日志的对应关系尚未在本轮审计中建立。\n\n[返回逐项状态表](../../../README.md)\n'
            (source_dir/'README.md').write_text(source_readme)
            reproducer = str(bundled[0].relative_to(ROOT)) if bundled else None
        else:
            assert len(candidates)==1,(repo,number,row['source'],candidates)
            old = candidates[0]
            source=Path(old['path'])
            batch={'paper86':'原表','additions13':'增补 13','additions3':'增补 3'}[old['cohort']]+' · '+old['bug'][4:7]
            reproducer=old['reproducer']
            source_kind='historical_bundled_reproducer'
        proof=[]
        commits=[]
        for token in row['prs'].split(','):
            if token=='-': continue
            if token.startswith('commit:'):
                continue  # The same explicitly supplied commit is attached below.
            target_repo, n = repo, token
            if ':' in token:
                prefix,n=token.split(':')
                target_repo=PREFIX_REPOS[prefix]
            p=dict(repo=target_repo,number=int(n),url='https://github.com/{}/pull/{}'.format(target_repo,n))
            if (target_repo,int(n)) in prs_live:
                p['live_state']=prs_live[(target_repo,int(n))]['state']
                p['live_merged']=prs_live[(target_repo,int(n))]['merged']
                p['draft']=prs_live[(target_repo,int(n))]['draft']
            proof.append(p)
        if number in COMMITS:
            commits.append('https://github.com/{}/commit/{}'.format(repo,COMMITS[number]))
        entry=dict(id=repo+'#'+str(number),stack=stack,repository=repo,issue_number=number,issue_url=issue_url,
                   summary=row['summary'],status='Fixed' if row['basis']!='none' else 'Open',fixed=row['basis']!='none',
                   fix_basis=row['basis'],github_issue_state=row['github_state'],github_closed_automatically=number in AUTO_CLOSED,
                   fix_prs=proof,fix_commit_urls=commits,
                   supporting_evidence=[dict(label=a,url=b) for a,b in SPECIAL_EVIDENCE.get((stack,number),[])],
                   source_path=str(source),source_label=batch,source_kind=source_kind,reproducer=reproducer,
                   comparison_change=row['change'],status_as_of='2026-12-19',timezone='Asia/Tokyo',
                   live_issue_metadata_checked=stack!='iree',experiment_run_attribution='not_reaudited')
        if report: entry['upstream_title']=report['title']
        if reproducer: entry['reproducer_sha256']=hashlib.sha256((ROOT/reproducer).read_bytes()).hexdigest()
        if number==207883: entry['related_reports']=[dict(role='parent_not_counted_separately',repo=repo,issue=208113,url='https://github.com/pytorch/pytorch/issues/208113')]
        if number==208559: entry['related_reports']=[dict(role='same_cause_not_counted_separately',repo=repo,issue=208279,url='https://github.com/pytorch/pytorch/issues/208279')]
        if number==118647: entry['note']='TF PR 130753 已关闭；XLA PR 49250 覆盖三元素及全 NaN 用例，按进行中归类。'
        if number in [116934,117547]: entry['note']='自动关单不构成修复证据；尚无对应修复 PR 或确切修复记录，仍列 Open。'
        entries.append(entry)
    counts={s:summarize([e for e in entries if e['stack']==s]) for s in NAMES}
    counts['three_stacks']=summarize([e for e in entries if e['stack']!='iree'])
    counts['all']=summarize(entries)
    outside=[]
    used={e['source_path'] for e in entries}
    for e in legacy['entries']:
        if e['path'] in used: continue
        issue=OLD_OUTSIDE[(e['stack'],e['bug'][4:7])]
        outside.append(dict(stack=e['stack'],issue=issue,path=e['path'],
                            reason='not_selected_in_supplied_20261219_reporting_scope',
                            known_duplicate=issue==180772))
    data=dict(schema_version=1,as_of='2026-12-19',timezone='Asia/Tokyo',scope='wuyii8941 reports in PyTorch, TensorFlow, OpenXLA and TVM; IREE seven-entry classification carried forward',
              fixed_definition=POLICY,fix_basis_priority=['fix_record','pr_in_progress','closed_unmerged_pr'],counts=counts,
              fixed_rate_percent=round(100*counts['all']['fixed']/counts['all']['total'],1),
              previous_user_audit=dict(total=108,fixed=90,open=18,added=5,reclassified_open_to_fixed=11),
              repository_baseline=dict(commit='e4057d76ad10c1ef88d09ab0344eb9fcdab91120',historical_inventory_entries=102,
                                       existing_sources_used=len(entries)-len(NEW_SOURCES),new_source_records=len(NEW_SOURCES)),
              verification_scope=snapshot['scope'],
              runtime_scope='No complete runtime replay or independent-root audit in this update. Upstream reporting status does not establish paper-campaign attribution.',
              excluded_historical_sources=outside,entries=entries)
    dump(OUT/'status.json',data)
    # Keep the rebuttal entry point aligned with the current reporting policy.
    old_status=ROOT/'rebuttal/bug_fix_status.json'
    saved=ROOT/'rebuttal/bug_fix_status_20261216.json'
    if not saved.exists(): saved.write_bytes(old_status.read_bytes())
    legacy_fixed=json.loads(saved.read_text())['fixed_at_submission']
    summary=dict(schema_version=3,as_of=data['as_of'],timezone=data['timezone'],catalog_entries=113,
                 confirmed_nonduplicate_reports=113,known_duplicate_reports=0,
                 fixed={'PyTorch':39,'TF/XLA':33,'TVM':32,'IREE':2,'total':106},
                 open={'PyTorch':0,'TF/XLA':2,'TVM':0,'IREE':5,'total':7},
                 fix_basis_counts={k:counts['all'][k] for k in ['fix_record','pr_in_progress','closed_unmerged_pr']},
                 github_open=33,fixed_rate_percent=data['fixed_rate_percent'],fixed_at_submission=legacy_fixed,
                 policy=POLICY,verification_scope=data['verification_scope'],runtime_scope=data['runtime_scope'],
                 historical_inventory='data/confirmed_bugs/catalog.json',current_report='confirmed-bugs/status.json',
                 bugs=[dict(stack=e['stack'],bug=Path(e['source_path']).name,issue=e['id'],source_path=e['source_path'],
                            fixed=e['fixed'],status=e['status'],fix_basis=e['fix_basis'],github_issue_state=e['github_issue_state'],
                            status_as_of=data['as_of']) for e in entries])
    dump(old_status,summary)
    fixed=counts['all']['fixed']
    text='# 已确认报告与修复关联清单\n\n'
    text+='核对日期：**2026 年 12 月 19 日（日本时间，Asia/Tokyo）**。三栈覆盖 wuyii8941 在 PyTorch、TensorFlow、OpenXLA 和 Apache TVM 的报告，OpenXLA 归入 TensorFlow / XLA。IREE 沿用上一版 7 项及其修复分类。\n\n'
    text+='三栈合计 **106 项，Fixed 104 项，Open 2 项**；四栈合计 **113 项，Fixed 106 项，Open 7 项**。按本次定义，四栈 Fixed 占 **93.8%**。\n\n'
    text+='## 总表\n\n| 编译栈 | Total | Fixed | Open | 有修复记录 | PR 进行中 | 仅有已关闭未合并 PR | GitHub 仍开放 |\n|---|---:|---:|---:|---:|---:|---:|---:|\n'
    for s in ['pytorch','tensorflow','tvm']: text+=table_row(NAMES[s],counts[s])
    text+=table_row('三栈小计',counts['three_stacks'])+table_row(NAMES['iree'],counts['iree'])+table_row('四栈合计',counts['all'])
    text+='\n**Fixed 的口径：** '+POLICY+'\n\n'
    text+='**如何读表：** Fixed 的三类依据互斥，依次按已有修复记录、仍有进行中的 PR、仅有已关闭未合并 PR 归类。四栈为 **84＋15＋7＝106**。有些修复通过提交或同步引入，原 PR 可显示 Closed。最右列单独按代表 issue 页面计数；统计状态和 GitHub 工单状态分别记录。每项只计一次，多份 PR 不增加问题数。\n\n'
    text+='## 与上一版统计的差异\n\n| 编译栈 | 上一版 Total | 补录 | Open 转 Fixed | 本版 Total | 本版 Fixed | 本版 Open |\n|---|---:|---:|---:|---:|---:|---:|\n| PyTorch / Inductor | 36 | 3 | 8 | 39 | 39 | 0 |\n| TensorFlow / XLA | 33 | 2 | 3 | 35 | 33 | 2 |\n| TVM | 32 | 0 | 0 | 32 | 32 | 0 |\n| IREE | 7 | 0 | 0 | 7 | 2 | 5 |\n| 合计 | 108 | 5 | 11 | 113 | 106 | 7 |\n\n'
    text+='上一版统计为 90 项 Fixed，本次重新分类 11 项并补录 5 项，增加 16 项 Fixed。这里的“上一版 108 项”是本次提供的统计基线；仓库 12 月 16 日的归档用例目录快照为 102 条，两者不是同一统计范围。\n\n'
    text+='- [PyTorch #207883](https://github.com/pytorch/pytorch/issues/207883) 与[父问题 #208113](https://github.com/pytorch/pytorch/issues/208113)通过[PR #208477](https://github.com/pytorch/pytorch/pull/208477)关联，合计一项。\n'
    text+='- [PyTorch #208559](https://github.com/pytorch/pytorch/issues/208559) 与 [#208279](https://github.com/pytorch/pytorch/issues/208279)为相同的常量折叠插入位置问题，合计一项。\n'
    text+='- [TensorFlow #118647](https://github.com/tensorflow/tensorflow/issues/118647)的[TF PR](https://github.com/tensorflow/tensorflow/pull/130753)已关闭，[OpenXLA PR #49250](https://github.com/openxla/xla/pull/49250)覆盖同一 NaN 用例，按进行中处理。\n'
    text+='- [TensorFlow #116934](https://github.com/tensorflow/tensorflow/issues/116934)、[#117547](https://github.com/tensorflow/tensorflow/issues/117547)虽被自动关闭，仍无对应修复 PR 或确切修复记录，本次继续列 Open。\n\n'
    groups=[('补录 · PyTorch / Inductor',lambda e:e['stack']=='pytorch' and e['comparison_change']=='added'),
            ('补录 · TensorFlow / XLA',lambda e:e['stack']=='tensorflow' and e['comparison_change']=='added'),
            ('Open 转 Fixed · PyTorch / Inductor',lambda e:e['stack']=='pytorch' and e['comparison_change']=='reclassified'),
            ('Open 转 Fixed · TensorFlow / XLA',lambda e:e['stack']=='tensorflow' and e['comparison_change']=='reclassified'),
            ('沿用上一版状态 · PyTorch / Inductor',lambda e:e['stack']=='pytorch' and e['comparison_change']=='retained'),
            ('沿用上一版状态 · TensorFlow / XLA',lambda e:e['stack']=='tensorflow' and e['comparison_change']=='retained'),
            ('TVM',lambda e:e['stack']=='tvm'),('IREE · 沿用原分类',lambda e:e['stack']=='iree')]
    for title, pred in groups:
        group=[e for e in entries if pred(e)]
        text+='## '+title+'（'+str(len(group))+' 项）\n\n| Issue | 问题简述 | 统计状态 | GitHub issue | 修复进展 | PR 与核对依据 | 来源 |\n|---|---|---|---|---|---|---|\n'
        for e in group:
            issue_label=('XLA ' if e['repository']=='openxla/xla' else '')+'#'+str(e['issue_number'])
            status={'added':'补录 · ','reclassified':'Open → ','retained':''}[e['comparison_change']]+e['status']
            github=e['github_issue_state'].capitalize()+('（自动）' if e['github_closed_automatically'] else '')
            proofs=[]
            for p in e['fix_prs']:
                prefix='XLA ' if p['repo']=='openxla/xla' else ('TIRx ' if p['repo']=='apache/tvm-tirx' else ('torch-mlir ' if p['repo']=='llvm/torch-mlir' else ('LLVM ' if p['repo']=='llvm/llvm-project' else '')))
                proofs.append('['+prefix+'#'+str(p['number'])+']('+p['url']+')'+('（草稿）' if p.get('draft') else ''))
            proofs += ['['+url.rsplit('/',1)[1]+']('+url+')' for url in e['fix_commit_urls']]
            proofs += ['['+p['label']+']('+p['url']+')' for p in e['supporting_evidence']]
            if not proofs: proofs=['沿用 IREE 快照' if e['stack']=='iree' else '尚无确切修复记录']
            text+='| ['+issue_label+']('+e['issue_url']+') | '+e['summary']+' | '+status+' | '+github+' | '+BASIS[e['fix_basis']]+' | '+' · '.join(proofs)+' | ['+e['source_label']+'](../'+e['source_path']+'/) |\n'
        text+='\n'
    text+='## 数据来源与范围\n\n'
    text+='以[12 月 16 日仓库快照](https://github.com/wuyii8941/submission-artifact/tree/e4057d76ad10c1ef88d09ab0344eb9fcdab91120)为起点，按描述及复现条件匹配匿名目录。本轮重新读取了三栈 **106 个代表 issue** 的作者与页面状态，均与本表一致；IREE 沿用。所有 15 个进行中 PR 类报告和 7 个仅有已关闭未合并 PR 类报告均有关键 PR 元数据核对。已有修复记录类沿用提供的逐项审计，并补入上游明确确认的链接。\n\n'
    text+='本次统计衡量报告与修复 PR 的对应关系。没有重新执行全部用例，也未对全部历史报告重新开展独立根因审计。判断报告是否来自论文原始实验，仍需对照运行日志，尤其是账号历史及候选区补入的报告。\n\n'
    text+='来源目录有两类：93 项链接到原有匿名用例目录，20 项使用本附录新增的匿名来源索引。来源索引若未打包脚本，会明确说明，并指向上游报告；不会把目录索引当作已完成最小化或实验归属核验。原有 102 条目录及其旧口径快照完整保留，其中 9 条未纳入本次指定范围，详见[范围对照](SCOPE.md)。\n\n'
    text+='[逐项结构化清单](status.json) · [上游页面快照](upstream_snapshot.json) · [逐项输入记录](records.tsv) · [归档复现目录](../data/confirmed_bugs/)\n\n验证命令：`python3 tools/check_confirmed_bugs.py`。\n'
    (OUT/'README.md').write_text(text)
    scope='# 统计范围与归档用例对照\n\n本次统计 113 项；原仓库 102 条复现目录作为历史语料保留。当前清单复用其中 93 项来源目录，另建立 20 项来源索引。下面 9 条归档目录未纳入用户提供的本次清单；保留目录不表示本轮又将其计为独立报告。除明确的重复标记外，本轮不为其他排除项推断新的根因或否认结论。\n\n| 栈 | 历史报告 | 保留目录 | 说明 |\n|---|---|---|---|\n'
    for e in outside:
        repo=REPOS[e['stack']]
        scope+='| '+NAMES[e['stack']]+' | [#'+str(e['issue'])+'](https://github.com/'+repo+'/issues/'+str(e['issue'])+') | ['+Path(e['path']).name+'](../'+e['path']+'/) | '+('已知重复报告；历史快照保留' if e['known_duplicate'] else '未纳入本次指定统计范围；原始材料保留')+' |\n'
    scope+='\n“上一版 108 项”的变化表来自提供的上一版统计，不等同于仓库原 102 条目录数。归档目录计数、当前报告计数、GitHub issue 状态和修复 PR 状态分别记录。\n'
    (OUT/'SCOPE.md').write_text(scope)
    return data


if __name__=='__main__':
    data=build()
    print(json.dumps(data['counts'],indent=2,ensure_ascii=False))
