"""WhiteFox step 1 (gpt4.py) on the nightly src2req prompts, then step-2 req2test prompts.

Same as WhiteFox gpt4.py run as in its README (`--temperature=0.0 --batch-size=1`, --iter 1):
system "You are a source code analyzer for PyTorch.", user = src2req prompt, max_tokens=512,
top_p=1.0, temperature=0.0, n=1, timeout=300; outputs <outdir>/<opt>/{prompt.txt,<opt>_1.py,<opt>_1.txt}
and outputs.json, skipping opts already done. Model substitution: gpt-4 (0613, retired) ->
gpt-4.1-2025-04-14. Retries are capped (gpt4.py retries forever). Costs are logged to cost.jsonl;
the run stops when the cumulative cost reaches --cost-cap.

req2test (scripts/whitefox-torch-prompt-gen-req2test.sh, prompt_gen nl2test): template.format(<opt>_1.txt
stripped), with the template variant the released Prompts/torch-inductor/req2test files use
(starcoder-nl2test-oneshot.txt for the pre-grad function passes, -oneshot-pattern.txt otherwise,
both with the released wording "public PyTorch APIs meets"); checked to reproduce all 61 released
req2test files from the released requirements byte-for-byte.
Usage: summarize.py <req_new_dir> [--cost-cap 20]
"""
import argparse, json, os, sys, time
from pathlib import Path

WF = Path('/data1/tzh/WhiteFox')
KEY = Path('/data1/tzh/new_experiments/tfk_v1/secrets/openai_key')
MODEL = 'gpt-4.1-2025-04-14'
PRICE = {'in': 2.00e-6, 'out': 8.00e-6}  # USD/token, gpt-4.1 list price
SYSTEM = 'You are a source code analyzer for {}.'.format('PyTorch')
PREGRAD = {'fuse_conv_bn', 'linear_permute_fusion', 'permute_linear_fusion', 'permute_matmul_fusion',
           'sink_cat_after_pointwise', 'replace_fx'}


def process_msg(msg):  # WhiteFox gpt4.py, verbatim
    if "```" not in msg:
        return msg
    code_st = False
    code = ""
    for line in msg.splitlines():
        if code_st:
            if line.strip().startswith("```"):
                code_st = False
                continue
            code += line + "\n"
        else:
            if line.strip().startswith("```"):
                code_st = True
    return code


def templates():
    t = {}
    for k in ('oneshot', 'oneshot-pattern'):
        s = (WF / f'template-torch/starcoder-nl2test-{k}.txt').read_text()
        t[k] = s.replace('public PyTorch APIs that meets', 'public PyTorch APIs meets')
    # self-check against the released files
    for p in (WF / 'Prompts/torch-inductor/req2test').glob('*.txt'):
        nl = (WF / 'Requirements/torch-inductor/req' / p.stem / f'{p.stem}_1.txt').read_text().strip()
        k = 'oneshot' if p.stem in PREGRAD else 'oneshot-pattern'
        assert t[k].format(nl) == p.read_text(), p.stem
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('--cost-cap', type=float, default=20.0)
    ap.add_argument('--only', default='')
    a = ap.parse_args()
    root = Path(a.root)
    tpl = templates()
    from openai import OpenAI
    client = OpenAI(api_key=KEY.read_text().strip())
    outdir = root / 'req'
    cost_log = root / 'cost.jsonl'
    spent = sum(json.loads(l)['usd'] for l in cost_log.read_text().splitlines()) if cost_log.exists() else 0.0
    opts = {p.stem: p.read_text() for p in sorted((root / 'src2req').glob('*.txt'))}
    if a.only:
        opts = {k: v for k, v in opts.items() if k in a.only.split(',')}
    for i, (opt, user_input) in enumerate(opts.items()):
        if (outdir / opt / f'{opt}_1.py').exists():
            continue
        if spent >= a.cost_cap:
            print('COST CAP reached', spent); sys.exit(2)
        (outdir / opt).mkdir(parents=True, exist_ok=True)
        (outdir / opt / 'prompt.txt').write_text(user_input)
        for attempt in range(8):
            try:
                t0 = time.time()
                resp = client.chat.completions.create(
                    model=MODEL,
                    messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user_input}],
                    max_tokens=512, top_p=1.0, temperature=0.0, n=1, timeout=300)
                g = time.time() - t0
                break
            except Exception as e:  # noqa
                print(opt, 'error', type(e).__name__, str(e)[:200]); time.sleep(10)
        else:
            raise SystemExit('giving up on ' + opt)
        u = resp.usage
        usd = u.prompt_tokens * PRICE['in'] + u.completion_tokens * PRICE['out']
        spent += usd
        with open(cost_log, 'a') as f:
            f.write(json.dumps({'opt': opt, 'model': resp.model, 'prompt_tokens': u.prompt_tokens,
                                'completion_tokens': u.completion_tokens, 'usd': usd, 'cum_usd': spent,
                                'finish': resp.choices[0].finish_reason, 'time': time.time()}) + '\n')
        msgs = [c.message.content for c in resp.choices]
        codes = []
        for j, msg in enumerate(msgs, 1):
            code = process_msg(msg)
            codes.append(code)
            (outdir / opt / f'{opt}_{j}.py').write_text(code)
            (outdir / opt / f'{opt}_{j}.txt').write_text(msg)
        with open(outdir / 'outputs.json', 'a') as f:
            f.write(json.dumps({'opt': opt, 'response': {0: {'raw': resp.model_dump(), 'code': codes, 'g_time': g}}}, indent=4) + '\n')
        print(f'[{i+1}/{len(opts)}] {opt} {g:.1f}s ${spent:.4f} {resp.choices[0].finish_reason}', flush=True)

    # req2test prompts
    rdir = root / 'req2test'
    rdir.mkdir(exist_ok=True)
    n = 0
    for d in sorted(outdir.iterdir()):
        f = d / f'{d.name}_1.txt'
        if d.is_dir() and f.exists():
            k = 'oneshot' if d.name in PREGRAD else 'oneshot-pattern'
            (rdir / f'{d.name}.txt').write_text(tpl[k].format(f.read_text().strip()))
            n += 1
    print(json.dumps({'req2test': n, 'usd': round(spent, 4)}))


if __name__ == '__main__':
    main()
