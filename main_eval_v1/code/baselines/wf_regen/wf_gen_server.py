"""Persistent StarCoder (GPTQ 4-bit) generation server for the WhiteFox regeneration arm.

Runs in env forkcert-vllm on one GPU. Sampling exactly as WhiteFox starcoder_gen.py:
temperature=1.0, top_p=1.0, max_tokens=4096, stop=EOF_STRINGS, n=10 per prompt (n may be smaller
only for the final, budget-truncated step).  Model load as whitefox/gen_bench.py (fp16 activations,
max_model_len 8192 = StarCoder context; gpu_memory_utilization 0.92).
Protocol: stdin JSON line {"job", "prompts": [...], "n": [...], "seed": int}
          stdout JSON line {"job", "outputs": [[text, ...], ...], "tokens": int, "t": s}
"""
import json, sys, time

EOF_STRINGS = ["<|endoftext|>", "###", "__output__ =", "if __name__", '"""', "'''", "# Model ends",
               "# LLVM IR ends", "# C++ Code ends"]  # verbatim from WhiteFox starcoder_gen.py


def main():
    model = sys.argv[1]
    out = sys.stdout
    sys.stdout = sys.stderr
    from vllm import LLM, SamplingParams
    t0 = time.time()
    llm = LLM(model=model, dtype='float16', quantization='gptq', max_model_len=8192,
              gpu_memory_utilization=0.92, seed=0)
    out.write(json.dumps({'ready': True, 't_load': time.time() - t0}) + '\n'); out.flush()
    for line in sys.stdin:
        req = json.loads(line)
        t1 = time.time()
        sps = [SamplingParams(n=n, temperature=1.0, top_p=1.0, max_tokens=4096, stop=EOF_STRINGS,
                              seed=req['seed'] * 1000 + i) for i, n in enumerate(req['n'])]
        outs = llm.generate(req['prompts'], sps, use_tqdm=False)
        texts = [[c.text for c in o.outputs] for o in outs]
        ntok = sum(len(c.token_ids) for o in outs for c in o.outputs)
        fin = [[c.finish_reason for c in o.outputs] for o in outs]
        out.write(json.dumps({'job': req['job'], 'outputs': texts, 'finish': fin, 'tokens': ntok,
                              't': time.time() - t1}) + '\n'); out.flush()


if __name__ == '__main__':
    main()
