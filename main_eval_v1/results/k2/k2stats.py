import pickle, random, re, collections, statistics
ARMS = ['A', 'B', 'C', 'D', 'OAT', 'WF']
K = {a: pickle.load(open(f'../cov/merged/{a}.pkl', 'rb'))[2] for a in ARMS}
PRE = re.compile(r'^(triton_(?:poi|red|per|tem|for|spl|sca|mm|bmm)?_?|cpp_)(.*)$')
def split(n):
    m = re.match(r'^(triton_[a-z]+|cpp)_(.*)$', n)
    kind, rest = (m.group(1), m.group(2)) if m else ('?', n)
    return kind, rest
for a in ARMS:
    S = K[a]
    kinds = collections.Counter(split(n)[0] for n in S)
    lens = [len(n) for n in S]
    nops = [len(split(n)[1].split('_')) for n in S]
    print(f'{a}: K2={len(S)} kinds={kinds.most_common(8)} len median={statistics.median(lens)} max={max(lens)} tokens median={statistics.median(nops)}')
random.seed(0)
for a in ['B', 'D']:
    print('---', a, 'random sample')
    for n in random.sample(sorted(K[a]), 15): print('  ', n)
