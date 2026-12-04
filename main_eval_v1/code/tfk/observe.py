"""Observe the kernel decisions Inductor itself recorded for each compiled graph.

Every module Inductor loads through PyCodeCache (output wrappers and Triton
kernel modules) is read once; from its source we extract, per generated kernel:
  kind      - Triton heuristic decorator Inductor chose (pointwise, reduction,
              persistent_reduction, template, split_scan, foreach, ...)
  name      - kernel name (encodes the fused ATen ops, e.g. triton_per_fused_add_sum_0)
  ops       - fused op tokens parsed from the name
  rhint     - ReductionHint Inductor assigned, if any
  size_hints- the iteration-space sizes Inductor planned for
  dtypes    - pointer dtypes in the kernel signature
plus extern calls (extern_kernels.*) and ATen fallbacks the wrapper emits.
No target list is involved: whatever Inductor emits is what we record.
"""
import hashlib
import re

_RECORD = None

KERNEL_RE = re.compile(
    r"@triton_heuristics\.(?P<kind>\w+)\((?P<deco>.*?)\)\s*\n\s*@triton\.jit\s*\n\s*def (?P<name>\w+)\(",
    re.S)
SIZE_RE = re.compile(r"size_hints=(\{[^}]*\}|\[[^\]]*\])")
RHINT_RE = re.compile(r"reduction_hint=ReductionHint\.(\w+)")
SIG_RE = re.compile(r"'signature': \{([^}]*)\}")
DTYPE_RE = re.compile(r"'\*?(fp16|fp32|fp64|bf16|i1|i8|i16|i32|i64|u8|fp8\w*)'")
EXTERN_RE = re.compile(r"extern_kernels\.(\w+)\(")
FALLBACK_RE = re.compile(r"torch\.ops\.(aten|prims)\.(\w+)\.?(\w*)\(")
NUMEL_RE = re.compile(r"^\s*(x|y|z|r0_|r1_|r)numel = (\d+)\s*$", re.M)
NAME_PREFIX_RE = re.compile(r"^triton_(?:poi|red|per|tem|spl|for|unk|cooperative|split_scan)?_?(?:fused_)?")


def _ops_from_name(name):
    core = NAME_PREFIX_RE.sub('', name)
    core = re.sub(r'_\d+$', '', core)
    return core


def parse(source):
    kernels = []
    matches = list(KERNEL_RE.finditer(source))
    for i, m in enumerate(matches):
        body = source[m.end(): matches[i + 1].start() if i + 1 < len(matches) else len(source)]
        numels = {a: int(v) for a, v in NUMEL_RE.findall(body[:4000])}
        deco = m.group('deco')
        size = SIZE_RE.search(deco)
        rhint = RHINT_RE.search(deco)
        sig = SIG_RE.search(deco)
        dtypes = sorted(set(DTYPE_RE.findall(sig.group(1)))) if sig else []
        name = m.group('name')
        kernels.append({
            'kind': m.group('kind'), 'name': name, 'ops': _ops_from_name(name),
            'rhint': rhint.group(1) if rhint else None,
            'size_hints': size.group(1) if size else None, 'dtypes': dtypes,
            'numels': numels,
        })
    externs = sorted(set(EXTERN_RE.findall(source)))
    fallbacks = sorted({f'{a}.{b}' for a, b, _ in FALLBACK_RE.findall(source)})
    return kernels, externs, fallbacks


# K2 (main_eval_v1): Inductor's own generated-kernel name with the trailing
# numeric suffix stripped. Triton kernels (incl. templates) are found by their
# @triton.jit definition inside Inductor-emitted modules; C++ kernels by the
# wrapper's async_compile.cpp* binding. Extern calls are not kernels here.
TRITON_DEF_RE = re.compile(r"@triton\.jit\s*\n\s*def (triton_\w+)\(")  # excludes _triton_helper_fn_* combine fns
CPP_DEF_RE = re.compile(r"^(cpp_\w+) = async_compile\.cpp\w*\(", re.M)
SUFFIX_RE = re.compile(r"_\d+$")


def k2_names(source):
    names = set(TRITON_DEF_RE.findall(source)) | set(CPP_DEF_RE.findall(source))
    return {SUFFIX_RE.sub('', n) for n in names}


class Recorder:
    def __init__(self):
        self.seen = set()
        self.kernels = []
        self.externs = set()
        self.fallbacks = set()
        self.modules = 0
        self.k2 = set()

    def add(self, source):
        digest = hashlib.sha256(source.encode()).hexdigest()
        if digest in self.seen:
            return
        self.seen.add(digest)
        self.modules += 1
        self.k2.update(k2_names(source))
        kernels, externs, fallbacks = parse(source)
        known = {(k['name'], k['size_hints']) for k in self.kernels}
        for k in kernels:
            if (k['name'], k['size_hints']) not in known:
                self.kernels.append(k)
        self.externs.update(externs)
        self.fallbacks.update(fallbacks)

    def summary(self):
        return {'kernels': self.kernels, 'externs': sorted(self.externs),
                'fallbacks': sorted(self.fallbacks), 'modules': self.modules,
                'k2': sorted(self.k2)}


def install():
    from torch._inductor.codecache import PyCodeCache
    orig = PyCodeCache.load_by_key_path.__func__

    def load_by_key_path(cls, key, path, *args, **kwargs):
        if _RECORD is not None:
            try:
                with open(path) as f:
                    _RECORD.add(f.read())
            except OSError:
                pass
        return orig(cls, key, path, *args, **kwargs)

    PyCodeCache.load_by_key_path = classmethod(load_by_key_path)


def start():
    global _RECORD
    _RECORD = Recorder()
    return _RECORD


def stop():
    global _RECORD
    rec, _RECORD = _RECORD, None
    return rec.summary() if rec else None
