# Lab 5: Frameworks and automatic differentiation

## Setup

- Software: Linux (cloud container), Python 3.13, PyTorch 2.15.0+cu132 (CUDA runtime packages
  present only to satisfy the wheel's import-time `dlopen` checks — no GPU in this environment, all
  tensors ran on CPU), numpy 2.5.3, scikit-learn 1.9.1
- Code: `autograd.py` (the `Value` engine), `test_engine.py` (pure-Python unit tests, no PyTorch
  needed), `validate_gradients.py` (task 4), `train_moons.py` (task 5), `compile_bench.py` (task 6)
- Raw numbers below are copied verbatim from each script's stdout; every script is deterministic
  (fixed seeds) and reproduces the same numbers on rerun except for the wall-clock timings, which
  vary by a few percent run to run.

## 1. Value node design [25]

`Value` (`autograd.py`) stores four things per node: `data` (the scalar), `grad` (accumulator,
starts at 0), `_parents` (a tuple of the `Value`s that produced it), and `_backward` (a zero-argument
closure holding the local derivative rule for this specific node — set once, at construction time, by
whichever operator built the node). `_op` is kept only for debugging/printing, not used by backward().

```python
class Value:
    def __init__(self, data, _parents=(), _op=""):
        self.data = float(data)
        self.grad = 0.0
        self._parents = _parents
        self._op = _op
        self._backward = lambda: None
```

The default `_backward` is a no-op, so leaf nodes (inputs, parameters) created with no parents
require no special-casing in `backward()` — they just never get their gradient pushed anywhere
further back.

## 2. Forward ops and graph construction [20]

`+`, `*`, `**` (int/float exponent only), and `relu()` are implemented as methods that (a) compute
the forward value and (b) attach a `_backward` closure that knows the local derivative of *that*
op, closing over the specific input/output `Value` objects involved:

| Op | Forward | Local derivative (in `_backward`) |
|---|---|---|
| `a + b` | `a.data + b.data` | `da = 1`, `db = 1` |
| `a * b` | `a.data * b.data` | `da = b.data`, `db = a.data` |
| `a ** k` | `a.data ** k` | `da = k * a.data**(k-1)` |
| `a.relu()` | `max(0, a.data)` | `da = 1` if `out.data > 0` else `0` |

Every one of these passes `(self, other)` or `(self,)` as `_parents` to the output `Value`, so a
chain of these calls builds up the DAG implicitly during the forward pass — there is no separate
"graph-building mode"; constructing the result *is* constructing the graph. `sigmoid()` and `log()`
(needed for task 5's BCE loss) are added the same way, plus `-`, `/`, `sum()` as thin wrappers around
the four primitives so training code can read naturally (`sum()` on a single scalar `Value` is the
identity, since the lab's graded expression in task 4 only ever reduces a single scalar).

Constants are coerced automatically (`Value._coerce`), so `a * 2` and `2 * a` both work via
`__rmul__`, without the literal `2` becoming a graph node that needs a gradient.

## 3. Backward pass [25]

`backward()` on the output node:

1. Builds a topological order with a recursive DFS (`build()`), visiting all parents of a node
   before appending the node itself to `topo`, and marking nodes visited by `id()` so a value used
   more than once is only processed once.
2. Sets `self.grad = 1.0` on the output (dL/dL = 1), *after* building `topo` (order doesn't matter
   here since `build` doesn't read `.grad`).
3. Walks `reversed(topo)` and calls each node's `_backward()`, which reads `out.grad` and does
   `parent.grad += local_derivative * out.grad` — **accumulates**, never assigns with `=`.

The accumulate-not-overwrite rule is the one place this task is easy to get wrong (a node used
twice as both terms of an addition, or shared between two branches of the graph, must sum both
contributions). `test_engine.py::test_gradient_accumulation_shared_node` checks it directly:
`b = a + a` on `a = Value(3.0)` must give `a.grad == 2.0`, not `1.0` — a `=` instead of `+=` in any
`_backward` would read `0.0` or `1.0` depending on traversal order and silently produce wrong
gradients only on shared nodes, which is exactly the bug class this test targets.

`test_engine.py` — 5/5 pure-Python checks pass, no PyTorch required for any of them:

```
PASS test_graph_construction
PASS test_gradient_accumulation_shared_node
PASS test_relu_backward
PASS test_power_and_chain_rule
PASS test_topological_order_visits_each_node_once_per_path

5/5 tests passed.
```

## 4. Validation against PyTorch and numerical gradients [10]

`validate_gradients.py` runs `((a*b + c)**2).relu().sum()` with `a=-2, b=3, c=1` through the `Value`
engine, through PyTorch autograd (`requires_grad=True` tensors), and through central-difference
numerical differentiation (`h=1e-6`):

```
Value engine : out=25.000000 grads=(-30.0, 20.0, -10.0)
PyTorch      : out=25.000000 grads=(-30.0, 20.0, -10.0)
Numerical    : out=25.000000 grads=(-30.000000000640625, 20.00000000279556, -10.00000000139778)

max abs diff vs PyTorch   : 0.000e+00
max abs diff vs numerical : 2.796e-09

PASS: Value engine matches PyTorch autograd and numerical gradients (<1e-6).
```

The `Value` engine matches PyTorch **exactly** (both do the same float64/float32-equivalent chain
rule arithmetic in the same order for this expression) and matches the numerical gradient to
`2.8e-9`, three orders of magnitude inside the `1e-6` requirement — the residual is the expected
`O(h²)` central-difference truncation error, not an engine bug.

## 5. make_moons training comparison [15]

A 2→8→1 MLP (`relu` hidden layer, `sigmoid` output, BCE loss, plain SGD, lr=0.1, 50 epochs,
200 samples from `sklearn.datasets.make_moons(noise=0.1, random_state=0)`) was trained twice: once
on the `Value` engine (scalar ops, one `Value` per weight and per feature, forward+backward is pure
Python object graph traversal) and once as the equivalent `nn.Linear`×2 PyTorch model on batched
tensors. Median of 5 runs each:

```
Value engine : median 10.5851s over 5 runs (final loss 0.5189)
PyTorch      : median 0.0245s over 5 runs (final loss 0.5370)
PyTorch is 432.4x faster than the scalar Value engine for this 200-sample, 50-epoch training loop.
```

**Why 432x, not some smaller framework-overhead number.** This is architecture, not just constant
factors: the `Value` engine does one Python-level object allocation and one closure call per scalar
multiply-add, so a single forward+backward pass over 200 samples × (2×8 + 8×1) weights is thousands
of individual Python-interpreted operations; PyTorch's `nn.Linear` does the same math as two BLAS
`gemm` calls over the whole batch. The gap is the classic case study in Reddi §7.3–7.4 for why
tensor frameworks exist at all — the `Value` engine is correct (§4 above) but architecturally cannot
close this gap without becoming a tensor engine itself.

**Caveat on the final-loss numbers.** 0.5189 vs 0.5370 are *not* meant to show which trains
better — the two models start from different random weight initializations (Python's `random.Random`
vs `torch.manual_seed`, no shared RNG), so their optimization trajectories diverge from step one
even with identical architecture, data, learning rate and epoch count. The final-loss numbers are
reported only as a sanity check that both models are actually learning (loss drops from ~0.66 at
epoch 0 to ~0.52 by epoch 40 for the `Value` engine, see §3 run log), not as a head-to-head accuracy
comparison.

## 6. Eager vs compiled/traced execution [20]

`compile_bench.py` builds a small 2-layer MLP (64→128→16, batch 256) and inspects its
`torch.jit.trace` graph:

```
graph(%self.1 : __torch__.SmallModel,
      %x : Float(256, 64, strides=[64, 1], requires_grad=0, device=cpu)):
  %l2 : __torch__.torch.nn.modules.linear.___torch_mangle_0.Linear = prim::GetAttr[name="l2"](%self.1)
  %l1 : __torch__.torch.nn.modules.linear.Linear = prim::GetAttr[name="l1"](%self.1)
  %27 : Tensor = prim::CallMethod[name="forward"](%l1, %x)
  %input : Float(256, 128, strides=[128, 1], requires_grad=0, device=cpu) = aten::relu(%27)
  %28 : Tensor = prim::CallMethod[name="forward"](%l2, %input)
  return (%28)
```

Median forward-pass latency, 10-iteration warm-up then 100 timed calls:

```
median eager forward   : 72.2 us
median traced forward  : 71.5 us
median compiled forward: 86.6 us
```

**`torch.compile` was *slower* than eager here**, not faster. For a model this small, eager
dispatch is already near the floor set by Python call overhead plus two small `gemm`s; `torch.compile`
(Dynamo + Inductor) adds per-call guard checks (shape/dtype/device specialization validation) before
it can replay the compiled kernel, and at this size there is no elementwise-fusion or kernel-launch
savings large enough to pay for those guard checks. `torch.jit.trace` has no such per-call guard
overhead (it's a fixed, already-specialized graph), which is why it lands within noise of eager
instead of behind it. This matches Reddi §7.7–7.8's point that compilation wins scale with graph
size/compute intensity, not just "is compiled code faster than interpreted code" in general.

**Tensor shape / dtype / contiguity:**

```
x            : shape=(64, 128) dtype=torch.float32 contiguous=True
x.t()        : shape=(128, 64) dtype=torch.float32 contiguous=False
```

Non-contiguous-view matmul overhead (64×128 @ 128×32 vs the same shape built from a transposed,
non-contiguous view):

```
median matmul, contiguous rhs    : 6.5 us
median matmul, non-contiguous rhs: 7.1 us
non-contiguous overhead: +10.3%
```

`.t()` only swaps strides — it does not copy — so `x.t()` is "free" to produce but every subsequent
op that cannot exploit the transposed memory layout pays a small, consistent penalty (here +10.3%)
for strided memory access instead of a linear scan. At this tensor size (well within L2 cache) the
penalty is modest; it grows substantially on larger tensors where strided access defeats
cache-line prefetching, which is why `.contiguous()` calls before hot loops are a standard
PyTorch performance idiom.

## Requirement checklist

| Requirement (from lab manual) | Where verified |
|---|---|
| `Value`: data, grad, parents, local derivative rule | `autograd.py: Value.__init__` |
| `+`, `*`, `**`, `relu` build a graph during forward | `autograd.py`: `__add__`, `__mul__`, `__pow__`, `relu`; `test_engine.py::test_graph_construction` |
| Topological sort before backward | `autograd.py: Value.backward` → `build()` |
| Output gradient set to 1 | `backward()`: `self.grad = 1.0` |
| Nodes visited in reverse topological order | `for v in reversed(topo)` |
| Gradients accumulated, not overwritten | `+=` in every `_backward` closure; `test_engine.py::test_gradient_accumulation_shared_node` |
| Max abs diff vs PyTorch / numerical < 1e-6 | `validate_gradients.py`: `0.0` / `2.8e-9` |
| 2→8→1 sigmoid/BCE trained on `make_moons`, timed vs PyTorch, median of 5 | `train_moons.py` |
| Eager vs compiled/traced timing, after warm-up | `compile_bench.py: bench_eager_vs_compiled` |
| Tensor shape/dtype/contiguity inspected; non-contiguous cost measured | `compile_bench.py: inspect_contiguity` |
