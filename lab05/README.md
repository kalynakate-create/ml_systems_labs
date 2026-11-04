# Lab 5: Frameworks and Automatic Differentiation

Scalar automatic-differentiation engine with graph construction, topological
backpropagation, and a comparison against PyTorch (eager, traced, and
compiled execution).

## Files

- `autograd.py` — the `Value` node: stores `data`, `grad`, parent nodes, and
  a local backward rule per operator. Implements `+`, `*`, `**`, `relu`,
  `sigmoid`, and the derived `-`, `/`. `backward()` topologically sorts the
  graph, seeds the output gradient to 1, then walks nodes in reverse
  order, **accumulating** (not overwriting) gradients at shared nodes.
- `test_engine.py` — pure-Python sanity checks (no PyTorch needed): graph
  construction, gradient accumulation on a node used twice, ReLU gating,
  power/chain rule, and a diamond-shaped graph.
- `validate_gradients.py` — Part 4. Validates
  `((a*b + c)**2).relu().sum()` against PyTorch autograd and central-difference
  numerical gradients; asserts max absolute difference `< 1e-6`.
- `train_moons.py` — Part 5. Trains a 2→8→1 sigmoid MLP with BCE loss on
  `make_moons`, once with the `Value` engine and once with PyTorch, and
  reports median wall-clock time over 5 runs each.
- `compile_bench.py` — Part 6. Prints the traced graph of a small PyTorch
  model, times eager vs `torch.compile` (falling back to `torch.jit.trace`
  if compilation isn't supported in this environment) after warm-up, and
  measures how a non-contiguous tensor view changes matmul speed.

## Running

```bash
pip install torch scikit-learn
python3 test_engine.py
python3 validate_gradients.py
python3 train_moons.py
python3 compile_bench.py
```

## Graded evidence

### Autograd engine matching PyTorch

`validate_gradients.py` on `((a*b + c)**2).relu().sum()` with `a=-2, b=3, c=1`:

```
Value engine : out=25.000000 grads=(-30.0, 20.0, -10.0)
PyTorch      : out=25.000000 grads=(-30.0, 20.0, -10.0)
Numerical    : out=25.000000 grads=(-30.000000000640625, 20.00000000279556, -10.00000000139778)

max abs diff vs PyTorch   : 0.000e+00
max abs diff vs numerical : 2.796e-09

PASS: Value engine matches PyTorch autograd and numerical gradients (<1e-6).
```

`test_engine.py` (5 pure-Python sanity checks: graph construction, gradient
accumulation on a shared node, ReLU gating, power/chain rule, diamond graph)
also passes 5/5.

### Eager vs compiled timings

`train_moons.py` — 2→8→1 sigmoid MLP, BCE loss, 200 `make_moons` samples,
50 epochs, median of 5 runs:

```
Value engine : median 10.5851s over 5 runs (final loss 0.5189)
PyTorch      : median 0.0245s over 5 runs (final loss 0.5370)
PyTorch is 432.4x faster than the scalar Value engine for this 200-sample, 50-epoch training loop.
```

`compile_bench.py` — small 2-layer MLP (64→128→16), batch 256, eager vs
`torch.jit.trace` vs `torch.compile`, median of 100 runs after 10-iteration
warm-up:

```
median eager forward   : 72.2 us
median traced forward  : 71.5 us
median compiled forward: 86.6 us
```

Non-contiguous tensor overhead (64×128 @ 128×32 matmul, contiguous vs a
transposed/non-contiguous view of the same shape):

```
x            : shape=(64, 128) dtype=torch.float32 contiguous=True
x.t()        : shape=(128, 64) dtype=torch.float32 contiguous=False

median matmul, contiguous rhs    : 6.5 us
median matmul, non-contiguous rhs: 7.1 us
non-contiguous overhead: +10.3%
```

### Note on when compilation helps

The scalar `Value` engine is ~430x slower than PyTorch on the same training
loop: every scalar op is a Python object allocation plus closure call, so
the interpreter overhead dominates even for a tiny 2→8→1 network — this is
exactly the tensor-vs-scalar framework overhead the lab is pointing at.

Within PyTorch itself, `torch.compile` was *slower* than eager (86.6us vs
72.2us) on this 64→128→16 MLP at batch size 256. Compilation pays off when
the per-call graph-replay/guard-check overhead is amortized over enough
actual compute — large models, big batches, or graphs with many fusible
elementwise ops. For a model this small, forward pass is already memory-
bandwidth/dispatch-bound in eager mode, so Dynamo's guard checks and the
compiled-graph dispatch path add pure overhead with nothing to fuse away.
Compilation would be expected to win as model/batch size grows, or when
the same shapes are replayed enough times to amortize the one-time
compile cost. Non-contiguous tensors (the transposed view) added a modest
+10% to matmul latency here, since PyTorch has to handle the irregular
stride pattern instead of reading contiguous memory.
