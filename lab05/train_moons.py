"""Part 5: train a tiny 2->8->1 sigmoid MLP on make_moons with BCE loss,
once using the scalar Value engine and once using PyTorch, and compare
wall-clock training speed (median of 5 runs).
"""

import random
import statistics
import time

import torch
import torch.nn as nn
from sklearn.datasets import make_moons

from autograd import Value

N_SAMPLES = 200
N_EPOCHS = 50
LR = 0.1
HIDDEN = 8
SEED = 0
N_RUNS = 5


def get_data():
    X, y = make_moons(n_samples=N_SAMPLES, noise=0.1, random_state=SEED)
    return X, y


# ---------------------------------------------------------------- Value MLP
class ValueLayer:
    def __init__(self, nin, nout, rng):
        self.w = [[Value(rng.uniform(-1, 1) / nin ** 0.5) for _ in range(nin)] for _ in range(nout)]
        self.b = [Value(0.0) for _ in range(nout)]

    def __call__(self, x):
        outs = []
        for wi, bi in zip(self.w, self.b):
            act = bi
            for wij, xj in zip(wi, x):
                act = act + wij * xj
            outs.append(act)
        return outs

    def parameters(self):
        return [p for wi in self.w for p in wi] + self.b


class ValueMLP:
    def __init__(self, nin, nhidden, nout, rng):
        self.l1 = ValueLayer(nin, nhidden, rng)
        self.l2 = ValueLayer(nhidden, nout, rng)

    def __call__(self, x):
        h = [v.relu() for v in self.l1(x)]
        o = self.l2(h)[0]
        return o.sigmoid()

    def parameters(self):
        return self.l1.parameters() + self.l2.parameters()


def bce_loss(pred, target):
    eps = 1e-7
    p = pred
    # clamp via plain python since Value has no clamp; add eps inside log args
    return -(target * _log(p + eps) + (1 - target) * _log(1 - p + eps))


def _log(value: Value) -> Value:
    import math
    out = Value(math.log(value.data), (value,), "log")

    def _backward():
        value.grad += (1.0 / value.data) * out.grad

    out._backward = _backward
    return out


def train_value_engine(X, y):
    rng = random.Random(SEED)
    model = ValueMLP(2, HIDDEN, 1, rng)
    params = model.parameters()

    start = time.perf_counter()
    for epoch in range(N_EPOCHS):
        total_loss = Value(0.0)
        for xi, yi in zip(X, y):
            x = [Value(float(v)) for v in xi]
            pred = model(x)
            total_loss = total_loss + bce_loss(pred, float(yi))

        loss = total_loss * (1.0 / len(X))

        for p in params:
            p.grad = 0.0
        loss.backward()
        for p in params:
            p.data -= LR * p.grad
    elapsed = time.perf_counter() - start
    return elapsed, loss.data


# ---------------------------------------------------------------- PyTorch MLP
class TorchMLP(nn.Module):
    def __init__(self, nin, nhidden, nout):
        super().__init__()
        self.l1 = nn.Linear(nin, nhidden)
        self.l2 = nn.Linear(nhidden, nout)

    def forward(self, x):
        h = torch.relu(self.l1(x))
        return torch.sigmoid(self.l2(h)).squeeze(-1)


def train_torch(X, y):
    torch.manual_seed(SEED)
    model = TorchMLP(2, HIDDEN, 1)
    opt = torch.optim.SGD(model.parameters(), lr=LR)
    loss_fn = nn.BCELoss()

    Xt = torch.tensor(X, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)

    start = time.perf_counter()
    for epoch in range(N_EPOCHS):
        opt.zero_grad()
        pred = model(Xt)
        loss = loss_fn(pred, yt)
        loss.backward()
        opt.step()
    elapsed = time.perf_counter() - start
    return elapsed, loss.item()


def main():
    X, y = get_data()

    value_times, torch_times = [], []
    value_final_loss = torch_final_loss = None

    for _ in range(N_RUNS):
        t, loss = train_value_engine(X, y)
        value_times.append(t)
        value_final_loss = loss

    for _ in range(N_RUNS):
        t, loss = train_torch(X, y)
        torch_times.append(t)
        torch_final_loss = loss

    print(f"Value engine : median {statistics.median(value_times):.4f}s over {N_RUNS} runs "
          f"(final loss {value_final_loss:.4f})")
    print(f"PyTorch      : median {statistics.median(torch_times):.4f}s over {N_RUNS} runs "
          f"(final loss {torch_final_loss:.4f})")
    speedup = statistics.median(value_times) / statistics.median(torch_times)
    print(f"PyTorch is {speedup:.1f}x faster than the scalar Value engine "
          f"for this {N_SAMPLES}-sample, {N_EPOCHS}-epoch training loop.")


if __name__ == "__main__":
    main()
