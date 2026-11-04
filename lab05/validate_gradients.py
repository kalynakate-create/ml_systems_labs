"""Part 4: validate the scalar engine against PyTorch autograd and numerical gradients.

Expression under test: ((a*b + c)**2).relu().sum()
Requirement: max absolute difference < 1e-6 vs both PyTorch autograd and
central-difference numerical gradients.
"""

import torch

from autograd import Value

INPUTS = (-2.0, 3.0, 1.0)


def expr_value(a, b, c):
    out = ((a * b + c) ** 2).relu().sum()
    return out


def run_value_engine(a0, b0, c0):
    a, b, c = Value(a0), Value(b0), Value(c0)
    out = expr_value(a, b, c)
    out.backward()
    return out.data, (a.grad, b.grad, c.grad)


def run_torch(a0, b0, c0):
    a = torch.tensor(a0, requires_grad=True)
    b = torch.tensor(b0, requires_grad=True)
    c = torch.tensor(c0, requires_grad=True)
    out = ((a * b + c) ** 2).relu().sum()
    out.backward()
    return out.item(), (a.grad.item(), b.grad.item(), c.grad.item())


def f_plain(a0, b0, c0):
    x = (a0 * b0 + c0) ** 2
    return x if x > 0 else 0.0


def numerical_grad(a0, b0, c0, h=1e-6):
    da = (f_plain(a0 + h, b0, c0) - f_plain(a0 - h, b0, c0)) / (2 * h)
    db = (f_plain(a0, b0 + h, c0) - f_plain(a0, b0 - h, c0)) / (2 * h)
    dc = (f_plain(a0, b0, c0 + h) - f_plain(a0, b0, c0 - h)) / (2 * h)
    return f_plain(a0, b0, c0), (da, db, dc)


def main():
    a0, b0, c0 = INPUTS

    val_out, val_grads = run_value_engine(a0, b0, c0)
    torch_out, torch_grads = run_torch(a0, b0, c0)
    num_out, num_grads = numerical_grad(a0, b0, c0)

    print(f"inputs: a={a0}, b={b0}, c={c0}")
    print(f"Value engine : out={val_out:.6f} grads={val_grads}")
    print(f"PyTorch      : out={torch_out:.6f} grads={torch_grads}")
    print(f"Numerical    : out={num_out:.6f} grads={num_grads}")

    diffs_vs_torch = [abs(v - t) for v, t in zip(val_grads, torch_grads)]
    diffs_vs_numerical = [abs(v - n) for v, n in zip(val_grads, num_grads)]
    max_diff_torch = max(diffs_vs_torch + [abs(val_out - torch_out)])
    max_diff_numerical = max(diffs_vs_numerical + [abs(val_out - num_out)])

    print(f"\nmax abs diff vs PyTorch   : {max_diff_torch:.3e}")
    print(f"max abs diff vs numerical : {max_diff_numerical:.3e}")

    assert max_diff_torch < 1e-6, "Value engine does not match PyTorch within tolerance"
    assert max_diff_numerical < 1e-6, "Value engine does not match numerical gradient within tolerance"
    print("\nPASS: Value engine matches PyTorch autograd and numerical gradients (<1e-6).")


if __name__ == "__main__":
    main()
