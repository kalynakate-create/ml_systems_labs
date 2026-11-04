"""Pure-Python sanity checks for the Value engine (no PyTorch needed).

Covers: basic ops building a graph, gradient accumulation when a node is
used more than once (the classic bug backward() must avoid), and ReLU.
"""

from autograd import Value


def test_graph_construction():
    a = Value(2.0)
    b = Value(3.0)
    c = a * b + a
    assert c._op == "+"
    assert c.data == 8.0


def test_gradient_accumulation_shared_node():
    # a is used twice; its gradient must accumulate, not overwrite.
    a = Value(3.0)
    b = a + a  # d(b)/d(a) = 2
    b.backward()
    assert a.grad == 2.0, f"expected grad 2.0, got {a.grad}"


def test_relu_backward():
    a = Value(-1.0)
    b = Value(2.0)
    out = (a + b).relu()  # a+b = 1 > 0, relu passes gradient through
    out.backward()
    assert a.grad == 1.0
    assert b.grad == 1.0

    a2 = Value(-5.0)
    b2 = Value(1.0)
    out2 = (a2 + b2).relu()  # a2+b2 = -4 <= 0, relu blocks gradient
    out2.backward()
    assert a2.grad == 0.0
    assert b2.grad == 0.0


def test_power_and_chain_rule():
    x = Value(4.0)
    y = x ** 2  # dy/dx = 2x = 8
    y.backward()
    assert abs(x.grad - 8.0) < 1e-9


def test_topological_order_visits_each_node_once_per_path():
    a = Value(1.0)
    b = a * 2
    c = a * 3
    d = b + c  # d/da = 2 + 3 = 5
    d.backward()
    assert abs(a.grad - 5.0) < 1e-9


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed.")
