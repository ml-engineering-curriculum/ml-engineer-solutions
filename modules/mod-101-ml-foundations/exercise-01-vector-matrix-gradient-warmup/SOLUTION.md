# SOLUTION — Exercise 01: Vector, matrix, and gradient warm-up

> Reference solution for
> [`lessons/mod-101-ml-foundations/exercises/exercise-01-vector-matrix-gradient-warmup.md`](https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-01-vector-matrix-gradient-warmup.md)
> in the paired learning repo. Read it only after attempting your own
> submission.

## 1. Solution overview

The exercise is an **implementation drill** on the three operations
every ML engineer leans on before touching a framework: vector/matrix
algebra, broadcasting, and gradient computation (analytical + numerical).
The deliverable is a small NumPy module plus tests that:

1. Compute standard vector/matrix primitives without `for` loops over
   elements.
2. Derive the gradient of a scalar-valued loss analytically.
3. Verify the analytical gradient against a central-difference numerical
   gradient to a tight tolerance.

The reference solution is organised as three files:

| File | Role |
| --- | --- |
| `linear_algebra.py` | Vector/matrix primitives: dot, norm, projection, matrix-vector product, broadcasting examples. |
| `gradients.py` | Analytical gradient of least-squares loss + central-difference checker. |
| `tests/` | `pytest` coverage of shape, value, and gradient-check tolerance. |

Three non-obvious decisions:

- **Use `np.random.default_rng(seed)`, not `np.random.seed`.** The legacy
  global generator is explicitly discouraged in the
  [NumPy random guide](https://numpy.org/doc/stable/reference/random/index.html).
- **Central differences for numerical gradient.** Forward differences
  have $O(h)$ error; central differences have $O(h^2)$, which is the
  difference between a passing and failing gradient check at
  reasonable step sizes. See
  [`numpy.gradient`](https://numpy.org/doc/stable/reference/generated/numpy.gradient.html)
  (used as a reference for the central-difference formula, not for
  computing the gradient of our loss).
- **Relative tolerance in the check.** Absolute tolerance breaks when
  weights are small; `np.allclose(..., atol=1e-6, rtol=1e-5)` is the
  convention and matches
  [`numpy.allclose`](https://numpy.org/doc/stable/reference/generated/numpy.allclose.html)'s
  default behaviour.

<!-- needs-research: Confirm against learning lesson that the target loss is ordinary least squares and the target primitives list matches. -->

## 2. Worked answer or implementation

### Part A — `linear_algebra.py`

```python
# linear_algebra.py
from __future__ import annotations
import numpy as np


def dot(x: np.ndarray, y: np.ndarray) -> float:
    """Inner product of two 1-D vectors."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or x.shape != y.shape:
        raise ValueError("dot expects two 1-D arrays of equal length")
    return float(x @ y)


def l2_norm(x: np.ndarray) -> float:
    """Euclidean norm. Thin wrapper on numpy.linalg.norm for readability."""
    x = np.asarray(x, dtype=np.float64)
    return float(np.linalg.norm(x))


def project(x: np.ndarray, onto: np.ndarray) -> np.ndarray:
    """Orthogonal projection of x onto the line spanned by ``onto``.

    proj_u(x) = (x . u / u . u) * u

    Raises if ``onto`` is the zero vector (projection undefined).
    """
    x = np.asarray(x, dtype=np.float64)
    u = np.asarray(onto, dtype=np.float64)
    denom = float(u @ u)
    if denom == 0.0:
        raise ValueError("cannot project onto the zero vector")
    return (x @ u / denom) * u


def mat_vec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Matrix-vector product. Keeps shape (m,) when A is (m, n)."""
    A = np.asarray(A, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    if A.ndim != 2 or x.ndim != 1 or A.shape[1] != x.shape[0]:
        raise ValueError("shapes do not line up for A @ x")
    return A @ x


def row_normalise(A: np.ndarray) -> np.ndarray:
    """Divide each row by its L2 norm using broadcasting. Zero rows are
    left as zeros rather than producing NaN."""
    A = np.asarray(A, dtype=np.float64)
    if A.ndim != 2:
        raise ValueError("row_normalise expects a 2-D array")
    norms = np.linalg.norm(A, axis=1, keepdims=True)  # shape (m, 1)
    safe = np.where(norms == 0, 1.0, norms)
    return A / safe
```

Why these primitives:

- `x @ y` for dot product, `A @ x` for mat-vec. The `@` operator is the
  official NumPy linear-algebra operator per
  [NEP 465 / PEP 465](https://numpy.org/neps/nep-0030-duck-array-protocol.html)
  and reads closer to the maths than `np.dot`.
- `keepdims=True` keeps `norms` as `(m, 1)` so broadcasting with the
  `(m, n)` matrix is explicit — see
  [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html).
- Zero-norm rows are sent to zero, not NaN, to keep the function
  composable in pipelines.

### Part B — `gradients.py` (analytical + numerical)

Target loss: **ordinary least squares** on a design matrix $X \in
\mathbb{R}^{n\times d}$, response $y \in \mathbb{R}^{n}$, weights
$w \in \mathbb{R}^{d}$.

$$
L(w) = \tfrac{1}{2n} \lVert Xw - y \rVert_2^2
$$

Gradient:

$$
\nabla_w L(w) = \tfrac{1}{n} X^\top (Xw - y)
$$

Derivation (chain rule):

1. Let $r = Xw - y$. Then $L = \tfrac{1}{2n} r^\top r$.
2. $\partial L / \partial r = \tfrac{1}{n} r$.
3. $\partial r / \partial w = X$ (Jacobian).
4. By the chain rule, $\nabla_w L = X^\top (\tfrac{1}{n} r) = \tfrac{1}{n} X^\top (Xw - y)$.

```python
# gradients.py
from __future__ import annotations
from typing import Callable
import numpy as np


def mse_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """L(w) = (1/2n) * ||Xw - y||^2"""
    r = X @ w - y
    return float(0.5 * (r @ r) / X.shape[0])


def mse_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Analytical gradient:  (1/n) * X.T @ (Xw - y)"""
    return (X.T @ (X @ w - y)) / X.shape[0]


def numerical_grad(
    f: Callable[[np.ndarray], float], w: np.ndarray, h: float = 1e-5
) -> np.ndarray:
    """Central-difference numerical gradient.

    df/dw_i ~= (f(w + h e_i) - f(w - h e_i)) / (2h)

    Central differences have O(h^2) error, so at h=1e-5 the numerical
    and analytical gradients agree to ~1e-9 on well-scaled problems.
    """
    w = np.asarray(w, dtype=np.float64).copy()
    g = np.zeros_like(w)
    for i in range(w.size):
        orig = w[i]
        w[i] = orig + h
        fp = f(w)
        w[i] = orig - h
        fm = f(w)
        w[i] = orig
        g[i] = (fp - fm) / (2.0 * h)
    return g


def gradient_check(
    f: Callable[[np.ndarray], float],
    grad_f: Callable[[np.ndarray], np.ndarray],
    w: np.ndarray,
    h: float = 1e-5,
    atol: float = 1e-6,
    rtol: float = 1e-5,
) -> bool:
    """Return True iff analytical and numerical gradients agree."""
    g_num = numerical_grad(f, w, h=h)
    g_ana = grad_f(w)
    return bool(np.allclose(g_ana, g_num, atol=atol, rtol=rtol))
```

Notes:

- The `for` loop in `numerical_grad` is over **parameters**, not over
  training examples, and runs `2 * d` forward passes total. That is the
  standard gradient-check pattern and is $O(d \cdot \text{cost}(f))$,
  which is why you only use it to verify, never to train.
- `h = 1e-5` is a safe default: below $\sim 10^{-7}$, floating-point
  cancellation dominates; above $\sim 10^{-3}$, truncation error
  dominates.
- The check uses both `atol` and `rtol` — `np.allclose` tests
  `|a - b| <= atol + rtol * |b|`, which is the right criterion when
  gradient magnitudes vary across components.

### Part C — tests

```python
# tests/test_linear_algebra.py
import numpy as np
import pytest
from linear_algebra import dot, l2_norm, project, mat_vec, row_normalise


def test_dot_matches_numpy():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(5)
    y = rng.standard_normal(5)
    np.testing.assert_allclose(dot(x, y), x @ y)


def test_l2_norm_matches_numpy():
    x = np.array([3.0, 4.0])
    assert l2_norm(x) == pytest.approx(5.0)


def test_project_onto_axis():
    x = np.array([2.0, 3.0])
    u = np.array([1.0, 0.0])
    np.testing.assert_allclose(project(x, u), [2.0, 0.0])


def test_project_zero_raises():
    with pytest.raises(ValueError):
        project(np.array([1.0, 2.0]), np.zeros(2))


def test_mat_vec_shape():
    A = np.arange(6).reshape(2, 3).astype(float)
    x = np.array([1.0, 1.0, 1.0])
    out = mat_vec(A, x)
    assert out.shape == (2,)
    np.testing.assert_allclose(out, [3.0, 12.0])


def test_row_normalise_unit_rows():
    A = np.array([[3.0, 4.0], [0.0, 0.0], [1.0, 0.0]])
    out = row_normalise(A)
    # Row 0: unit; row 1: left as zero (no NaN); row 2: already unit.
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), [1.0, 0.0, 1.0])
    assert not np.isnan(out).any()
```

```python
# tests/test_gradients.py
import numpy as np
from gradients import mse_loss, mse_grad, numerical_grad, gradient_check


def _rand_problem(seed: int = 0, n: int = 50, d: int = 4):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    w_true = rng.standard_normal(d)
    y = X @ w_true + 0.1 * rng.standard_normal(n)
    return X, y


def test_mse_loss_nonnegative():
    X, y = _rand_problem()
    w = np.zeros(X.shape[1])
    assert mse_loss(w, X, y) >= 0.0


def test_mse_grad_zero_at_optimum():
    X, y = _rand_problem()
    w_star, *_ = np.linalg.lstsq(X, y, rcond=None)
    g = mse_grad(w_star, X, y)
    np.testing.assert_allclose(g, np.zeros_like(g), atol=1e-8)


def test_mse_grad_matches_numerical():
    X, y = _rand_problem()
    w = np.array([0.5, -0.3, 1.0, 0.0])
    assert gradient_check(
        lambda ww: mse_loss(ww, X, y),
        lambda ww: mse_grad(ww, X, y),
        w,
    )


def test_numerical_grad_handles_single_param():
    f = lambda w: float((w[0] - 3.0) ** 2)
    g = numerical_grad(f, np.array([5.0]))
    np.testing.assert_allclose(g, [4.0], atol=1e-6)
```

## 3. Validation steps

```bash
uv sync                       # or: pip install numpy pytest
uv run pytest -q              # all tests green
```

Spot checks:

1. `grep -n "np.random.seed" .` — should return nothing (use
   `default_rng` only).
2. `grep -n "for .* in" linear_algebra.py` — should return nothing
   (vectorise everything in Part A).
3. In a REPL:

   ```python
   import numpy as np
   from gradients import gradient_check, mse_loss, mse_grad
   rng = np.random.default_rng(1)
   X = rng.standard_normal((100, 5)); y = rng.standard_normal(100)
   w = rng.standard_normal(5)
   assert gradient_check(lambda ww: mse_loss(ww, X, y),
                         lambda ww: mse_grad(ww, X, y), w)
   ```

   Pass means the analytical derivation is correct.

## 4. Rubric or review checklist

| Dimension | Looking for | Weight |
| --- | --- | --- |
| Shape discipline | Every primitive validates input shapes with a clear error message | 10 |
| Vectorisation | No Python-level loops over elements in Part A | 15 |
| Correctness | All primitives match NumPy reference values on random inputs | 20 |
| Derivation | OLS gradient derived step-by-step; dimensions tracked | 15 |
| Numerical gradient | Central differences, sensible default `h`, parameter-level loop only | 10 |
| Gradient check | Uses both `atol` and `rtol`; agrees to tight tolerance on multi-dim `w` | 15 |
| Edge cases | Zero-vector projection raises; zero-norm row normalises to zero, not NaN | 10 |
| Tests | ≥ 1 test per function; seeded RNG; gradient check included | 5 |

Binary review checklist:

- [ ] `uv run pytest -q` green on a fresh clone.
- [ ] No `np.random.seed` anywhere.
- [ ] No `for` loop over array elements in the linear-algebra module.
- [ ] `gradient_check` passes on a non-trivial `w` for OLS.
- [ ] Zero-vector projection raises; zero-row `row_normalise` returns zeros without NaN.
- [ ] Derivation of $\nabla L$ written out, not just the final formula.

## 5. Common mistakes

1. **Forward differences for the gradient check.**
   $[f(w+h) - f(w)] / h$ is $O(h)$-accurate. At $h = 10^{-5}$ it
   disagrees with a correct analytical gradient by $\sim 10^{-5}$,
   which looks like a bug. Use central differences.
2. **Picking `h` too small.** $h = 10^{-10}$ puts you inside the
   floating-point noise floor; the numerical gradient becomes random.
   $10^{-5}$ is the sweet spot for `float64`.
3. **Absolute-only tolerance in `np.allclose`.** Works for order-one
   weights; fails silently when weights are $\sim 10^{-3}$. Always
   include `rtol`.
4. **Forgetting the $1/n$ in the MSE gradient.** $X^\top X w - X^\top y$
   is the gradient of the *un-scaled* sum of squares. The exercise
   defines the loss as the mean, so divide by $n$.
5. **Looping over rows for matrix-vector product.** `A @ x` is one call
   into BLAS; a Python loop is 100–1000× slower and buys nothing.
6. **Using `np.random.seed(0)`.** Global, mutable, leaks across tests.
   `np.random.default_rng(0)` is the current NumPy recommendation.
7. **Dividing by `np.linalg.norm` without masking zero rows.** Produces
   NaN; those NaNs then propagate through every downstream operation.

## 6. References

Local exercise context:

- Learning exercise —
  <https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-01-vector-matrix-gradient-warmup.md>

Official project documentation:

- NumPy user guide — <https://numpy.org/doc/stable/user/index.html>
- NumPy broadcasting — <https://numpy.org/doc/stable/user/basics.broadcasting.html>
- NumPy random Generator — <https://numpy.org/doc/stable/reference/random/index.html>
- `numpy.linalg.norm` — <https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html>
- `numpy.allclose` — <https://numpy.org/doc/stable/reference/generated/numpy.allclose.html>
- `numpy.gradient` (reference for central-difference formula) —
  <https://numpy.org/doc/stable/reference/generated/numpy.gradient.html>
- pytest fixtures — <https://docs.pytest.org/en/stable/explanation/fixtures.html>
