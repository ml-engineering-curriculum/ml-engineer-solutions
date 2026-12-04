# SOLUTION — Exercise 03: Loss functions and optimisation intuition

> Reference solution for
> [`lessons/mod-101-ml-foundations/exercises/exercise-03-loss-functions-and-optimization-intuition.md`](https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-03-loss-functions-and-optimization-intuition.md)
> in the paired learning repo. Read it only after attempting your own
> submission.

## 1. Solution overview

The exercise is an **implementation drill with a written postmortem**.
It covers three common losses — squared error (MSE), binary
cross-entropy (BCE / log-loss), and Huber — and then walks gradient
descent on each until the learner sees:

1. why cross-entropy needs numerical stabilisation,
2. why Huber is robust to outliers compared to MSE, and
3. why learning-rate choice dominates the optimisation trace.

Deliverables:

- A NumPy module with each loss and its analytical gradient.
- A gradient-descent runner that returns the loss trace per step.
- Three plots (or printed traces) comparing the losses and three
  learning rates.
- A short written answer to the three "intuition" prompts.

Reference solution layout:

| File | Role |
| --- | --- |
| `losses.py` | MSE, BCE, Huber + analytical gradients. All scalar-safe. |
| `gd.py` | Minimal gradient-descent loop with learning-rate and max-step arguments. |
| `tests/` | Loss correctness, gradient-check vs. central differences, GD convergence on a convex problem. |

Three non-obvious decisions:

- **Cross-entropy is computed via the logit, not the probability.**
  Passing probabilities close to 0 or 1 into `log` blows up to
  `-inf`. The reference solution uses
  [`scipy.special.logaddexp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logaddexp.html)
  so the loss stays stable for arbitrary logits; this mirrors the
  stable logistic-regression form in the
  [scikit-learn LogisticRegression docs](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression).
- **Huber uses the vectorised piecewise form.** `np.where(|r| <= δ, ...)`
  avoids a Python loop and the branch is correct on both sides.
- **Learning rate is checked against the problem's Lipschitz constant.**
  For MSE with design matrix $X$, gradient descent converges for
  $\eta \in (0, 2/L)$ where $L = \lambda_{\max}(X^\top X) / n$. The
  reference solution uses `np.linalg.eigvalsh` to compute $L$ and sets
  a safe default $\eta = 1/L$.

<!-- needs-research: Confirm the lesson's exact loss list; some versions include MAE and hinge loss. If MAE/hinge are required, extend `losses.py` accordingly. -->

## 2. Worked answer or implementation

### Part A — losses and gradients

Given predictions $\hat{y} \in \mathbb{R}^n$ and targets $y \in
\mathbb{R}^n$.

**MSE.**

$$
L_\text{MSE}(w) = \tfrac{1}{2n} \lVert Xw - y \rVert_2^2,
\qquad
\nabla_w L_\text{MSE} = \tfrac{1}{n} X^\top (Xw - y).
$$

**Binary cross-entropy (BCE).** Let $z = Xw$ (the *logit*), and
$\sigma(z) = 1 / (1 + e^{-z})$ (the *probability*). With $y \in \{0, 1\}$:

$$
L_\text{BCE}(w) = \tfrac{1}{n} \sum_i \mathrm{softplus}(z_i) - y_i z_i,
\qquad \mathrm{softplus}(z) = \log(1 + e^z).
$$

This form is numerically stable (never evaluates `log` of a number
near zero). The gradient is the familiar expression

$$
\nabla_w L_\text{BCE} = \tfrac{1}{n} X^\top (\sigma(z) - y).
$$

**Huber.** Define residuals $r = Xw - y$. With threshold $\delta > 0$:

$$
L_\text{Huber}(w) = \tfrac{1}{n} \sum_i
\begin{cases}
\tfrac{1}{2} r_i^2 & \text{if } |r_i| \le \delta, \\
\delta \lvert r_i \rvert - \tfrac{1}{2}\delta^2 & \text{otherwise}.
\end{cases}
$$

Gradient per residual: $r_i$ in the quadratic region,
$\delta \cdot \mathrm{sign}(r_i)$ in the linear region. In matrix
form, $\nabla_w L_\text{Huber} = \tfrac{1}{n} X^\top g$ where

$$
g_i =
\begin{cases}
r_i & |r_i| \le \delta, \\
\delta \cdot \mathrm{sign}(r_i) & |r_i| > \delta.
\end{cases}
$$

```python
# losses.py
from __future__ import annotations
import numpy as np
from scipy.special import expit, log1p


def mse_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    r = X @ w - y
    return float(0.5 * (r @ r) / X.shape[0])


def mse_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (X.T @ (X @ w - y)) / X.shape[0]


def _softplus(z: np.ndarray) -> np.ndarray:
    """log(1 + exp(z)) without overflow for large positive z."""
    # Equivalent to np.logaddexp(0.0, z), but spelled out for clarity.
    # For z >> 0: softplus(z) ~= z; log1p(exp(-|z|)) is the correction.
    return np.maximum(z, 0.0) + log1p(np.exp(-np.abs(z)))


def bce_loss(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Binary cross-entropy from logits.  y in {0, 1}."""
    z = X @ w
    return float(np.mean(_softplus(z) - y * z))


def bce_grad(w: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    z = X @ w
    return (X.T @ (expit(z) - y)) / X.shape[0]


def huber_loss(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, delta: float = 1.0
) -> float:
    if delta <= 0:
        raise ValueError("delta must be > 0")
    r = X @ w - y
    a = np.abs(r)
    quad = 0.5 * r * r
    lin = delta * a - 0.5 * delta * delta
    return float(np.mean(np.where(a <= delta, quad, lin)))


def huber_grad(
    w: np.ndarray, X: np.ndarray, y: np.ndarray, delta: float = 1.0
) -> np.ndarray:
    if delta <= 0:
        raise ValueError("delta must be > 0")
    r = X @ w - y
    g = np.where(np.abs(r) <= delta, r, delta * np.sign(r))
    return (X.T @ g) / X.shape[0]
```

Why the specific primitives:

- `scipy.special.expit` is the numerically-stable sigmoid (no overflow
  for $|z| > 700$). See the
  [`scipy.special` reference](https://docs.scipy.org/doc/scipy/reference/special.html).
- `_softplus(z) = max(z, 0) + log1p(exp(-|z|))` is the standard
  overflow-safe form; it is what TensorFlow and PyTorch implement under
  the hood for `BinaryCrossEntropyWithLogits`.
- `np.where` for Huber's piecewise branch — vectorised, no NaN in the
  non-selected branch because both branches are evaluated on all
  entries and both are finite.

### Part B — gradient descent runner

```python
# gd.py
from __future__ import annotations
from typing import Callable
import numpy as np


def gradient_descent(
    w0: np.ndarray,
    grad_fn: Callable[[np.ndarray], np.ndarray],
    loss_fn: Callable[[np.ndarray], float],
    lr: float,
    n_steps: int = 500,
    tol: float = 1e-10,
) -> tuple[np.ndarray, list[float]]:
    """Plain batch gradient descent.

    Stops early when ||grad||^2 < tol.
    Returns (final w, loss trace of length <= n_steps + 1).
    """
    w = np.asarray(w0, dtype=np.float64).copy()
    trace = [loss_fn(w)]
    for _ in range(n_steps):
        g = grad_fn(w)
        if float(g @ g) < tol:
            break
        w -= lr * g
        trace.append(loss_fn(w))
    return w, trace


def mse_lipschitz(X: np.ndarray) -> float:
    """L = lambda_max(X^T X) / n.  Safe GD lr is in (0, 2/L]."""
    n = X.shape[0]
    # eigvalsh is sorted ascending for symmetric matrices.
    return float(np.linalg.eigvalsh(X.T @ X)[-1] / n)
```

Notes:

- The termination criterion is on the **squared gradient norm**
  — that's one BLAS dot instead of a `sqrt` per step.
- `eigvalsh` is used (not `eigvals`) because $X^\top X$ is
  symmetric; `eigvalsh` is faster and returns real values with no
  complex-part noise. See the
  [`numpy.linalg.eigvalsh` docs](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html).

### Part C — written "intuition" answers

**(i) Why does learning-rate choice dominate the trace?**

For a convex quadratic loss $L(w) = \tfrac{1}{2} w^\top H w + b^\top w$,
one gradient-descent step contracts the error component along
eigenvector $v_i$ by $(1 - \eta \lambda_i)$ per step, where
$\lambda_i$ is the corresponding eigenvalue of $H$. Convergence
requires $|1 - \eta \lambda_i| < 1$ for every $i$, i.e.
$\eta < 2 / \lambda_\max$. Picking $\eta$ too small makes the slowest
direction crawl ($\lambda_\min \ll \lambda_\max$); too large and the
largest-eigenvalue direction oscillates and diverges. The practical
rule for MSE is $\eta \in (0, 2/L)$ with $L = \lambda_\max(X^\top X)/n$;
$\eta = 1/L$ is a safe default.

**(ii) Why does Huber tolerate outliers but MSE does not?**

MSE's per-example gradient is $r_i$, so one outlier with $r_i = 100$
contributes a term 10× larger than ten inliers with $r = 1$. Its pull
dominates the step. Huber clips this: beyond $|r| > \delta$, each
example's gradient contribution is $\delta$, i.e. bounded. The
optimum therefore depends on the *median*-like majority of the data
rather than the extreme tail. The trade-off is that Huber is not
differentiable at $|r| = \delta$ (the gradient is only *subgradient*
at that point); in practice the measure-zero non-smoothness never
bites because residuals rarely land exactly on the threshold.

**(iii) Why does BCE need numerical stabilisation and MSE does not?**

MSE is a polynomial in the predictions, so there is nothing to
underflow. BCE evaluates $\log \sigma(z)$ and $\log(1 - \sigma(z))$; a
confident wrong prediction drives $\sigma(z)$ to the floating-point
edge of $\{0, 1\}$ and $\log$ to $-\infty$. The fix is to rewrite the
whole expression in terms of the *logit* $z$: $\log \sigma(z) =
-\mathrm{softplus}(-z)$, $\log(1 - \sigma(z)) = -\mathrm{softplus}(z)$.
Both softplus forms stay finite for any `float64` input.

### Part D — tests

```python
# tests/test_losses.py
import numpy as np
import pytest
from losses import (
    mse_loss, mse_grad,
    bce_loss, bce_grad,
    huber_loss, huber_grad,
)


def _central_grad(f, w, h=1e-5):
    g = np.zeros_like(w)
    for i in range(w.size):
        wp = w.copy(); wp[i] += h
        wm = w.copy(); wm[i] -= h
        g[i] = (f(wp) - f(wm)) / (2 * h)
    return g


def _rand_regression(seed=0, n=50, d=4):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    w_true = rng.standard_normal(d)
    y = X @ w_true + 0.1 * rng.standard_normal(n)
    return X, y, w_true


def _rand_classification(seed=0, n=50, d=4):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    w_true = rng.standard_normal(d)
    p = 1.0 / (1.0 + np.exp(-X @ w_true))
    y = (rng.random(n) < p).astype(np.float64)
    return X, y


def test_mse_gradient_matches_numerical():
    X, y, _ = _rand_regression()
    w = np.array([0.5, -0.3, 1.0, 0.0])
    g_num = _central_grad(lambda ww: mse_loss(ww, X, y), w)
    g_ana = mse_grad(w, X, y)
    np.testing.assert_allclose(g_ana, g_num, atol=1e-6, rtol=1e-5)


def test_bce_gradient_matches_numerical():
    X, y = _rand_classification()
    w = np.array([0.2, -0.4, 0.1, 0.9])
    g_num = _central_grad(lambda ww: bce_loss(ww, X, y), w)
    g_ana = bce_grad(w, X, y)
    np.testing.assert_allclose(g_ana, g_num, atol=1e-6, rtol=1e-5)


def test_huber_gradient_matches_numerical_both_regions():
    X, y, _ = _rand_regression()
    # Inflate one residual into the linear region by poisoning y.
    y = y.copy(); y[0] += 50.0
    w = np.zeros(X.shape[1])
    g_num = _central_grad(lambda ww: huber_loss(ww, X, y, delta=1.0), w)
    g_ana = huber_grad(w, X, y, delta=1.0)
    np.testing.assert_allclose(g_ana, g_num, atol=1e-5, rtol=1e-5)


def test_bce_stable_at_large_logits():
    # Large-magnitude logits -> sigmoid saturates -> naive log(p) is -inf.
    # Our softplus form must stay finite.
    X = np.array([[50.0]]); y = np.array([0.0])
    w = np.array([1.0])
    val = bce_loss(w, X, y)
    assert np.isfinite(val)
    assert val > 40.0  # order-of-magnitude sanity: |logit| ~= loss


def test_huber_matches_mse_in_quadratic_region():
    X, y, _ = _rand_regression()
    w = np.zeros(X.shape[1])
    # With delta so large everything is in the quadratic region, huber == mse.
    assert huber_loss(w, X, y, delta=1e6) == pytest.approx(mse_loss(w, X, y))
```

```python
# tests/test_gd.py
import numpy as np
from losses import mse_loss, mse_grad
from gd import gradient_descent, mse_lipschitz


def test_gd_converges_on_mse():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 5))
    y = X @ rng.standard_normal(5) + 0.1 * rng.standard_normal(100)
    L = mse_lipschitz(X)
    w0 = np.zeros(X.shape[1])
    w_hat, trace = gradient_descent(
        w0,
        grad_fn=lambda w: mse_grad(w, X, y),
        loss_fn=lambda w: mse_loss(w, X, y),
        lr=1.0 / L,
        n_steps=500,
    )
    # Loss strictly non-increasing until the stopping condition.
    diffs = np.diff(trace)
    assert (diffs <= 1e-12).all()
    # Final gradient close to zero.
    np.testing.assert_allclose(
        mse_grad(w_hat, X, y), np.zeros(X.shape[1]), atol=1e-6
    )


def test_gd_diverges_above_lipschitz():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((50, 3))
    y = X @ np.array([1.0, -1.0, 0.5])
    L = mse_lipschitz(X)
    _, trace = gradient_descent(
        np.zeros(3),
        grad_fn=lambda w: mse_grad(w, X, y),
        loss_fn=lambda w: mse_loss(w, X, y),
        lr=4.0 / L,  # well above 2/L
        n_steps=50,
    )
    assert trace[-1] > trace[0]
```

## 3. Validation steps

```bash
uv sync                      # or: pip install numpy scipy pytest
uv run pytest -q             # all tests green
```

Optional visual check (not required for grading):

```python
import numpy as np, matplotlib.pyplot as plt
from losses import mse_loss, mse_grad
from gd import gradient_descent, mse_lipschitz

rng = np.random.default_rng(0)
X = rng.standard_normal((100, 5)); y = X @ rng.standard_normal(5)
L = mse_lipschitz(X)
for mult in (0.1, 1.0, 1.9):
    _, trace = gradient_descent(
        np.zeros(5),
        lambda w: mse_grad(w, X, y),
        lambda w: mse_loss(w, X, y),
        lr=mult / L, n_steps=100,
    )
    plt.semilogy(trace, label=f"lr = {mult:.1f}/L")
plt.xlabel("step"); plt.ylabel("loss"); plt.legend(); plt.show()
```

The three traces should split cleanly: slow, right-sized, and
oscillating-but-still-converging.

## 4. Rubric or review checklist

| Dimension | Looking for | Weight |
| --- | --- | --- |
| Loss derivations | MSE / BCE / Huber gradients all written out, not just quoted | 15 |
| Implementation | Vectorised; no Python loops over examples | 10 |
| Numerical stability | BCE from logits (`softplus` / `expit`); stays finite for $\lvert z \rvert = 50$ | 15 |
| Huber correctness | Piecewise branch vectorised; both quadratic and linear regions exercised in tests | 10 |
| GD runner | Loss trace returned; non-increasing when $\eta \le 1/L$; diverges when $\eta > 2/L$ | 15 |
| Written intuition | All three prompts answered with a reason, not a slogan | 20 |
| Tests | Gradient check against central differences for all three losses + GD convergence test | 10 |
| References | Point to NumPy / SciPy / scikit-learn official docs, not blog posts | 5 |

Binary review checklist:

- [ ] `uv run pytest -q` green on a fresh clone.
- [ ] `bce_loss(w=[1.0], X=[[50]], y=[0.0])` returns a finite number
      larger than 40.
- [ ] GD with `lr = 1 / L` produces a strictly non-increasing loss trace.
- [ ] GD with `lr = 4 / L` *does not* decrease loss (demonstrates divergence).
- [ ] All three "intuition" answers are present and reference eigenvalues
      / outlier gradient magnitudes / log-space arithmetic respectively.

## 5. Common mistakes

1. **Computing BCE as `-y * log(p) - (1 - y) * log(1 - p)`.** Works
   for well-calibrated predictions; produces `-inf` the first time a
   model is confidently wrong. Always compute BCE from logits.
2. **Using `np.log(1 + np.exp(z))` for softplus.** `np.exp(z)`
   overflows for $z \gtrsim 710$ in `float64`. The
   `max(z, 0) + log1p(exp(-|z|))` form (or `np.logaddexp(0, z)`)
   is the stable identity.
3. **Setting a learning rate without reference to the data.** On
   normalised features $L$ is close to 1; on raw features it can be
   $10^6$. Compute $L$ or at least standardise the columns before
   picking $\eta$.
4. **Treating Huber's non-differentiability at $|r| = \delta$ as a
   bug.** The subgradient is well-defined, and the measure-zero edge
   case never bites in practice. Do not clip to `delta - eps`.
5. **Using a stopping criterion on the loss delta instead of the
   gradient norm.** Loss can plateau in a saddle; gradient norm is
   the stationarity certificate.
6. **Looping over examples to evaluate the loss / gradient.** `X @ w`
   is a single BLAS call; a Python loop is 100× slower and reads worse.

## 6. References

Local exercise context:

- Learning exercise —
  <https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-03-loss-functions-and-optimization-intuition.md>

Official project documentation:

- NumPy user guide — <https://numpy.org/doc/stable/user/index.html>
- NumPy random Generator — <https://numpy.org/doc/stable/reference/random/index.html>
- `numpy.linalg.eigvalsh` —
  <https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html>
- SciPy special functions — <https://docs.scipy.org/doc/scipy/reference/special.html>
- `scipy.special.expit` —
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.expit.html>
- `scipy.special.logaddexp` —
  <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logaddexp.html>
- scikit-learn Logistic Regression (stable loss formulation) —
  <https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression>
- pytest — <https://docs.pytest.org/en/stable/>
