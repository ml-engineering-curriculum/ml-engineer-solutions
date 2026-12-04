# SOLUTION — Exercise 02: Probability and Bayes from scratch

> Reference solution for
> [`lessons/mod-101-ml-foundations/exercises/exercise-02-probability-and-bayes-from-scratch.md`](https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-02-probability-and-bayes-from-scratch.md)
> in the paired learning repo. Read it only after attempting your own
> submission.

## 1. Solution overview

The exercise is a **mixed design-and-implementation drill** on the
probability building blocks every ML engineer uses before touching a
trained model: joint vs. conditional vs. marginal probability, Bayes'
rule, the base-rate fallacy, and a worked small-scale Monte Carlo
simulation. The deliverable is:

1. A written derivation of $P(A \mid B)$ from $P(A, B)$, $P(B \mid A)$,
   and $P(A)$.
2. A worked numerical answer to the classic **positive-screening-test**
   problem (base-rate fallacy).
3. A NumPy Monte Carlo that confirms the analytical posterior empirically.

The reference solution is organised as two files:

| File | Role |
| --- | --- |
| `bayes.py` | Analytical posterior function + Monte Carlo simulator. |
| `tests/test_bayes.py` | Unit tests for the analytical function, a sanity check on the Monte Carlo, and the base-rate worked example. |

Three non-obvious decisions:

- **Work in log-space when probabilities get small.** $P \sim 10^{-6}$
  × likelihoods $\sim 10^{-4}$ underflows a `float32`. The reference
  solution is `float64` and still prefers `logsumexp` for the
  normaliser on the generalised-Bayes path. See
  [`scipy.special.logsumexp`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html).
- **Seed every simulation with `np.random.default_rng(seed)`.** The
  legacy `np.random.*` globals leak state across tests. See the
  [NumPy random guide](https://numpy.org/doc/stable/reference/random/index.html).
- **Confidence interval on the Monte Carlo estimate, not a point
  value.** For a Bernoulli outcome with $n$ trials and estimate
  $\hat{p}$, the normal-approx CI half-width is
  $z \sqrt{\hat{p}(1-\hat{p})/n}$. With $n = 10^6$ and
  $\hat{p} \approx 0.02$, the 95% CI half-width is $\approx 3 \times
  10^{-4}$ — so comparisons against an analytical answer have to allow
  that tolerance or the test is flaky.

<!-- needs-research: Confirm against learning lesson that the worked example is a positive medical screening test; some curricula use a spam-filter framing instead. -->

## 2. Worked answer or implementation

### Part A — definitions and Bayes derivation

Let $A, B$ be events with $P(B) > 0$.

- **Joint**: $P(A, B)$ — probability that both happen.
- **Conditional**: $P(A \mid B) = P(A, B) / P(B)$.
- **Marginal**: $P(A) = \sum_{b} P(A, B = b)$ (sum rule).

**Bayes' rule.** Starting from the two equivalent forms of the joint:

$$
P(A, B) = P(A \mid B) P(B) = P(B \mid A) P(A).
$$

Divide both sides by $P(B)$ (allowed because $P(B) > 0$):

$$
P(A \mid B) = \frac{P(B \mid A) P(A)}{P(B)}.
$$

Reading left-to-right:

- $P(A)$ is the **prior** (what you believed before seeing $B$).
- $P(B \mid A)$ is the **likelihood** (how plausible $B$ is if $A$ holds).
- $P(B)$ is the **evidence** (also the normaliser: $P(B \mid A) P(A) +
  P(B \mid \neg A) P(\neg A)$).
- $P(A \mid B)$ is the **posterior** (what you believe after seeing $B$).

### Part B — worked example: positive screening test

Scenario (illustrative numbers, not a real clinical claim):

- Disease prevalence $P(D) = 0.001$ (0.1%).
- Test sensitivity $P(+ \mid D) = 0.99$.
- Test specificity $P(- \mid \neg D) = 0.95$ → $P(+ \mid \neg D) = 0.05$.

Question: given a positive test, what is $P(D \mid +)$?

$$
P(D \mid +) = \frac{P(+ \mid D) P(D)}{P(+ \mid D) P(D) + P(+ \mid \neg D) P(\neg D)}
            = \frac{0.99 \cdot 0.001}{0.99 \cdot 0.001 + 0.05 \cdot 0.999}
            \approx \frac{0.00099}{0.05094}
            \approx 0.0194.
$$

So **about 1.9%**. This is the base-rate fallacy: a 99%-sensitive test
with 95% specificity still gives mostly false positives when the
disease is rare, because there are ~1000× more healthy people than
sick people in the sampled population.

### Part C — `bayes.py`

```python
# bayes.py
from __future__ import annotations
import numpy as np


def posterior_from_prior(
    prior: float,
    sensitivity: float,
    specificity: float,
) -> float:
    """P(disease | positive test) via Bayes' rule.

    Parameters are all probabilities in [0, 1]:
      prior       = P(D)                — disease base rate
      sensitivity = P(+ | D)             — true-positive rate
      specificity = P(- | ~D)            — true-negative rate

    Returns P(D | +).
    """
    for name, p in {
        "prior": prior,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }.items():
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]; got {p}")

    fpr = 1.0 - specificity
    joint_pos_and_d = sensitivity * prior
    joint_pos_and_notd = fpr * (1.0 - prior)
    evidence = joint_pos_and_d + joint_pos_and_notd
    if evidence == 0.0:
        # No one tests positive under these parameters; posterior is undefined.
        raise ValueError("evidence P(+) is zero; posterior undefined")
    return joint_pos_and_d / evidence


def simulate_posterior(
    prior: float,
    sensitivity: float,
    specificity: float,
    n: int = 1_000_000,
    seed: int = 0,
) -> tuple[float, float]:
    """Monte-Carlo estimate of P(D | +) and a 95% normal-approx CI half-width.

    Returns (p_hat, half_width).
    """
    rng = np.random.default_rng(seed)
    # Draw disease status for each simulated person.
    has_disease = rng.random(n) < prior
    # Draw a test outcome conditional on disease status.
    u = rng.random(n)
    # P(+ | D) = sensitivity; P(+ | ~D) = 1 - specificity
    pos_given_d = u < sensitivity
    pos_given_notd = u < (1.0 - specificity)
    test_positive = np.where(has_disease, pos_given_d, pos_given_notd)

    n_pos = int(test_positive.sum())
    if n_pos == 0:
        raise ValueError("no positive tests in the simulation; increase n")
    n_pos_and_d = int(np.logical_and(test_positive, has_disease).sum())
    p_hat = n_pos_and_d / n_pos

    # 95% normal-approx CI half-width for a binomial proportion.
    z = 1.96
    half = float(z * np.sqrt(p_hat * (1.0 - p_hat) / n_pos))
    return p_hat, half


def log_posterior_grid(
    log_prior: np.ndarray,
    log_likelihood: np.ndarray,
) -> np.ndarray:
    """Normalised log-posterior for a discrete hypothesis grid.

    log_prior      : shape (k,) — log P(H_i)
    log_likelihood : shape (k,) — log P(data | H_i)

    Uses the log-sum-exp trick to avoid underflow.
    """
    from scipy.special import logsumexp

    log_joint = log_prior + log_likelihood
    return log_joint - logsumexp(log_joint)
```

Notes:

- Draws come from a single `default_rng(seed)`, so the whole simulation
  is deterministic.
- `np.where(has_disease, pos_given_d, pos_given_notd)` is the vectorised
  equivalent of an `if` per row.
- `log_posterior_grid` is the generalised path (K-way categorical
  posterior). It uses `logsumexp` because the straightforward
  normaliser $\sum_i \exp(\ell_i)$ underflows the instant any
  log-likelihood is less than about $-700$.
- The exercise accepts either the two-event scalar version or the
  K-way grid version as the "generalised" answer.

### Part D — tests

```python
# tests/test_bayes.py
import numpy as np
import pytest
from bayes import posterior_from_prior, simulate_posterior, log_posterior_grid


def test_worked_example_matches_analytical():
    # Numbers from the lesson scenario in the SOLUTION overview.
    p = posterior_from_prior(prior=0.001, sensitivity=0.99, specificity=0.95)
    assert p == pytest.approx(0.019434629, rel=1e-6)


def test_posterior_rejects_out_of_range():
    with pytest.raises(ValueError):
        posterior_from_prior(prior=-0.01, sensitivity=0.9, specificity=0.9)


def test_posterior_handles_perfect_test():
    # Perfect test: sensitivity=specificity=1.0; positive implies disease.
    p = posterior_from_prior(prior=0.5, sensitivity=1.0, specificity=1.0)
    assert p == pytest.approx(1.0)


def test_simulation_agrees_with_analytical():
    prior, sens, spec = 0.001, 0.99, 0.95
    analytical = posterior_from_prior(prior, sens, spec)
    p_hat, half = simulate_posterior(prior, sens, spec, n=1_000_000, seed=0)
    # 95% CI should cover the analytical value.
    assert abs(p_hat - analytical) <= half


def test_log_grid_normalises_to_one():
    # Three hypotheses, one implausible.
    log_prior = np.log(np.array([0.5, 0.3, 0.2]))
    log_lik = np.array([-1.0, -2.0, -50.0])  # the -50 would underflow in exp
    lp = log_posterior_grid(log_prior, log_lik)
    np.testing.assert_allclose(np.exp(lp).sum(), 1.0, atol=1e-12)
    # The hypothesis with log-lik -50 should have ~0 posterior.
    assert np.exp(lp[2]) < 1e-10
```

## 3. Validation steps

```bash
uv sync                   # or: pip install numpy scipy pytest
uv run pytest -q          # all tests green
```

Spot checks:

1. `grep -n "np.random.seed\|random.random()" .` — should return
   nothing.
2. Re-run the Monte Carlo with a different seed and confirm the
   analytical value still falls inside the reported CI.
3. In a REPL, confirm the generalised path handles a hypothesis with
   log-likelihood below `-700` without producing NaN or `inf`.

## 4. Rubric or review checklist

| Dimension | Looking for | Weight |
| --- | --- | --- |
| Definitions | Joint / conditional / marginal stated cleanly and consistently | 10 |
| Bayes derivation | Step-by-step from $P(A, B) = P(A \mid B) P(B) = P(B \mid A) P(A)$, division justified | 15 |
| Worked answer | Correct to 3 significant figures; shows the evidence expansion | 15 |
| Base-rate commentary | Explains *why* the posterior is low despite 99% sensitivity | 10 |
| Numerical stability | `logsumexp` (or equivalent) used in the generalised path | 10 |
| Simulation | Uses `default_rng(seed)`; reports CI, not a point estimate | 15 |
| Tests | Covers analytical, simulation, and the boundary case of perfect sensitivity/specificity | 15 |
| Edge cases | Rejects out-of-range probabilities; handles zero-evidence degenerate case | 10 |

Binary review checklist:

- [ ] `uv run pytest -q` green on a fresh clone.
- [ ] Worked-example answer written out, not just printed.
- [ ] Monte Carlo seeded and deterministic.
- [ ] Analytical answer agrees with simulation to within the reported CI.
- [ ] No use of `np.random.seed` or `random.random()`.
- [ ] Generalised path uses log-space arithmetic.

## 5. Common mistakes

1. **Flipping $P(B \mid A)$ and $P(A \mid B)$.** Confusing the two is
   the whole point of the base-rate exercise; readers who skip the
   derivation almost always do this.
2. **Dividing by $P(B \mid A)$ instead of $P(B)$.** A sign that the
   normaliser was never expanded via the law of total probability.
3. **Reporting the Monte Carlo as a single number.** Without a CI the
   reader has no idea whether the simulation agrees with the analytical
   answer to 1%, 10%, or 50%.
4. **Using the global `np.random` state.** Breaks reproducibility
   across runs and across tests.
5. **Normalising via `exp(log_joint).sum()` directly.** Underflows
   whenever any component log-likelihood is strongly negative;
   `logsumexp` is the standard fix.
6. **Reporting a positive-test posterior without stating the prior.**
   "99% sensitive and 95% specific" is incomplete — the posterior is
   mostly determined by the prevalence.

## 6. References

Local exercise context:

- Learning exercise —
  <https://github.com/ai-infra-curriculum/ml-engineer-learning/blob/main/lessons/mod-101-ml-foundations/exercises/exercise-02-probability-and-bayes-from-scratch.md>

Official project documentation:

- NumPy random Generator — <https://numpy.org/doc/stable/reference/random/index.html>
- `numpy.random.Generator.random` — <https://numpy.org/doc/stable/reference/random/generated/numpy.random.Generator.random.html>
- `numpy.where` — <https://numpy.org/doc/stable/reference/generated/numpy.where.html>
- `scipy.special.logsumexp` — <https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.logsumexp.html>
- pytest — <https://docs.pytest.org/en/stable/>
