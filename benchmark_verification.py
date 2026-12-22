import numpy as np
import scipy.optimize as opt
import scipy.stats as stats
import sympy as sp

SEED = 42
rng = np.random.default_rng(SEED)

x_sym = sp.Symbol("x", positive=True)
naive_expr = sp.sqrt(x_sym + 1) - sp.sqrt(x_sym)
stable_expr = 1 / (sp.sqrt(x_sym + 1) + sp.sqrt(x_sym))
assert sp.simplify(naive_expr - stable_expr) == 0

x_large = 1e16
naive_val = np.sqrt(x_large + 1.0) - np.sqrt(x_large)
stable_val = 1.0 / (np.sqrt(x_large + 1.0) + np.sqrt(x_large))
assert naive_val == 0.0
assert np.isclose(stable_val, 5e-9, rtol=1e-12)

p_disease = 0.01
p_pos_given_disease = 0.95
p_pos_given_healthy = 0.05
p_pos = p_pos_given_disease * p_disease + p_pos_given_healthy * (1 - p_disease)
exact_posterior = (p_pos_given_disease * p_disease) / p_pos

n_trials = 500_000
has_disease = rng.random(n_trials) < p_disease
test_pos = np.where(
    has_disease,
    rng.random(n_trials) < p_pos_given_disease,
    rng.random(n_trials) < p_pos_given_healthy,
)
mc_posterior = has_disease[test_pos].mean()
assert np.isclose(mc_posterior, exact_posterior, atol=5e-3)

sample_size = 50
n_reps = 20_000
lam = 2.0
samples = rng.exponential(scale=1.0 / lam, size=(n_reps, sample_size))
sample_means = samples.mean(axis=1)
theo_mean = 1.0 / lam
theo_se = (1.0 / lam) / np.sqrt(sample_size)
ks_stat, ks_pval = stats.kstest((sample_means - theo_mean) / theo_se, "norm")
assert np.isclose(sample_means.mean(), theo_mean, atol=2e-3)
assert np.isclose(sample_means.std(ddof=1), theo_se, atol=2e-3)

obj = lambda v: (v[0] - 2.0) ** 2 + (v[1] - 1.0) ** 2
grad = lambda v: np.array([2.0 * (v[0] - 2.0), 2.0 * (v[1] - 1.0)])
cons = (
    {"type": "eq", "fun": lambda v: v[0] + v[1] - 1.0, "jac": lambda v: np.array([1.0, 1.0])},
    {"type": "ineq", "fun": lambda v: v[0], "jac": lambda v: np.array([1.0, 0.0])},
    {"type": "ineq", "fun": lambda v: v[1], "jac": lambda v: np.array([0.0, 1.0])},
)
res = opt.minimize(
    obj,
    x0=np.array([0.5, 0.5]),
    jac=grad,
    constraints=cons,
    method="SLSQP",
    options={"ftol": 1e-12},
)
assert res.success
assert np.allclose(res.x, [1.0, 0.0], atol=1e-9)
assert np.isclose(res.fun, 2.0, atol=1e-9)

print(f"naive={naive_val:.6e}, stable={stable_val:.12e}")
print(f"exact_bayes={exact_posterior:.6f}, mc_bayes={mc_posterior:.6f}")
print(
    f"clt_mean={sample_means.mean():.5f} (theo {theo_mean:.5f}), "
    f"clt_se={sample_means.std(ddof=1):.5f} (theo {theo_se:.5f}), "
    f"ks_p={ks_pval:.4f}"
)
print(f"opt_success={res.success}, x*={res.x}, f*={res.fun:.6f}")
