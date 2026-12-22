Computational Math \& Statistics Verification Suite



Deterministic verification benchmarks built with NumPy, SciPy, and SymPy to catch common LLM reasoning, numerical stability, statistical inference, and constrained optimization errors.



Included Checks



1\. Numerical Stability (SymPy + NumPy): Proves symbolic equivalence between \\(\\sqrt{x+1} - \\sqrt{x}\\) and \\(\\frac{1}{\\sqrt{x+1}+\\sqrt{x}}\\), then demonstrates catastrophic cancellation in IEEE-754 float64 at x = 10¹⁶.

2\. Bayesian Posterior Verification (NumPy): Compares exact Bayes' theorem posterior (0.161017) against a seeded 500,000-trial Monte Carlo simulation (0.163327).

3\. Central Limit Theorem Diagnostics (SciPy): Checks sample mean and standard error for Exponential(λ = 2) at n = 50 across 20,000 replications while flagging residual skewness via a Kolmogorov-Smirnov test.

4\. Constrained Convex Optimization (SciPy): Minimizes (x - 2)² + (y - 1)² over the probability simplex x + y = 1, x, y ≥ 0 using SLSQP with analytic gradients and constraint Jacobians, verifying the boundary optimum (1, 0) with \\(f^\* = 2\\).



Run Locally



bash

pip install -r requirements.txt

python benchmark\_verification.py

Use code with caution.

