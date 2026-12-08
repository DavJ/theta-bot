# AGENTS.md — Research and verification instructions

Follow existing repository policies and more specific scoped instructions; these instructions supplement them.

## Neurosymbolic research and verification

Use a hybrid workflow: propose hypotheses, encode assumptions, perform symbolic derivations, search for counterexamples, independently verify, and revise or reject. Select tools by mathematical problem, not by novelty. Use the existing verified toolchain before adding dependencies.

- SymPy / Maxima: exact algebra, differentiation, integration, limits, matrix/tensor calculations and polynomial elimination (including Groebner bases); explicitly encode domains, noncommutativity, branch choices and singular cases.
- SageMath / GAP: exact algebra, group theory, root systems and representations; distinguish computed examples from general proofs.
- Z3 or other suitable SMT solvers: satisfiability, constrained counterexamples and supported finite or logical claims. Record the encoding and solver status; unknown, timeout and unsupported theories are not proof.
- Lean 4 / Mathlib: formal theorem statements and proofs when applicable; preserve any existing Lean-first requirement. Report actual build/check results and assumptions, including admitted axioms or sorry if present. Never treat incomplete proof as verified.
- PySR or other symbolic regression: exploratory hypothesis generation only; impose justified constraints and evaluate against independent data and baselines. Do not treat fitted expressions as derivations.
- JAX (optional): automatic differentiation of numerical programs (`grad`, `jacfwd`, `jacrev`, `hessian`), vectorized simulations (`vmap`) and optimization. Prefer CPU with explicit 64-bit precision for verification; record JAX/jaxlib versions, backend, dtype, tolerances and random seeds. Check derivatives independently against exact CAS or convergence-tested finite differences; treat complex variables, constraints and nondifferentiable points explicitly. Autodiff is not symbolic algebra or formal proof. Offline estimator Jacobians, objective gradients and parameter sensitivity under frozen evaluation protocols; no live deployment. Keep JAX out of mandatory baseline dependencies unless separately reviewed; Octave/MATLAB/Mathcad are optional alternatives, not required installations.
- Prolog or rule-based engines: optional for explicit knowledge and finite logical inference. NumPy/SciPy/mpmath: independent numerical tests with precision, tolerances and convergence checks; numerical agreement is not a proof.

For material derivations, normally use at least two genuinely independent verification channels when feasible (e.g. exact CAS and Lean, or an independent exact implementation); report shared assumptions and any missing channel. Save reproducible scripts, inputs, assumptions, tool versions, commands, results, limitations and negative results in existing repository locations. Separate exact proof, conditional proof, empirical evidence, conjecture and unresolved gap. A passing checker establishes only its encoded statement, not physical validity or broader claims.

Check tool availability before execution. Use pinned or recorded versions and isolated environments; keep optional heavy tooling out of baseline CI unless separately reviewed. If unavailable, record the blocker and use an appropriate available alternative; do not fabricate results. Never bypass repository governance, confidentiality, data permissions, required CI or review. Do not send private material to an external service without explicit authorization. This instruction does not install software or grant permissions.

### Repository-specific application

Read README.md and existing evaluation protocols first. Use CAS for estimator and objective identities, solvers for offline constraints and symbolic regression only on training data. Freeze time-ordered splits, publication latency, fees, risk constraints and untouched holdouts; report negative results. No live trading, orders, risk-setting changes or deployment authorization follow from this policy.
