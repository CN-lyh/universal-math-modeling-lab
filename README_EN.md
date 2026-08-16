# Math Model Runner — A General-Purpose Math Modeling Workbench

A local, runnable math-modeling platform: feed it a structured model definition
(`ModelSpec`), and it dispatches to a real solver (scipy / statsmodels / numpy),
returning results with **strictly-defined interval semantics** — estimates,
confidence intervals, error bounds, sensitivity ranges, and optimality gaps.
A web workbench (model-type selector, capability matrix, ModelSpec editor,
result visualization, and downloads) is included.

> 中文文档见 [README.md](README.md).

## Screenshots

| Workbench home | Equation result page |
|---|---|
| ![home](docs/screenshot-home.png) | ![result](docs/screenshot-result.png) |

## Design Principles

1. **Unified input**: `ModelSpec` (schema v1.0) — `model_type / question /
   variables / parameters / data / objective / constraints / simulation`.
   See [docs/model-spec.md](docs/model-spec.md).
2. **Unified output**: `ResultSpec` — `estimate / confidence_interval /
   prediction_interval / numerical_error_bound / sensitivity_range /
   optimality_gap / diagnostics / assumptions / warnings / evidence`.
   See [docs/result-semantics.md](docs/result-semantics.md).
   **Not every model returns a generic 95% CI**: only statistical-inference
   models produce confidence intervals; numerical solvers report error bounds
   and sensitivity; optimization models report optimality gaps.
3. **Real algorithms only**: every `implemented` model performs a real solve —
   no stubs, no fabricated data, no fabricated intervals.
4. **500-rule**: stochastic models (MC / Bootstrap / permutation) require
   `n ≥ 500` (default 1000), seed-fixed and reproducible.
5. **Auto-modeling**: natural-language problem → router classification →
   ModelSpec + assumptions → **user confirms or edits** → validation → solve.
   Low-confidence routing defers to manual model selection; the platform never
   invents data, constraints, or objective functions.
6. **Never rewrite the verified kernel**: `geometry.monte_carlo` wraps the
   existing engine (`parse_spec` / `run_solver` in `generic_kernel.py`),
   preserving the zero-divergence verification contract.

## Implemented Models (12, full first priority)

| model_type | Solver | Intervals (true semantics) |
|---|---|---|
| `geometry.monte_carlo` | generic_kernel engine (MC) | Wilson / normal-approx 95% CI |
| `equation.univariate` | scipy brentq/Newton + sympy closed form | error bound + ±1% sensitivity |
| `equation.nonlinear` | scipy root(hybr), multi-start | residual bound + solution set range |
| `ode.ivp` | scipy solve_ivp(RK45) | tolerance bound + ±10% parameter sweep |
| `optimization.linear` | scipy linprog(highs) | strong-duality gap + shadow prices |
| `optimization.milp` | scipy milp | mip_gap (no sensitivity, honestly absent) |
| `optimization.nonlinear` | scipy minimize(SLSQP/trust-constr) | first-order gap + coefficient sweep |
| `regression.linear` | statsmodels OLS | coefficient t-CI + prediction interval (+Bootstrap) |
| `regression.logistic` | statsmodels Logit (MLE) | z-CI + odds ratios |
| `statistics.inference` | scipy.stats t/z/χ² | statistic t-CI + effect size |
| `statistics.anova` | scipy f_oneway + Tukey HSD | Tukey pairwise CI |
| `simulation.bootstrap` | numpy resampling (n≥500) | percentile 95% CI |

Machine-readable matrix: `modeling/capabilities.json` (auto-generated);
human-readable: [docs/model-capability-matrix.md](docs/model-capability-matrix.md).

## Quick Start

```bash
git clone https://github.com/CN-lyh/math-model-runner.git
cd math-model-runner
pip install -e ".[stats]"     # base + statistics; or ".[all]" / ".[dev]"
python web_app.py --host 127.0.0.1 --port 8000   # then open http://127.0.0.1:8000/
```

Dependency extras (declared honestly in `pyproject.toml`): base (numpy/scipy/
sympy/pandas/matplotlib), stats (scikit-learn/statsmodels — real dependency of
regression), network (networkx — reserved, no model uses it yet),
optimization (pulp/ortools — optional; LP/MILP are implemented with scipy),
spreadsheet (openpyxl), dev (pytest/pytest-cov/ruff). Missing optional
dependencies surface as `missing_dependency` status / `MissingDependencyError`
— never silent fake results.

Experimental: LLM-assisted routing (`MODEL_PROVIDER != local`, requires
`MODEL_API_KEY`/`MODEL_ENDPOINT` env vars; **default `local` keyword routing,
no external API**); `run_problem.py` CLI (geometry engine specs only).
Not supported: time series, tree/ML models, PDE, graph models (reserved),
multi-objective optimization.

```python
import modeling
modeling.import_adapters()
from modeling.skeletons import skeleton
from modeling.schema import ModelSpec
from modeling.registry import REGISTRY

spec = ModelSpec.from_dict(skeleton('equation.univariate')['example'])
spec.validate()
res = REGISTRY.resolve('equation.univariate').solve(spec)
print(res.estimate['value'])       # 1.4142135623… (√2)
print(res.numerical_error_bound)   # residual-based error bound
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | service status, model count (12 implemented) |
| GET | `/api/model-types` | capability matrix (intervals/status/dependencies) |
| POST | `/api/model` | question → route + ModelSpec + assumptions (candidates if low confidence) |
| POST | `/api/run` | submit ModelSpec, async (returns job_id) |
| GET | `/api/job/<id>` | poll result (ResultSpec + plot + report text) |
| GET | `/api/job/<id>/file?name=...` | whitelisted downloads (JSON/report/PNG) |

## Testing & Verification

```bash
python -m compileall .
python -m pytest tests/ -q                    # 72 passed + 72 subtests
python verify/compare_generic.py 200 20260816 # engine zero-divergence matrix (41)
python verify/adversarial_check.py            # engine adversarial suite (11)
```

Adapter tests assert known numerical answers (√2, e³, LP z*=12, MILP 220,
regression r², χ²=15.367 …), boundary cases, illegal-input rejection,
same-seed reproducibility, and the ResultSpec contract (undeclared intervals
must not appear).

## License & Compliance

MIT (see [LICENSE](LICENSE)). This repository is a general-purpose modeling
tool and contains **no competition problem statements, attachments, or answer
chains**; all examples are self-constructed abstract problems. During contests,
follow the official AI-usage and confidentiality rules of the event you
participate in, and verify the repo contains zero contest material before any
public release.
