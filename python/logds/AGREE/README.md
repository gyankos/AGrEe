# logds.AGREE - the Python package

Everything Python of the project lives here (`pip install -e .` at the repository root, see `pyproject.toml`). The C++ engine is the nanobind module `pipeline/_core`
(built from `CMakeLists.txt` by scikit-build-core); the rest of the package never needs it: it generates the data, fits the models and runs the experiments.

```
logds/AGREE/
  pipeline/        the C++ front-end: _core (nanobind, built) + __init__.py (TapeBuilder, make_loss, randn)
  examples/        short usage examples
  data_gen/        every script that makes data: workloads (gen_workloads, gen_current_dataset), experiment tensors (gen_experiments, make_exp3_cases),
                   route tables (gen_structural_dataset, make_table2, merge_table_*), parity fixtures (make_gbm_parity), raw archive
  models/          the learned components, as the C++ side runs them
    expert_stack/    trees/cart (cart_experts: the forest model + its text format), trees/gbm (gbm_censored, gbm_verifier, export_*), rankers/ (ReHLine, sorf), teacher/ (dual-head meta-expert)
    student/         student_net (ListNet MLP over the candidates), student_distill (distilled from the boosted experts)
    gateway/         (the small-query gateway is fitted in train_models/gateway)
    others/          tiny_models, small_models, mlp_net, fit_route_learner (model-selection studies)
  train_models/    how the models are fitted (same folders as models/): agree_pipeline (all stages, checkpointed), cost_model/, gateway/, expert_stack/...
  oracles/         the oracle (best route) definitions
  experiments/
    commons/         shared: bench_common (verdict / MAD conventions), ablation (L1 / L2 / L3 protocol), bench_yaml + yaml_model (Python runner), bench_cores
    exp1a/           1a: the JIT pipeline without the einsum node                   reports/ analyze_1a, compare_exp1, plot_exp1, profile_exp1
    exp1bc/          1b / 1c: structural workloads, ablation vs best Python         reports/ analyze_1bc, diagnose_1c, plot_1bc, ladder*, cascade_real
    exp2/            2: jit_memory                                                  reports/ analyze_exp2
    exp3/            3 (1d): end to end                                             run_experiment3.py (routes | e2e | table), reports/ merge_*
    benchmarks/      the Python sides of the paired C++ benchmarks (bench_coo, bench_einsum, bench_scalability, ...)
  tests/           the Python tests, flat
  parities/        parity fixtures the C++ tests replay (tests/test_gbm.cpp)
```

Run any script as a module from the repository root, e.g. `python -m logds.AGREE.train_models.gateway.fit_gateway TABLE.csv OUT --phase fwd`.
The orchestration (timing on isolated cores, one process per case) stays in `scripts/*.sh`, which call these modules:

| experiment | launcher | data generation | training | reports |
|---|---|---|---|---|
| 1a | `scripts/exp3/run_exp1.sh` | `data_gen.gen_experiments` | - | `experiments.exp1a.reports.*` |
| 1b / 1c | `scripts/run_1bc.sh` (+ `train_splits.sh`, `run_ablation_cpp.sh`) | `data_gen.gen_current_dataset`, `exp3/run_table.sh` | `train_models.expert_stack.trees.cart.fit_expert_stack`, `train_models.student.fit_student_stack`, `train_models.gateway.fit_gateway` | `experiments.exp1bc.reports.*` |
| 3 (1d) | `scripts/exp3/run_table.sh`, `run_python.sh`, `make_models.sh`, then `experiments.exp3.run_experiment3 e2e` | `data_gen.make_exp3_cases` | `scripts/exp3/make_models.sh` | `experiments.exp3.reports.*` |

Split so far (model definition in `models/`, data + fitting + CLI in `train_models/`, verified byte-equal against the old scripts): CART experts (`cart_experts` / `fit_expert_stack`), student (`student_net` / `fit_student_stack`), pooled MLP (`mlp_net` / `fit_mlp_stack`). Still mixed: `fit_route_learner`, `student_distill`, `gbm_censored`/`gbm_verifier`, `teacher/core`+`meta`, the rankers, `tiny_models`/`small_models`.
