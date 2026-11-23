# Trait census (tree-sitter, 2170 functions parsed; kernels = 291, outside = 1879)

`hot` = site inside a loop of the function. `routes` = registered algorithm routes whose table entry lists a function with the trait (kernels / host / internal helpers); planner routes reach the same kernels through `planner_strategies` and are not counted here.

| trait | fns (kernels / outside) | hot fns (kernels / outside) | sites (hot) | routes reaching | kernels the table prices | example hot functions |
|---|---|---|---|---|---|---|
| LOOP_BRANCH | 71 / 263 | 71 / 263 | 999 (999) | 11 | 11 | sparse_ew.cpp::Cells, sparse_ew.cpp::relu_backward, sparse_ew.cpp::merge_forward |
| DYN_GROW | 62 / 296 | 44 / 203 | 1019 (654) | 9 | 2 | sparse_ew.cpp::merge_forward, sparse_ew.cpp::coo_add, sparse_ew.cpp::relu_grad_from_dense |
| MINMAX_SCALAR | 36 / 104 | 24 / 63 | 313 (177) | 5 | 3 | sparse_ew.cpp::merge_forward, sparse_ew.cpp::clip_values, sparse_ew.cpp::reduce_coo |
| SCALAR_ONLY_LOOPS | 16 / 69 | 16 / 69 | 126 (126) | 3 | 3 | sparse_ew.cpp::mul_dense_backward, sparse_ew.cpp::scatter_add, sparse_ew.cpp::strides_of |
| INDIRECT_GATHER_READ | 18 / 52 | 16 / 50 | 168 (138) | 6 | 3 | sparse_ew.cpp::relu_grad_from_dense, sparse_ew.cpp::relu_grad_from_coo, sparse_ew.cpp::gather_at |
| BULK_COPY | 17 / 174 | 9 / 55 | 355 (108) | 6 | 1 | sparse_ew.cpp::merge_forward, einsum_engine.cpp::einsum_engine_run, einsum_exec.cpp::permute_fast |
| FLOAT_BUF_OR_STRING | 7 / 130 | 2 / 60 | 278 (131) | 0 | 0 | case_features.cpp::case_features, einsum_exec.cpp::dense_prog, einsum_exec.cpp::factorised_eval |
| SHIFT_KEYDECODE | 10 / 45 | 10 / 45 | 384 (384) | 2 | 3 | case_features.cpp::case_features_fast, einsum_engine.cpp::einsum_auto_nd, einsum_exec.cpp::factorised_eval |
| SCAN_RUNNING_SUM | 19 / 29 | 19 / 29 | 93 (93) | 4 | 6 | sparse_ew.cpp::gather_nd_coo, einsum_engine.cpp::einsum_auto_nd, einsum_exec.cpp::unary_fast |
| INDIRECT_SCATTER_WRITE | 13 / 35 | 12 / 35 | 81 (79) | 2 | 2 | sparse_ew.cpp::gather_nd_coo, sparse_ew.cpp::permute_coo, case_features.cpp::case_features |
| HASH_CONTAINER_OP | 8 / 36 | 8 / 31 | 97 (89) | 2 | 1 | case_features.cpp::case_features, einsum_exec.cpp::pair_dense, einsum_exec.cpp::compile_dense |
| SHORT_FIXED_LOOP | 7 / 29 | 7 / 29 | 48 (48) | 10 | 2 | case_features.cpp::case_feature_id, case_features.cpp::to_map, case_features.cpp::case_features_fast |
| INT_MOD | 10 / 25 | 10 / 23 | 42 (37) | 1 | 2 | sparse_ew.cpp::stack_coo, sparse_ew.cpp::spmm_impl, sparse_ew.cpp::slice_coo |
| SIMD_LOADSTORE | 24 / 6 | 24 / 5 | 146 (130) | 18 | 16 | tape_simd.cpp::ReduceRows, tape_simd.cpp::HadamardReduce, tape_simd.cpp::StridedInner |
| BULK_FILL | 30 / 48 | 9 / 19 | 125 (45) | 3 | 2 | sparse_ew.cpp::merge_forward, einsum_exec.cpp::pair_dense, einsum_exec.cpp::exec_pair |
| SIMD_FMA | 21 / 5 | 20 / 5 | 115 (96) | 18 | 15 | tape_simd.cpp::ReduceRows, tape_simd.cpp::HadamardReduce, tape_simd.cpp::StridedInner |
| STRIDED_INDEX | 7 / 18 | 6 / 18 | 44 (43) | 4 | 3 | sparse_ew.cpp::gather_nd_coo, tape_simd.cpp::StridedInner, einsum_exec.cpp::permute_fast |
| SIMD_OTHER | 34 / 5 | 19 / 3 | 144 (48) | 17 | 9 | tape_simd.cpp::ReduceRows, tape_simd.cpp::HadamardReduce, tape_simd.cpp::GemmTile |
| CONVERSION | 9 / 65 | 2 / 16 | 120 (35) | 1 | 0 | sparse_ew.cpp::merge_forward, einsum_engine.cpp::einsum_auto_nd, einsum_engine.cpp::einsum_engine_run |
| INT_DIV | 11 / 18 | 6 / 10 | 34 (18) | 5 | 2 | sparse_ew.cpp::reduce_coo, sparse_ew.cpp::stack_coo, sparse_ew.cpp::spmm_impl |
| SCALAR_TRANSCENDENTAL | 5 / 44 | 2 / 13 | 64 (22) | 0 | 0 | case_features.cpp::case_features, case_features.cpp::case_features_fast, einsum_exec.cpp::sparse_cost_ns |
| SORT | 5 / 48 | 2 / 9 | 70 (18) | 0 | 0 | einsum_exec.cpp::sparse_component, tune.cpp::measure_one, csf_kernels.cpp::pull_agg |
| SIMD_SHUFFLE_REDUCE | 12 / 3 | 8 / 2 | 25 (20) | 14 | 3 | tape_simd.cpp::ReduceRows, tape_simd.cpp::HadamardReduce, csf_simd.cpp::IntersectBlocks |
| BIT_INTRINSIC | 6 / 6 | 5 / 4 | 17 (14) | 1 | 1 | csf_simd.cpp::IntersectBlocks, csf_simd.cpp::BitmapAndRank, csf_simd.cpp::BitmapProbe |
| ODOMETER | 3 / 5 | 3 / 5 | 13 (13) | 0 | 0 | einsum_exec.cpp::pair_dense, tune.cpp::naive_einsum, csf_kernels.cpp::iterate |
| MERGE_TWO_POINTER | 3 / 4 | 3 / 4 | 7 (7) | 0 | 0 | sparse_ew.cpp::merge_forward, sparse_ew.cpp::coo_add, sparse_ew.cpp::relu_grad_from_coo |
| BINARY_SEARCH | 4 / 9 | 3 / 3 | 15 (7) | 4 | 0 | sparse_ew.cpp::gather_nd_coo, gbm.cpp::raw, csf_kernels.cpp::iterate |
| OPAQUE_LIB | 6 / 6 | 3 / 3 | 23 (10) | 0 | 0 | einsum_exec.cpp::pair_dense, einsum_exec.cpp::exec_pair, sparse_dispatch.cpp::dense_mp |
| INDIRECT_RMW | 4 / 2 | 4 / 2 | 6 (6) | 1 | 0 | tune.cpp::naive_einsum, csf_kernels.cpp::inner, kernel_support.cpp::run_stream |
| CHASE_DEPENDENT | 3 / 3 | 2 / 3 | 6 (5) | 0 | 0 | einsum_exec.cpp::sparse_component, sparse_coo_kernels.cpp::join_once, sddmm.cpp::einsum_at_pattern_impl |
| ALLOC_UNINIT | 10 / 22 | 0 / 4 | 38 (6) | 0 | 0 | sparse_ew.cpp::merge_forward, einsum_engine.cpp::einsum_engine_run, sparse_dispatch.cpp::dense_mp |
| BITMAP_SCAN | 3 / 1 | 3 / 1 | 4 (4) | 1 | 1 | csf_simd.cpp::IntersectBlocks, csf_simd.cpp::BitmapAndRank, spgemm.cpp::multiply |
| SWITCH_DISPATCH | 8 / 23 | 0 / 3 | 34 (5) | 0 | 0 | sparse_ew.cpp::reduce_coo, tape.cpp::run, routes.cpp::choose_core |
| HASH_COMPUTE | 8 / 9 | 0 / 3 | 30 (7) | 0 | 0 | case_features.cpp::case_features_fast, sparse_dispatch.cpp::run_auto, routes.cpp::query_key |
| SIMD_MASKED | 4 / 0 | 3 / 0 | 9 (8) | 0 | 2 | csf_simd.cpp::BitmapAndRank, dense_simd.cpp::CountCapped, dense_simd.cpp::Compact |
| SCALAR_SQRT_DIV | 0 / 12 | 0 / 2 | 12 (2) | 0 | 0 | einsum_exec.cpp::einsum, sparse_coo.cpp::axis_distinct |
| SIMD_CMP_MINMAX | 3 / 0 | 2 / 0 | 4 (3) | 0 | 0 | csf_simd.cpp::IntersectBlocks, csf_simd.cpp::BitmapAndRank |
| SIMD_GATHER | 2 / 0 | 2 / 0 | 3 (3) | 2 | 1 | csf_simd.cpp::L1Mem, sddmm_simd.cpp::DotCellsVec |
| PREFETCH_NT | 2 / 0 | 2 / 0 | 2 (2) | 6 | 2 | outer_simd.cpp::Row, sddmm_simd.cpp::DotRowsBlocked |
| ALLOC_ZEROED | 5 / 2 | 0 / 1 | 9 (2) | 0 | 0 | tune.cpp::measure_conversions |
| SIMD_INT_BIT | 2 / 0 | 1 / 0 | 2 (1) | 0 | 0 | csf_simd.cpp::BitmapAndRank |
| TLS_WORKSPACE | 9 / 16 | 0 / 0 | 42 (0) | 0 | 0 |  |
| SIMD_DIV_SQRT_TRANSC | 1 / 0 | 0 / 0 | 4 (0) | 0 | 0 |  |
| INDIRECT_CALL | 0 / 1 | 0 / 0 | 1 (0) | 0 | 0 |  |

## Callees inside loops that match no trait (candidates for missing traits)

| callee | sites in loops | functions | example |
|---|---|---|---|
| `static_cast` | 1374 | 285 | AdamW.hpp::step |
| `b.muls` | 52 | 8 | AdaGrad.hpp::step |
| `std::invalid_argument` | 46 | 29 | JitFusedPointwiseOp.hpp::FusedPointwiseOp |
| `g_.graph.id` | 30 | 10 | JitCompiler.hpp::JitCompiler |
| `b.mul` | 28 | 9 | AdaGrad.hpp::step |
| `LOGDS_OMP_SIMD` | 25 | 12 | JitFusedPointwiseOp.hpp::backward_block |
| `f` | 22 | 15 | csf_kernels.cpp::iterate |
| `std::chrono::steady_clock::now` | 22 | 11 | csf_simd.cpp::ChunkGBs |
| `s.size` | 21 | 15 | JitCompiler.hpp::find_chains |
| `has` | 21 | 7 | chainsp.cpp::cost_of |
| `x` | 21 | 7 | EinsteinSumOp.hpp::forward |
| `ops.size` | 20 | 8 | einsum_engine.cpp::dense_fused_run |
| `put` | 19 | 4 | case_features.cpp::case_features |
| `b.add` | 19 | 12 | AdaGrad.hpp::step |
| `P.size.at` | 17 | 6 | einsum_exec.cpp::compile_dense |
| `in.size` | 16 | 10 | EinsteinSumOp.hpp::backward_core |
| `prod` | 16 | 3 | einsum_exec.cpp::compile_dense |
| `val` | 16 | 3 | EinsteinSumOp.hpp::backward_core |
| `m_.at` | 16 | 4 | AdamW.hpp::step |
| `d.size` | 15 | 11 | case_features.cpp::case_features |
| `l.size` | 15 | 10 | case_features.cpp::case_features |
| `r.feat.count` | 15 | 7 | tune.cpp::decision_report |
| `ShapeValidationError` | 15 | 9 | NAndCellWiseSumOp.hpp::static_shape_inference |
| `op->inputs` | 15 | 9 | JitCompiler.hpp::annotate_sparsity |
| `in_str` | 14 | 1 | case_features.cpp::case_features |
| `num` | 14 | 2 | plan_hints.cpp::save_plan_hints |
| `o.lab.size` | 14 | 2 | sparse_dispatch.cpp::prereduce_op |
| `ms_since` | 14 | 6 | sparse_dispatch.cpp::dense_mp |
| `r.feat.at` | 14 | 6 | tune.cpp::decision_report |
| `failed` | 14 | 1 | tune.cpp::measure_one |
| `items.size` | 14 | 2 | sparse_coo_kernels.cpp::einsum_core |
| `b.inplace` | 14 | 11 | AdaGrad.hpp::step |
| `b.shape` | 14 | 9 | EinsteinSumOp.hpp::backward_core |
| `acc` | 14 | 6 | EinsteinSumOp.hpp::backward_core |
| `op->output` | 14 | 10 | JitCompiler.hpp::annotate_sparsity |
| `b.sub` | 14 | 8 | AdaGrad.hpp::step |
| `act::clipf` | 13 | 8 | simd_kernels.cpp::acc_loop |
| `args.size` | 13 | 4 | case_features.cpp::case_features |
| `numel` | 13 | 3 | einsum_exec.cpp::compile_dense |
| `ord.size` | 13 | 11 | batched.cpp::run |
| `emit` | 13 | 4 | checkpoint.hpp::save_checkpoint |
| `repr` | 13 | 7 | NAndCellWiseSumOp.hpp::static_shape_inference |
| `b.zeros_like` | 13 | 9 | AdaGrad.hpp::step |
| `this->inputs_.size` | 13 | 9 | EinsteinSumOp.hpp::forward |
| `t.get` | 13 | 10 | JitCompiler.hpp::JitCompiler |
