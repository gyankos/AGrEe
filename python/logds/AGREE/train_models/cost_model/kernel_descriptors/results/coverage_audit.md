# Coverage audit (static)
Functions analysed: kernels 281, outside 262

## Allocation sites by class (all analysed functions)
| class | sites |
|---|---|
| vector_init | 263 |
| vector_grow | 201 |
| uninit_heap | 27 |
| thread_local | 18 |
| mmap_huge | 10 |
| zeroed_lazy | 5 |

## Representation-conversion call sites
| kind | sites |
|---|---|
| dense<->coo | 74 |
| coo->csf/csr/csc | 47 |
| axis permute | 22 |
| rowsparse | 17 |
| stream drain | 14 |

## Per route: functions it executes (route table), their allocation classes, conversions, opaque calls
| route | kernels | host | alloc classes (sites) | conversions | opaque |
|---|---|---|---|---|---|
| tspmm.l1ws.dense | tspmm_simd.cpp::L1Workspace | - | - | - | - |
| tspmm.csc.dense | tspmm_simd.cpp::Csc | - | - | - | - |
| batched.own.rowsparse | batched.cpp::own_kernel | - | - | - | - |
| batched.own.dense | batched.cpp::own_kernel | - | - | - | - |
| batched.own.stream.coo | batched.cpp::own_kernel | - | - | - | - |
| batched.own.stream.dense | batched.cpp::own_kernel | - | - | - | - |
| batched.mkl.rowsparse | - | batched.cpp::run | vector_grow 2, uninit_heap 2, vector_init 1 | rowsparse 1, axis permute 1 | mkl_sparse_s_mm |
| batched.mkl.dense | - | batched.cpp::run | vector_grow 2, uninit_heap 2, vector_init 1 | rowsparse 1, axis permute 1 | mkl_sparse_s_mm |
| batched.mkl.stream.coo | - | batched.cpp::run | vector_grow 2, uninit_heap 2, vector_init 1 | rowsparse 1, axis permute 1 | mkl_sparse_s_mm |
| batched.mkl.stream.dense | - | batched.cpp::run | vector_grow 2, uninit_heap 2, vector_init 1 | rowsparse 1, axis permute 1 | mkl_sparse_s_mm |
| star.keys | star_simd.cpp::SumRun | star.cpp::run | vector_grow 2, vector_init 9 | - | - |
| star.mirror | star_simd.cpp::DenseReduce | star.cpp::run | vector_grow 2, vector_init 9 | - | - |
| star.bitmap | star_simd.cpp::RunSum | star.cpp::run | vector_grow 2, vector_init 9 | - | - |
| outer.emit | outer.cpp::emit_row | - | - | - | - |
| outer.dense | outer_simd.cpp::OuterRows | - | - | - | - |
| rows.chain | fused_chain.cpp::rows_kernel | - | - | - | - |
| spgemm.twophase | spgemm.cpp::multiply | - | vector_init 5 | coo->csf/csr/csc 2 | - |
| chainsp.pairwise.dense | chainsp.cpp::spair | - | vector_init 2 | - | - |
| dfused.star.dense | dense_fused_simd.cpp::StarFused, dense_fused_simd.cpp::DotRows, dense_fused_simd.cpp::StarBwdRS, dense_fused_simd.cpp::ChainRows | - | - | - | - |
| tape.compose | - | kernel_support.cpp::run_tape | vector_init 3, thread_local 1, uninit_heap 1 | dense<->coo 1 | - |
| ndvec.einsum | - | sparse_coo_kernels.cpp::einsum_core | vector_init 1, vector_grow 3 | - | - |
| stream.auto | - | kernel_support.cpp::run_stream | vector_init 1 | - | - |
| sddmm.pattern.dense | sddmm_simd.cpp::DotRows | - | - | - | - |
| sddmm.pattern.coo | sddmm_simd.cpp::DotRows | - | - | - | - |
| sddmm.blocked.dense | sddmm_simd.cpp::DotRowsBlocked | - | - | - | - |
| sddmm.blocked.coo | sddmm_simd.cpp::DotRowsBlocked | - | - | - | - |
| sddmm.colsorted.dense | sddmm_simd.cpp::DotRowsBlocked | - | - | - | - |
| sddmm.colsorted.coo | sddmm_simd.cpp::DotRowsBlocked | - | - | - | - |
| sddmm.strip.dense | sddmm_simd.cpp::DotRowsBlocked | - | - | - | - |
| sddmm.strip.coo | sddmm_simd.cpp::DotRowsBlocked | - | - | - | - |
| sddmm.cellvec.dense | sddmm_simd.cpp::DotCellsVec | - | - | - | - |
| sddmm.cellvec.coo | sddmm_simd.cpp::DotCellsVec | - | - | - | - |
| sddmm.tiled.dense | sddmm_simd.cpp::DotRows | - | - | - | sgemm |
| sddmm.tilemask.dense | sddmm_simd.cpp::DotRows | - | - | - | sgemm |
| sddmm.tilemask.coo | sddmm_simd.cpp::DotRows | - | - | - | sgemm |
| sddmm.fused.dense | sddmm_simd.cpp::DotRows | - | - | - | - |
| sddmm.fused.coo | sddmm_simd.cpp::DotRows | - | - | - | - |

## Reachability (transitive callees from each route family entry; over-approximate: name-resolved)
| route family | entry | reachable fns | with loops | loop-bearing NOT priced/declared | alloc classes | conversions | opaque sites |
|---|---|---|---|---|---|---|---|
| tspmm (2 routes) | run_tspmm | 3 | 0 | 0:  | zeroed_lazy 1 | - | 0 |
| batched (4 routes) | run_batched | 5 | 1 | 1: batched.cpp::live_of | zeroed_lazy 1, vector_grow 3, vector_init 2 | rowsparse 1 | 1 |
| batched.own.stream (2 routes) | run_batched_stream | 31 | 20 | 20: batched.cpp::live_of, einsum_exec.cpp::NdVec::estimate_einsum_cost, einsum_exec.cpp::dense_cost_ns, einsum_exec.cpp::factorised_cost_ns, einsum_exec.cpp::parse_shapes, einsum_exec.cpp::sparse_cost_ns, kernel_support.cpp::run_batched_stream, kernel_support.cpp::run_stream ... | zeroed_lazy 1, vector_grow 33, vector_init 54, thread_local 3, uninit_heap 2 | dense<->coo 3, coo->csf/csr/csc 12, stream drain 1 | 1 |
| batched.mkl.stream (2 routes) | run_batched_stream | 31 | 20 | 20: batched.cpp::live_of, einsum_exec.cpp::NdVec::estimate_einsum_cost, einsum_exec.cpp::dense_cost_ns, einsum_exec.cpp::factorised_cost_ns, einsum_exec.cpp::parse_shapes, einsum_exec.cpp::sparse_cost_ns, kernel_support.cpp::run_batched_stream, kernel_support.cpp::run_stream ... | zeroed_lazy 1, vector_grow 33, vector_init 54, thread_local 3, uninit_heap 2 | dense<->coo 3, coo->csf/csr/csc 12, stream drain 1 | 1 |
| star (3 routes) | run_star | 2 | 0 | 0:  | - | - | 0 |
| outer.emit (1 routes) | einsum_outer | 7 | 4 | 3: outer.cpp::outer_shape, outer.cpp::product, sparse_coo.cpp::numel_of | vector_grow 1, vector_init 1, uninit_heap 2 | coo->csf/csr/csc 1 | 0 |
| outer.dense (1 routes) | einsum_outer_dense | 6 | 3 | 3: outer.cpp::einsum_outer_dense, outer.cpp::outer_shape, sparse_coo.cpp::numel_of | vector_init 2, thread_local 1, uninit_heap 3, zeroed_lazy 1, vector_grow 1 | coo->csf/csr/csc 1 | 0 |
| rows.chain (1 routes) | einsum_rows | 8 | 5 | 5: row_sparse.cpp::chain_rows_sparse, row_sparse.cpp::rows_compact, sparse_coo.cpp::numel_of, sparse_dispatch.cpp::axis_of, sparse_dispatch.cpp::rows_impl | vector_grow 1, vector_init 2, uninit_heap 3 | rowsparse 8 | 0 |
| spgemm (1 routes) | einsum_spgemm | 12 | 7 | 6: sparse_coo.cpp::numel_of, sparse_dispatch.cpp::axis_of, sparse_dispatch.cpp::einsum_spgemm, spgemm.cpp::analyse, spgemm.cpp::csr_of, spgemm.cpp::identity | vector_grow 2, vector_init 7, uninit_heap 2 | coo->csf/csr/csc 5 | 0 |
| chainsp (1 routes) | run_chainsp | 2 | 0 | 0:  | - | - | 0 |
| dfused (1 routes) | run_dfstar | 13 | 7 | 7: dense_fused.cpp::parse_chain3, dense_fused.cpp::parse_star, dense_fused.cpp::parse_star_bwd, dense_fused.cpp::split_eq, kernel_support.cpp::dfstar_plan, kernel_support.cpp::run_dfstar, sparse_coo.cpp::numel_of | uninit_heap 3, vector_init 2, vector_grow 2, thread_local 1 | - | 0 |
| tape (1 routes) | run_tape | 15 | 12 | 12: kernel_support.cpp::run_tape, kernel_support.cpp::tape_dims, kernel_support.cpp::tape_for, sparse_coo.cpp::numel_of, tape.cpp::coalesce, tape.cpp::compile, tape.cpp::contiguous, tape.cpp::label_stride ... | vector_init 4, thread_local 2, uninit_heap 3, vector_grow 4 | dense<->coo 1, coo->csf/csr/csc 1 | 0 |
| ndvec (1 routes) | run_ndvec | 35 | 27 | 26: csf.cpp::view_of, csf_kernels.cpp::all_finite, csf_kernels.cpp::occupancy, csf_kernels.cpp::scan, csf_kernels.cpp::setup_join, dense_kernels.hpp::sgemm, einsum_exec.cpp::NdVec::einsum, einsum_exec.cpp::compile_dense ... | vector_grow 33, vector_init 42, uninit_heap 7 | coo->csf/csr/csc 2, axis permute 10, dense<->coo 1, stream drain 1 | 3 |
| stream.auto (1 routes) | run_stream | 37 | 25 | 24: batched.cpp::live_of, batched.cpp::run_stream, batched.cpp::shape, chainsp.cpp::distinct, einsum_exec.cpp::NdVec::estimate_einsum_cost, einsum_exec.cpp::dense_cost_ns, einsum_exec.cpp::factorised_cost_ns, einsum_exec.cpp::parse_shapes ... | uninit_heap 3, vector_grow 33, vector_init 54, thread_local 3 | axis permute 2, dense<->coo 3, coo->csf/csr/csc 12, stream drain 1 | 4 |
| sddmm (15 routes) | einsum_at_pattern_impl | 60 | 41 | 36: csf.cpp::view_of, csf_kernels.cpp::all_finite, csf_kernels.cpp::finish, csf_kernels.cpp::flush_row, csf_kernels.cpp::inner, csf_kernels.cpp::iterate, csf_kernels.cpp::occupancy, csf_kernels.cpp::scan ... | vector_grow 44, vector_init 60, zeroed_lazy 1, thread_local 1, uninit_heap 8 | axis permute 12, coo->csf/csr/csc 2, dense<->coo 1, stream drain 1 | 5 |
| plan. (1 routes) | run_auto | 34 | 19 | 18: csf_kernels.cpp::join_sparse, einsum_exec.cpp::NdVec::estimate_einsum_cost, einsum_exec.cpp::dense_cost_ns, einsum_exec.cpp::dense_work, einsum_exec.cpp::factorised_cost_ns, einsum_exec.cpp::parse_shapes, einsum_exec.cpp::sparse_cost_ns, sparse_coo_kernels.cpp::einsum_core ... | thread_local 3, vector_init 53, vector_grow 30, uninit_heap 2 | dense<->coo 7, coo->csf/csr/csc 12, stream drain 2 | 0 |
| legacy. (1 routes) | run_auto | 34 | 19 | 18: csf_kernels.cpp::join_sparse, einsum_exec.cpp::NdVec::estimate_einsum_cost, einsum_exec.cpp::dense_cost_ns, einsum_exec.cpp::dense_work, einsum_exec.cpp::factorised_cost_ns, einsum_exec.cpp::parse_shapes, einsum_exec.cpp::sparse_cost_ns, sparse_coo_kernels.cpp::einsum_core ... | thread_local 3, vector_init 53, vector_grow 30, uninit_heap 2 | dense<->coo 7, coo->csf/csr/csc 12, stream drain 2 | 0 |

## Functions OUTSIDE the descriptor root, with loops, allocation sites or conversions (planner, dense einsum, operand builders)
| function | loops | alloc | conv | opaque |
|---|---|---|---|---|
| sparse_dispatch.cpp::run_auto | 73 | thread_local 3, vector_init 22, vector_grow 8 | dense<->coo 2, coo->csf/csr/csc 1 | - |
| einsum_exec.cpp::NdVec::einsum | 28 | vector_grow 8, vector_init 7 | coo->csf/csr/csc 1, axis permute 1 | - |
| einsum_exec.cpp::pair_dense | 31 | vector_grow 4, uninit_heap 2 | axis permute 3 | 1 |
| sparse_dispatch.cpp::chain_route | 16 | thread_local 2, vector_grow 5, vector_init 5, uninit_heap 2 | dense<->coo 4 | - |
| tape.cpp::compile | 27 | vector_init 1, vector_grow 1 | - | - |
| csf.cpp::from_dense | 13 | vector_init 6, vector_grow 9 | dense<->coo 2 | - |
| einsum_exec.cpp::NdVec::estimate_einsum_cost | 19 | vector_init 4, vector_grow 2 | - | - |
| sparse_dispatch.cpp::step | 12 | vector_init 7, vector_grow 6 | dense<->coo 2 | - |
| nd_vec_tensor.cpp::NdVec::einsum_reference | 17 | vector_grow 5, vector_init 2 | - | - |
| einsum_exec.cpp::sparse_cost_ns | 17 | vector_init 3 | - | - |
| sparse_ew.cpp::merge_forward | 9 | vector_grow 7, vector_init 3, uninit_heap 1 | rowsparse 1, dense<->coo 1 | - |
| sparse_dispatch.cpp::densify | 13 | vector_grow 1, vector_init 5 | dense<->coo 1 | - |
| einsum_engine.cpp::einsum_auto_nd | 11 | vector_grow 5, vector_init 2 | coo->csf/csr/csc 1, dense<->coo 5, rowsparse 1 | - |
| einsum_exec.cpp::unary_fast | 11 | vector_grow 3, uninit_heap 1 | axis permute 2 | - |
| einsum_exec.cpp::compile_dense | 11 | vector_grow 4 | - | - |
| sparse_coo.cpp::? | 11 | vector_init 4 | - | - |
| einsum_exec.cpp::sparse_component | 5 | vector_init 5, vector_grow 4 | coo->csf/csr/csc 1, dense<->coo 1 | - |
| sparse_coo.cpp::Coo::derived_view | 7 | vector_init 5, vector_grow 1 | coo->csf/csr/csc 3 | - |
| tape.cpp::run_tile | 11 | vector_init 1, thread_local 1 | - | - |
| dense_kernels.hpp::sgemm | 10 | vector_init 2 | - | 1 |
| einsum_exec.cpp::permute_fast | 7 | vector_init 1, vector_grow 1, uninit_heap 1 | axis permute 1 | - |
| sparse_dispatch.cpp::prereduce_op | 5 | vector_grow 1, vector_init 4 | - | - |
| einsum_exec.cpp::dense_eval | 7 | vector_init 2 | - | - |
| simd_kernels.cpp::prod_grad_acc_all_range | 9 | - | - | - |
| sparse_coo.cpp::? | 6 | vector_init 3 | - | - |
| sparse_coo.cpp::Coo::build_bitmaps | 6 | vector_init 3 | coo->csf/csr/csc 2 | - |
| sparse_ew.cpp::coo_add | 3 | vector_grow 6 | - | - |
| sparse_ew.cpp::reduce_coo | 6 | vector_init 2, vector_grow 1 | - | - |
| einsum_exec.cpp::factorised_cost_ns | 3 | vector_init 5 | - | - |
| nd_vec_tensor.cpp::NdVec::Bcast::make | 5 | vector_init 2, vector_grow 1 | - | - |
| sparse_coo.cpp::american_flag | 8 | - | coo->csf/csr/csc 2 | - |
| sparse_dispatch.cpp::parse_eq | 7 | vector_grow 1 | - | - |
| einsum_exec.cpp::parse | 6 | vector_grow 1 | - | - |
| einsum_exec.cpp::parse_shapes | 6 | vector_grow 1 | - | - |
| row_sparse.cpp::rows_compact | 7 | - | rowsparse 1 | - |
| sparse_coo.cpp::Coo::csf | 1 | vector_init 6 | coo->csf/csr/csc 2 | - |
| sparse_dispatch.cpp::dense_mp | 3 | vector_grow 1, uninit_heap 2, vector_init 1 | dense<->coo 5, axis permute 2 | 1 |
| sparse_dispatch.cpp::rows_impl | 6 | vector_grow 1 | rowsparse 4 | - |
| einsum_exec.cpp::exec_pair | 5 | uninit_heap 1 | axis permute 3 | 1 |
| einsum_exec.cpp::dense_work | 6 | - | - | - |
| nd_vec_tensor.cpp::NdVec::permuted | 3 | vector_init 3 | axis permute 1 | - |
| nd_vec_tensor.cpp::NdVec::stacked | 6 | - | - | - |
| nd_vec_tensor.cpp::NdVec::concatenated | 6 | - | - | - |
| row_sparse.cpp::chain_rows_sparse | 3 | vector_init 2, uninit_heap 1 | rowsparse 2 | - |
| simd_kernels.cpp::prod_grad_acc_range | 6 | - | - | - |
| sparse_coo.cpp::lsd_radix | 5 | vector_init 1 | coo->csf/csr/csc 1 | - |
| sparse_coo.cpp::Coo::reorder | 4 | vector_init 2 | coo->csf/csr/csc 2 | - |
| sparse_ew.cpp::stack_coo | 4 | vector_grow 2 | dense<->coo 1 | - |
| sparse_ew.cpp::gather_nd_coo | 5 | vector_grow 1 | - | - |
| sparse_ew.cpp::permute_coo | 4 | vector_init 2 | dense<->coo 1 | - |
| einsum_engine.cpp::dense_fused_run | 3 | vector_grow 1, uninit_heap 1 | - | - |
| einsum_exec.cpp::dense_cost_ns | 5 | - | - | - |
| nd_vec_tensor.cpp::NdVec::sliced | 5 | - | - | - |
| simd_kernels.cpp::sum_prod_range | 5 | - | - | - |
| simd_kernels.cpp::unary_range | 5 | - | - | - |
| sparse_coo.cpp::build_csf | 5 | - | coo->csf/csr/csc 1 | - |
| tape.cpp::make_strided | 4 | vector_grow 1 | coo->csf/csr/csc 1 | - |
| csf.cpp::Tensor::to_dense | 3 | vector_init 1 | dense<->coo 1 | - |
| row_sparse.cpp::RowSparse::to_coo | 2 | vector_grow 2 | dense<->coo 1, rowsparse 1 | - |
| simd_kernels.cpp::sigmoid_grad_acc_range | 4 | - | - | - |
| simd_kernels.cpp::tanh_grad_acc_range | 4 | - | - | - |
| simd_kernels.cpp::gelu_grad_acc_range | 4 | - | - | - |
| simd_kernels.cpp::nary_sum_range | 4 | - | - | - |
| simd_kernels.cpp::nary_prod_range | 4 | - | - | - |
| simd_kernels.cpp::acc_loop | 4 | - | - | - |
| simd_kernels.cpp::affine_range | 4 | - | - | - |
| sparse_coo.cpp::sort_pairs | 1 | vector_init 3 | coo->csf/csr/csc 4 | - |
| sparse_dispatch.cpp::shapes_of | 2 | vector_init 1, vector_grow 1 | - | - |
| sparse_dispatch.cpp::export_plan_hints | 2 | vector_init 1, vector_grow 1 | - | - |
| sparse_ew.cpp::relu_grad_from_coo | 2 | vector_grow 2 | dense<->coo 1 | - |
| sparse_ew.cpp::gather_at | 3 | uninit_heap 1 | dense<->coo 1 | - |
| tape.cpp::run | 2 | vector_init 1, thread_local 1 | - | - |
| tape_simd.cpp::HadamardReduce | 4 | - | - | - |
| tape_simd.cpp::StridedInner | 4 | - | - | - |
| tape_simd.cpp::GemmTile | 4 | - | - | - |
| dense_kernels.hpp::for_each_index | 3 | - | - | - |
| einsum_engine.cpp::einsum_engine_run | 2 | uninit_heap 1 | dense<->coo 4 | - |
| einsum_engine.cpp::einsum_engine_stream | 1 | vector_init 1, vector_grow 1 | - | - |
| einsum_exec.cpp::NdVec::dense_work_features | 2 | vector_init 1 | - | - |
| nd_vec_tensor.cpp::row_major_strides | 1 | vector_init 2 | - | - |
| nd_vec_tensor.cpp::walk_nd_indices | 3 | - | - | - |
| simd_kernels.cpp::col_sum_range | 3 | - | - | - |
| sparse_coo.cpp::Coo::finish_ingest | 2 | vector_init 1 | dense<->coo 1, coo->csf/csr/csc 1 | - |
| sparse_coo.cpp::Coo::csf_view | 3 | - | coo->csf/csr/csc 2 | - |
| sparse_dispatch.cpp::einsum_spgemm | 2 | vector_grow 1 | - | - |
| tape_simd.cpp::ReduceRows | 3 | - | - | - |
| csf.cpp::Tensor::bytes | 2 | - | - | - |
| csf.cpp::view_of | 2 | - | - | - |
| dense_kernels.hpp::for_each_row | 2 | - | - | - |
| dense_kernels.hpp::binary_inplace | 2 | - | - | - |
| einsum_engine.cpp::memo_key | 2 | - | - | - |
| einsum_engine.cpp::cached_rowsums | 0 | vector_init 2 | - | - |
| einsum_exec.cpp::exec_dense | 1 | vector_init 1 | - | - |
| einsum_exec.cpp::dense_prog | 2 | - | - | - |
| einsum_exec.cpp::factorised_eval | 1 | vector_init 1 | - | - |
| nd_vec_tensor.cpp::NdVec::one_hot | 1 | vector_grow 1 | - | - |
| row_sparse.cpp::RowSparse::to_dense | 2 | - | dense<->coo 1, rowsparse 1 | - |
| simd_kernels.cpp::copy_clipped_range | 2 | - | - | - |
| simd_kernels.cpp::sigmoid_bias_range | 2 | - | - | - |
| simd_kernels.cpp::tanh_bias_range | 2 | - | - | - |
| simd_kernels.cpp::gelu_bias_range | 2 | - | - | - |
| sparse_coo.cpp::check_perm | 1 | vector_init 1 | - | - |
| sparse_coo.cpp::Coo::blank | 0 | uninit_heap 2 | - | - |
| sparse_coo.cpp::Coo::from_triplets | 2 | - | dense<->coo 2 | - |
| sparse_coo.cpp::Coo::original_key | 2 | - | - | - |
| sparse_coo.cpp::Coo::coords_of | 1 | vector_init 1 | - | - |
| sparse_coo.cpp::Coo::pattern_hash | 2 | - | - | - |
| sparse_dispatch.cpp::einsum_auto_dense_into | 2 | - | dense<->coo 6 | - |
| sparse_dispatch.cpp::einsum_auto_stream | 1 | vector_grow 1 | - | - |
| sparse_ew.cpp::relu_grad_from_dense | 1 | vector_grow 1 | dense<->coo 1 | - |
| sparse_ew.cpp::mul_coo_intersect | 1 | vector_grow 1 | - | - |
| sparse_ew.cpp::strides_of | 1 | vector_init 1 | - | - |
| sparse_ew.cpp::spmm_impl | 2 | - | - | - |
| sparse_ew.cpp::slice_coo | 1 | vector_grow 1 | - | - |
| sparse_ew.cpp::unslice_coo | 1 | vector_init 1 | - | - |
| tape.cpp::contiguous | 2 | - | - | - |
| tape.cpp::run_strided | 2 | - | - | - |
| dense_kernels.hpp::classify | 1 | - | - | - |
| einsum_engine.cpp::debug_plan | 0 | thread_local 1 | - | - |
| einsum_exec.cpp::? | 1 | - | - | - |
| einsum_exec.cpp::prod_of | 1 | - | - | - |
| einsum_exec.cpp::NdVec::set_einsum_cost_constants | 1 | - | - | - |
| nd_vec_tensor.cpp::NdVec::expanded | 0 | vector_grow 1 | - | - |
| nd_vec_tensor.cpp::NdVec::reshaped | 1 | - | - | - |
| nd_vec_tensor.cpp::NdVec::scatter_add_nd | 1 | - | - | - |
| row_sparse.cpp::RowSparse::scatter_into_zeroed | 1 | - | dense<->coo 1, rowsparse 1 | - |
| simd_kernels.cpp::sigmoid_range | 1 | - | - | - |
| simd_kernels.cpp::sigmoid_grad_range | 1 | - | - | - |
| simd_kernels.cpp::tanh_range | 1 | - | - | - |
| simd_kernels.cpp::tanh_grad_range | 1 | - | - | - |
| simd_kernels.cpp::gelu_range | 1 | - | - | - |
| simd_kernels.cpp::gelu_grad_range | 1 | - | - | - |
| simd_kernels.cpp::exp_range | 1 | - | - | - |
| simd_kernels.cpp::log_range | 1 | - | - | - |
| sparse_coo.cpp::numel_of | 1 | - | - | - |
| sparse_coo.cpp::level_bounds | 1 | - | coo->csf/csr/csc 1 | - |
| sparse_coo.cpp::is_identity | 1 | - | - | - |
| sparse_coo.cpp::level_dims | 1 | - | - | - |
| sparse_coo.cpp::Coo::order | 0 | vector_init 1 | - | - |
| sparse_coo.cpp::Coo::allocate | 0 | uninit_heap 1 | - | - |
| sparse_coo.cpp::Coo::dense_mirror | 0 | uninit_heap 1 | dense<->coo 1 | - |
| sparse_coo.cpp::Coo::scatter_into_zeroed | 1 | - | dense<->coo 1 | - |
| sparse_coo.cpp::Coo::to_dense | 1 | - | dense<->coo 1 | - |
| sparse_coo.cpp::Coo::derived_bytes | 1 | - | - | - |
| sparse_dispatch.cpp::Dec | 1 | - | - | - |
| sparse_dispatch.cpp::operator() | 1 | - | - | - |
| sparse_dispatch.cpp::run | 1 | - | - | - |
| sparse_dispatch.cpp::next | 1 | - | - | - |
| sparse_dispatch.cpp::next | 1 | - | - | - |
| sparse_dispatch.cpp::dense_numel_of | 1 | - | - | - |
| sparse_dispatch.cpp::import_plan_hints | 1 | - | - | - |
| sparse_dispatch.cpp::plan_cache_size | 1 | - | - | - |
| sparse_dispatch.cpp::axis_of | 1 | - | - | - |
| sparse_dispatch.cpp::labels_of | 1 | - | - | - |
| sparse_dispatch.cpp::einsum_auto_dense_into | 1 | - | dense<->coo 4 | - |
| sparse_dispatch.cpp::drain | 1 | - | stream drain 1, dense<->coo 1 | - |
| sparse_ew.cpp::Cells | 1 | - | - | - |
| sparse_ew.cpp::relu_forward | 1 | - | - | - |
| sparse_ew.cpp::relu_backward | 1 | - | - | - |
| sparse_ew.cpp::mul_dense_forward | 1 | - | - | - |
| sparse_ew.cpp::mul_dense_backward | 1 | - | - | - |
| sparse_ew.cpp::apply | 0 | uninit_heap 1 | - | - |
| sparse_ew.cpp::map_forward | 0 | uninit_heap 1 | dense<->coo 1, rowsparse 2 | - |
| sparse_ew.cpp::is_identity | 1 | - | - | - |
| sparse_ew.cpp::clip_values | 1 | - | - | - |
| sparse_ew.cpp::scatter_add | 1 | - | - | - |
| tape.cpp::numel | 1 | - | - | - |
| tape.cpp::label_stride | 1 | - | - | - |
| tape.cpp::mask_size | 1 | - | - | - |
| tape.cpp::coalesce | 1 | - | - | - |
| tape.cpp::make_tile | 1 | - | - | - |
| nd_vec_tensor.cpp::NdVec::transposed | 0 | - | axis permute 2 | - |
| sparse_coo.cpp::Coo::from_keys | 0 | - | dense<->coo 2 | - |
| sparse_coo.cpp::Coo::from_keys | 0 | - | dense<->coo 2 | - |
| sparse_coo.cpp::Coo::from_dense | 0 | - | dense<->coo 2 | - |
| sparse_coo.cpp::Coo::from_dense_counted | 0 | - | dense<->coo 2 | - |
| sparse_dispatch.cpp::einsum_rows | 0 | - | rowsparse 1 | - |
| sparse_dispatch.cpp::einsum_auto_dense_reuse | 0 | - | dense<->coo 2 | - |
| sparse_dispatch.cpp::einsum_auto_dense | 0 | - | dense<->coo 1 | - |
| sparse_dispatch.cpp::einsum_auto_dense | 0 | - | dense<->coo 2 | - |
| sparse_ew.cpp::x_finite | 0 | - | dense<->coo 1 | - |
| sparse_ew.cpp::densify_grad | 0 | - | dense<->coo 1 | - |
