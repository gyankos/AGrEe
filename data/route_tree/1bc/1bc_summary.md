# 1b / 1c - structural Einstein-sum workloads (ms; one process, one core)

"slower"/"faster" ignore differences below 2 us (noise of 5-30 us kernels).

## 1b  best C++ route vs best Python implementation (input conversion charged; outer2: dense delivery)

| family | cases | sum best C++ (ms) | sum best Python (ms) | geomean speed-up C++/Python | C++ faster in | most frequent best Python impl |
|---|---|---|---|---|---|---|
| triangle | 87 | 1.702 | 12.656 | 5.52x | 100% | torch.einsum |
| chain3 | 81 | 0.937 | 3.264 | 4.51x | 96% | torch_dense |
| batched | 103 | 2.626 | 10.316 | 7.46x | 100% | torch_dense |
| star | 95 | 0.291 | 5.007 | 20.13x | 100% | torch_dense |
| outer2 | 61 | 2057.697 | 2260.299 | 2.20x | 80% | torch_dense |

## 1c  ablation of ForeSum, held-out cases (time = decision + kernel + delivery) vs torch.einsum (densification + einsum); every table below is over the common set of cases where ALL variants ran


**regret vs best C++ route of 1b: geomean time/best (1.00 = oracle)**

| family | cases | baseline | cost model | ForeSum (L3) | student alone | best of baseline/cost/L3 | torch.einsum |
|---|---|---|---|---|---|---|---|
| triangle | 51 | 1.54 | 1.51 | 1.63 | 1.64 | 1.42 | 8.43 |
| chain3 | 65 | 4.51 | 5.15 | 5.04 | 4.22 | 3.83 | 14.05 |
| batched | 81 | 2.52 | 2.64 | 3.01 | 2.63 | 2.24 | 17.15 |
| star | 79 | 13.85 | 14.66 | 13.71 | 13.33 | 12.72 | 29.53 |
| outer2 | 26 | 3.07 | 3.17 | 3.11 | 3.22 | 2.92 | 4.53 |
| ALL | 302 | 4.17 | 4.41 | 4.52 | 4.18 | 3.76 | 14.98 |

**geomean speed-up vs torch.einsum (> 1: faster than torch.einsum)**

| family | cases | baseline | cost model | ForeSum (L3) | student alone | best of baseline/cost/L3 | torch.einsum |
|---|---|---|---|---|---|---|---|
| triangle | 51 | 5.48x | 5.59x | 5.19x | 5.15x | 5.92x | 1.00x |
| chain3 | 65 | 3.11x | 2.73x | 2.79x | 3.33x | 3.67x | 1.00x |
| batched | 81 | 6.81x | 6.48x | 5.70x | 6.53x | 7.64x | 1.00x |
| star | 79 | 2.13x | 2.01x | 2.15x | 2.22x | 2.32x | 1.00x |
| outer2 | 26 | 1.47x | 1.43x | 1.46x | 1.41x | 1.55x | 1.00x |
| ALL | 302 | 3.59x | 3.39x | 3.31x | 3.58x | 3.99x | 1.00x |

**faster than torch.einsum in % of the queries**

| family | cases | baseline | cost model | ForeSum (L3) | student alone | best of baseline/cost/L3 | torch.einsum |
|---|---|---|---|---|---|---|---|
| triangle | 51 | 94% | 94% | 92% | 94% | 94% | - |
| chain3 | 65 | 100% | 94% | 98% | 100% | 100% | - |
| batched | 81 | 100% | 100% | 100% | 100% | 100% | - |
| star | 79 | 76% | 80% | 78% | 82% | 81% | - |
| outer2 | 26 | 65% | 62% | 62% | 62% | 65% | - |
| ALL | 302 | 90% | 89% | 89% | 91% | 91% | - |

**failures: held-out cases where the variant produced no result (the run threw: a route chosen without the ok check could not run) - NOT in the columns above for that variant**

| variant | held-out cases | no result |
|---|---|---|
| baseline | 322 | 0 |
| cost model | 322 | 0 |
| ForeSum (L3) | 322 | 0 |
| student alone | 322 | 20 |
| student alone, no tier | 322 | 20 |
| ForeSum, no tier | 322 | 0 |

**sum of times (ms), common cases**

| family | cases | baseline | cost model | ForeSum (L3) | student alone | best of baseline/cost/L3 | torch.einsum |
|---|---|---|---|---|---|---|---|
| triangle | 51 | 1.715 | 1.786 | 1.928 | 1.937 | 1.607 | 86.098 |
| chain3 | 65 | 2.863 | 4.463 | 2.422 | 1.874 | 2.010 | 7.666 |
| batched | 81 | 3.548 | 4.271 | 7.091 | 6.636 | 3.499 | 35.845 |
| star | 79 | 2.330 | 2.504 | 2.198 | 2.144 | 2.053 | 8.938 |
| outer2 | 26 | 468.260 | 472.386 | 522.616 | 538.920 | 466.471 | 394.570 |
| ALL | 302 | 478.717 | 485.411 | 536.254 | 551.511 | 475.640 | 533.117 |

**decision quality alone (size tier off): geomean time/best C++ route | faster than torch.einsum**

| family | cases | cost model, no tier | ForeSum, no tier | student alone, no tier |
|---|---|---|---|---|
| triangle | 51 | 2.31 | 75% | 2.35 | 75% | 2.28 | 75% |
| chain3 | 65 | 119.07 | 8% | 16.97 | 22% | 10.51 | 60% |
| batched | 81 | 31.83 | 37% | 12.86 | 43% | 11.02 | 54% |
| star | 79 | 17.20 | 75% | 13.74 | 75% | 13.81 | 84% |
| outer2 | 26 | 3.50 | 54% | 3.36 | 62% | 3.64 | 58% |
| ALL | 302 | 19.11 | 48% | 9.29 | 54% | 8.06 | 67% |

## most correlated operand dimensions (|Spearman| vs log time; major, minor1, minor2) for the reference time (best C++)

| family | major | minor1 | minor2 |
|---|---|---|---|
| triangle | numel (+0.75) | nnz (+0.73) | rank (+0.47) |
| chain3 | nnz (+0.83) | out_cells (+0.83) | numel (+0.80) |
| batched | out_cells (+0.89) | numel (+0.88) | nnz (+0.68) |
| star | nnz (+0.87) | numel (+0.54) | rank (+0.38) |
| outer2 | numel (+0.99) | out_cells (+0.99) | n (+0.67) |
