# 1b / 1c - structural Einstein-sum workloads (ms; one process, one core)

Verdicts use the two-step gate: consistency (effect size |dmedian| / pooled(1.4826 MAD) >= 2) AND practical significance (|dmedian| > 2 us + 0.05 x min median). "faster" = consistent AND meaningful; "comparable" = noise or negligible; "slower" = the other one wins; "inconclusive" = large gap but too noisy.

## 1b  best C++ route vs best Python implementation (input conversion charged; outer2: dense delivery). The oracle has no repetition MAD in the route table: only the practical threshold is applied here.

| family | cases | sum best C++ (ms) | sum best Python (ms) | geomean speed-up C++/Python | C++ faster in | most frequent best Python impl |
|---|---|---|---|---|---|---|
| triangle | 87 | 1.702 | 15.897 | 7.15x | 100% | torch.einsum |
| chain3 | 81 | 0.937 | 3.243 | 5.25x | 96% | torch_dense |
| batched | 103 | 2.626 | 11.258 | 8.91x | 100% | torch_dense |
| star | 95 | 0.291 | 6.150 | 25.66x | 100% | torch_dense |
| outer2 | 61 | 2057.697 | 2471.054 | 2.86x | 89% | torch_dense |

## 1c  ablation of ForeSum, held-out common cases (time = decision + kernel + delivery) vs torch.einsum (densification + einsum)


**speed-up (geomean of torch.einsum time / variant time) and faster-in % (gate verdict), per query type**

| variant | triangle (n=62) speed-up | triangle faster % | chain3 (n=65) speed-up | chain3 faster % | batched (n=81) speed-up | batched faster % | star (n=79) speed-up | star faster % | outer2 (n=35) speed-up | outer2 faster % | ALL (n=322) speed-up | ALL faster % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 7.65x | 98% | 4.01x | 100% | 8.47x | 100% | 2.94x | 86% | 1.95x | 71% | 4.70x | 93% |
| cost model | 7.23x | 98% | 3.23x | 89% | 7.95x | 100% | 2.85x | 85% | 1.97x | 74% | 4.35x | 91% |
| ForeSum L3 (experts+student) | 7.37x | 98% | 3.75x | 100% | 7.87x | 100% | 2.92x | 87% | 1.96x | 71% | 4.51x | 93% |
| student alone | 7.37x | 98% | 4.22x | 100% | 8.06x | 100% | 3.02x | 87% | 1.93x | 69% | 4.68x | 93% |
| student + ok check (top-1) | 7.59x | 98% | 4.16x | 100% | 7.87x | 100% | 3.10x | 89% | 1.94x | 74% | 4.70x | 94% |
| best of baseline/cost/L3 (oracle choice) | 7.81x | 98% | 4.51x | 100% | 9.28x | 100% | 3.06x | 87% | 2.04x | 80% | 5.01x | 94% |

**full verdicts against torch.einsum: faster / comparable (noise+negligible) / inconclusive / slower, per query type**

| variant | triangle (n=62) | chain3 (n=65) | batched (n=81) | star (n=79) | outer2 (n=35) | ALL (n=322) |
|---|---|---|---|---|---|---|
| baseline | 61 / 0 / 0 / 1 | 65 / 0 / 0 / 0 | 81 / 0 / 0 / 0 | 68 / 3 / 0 / 8 | 25 / 3 / 4 / 3 | 300 / 6 / 4 / 12 |
| cost model | 61 / 0 / 0 / 1 | 58 / 2 / 3 / 2 | 81 / 0 / 0 / 0 | 67 / 2 / 1 / 9 | 26 / 3 / 3 / 3 | 293 / 7 / 7 / 15 |
| ForeSum L3 (experts+student) | 61 / 0 / 0 / 1 | 65 / 0 / 0 / 0 | 81 / 0 / 0 / 0 | 69 / 2 / 0 / 8 | 25 / 3 / 2 / 5 | 301 / 5 / 2 / 14 |
| student alone | 61 / 0 / 1 / 0 | 65 / 0 / 0 / 0 | 81 / 0 / 0 / 0 | 69 / 2 / 0 / 8 | 24 / 0 / 4 / 7 | 300 / 2 / 5 / 15 |
| student + ok check (top-1) | 61 / 0 / 0 / 1 | 65 / 0 / 0 / 0 | 81 / 0 / 0 / 0 | 70 / 1 / 0 / 8 | 26 / 2 / 2 / 5 | 303 / 3 / 2 / 14 |

**pairwise: is one ForeSum candidate really better than another? (faster / comparable / inconclusive / slower for the FIRST against the second)**

| pair | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| L3 vs baseline | 0 / 55 / 4 / 3 | 5 / 47 / 1 / 12 | 1 / 68 / 1 / 11 | 1 / 69 / 6 / 3 | 1 / 29 / 3 / 2 | 8 / 268 / 15 / 31 |
| student vs baseline | 0 / 54 / 5 / 3 | 8 / 49 / 1 / 7 | 2 / 68 / 0 / 11 | 1 / 71 / 7 / 0 | 1 / 30 / 1 / 3 | 12 / 272 / 14 / 24 |
| student vs L3 | 0 / 55 / 7 / 0 | 14 / 48 / 2 / 1 | 0 / 77 / 4 / 0 | 4 / 73 / 2 / 0 | 0 / 31 / 3 / 1 | 18 / 284 / 18 / 2 |
| studentok vs baseline | 0 / 56 / 3 / 3 | 7 / 50 / 2 / 6 | 3 / 67 / 0 / 11 | 1 / 71 / 7 / 0 | 0 / 30 / 2 / 3 | 11 / 274 / 14 / 23 |
| studentok vs L3 | 0 / 57 / 5 / 0 | 13 / 44 / 4 / 4 | 0 / 76 / 4 / 1 | 4 / 69 / 6 / 0 | 0 / 31 / 3 / 1 | 17 / 277 / 22 / 6 |
| studentok vs student | 0 / 56 / 5 / 1 | 2 / 58 / 2 / 3 | 0 / 78 / 1 / 2 | 0 / 77 / 1 / 1 | 0 / 31 / 4 / 0 | 2 / 300 / 13 / 7 |
| cost vs baseline | 0 / 54 / 4 / 4 | 2 / 49 / 3 / 11 | 2 / 66 / 0 / 13 | 0 / 67 / 8 / 4 | 1 / 31 / 2 / 1 | 5 / 267 / 17 / 33 |

**regret vs the best C++ route of 1b: geomean time/best (1.00 = oracle; torch.einsum for reference)**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| baseline | 1.33 | 3.95 | 2.27 | 12.37 | 2.16 | 3.45 |
| cost model | 1.41 | 4.89 | 2.42 | 12.79 | 2.14 | 3.73 |
| ForeSum L3 (experts+student) | 1.38 | 4.22 | 2.44 | 12.48 | 2.16 | 3.60 |
| student alone | 1.38 | 3.75 | 2.38 | 12.06 | 2.19 | 3.47 |
| student + ok check (top-1) | 1.34 | 3.80 | 2.44 | 11.75 | 2.18 | 3.45 |
| best of baseline/cost/L3 | 1.30 | 3.51 | 2.07 | 11.91 | 2.07 | 3.24 |
| torch.einsum | 10.20 | 15.82 | 19.21 | 36.41 | 4.22 | 16.22 |

**no timing: held-out cases where the variant produced no timing at all (should be 0; a case the table cannot score is still timed)**

| variant | held-out cases | no result |
|---|---|---|
| baseline | 322 | 0 |
| cost model | 322 | 0 |
| ForeSum L3 (experts+student) | 322 | 0 |
| student alone | 322 | 0 |
| student + ok check (top-1) | 322 | 0 |
| student alone, no tier | 322 | 0 |
| ForeSum L3, no tier | 322 | 0 |

**sum of times (ms), common cases**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| baseline | 1.523 | 2.676 | 3.203 | 2.027 | 998.007 | 1007.435 |
| cost model | 1.734 | 4.345 | 4.411 | 2.135 | 1007.337 | 1019.962 |
| ForeSum L3 (experts+student) | 1.655 | 1.904 | 5.811 | 2.019 | 1047.370 | 1058.759 |
| student alone | 1.656 | 1.669 | 5.626 | 1.942 | 1059.039 | 1069.932 |
| student + ok check (top-1) | 1.591 | 1.695 | 5.789 | 1.896 | 1039.377 | 1050.348 |
| best of baseline/cost/L3 | 1.482 | 1.714 | 3.170 | 1.947 | 988.422 | 996.734 |
| torch.einsum | 105.089 | 6.950 | 31.980 | 9.003 | 959.474 | 1112.496 |

**decision quality alone (size tier off): geomean time/best C++ route | faster-than-torch.einsum % (gate)**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| cost model, no tier | 1.97 | 79% | 120.91 | 9% | 30.77 | 41% | 16.32 | 78% | 2.69 | 54% | 15.69 | 52% |
| ForeSum L3, no tier | 1.77 | 87% | 11.81 | 45% | 8.67 | 68% | 11.63 | 95% | 2.41 | 63% | 6.35 | 73% |
| student alone, no tier | 1.95 | 87% | 5.73 | 94% | 7.07 | 86% | 11.03 | 97% | 2.50 | 57% | 5.27 | 88% |
| student + ok check, no tier | 1.72 | 87% | 5.74 | 95% | 6.94 | 88% | 10.00 | 100% | 2.40 | 57% | 4.98 | 89% |

## most correlated operand dimensions (|Spearman| vs log time; major, minor1, minor2) for the reference time (best C++)

| family | major | minor1 | minor2 |
|---|---|---|---|
| triangle | numel (+0.75) | nnz (+0.73) | rank (+0.47) |
| chain3 | nnz (+0.83) | out_cells (+0.83) | numel (+0.80) |
| batched | out_cells (+0.89) | numel (+0.88) | nnz (+0.68) |
| star | nnz (+0.87) | numel (+0.54) | rank (+0.38) |
| outer2 | numel (+0.99) | out_cells (+0.99) | n (+0.67) |
