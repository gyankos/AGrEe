# 1b / 1c - structural Einstein-sum workloads (ms; one process, one core)

Verdicts use the two-step gate: consistency (effect size |dmedian| / pooled(1.4826 MAD) >= 2) AND practical significance (|dmedian| > 2 us + 0.05 x min median). "faster" = consistent AND meaningful; "comparable" = noise or negligible; "slower" = the other one wins; "inconclusive" = large gap but too noisy.

## 1b  best C++ route vs best Python implementation (input conversion charged; outer2: dense delivery). The oracle has no repetition MAD in the route table: only the practical threshold is applied here.

| family | cases | sum best C++ (ms) | sum best Python (ms) | geomean speed-up C++/Python | C++ faster in | most frequent best Python impl |
|---|---|---|---|---|---|---|
| triangle | 103 | 2.993 | 66.937 | 7.84x | 99% | torch.einsum |
| chain3 | 97 | 13.317 | 43.515 | 4.45x | 96% | torch_dense |
| batched | 108 | 8.128 | 34.793 | 7.13x | 100% | torch_dense |
| star | 111 | 0.491 | 69.976 | 31.99x | 100% | torch_dense |
| outer2 | 61 | 275.476 | 2471.054 | 12.66x | 92% | torch_dense |

## 1c  ablation of ForeSum, held-out common cases (time = decision + kernel + delivery) vs torch.einsum (densification + einsum)


**speed-up (geomean of torch.einsum time / variant time) and faster-in % (gate winners) and faster-or-comparable % (winners + noise/negligible), per query type**

| variant | triangle (n=86) speed-up | triangle faster % | triangle faster or comparable % | chain3 (n=84) speed-up | chain3 faster % | chain3 faster or comparable % | batched (n=88) speed-up | batched faster % | batched faster or comparable % | star (n=91) speed-up | star faster % | star faster or comparable % | outer2 (n=47) speed-up | outer2 faster % | outer2 faster or comparable % | ALL (n=396) speed-up | ALL faster % | ALL faster or comparable % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 20.04x | 99% | 99% | 4.15x | 100% | 100% | 11.37x | 100% | 100% | 6.70x | 88% | 90% | 2.15x | 85% | 91% | 7.55x | 95% | 96% |
| cost model | 16.78x | 99% | 99% | 4.30x | 95% | 96% | 10.90x | 100% | 100% | 5.26x | 87% | 89% | 2.49x | 83% | 87% | 6.97x | 94% | 95% |
| ForeSum L3 (experts+student) | 16.25x | 99% | 99% | 5.24x | 100% | 100% | 10.27x | 100% | 100% | 7.04x | 90% | 93% | 6.13x | 94% | 94% | 8.48x | 97% | 97% |
| student alone | 18.08x | 99% | 100% | 5.47x | 98% | 98% | 11.04x | 100% | 100% | 7.40x | 90% | 92% | 6.81x | 96% | 96% | 9.12x | 96% | 97% |
| student + ok check (top-1) | 17.73x | 99% | 100% | 5.48x | 99% | 99% | 11.31x | 100% | 100% | 6.83x | 86% | 87% | 6.19x | 91% | 91% | 8.87x | 95% | 96% |
| best of baseline/cost/L3 (oracle choice) | 21.01x | 100% | 100% | 6.20x | 100% | 100% | 13.08x | 100% | 100% | 7.75x | 92% | 93% | 6.75x | 96% | 98% | 10.14x | 98% | 98% |

**full verdicts against torch.einsum: faster / comparable (noise+negligible) / inconclusive / slower, per query type**

| variant | triangle (n=86) | chain3 (n=84) | batched (n=88) | star (n=91) | outer2 (n=47) | ALL (n=396) |
|---|---|---|---|---|---|---|
| baseline | 85 / 0 / 1 / 0 | 84 / 0 / 0 / 0 | 88 / 0 / 0 / 0 | 80 / 2 / 3 / 6 | 40 / 3 / 2 / 2 | 377 / 5 / 6 / 8 |
| cost model | 85 / 0 / 1 / 0 | 80 / 1 / 1 / 2 | 88 / 0 / 0 / 0 | 79 / 2 / 1 / 9 | 39 / 2 / 4 / 2 | 371 / 5 / 7 / 13 |
| ForeSum L3 (experts+student) | 85 / 0 / 1 / 0 | 84 / 0 / 0 / 0 | 88 / 0 / 0 / 0 | 82 / 3 / 0 / 6 | 44 / 0 / 1 / 2 | 383 / 3 / 2 / 8 |
| student alone | 85 / 1 / 0 / 0 | 82 / 0 / 2 / 0 | 88 / 0 / 0 / 0 | 82 / 2 / 0 / 7 | 45 / 0 / 0 / 2 | 382 / 3 / 2 / 9 |
| student + ok check (top-1) | 85 / 1 / 0 / 0 | 83 / 0 / 1 / 0 | 88 / 0 / 0 / 0 | 78 / 1 / 4 / 8 | 43 / 0 / 2 / 2 | 377 / 2 / 7 / 10 |

**pairwise: is one ForeSum candidate really better than another? (faster / comparable / inconclusive / slower for the FIRST against the second)**

| pair | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| L3 vs baseline | 3 / 42 / 10 / 31 | 24 / 47 / 3 / 10 | 0 / 71 / 2 / 15 | 14 / 60 / 12 / 5 | 14 / 22 / 7 / 4 | 55 / 242 / 34 / 65 |
| student vs baseline | 6 / 53 / 10 / 17 | 29 / 44 / 3 / 8 | 1 / 70 / 2 / 15 | 17 / 60 / 10 / 4 | 17 / 24 / 6 / 0 | 70 / 251 / 31 / 44 |
| student vs L3 | 17 / 54 / 13 / 2 | 13 / 61 / 10 / 0 | 6 / 75 / 6 / 1 | 12 / 71 / 7 / 1 | 10 / 24 / 12 / 1 | 58 / 285 / 48 / 5 |
| studentok vs baseline | 5 / 48 / 17 / 16 | 35 / 37 / 5 / 7 | 2 / 71 / 1 / 14 | 15 / 43 / 19 / 14 | 14 / 23 / 6 / 4 | 71 / 222 / 48 / 55 |
| studentok vs L3 | 9 / 63 / 12 / 2 | 15 / 58 / 7 / 4 | 6 / 72 / 9 / 1 | 7 / 66 / 12 / 6 | 3 / 28 / 12 / 4 | 40 / 287 / 52 / 17 |
| studentok vs student | 6 / 59 / 15 / 6 | 6 / 58 / 14 / 6 | 3 / 77 / 7 / 1 | 8 / 56 / 10 / 17 | 4 / 25 / 8 / 10 | 27 / 275 / 54 / 40 |
| cost vs baseline | 2 / 57 / 6 / 21 | 26 / 46 / 2 / 10 | 2 / 70 / 3 / 13 | 3 / 44 / 13 / 31 | 5 / 32 / 10 / 0 | 38 / 249 / 34 / 75 |

**regret vs the best C++ route of 1b: geomean time/best (1.00 = oracle; torch.einsum for reference)**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| baseline | 0.86 | 3.26 | 1.40 | 7.52 | 7.28 | 2.70 |
| cost model | 1.03 | 3.14 | 1.46 | 9.58 | 6.30 | 2.92 |
| ForeSum L3 (experts+student) | 1.06 | 2.58 | 1.55 | 7.16 | 2.56 | 2.40 |
| student alone | 0.96 | 2.47 | 1.44 | 6.81 | 2.30 | 2.23 |
| student + ok check (top-1) | 0.97 | 2.47 | 1.41 | 7.38 | 2.53 | 2.30 |
| best of baseline/cost/L3 | 0.82 | 2.18 | 1.22 | 6.50 | 2.32 | 2.01 |
| torch.einsum | 17.27 | 13.52 | 15.91 | 50.37 | 15.68 | 20.35 |

**no timing: held-out cases where the variant produced no timing at all (should be 0; a case the table cannot score is still timed)**

| variant | held-out cases | no result |
|---|---|---|
| baseline | 396 | 0 |
| cost model | 396 | 0 |
| ForeSum L3 (experts+student) | 396 | 0 |
| student alone | 396 | 0 |
| student + ok check (top-1) | 396 | 0 |
| student alone, no tier | 396 | 0 |
| ForeSum L3, no tier | 396 | 0 |

**sum of times (ms), common cases**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| baseline | 2.180 | 23.882 | 8.106 | 2.146 | 1756.638 | 1792.953 |
| cost model | 2.814 | 20.338 | 10.929 | 3.067 | 1730.208 | 1767.355 |
| ForeSum L3 (experts+student) | 2.883 | 9.917 | 13.192 | 1.966 | 262.567 | 290.523 |
| student alone | 2.578 | 9.271 | 12.012 | 1.871 | 239.097 | 264.829 |
| student + ok check (top-1) | 2.619 | 9.288 | 12.219 | 2.045 | 254.319 | 280.490 |
| best of baseline/cost/L3 | 2.090 | 7.158 | 7.908 | 1.824 | 261.515 | 280.495 |
| torch.einsum | 2029.547 | 101.160 | 63.995 | 249.400 | 1800.935 | 4245.036 |

**decision quality alone (size tier off): geomean time/best C++ route | faster-than-torch.einsum % (gate)**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| cost model, no tier | 1.45 | 87% | 52.55 | 23% | 17.48 | 49% | 13.32 | 77% | 5.95 | 74% | 10.63 | 61% |
| ForeSum L3, no tier | 1.03 | 99% | 3.65 | 94% | 4.89 | 94% | 6.24 | 97% | 1.69 | 96% | 3.06 | 96% |
| student alone, no tier | 1.14 | 98% | 3.94 | 95% | 5.38 | 90% | 6.45 | 97% | 1.86 | 91% | 3.31 | 94% |
| student + ok check, no tier | 1.11 | 97% | 3.60 | 95% | 5.17 | 89% | 6.03 | 96% | 1.78 | 94% | 3.13 | 94% |

## most correlated operand dimensions (|Spearman| vs log time; major, minor1, minor2) for the reference time (best C++)

| family | major | minor1 | minor2 |
|---|---|---|---|
| triangle | numel (+0.76) | nnz (+0.75) | n (+0.42) |
| chain3 | out_cells (+0.87) | numel (+0.86) | nnz (+0.83) |
| batched | out_cells (+0.93) | numel (+0.92) | nnz (+0.67) |
| star | nnz (+0.92) | numel (+0.64) | rank (+0.35) |
| outer2 | numel (+0.86) | out_cells (+0.86) | nnz (+0.78) |
