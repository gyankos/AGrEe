# 1b / 1c - structural Einstein-sum workloads (ms; one process, one core)

Verdicts use the two-step gate: consistency (effect size |dmedian| / pooled(1.4826 MAD) >= 2) AND practical significance (|dmedian| > 2 us + 0.05 x min median). "faster" = consistent AND meaningful; "comparable" = noise or negligible; "slower" = the other one wins; "inconclusive" = large gap but too noisy.

## 1b  best C++ route vs best Python implementation (input conversion charged; outer2: dense delivery). The oracle has no repetition MAD in the route table: only the practical threshold is applied here.

| family | cases | sum best C++ (ms) | sum best Python (ms) | geomean speed-up C++/Python | C++ faster in | most frequent best Python impl |
|---|---|---|---|---|---|---|
| triangle | 103 | 2.993 | 66.937 | 7.84x | 99% | torch.einsum |
| chain3 | 97 | 13.317 | 43.515 | 4.45x | 96% | torch_dense |
| batched | 108 | 8.128 | 34.793 | 7.13x | 100% | torch_dense |
| star | 111 | 0.491 | 69.976 | 31.99x | 100% | torch_dense |
| outer2 | 61 | 275.319 | 2471.054 | 16.76x | 95% | torch_dense |

## 1c  ablation of ForeSum, held-out common cases (time = decision + kernel + delivery) vs torch.einsum (densification + einsum)


**speed-up (geomean of torch.einsum time / variant time) and faster-in % (gate winners) and faster-or-comparable % (winners + noise/negligible), per query type**

| variant | triangle (n=86) speed-up | triangle faster % | triangle faster or comparable % | chain3 (n=84) speed-up | chain3 faster % | chain3 faster or comparable % | batched (n=88) speed-up | batched faster % | batched faster or comparable % | star (n=91) speed-up | star faster % | star faster or comparable % | outer2 (n=47) speed-up | outer2 faster % | outer2 faster or comparable % | ALL (n=396) speed-up | ALL faster % | ALL faster or comparable % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 17.69x | 98% | 98% | 3.09x | 79% | 80% | 10.31x | 97% | 99% | 1.05x | 30% | 31% | 1.94x | 60% | 81% | 4.36x | 73% | 77% |
| cost model | 19.09x | 99% | 99% | 4.01x | 92% | 94% | 11.08x | 99% | 99% | 1.03x | 27% | 30% | 2.72x | 74% | 87% | 4.93x | 78% | 81% |
| ForeSum L3 (experts+student) | 19.22x | 99% | 99% | 5.75x | 100% | 100% | 9.94x | 99% | 99% | 10.42x | 100% | 100% | 8.30x | 94% | 96% | 10.11x | 99% | 99% |
| student alone | 16.90x | 99% | 99% | 5.22x | 100% | 100% | 10.35x | 99% | 99% | 9.00x | 99% | 100% | 6.81x | 87% | 94% | 9.18x | 98% | 99% |
| student + ok check (top-1) | 19.55x | 99% | 100% | 5.07x | 96% | 96% | 10.00x | 99% | 99% | 10.22x | 100% | 100% | 8.53x | 94% | 94% | 9.88x | 98% | 98% |
| best of baseline/cost/L3 (oracle choice) | 20.17x | 99% | 99% | 6.15x | 100% | 100% | 13.02x | 100% | 100% | 10.42x | 100% | 100% | 9.03x | 98% | 98% | 11.11x | 99% | 99% |

**full verdicts against torch.einsum: faster / comparable (noise+negligible) / inconclusive / slower, per query type**

| variant | triangle (n=86) | chain3 (n=84) | batched (n=88) | star (n=91) | outer2 (n=47) | ALL (n=396) |
|---|---|---|---|---|---|---|
| baseline | 84 / 0 / 2 / 0 | 66 / 1 / 15 / 2 | 85 / 2 / 1 / 0 | 27 / 1 / 6 / 57 | 28 / 10 / 5 / 4 | 290 / 14 / 29 / 63 |
| cost model | 85 / 0 / 0 / 1 | 77 / 2 / 2 / 3 | 87 / 0 / 1 / 0 | 25 / 2 / 1 / 63 | 35 / 6 / 3 / 3 | 309 / 10 / 7 / 70 |
| ForeSum L3 (experts+student) | 85 / 0 / 0 / 1 | 84 / 0 / 0 / 0 | 87 / 0 / 0 / 1 | 91 / 0 / 0 / 0 | 44 / 1 / 1 / 1 | 391 / 1 / 1 / 3 |
| student alone | 85 / 0 / 0 / 1 | 84 / 0 / 0 / 0 | 87 / 0 / 0 / 1 | 90 / 1 / 0 / 0 | 41 / 3 / 1 / 2 | 387 / 4 / 1 / 4 |
| student + ok check (top-1) | 85 / 1 / 0 / 0 | 81 / 0 / 3 / 0 | 87 / 0 / 1 / 0 | 91 / 0 / 0 / 0 | 44 / 0 / 1 / 2 | 388 / 1 / 5 / 2 |

**pairwise: is one ForeSum candidate really better than another? (faster / comparable / inconclusive / slower for the FIRST against the second)**

| pair | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| L3 vs baseline | 7 / 68 / 10 / 1 | 41 / 21 / 17 / 5 | 6 / 68 / 3 / 11 | 91 / 0 / 0 / 0 | 21 / 16 / 5 / 5 | 166 / 173 / 35 / 22 |
| student vs baseline | 3 / 60 / 9 / 14 | 37 / 24 / 15 / 8 | 10 / 65 / 3 / 10 | 91 / 0 / 0 / 0 | 16 / 16 / 8 / 7 | 157 / 165 / 35 / 39 |
| student vs L3 | 1 / 51 / 9 / 25 | 1 / 65 / 7 / 11 | 4 / 74 / 8 / 2 | 6 / 59 / 1 / 25 | 0 / 26 / 5 / 16 | 12 / 275 / 30 / 79 |
| studentok vs baseline | 10 / 60 / 14 / 2 | 33 / 24 / 22 / 5 | 7 / 67 / 4 / 10 | 91 / 0 / 0 / 0 | 21 / 19 / 5 / 2 | 162 / 170 / 45 / 19 |
| studentok vs L3 | 10 / 58 / 13 / 5 | 4 / 52 / 20 / 8 | 3 / 77 / 5 / 3 | 11 / 67 / 2 / 11 | 9 / 23 / 10 / 5 | 37 / 277 / 50 / 32 |
| studentok vs student | 24 / 48 / 13 / 1 | 9 / 57 / 15 / 3 | 4 / 73 / 8 / 3 | 21 / 66 / 3 / 1 | 18 / 20 / 8 / 1 | 76 / 264 / 47 / 9 |
| cost vs baseline | 8 / 71 / 7 / 0 | 23 / 30 / 24 / 7 | 12 / 66 / 6 / 4 | 20 / 23 / 25 / 23 | 12 / 24 / 5 / 6 | 75 / 214 / 67 / 40 |

**regret vs the best C++ route of 1b: geomean time/best (1.00 = oracle; torch.einsum for reference)**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| baseline | 0.98 | 4.37 | 1.54 | 47.80 | 11.10 | 4.85 |
| cost model | 0.90 | 3.37 | 1.44 | 48.77 | 7.89 | 4.28 |
| ForeSum L3 (experts+student) | 0.90 | 2.35 | 1.60 | 4.83 | 2.59 | 2.09 |
| student alone | 1.02 | 2.59 | 1.54 | 5.60 | 3.16 | 2.30 |
| student + ok check (top-1) | 0.88 | 2.67 | 1.59 | 4.93 | 2.52 | 2.14 |
| best of baseline/cost/L3 | 0.86 | 2.20 | 1.22 | 4.83 | 2.38 | 1.90 |
| torch.einsum | 17.27 | 13.52 | 15.91 | 50.37 | 21.50 | 21.13 |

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
| baseline | 2.406 | 10.770 | 13.502 | 12.848 | 1733.630 | 1773.156 |
| cost model | 2.282 | 18.116 | 11.198 | 13.735 | 1825.424 | 1870.755 |
| ForeSum L3 (experts+student) | 2.327 | 10.226 | 13.779 | 1.109 | 503.558 | 530.999 |
| student alone | 2.603 | 10.854 | 13.416 | 1.322 | 584.867 | 613.062 |
| student + ok check (top-1) | 2.180 | 10.075 | 13.355 | 1.128 | 804.704 | 831.442 |
| best of baseline/cost/L3 | 2.187 | 7.538 | 10.160 | 1.109 | 502.421 | 523.416 |
| torch.einsum | 2029.547 | 101.160 | 63.995 | 249.400 | 1800.935 | 4245.036 |

**decision quality alone (size tier off): geomean time/best C++ route | faster-than-torch.einsum % (gate)**

| variant | triangle | chain3 | batched | star | outer2 | ALL |
|---|---|---|---|---|---|---|
| cost model, no tier | 0.76 | 99% | 3.46 | 93% | 2.30 | 85% | 39.07 | 31% | 8.37 | 68% | 4.41 | 75% |
| ForeSum L3, no tier | 0.91 | 95% | 2.46 | 100% | 1.93 | 92% | 4.76 | 100% | 2.47 | 89% | 2.19 | 96% |
| student alone, no tier | 1.01 | 94% | 2.39 | 99% | 2.09 | 93% | 5.13 | 100% | 2.36 | 91% | 2.29 | 96% |
| student + ok check, no tier | 0.95 | 97% | 2.92 | 95% | 2.06 | 93% | 4.99 | 100% | 2.59 | 91% | 2.36 | 96% |

## most correlated operand dimensions (|Spearman| vs log time; major, minor1, minor2) for the reference time (best C++)

| family | major | minor1 | minor2 |
|---|---|---|---|
| triangle | numel (+0.76) | nnz (+0.75) | n (+0.42) |
| chain3 | out_cells (+0.87) | numel (+0.86) | nnz (+0.83) |
| batched | out_cells (+0.93) | numel (+0.92) | nnz (+0.67) |
| star | nnz (+0.92) | numel (+0.64) | rank (+0.35) |
| outer2 | numel (+0.88) | out_cells (+0.88) | nnz (+0.75) |
