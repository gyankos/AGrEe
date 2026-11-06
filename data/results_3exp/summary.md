
## C++ backend logds-numcpp

| suite | group | rows | legacy vs py fair | auto-cold vs py fair | auto vs py fair | auto+bound vs py fair | auto vs py pre | auto vs legacy | regret auto vs best C++ (mean/max) | regret auto vs all (mean/max) | auto wins vs py fair | sum auto ms | sum py fair ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| einsum_sparse | chain3 | 18 | 1.81x | 1.83x | 1.80x | - | 0.49x | 1.00x | 7.5% / 23.7% | 8.9% / 25.0% | 17/18 | 141.4 | 182.2 |
| einsum_sparse | spmm | 18 | 1.24x | 2.34x | 2.31x | - | 0.46x | 1.86x | 6.0% / 25.7% | 6.0% / 25.7% | 18/18 | 88.1 | 175.5 |
| jit_gated_mlp | sweep:batch | 12 | 2.76x | 2.79x | 2.73x | - | 2.73x | 0.99x | 5.0% / 17.8% | 5.0% / 17.8% | 12/12 | 242.2 | 410.2 |
| jit_gated_mlp | sweep:depth | 12 | 5.12x | 5.19x | 5.12x | - | 5.12x | 1.00x | 4.3% / 19.9% | 4.3% / 19.9% | 12/12 | 7.4 | 36.1 |
| jit_gated_mlp | sweep:width | 10 | 3.62x | 3.67x | 3.64x | - | 3.64x | 1.00x | 1.8% / 5.4% | 1.8% / 5.4% | 10/10 | 39.7 | 64.2 |
| jit_gated_mlp_memory | sweep:batch | 12 | 0.74x | 0.73x | 0.73x | - | 0.65x | 0.99x | 5.7% / 17.0% | 260.5% / 1227.1% | 6/12 | 937.1 | 1556.2 |
| jit_gated_mlp_memory | sweep:depth | 12 | 0.43x | 0.42x | 0.42x | - | 0.38x | 0.99x | 7.6% / 17.7% | 144.7% / 259.0% | 0/12 | 365.0 | 152.6 |
| jit_gated_mlp_memory | sweep:width | 10 | 0.95x | 1.02x | 1.01x | - | 0.85x | 1.06x | 3.2% / 10.1% | 108.6% / 269.6% | 4/10 | 1452.2 | 470.8 |

## C++ backend logds-std

| suite | group | rows | legacy vs py fair | auto-cold vs py fair | auto vs py fair | auto+bound vs py fair | auto vs py pre | auto vs legacy | regret auto vs best C++ (mean/max) | regret auto vs all (mean/max) | auto wins vs py fair | sum auto ms | sum py fair ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| einsum_sparse | batched | 18 | 1.06x | 1.06x | 1.06x | 1.06x | 0.61x | 1.00x | 7.4% / 44.1% | 13.2% / 44.1% | 12/18 | 9.6 | 8.6 |
| einsum_sparse | chain3 | 18 | 1.71x | 1.81x | 1.73x | 1.77x | 0.47x | 1.01x | 6.2% / 16.2% | 6.5% / 21.5% | 17/18 | 142.2 | 182.2 |
| einsum_sparse | spmm | 18 | 1.16x | 2.27x | 2.32x | 5.76x | 0.46x | 2.00x | 2.1% / 17.4% | 2.1% / 17.4% | 18/18 | 83.0 | 175.5 |
| einsum_sparse | star | 18 | 0.88x | 2.76x | 2.74x | 2.76x | 2.74x | 3.11x | 1.5% / 7.6% | 1.5% / 7.6% | 18/18 | 5.1 | 7.1 |
| jit_gated_mlp | sweep:batch | 12 | 2.77x | 2.70x | 2.79x | 2.88x | 2.79x | 1.01x | 2.6% / 19.2% | 2.6% / 19.2% | 12/12 | 216.2 | 410.2 |
| jit_gated_mlp | sweep:depth | 12 | 5.12x | 5.21x | 5.09x | 5.10x | 5.09x | 0.99x | 5.7% / 26.7% | 5.7% / 26.7% | 12/12 | 7.2 | 36.1 |
| jit_gated_mlp | sweep:width | 10 | 3.96x | 3.95x | 3.70x | 3.66x | 3.70x | 0.93x | 11.7% / 21.3% | 11.7% / 21.3% | 10/10 | 38.7 | 64.2 |
| jit_gated_mlp_memory | sweep:batch | 12 | 0.71x | 0.73x | 0.71x | 0.72x | 0.63x | 1.01x | 6.4% / 15.3% | 275.8% / 1310.8% | 6/12 | 966.2 | 1556.2 |
| jit_gated_mlp_memory | sweep:depth | 12 | 0.44x | 0.43x | 0.43x | 0.44x | 0.38x | 0.98x | 5.8% / 21.1% | 143.3% / 234.0% | 0/12 | 364.8 | 152.6 |
| jit_gated_mlp_memory | sweep:width | 10 | 1.00x | 1.06x | 0.99x | 1.02x | 0.84x | 0.99x | 9.4% / 23.1% | 114.4% / 268.9% | 4/10 | 1485.1 | 470.8 |

## einsum suite, std: per workload and phase (geometric mean over its 9 points; > 1 = C++ faster)

| workload | phase | legacy vs py fair | auto vs py fair | auto vs py pre | auto+bound vs py pre | auto vs legacy | points where auto > 1.1x slower than py fair |
|---|---|---|---|---|---|---|---|
| batched | fwd | 1.23x | 1.28x | 0.59x | 0.57x | 1.04x | - |
| batched | fwd_bwd | 0.92x | 0.89x | 0.63x | 0.65x | 0.97x | n256_d0.1, n256_d0.01, n1024_d0.1, n1024_d0.01, n1024_d0.001 |
| chain3 | fwd | 2.41x | 2.50x | 0.62x | 0.61x | 1.04x | - |
| chain3 | fwd_bwd | 1.21x | 1.20x | 0.36x | 0.38x | 0.99x | n8192_d0.001 |
| spmm | fwd | 1.31x | 2.32x | 0.42x | 2.24x | 1.78x | - |
| spmm | fwd_bwd | 1.03x | 2.32x | 0.52x | 0.59x | 2.26x | - |
| star | fwd | 1.11x | 2.94x | 2.94x | 2.95x | 2.65x | - |
| star | fwd_bwd | 0.70x | 2.55x | 2.55x | 2.57x | 3.64x | - |
