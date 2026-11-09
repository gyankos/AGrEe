| level | picked ms / oracle ms (3 splits) | regret | mean ratio (range) | best pick | within 5% | failing picks | picks that ran: ms / oracle ms (regret) |
|---|---|---|---|---|---|---|---|
| constant: best single route (legacy.ndvec.dense@1) | 68206 / 1700 | +3913% | x1.949 (1.898-2.029) | 8.4% | 62.8% | 126 | 813 / 238 (+241%) |
| L0 fitted cost models (argmin est_ms) | 4168 / 1700 | +145% | x1.917 (1.840-2.012) | 20.6% | 65.5% | 0 | 4168 / 1700 (+145%) |
| L1 CART dense/sparse (F0) + cost models | 2644 / 1700 | +56% | x1.813 (1.675-2.022) | 22.3% | 67.8% | 0 | 2644 / 1700 (+56%) |
| L1 CART dense/sparse (F2) + cost models | 2486 / 1700 | +46% | x1.761 (1.652-1.871) | 23.7% | 69.3% | 0 | 2486 / 1700 (+46%) |
| L2 CART over routes (F0) | 9671 / 1700 | +469% | x1.215 (1.180-1.245) | 42.1% | 89.9% | 3 | 1450 / 1098 (+32%) |
| L2 CART over routes (F1) | 9774 / 1700 | +475% | x1.251 (1.195-1.290) | 39.5% | 88.7% | 3 | 1553 / 1098 (+41%) |
| L2 CART over routes (F2) | 12945 / 1700 | +662% | x1.264 (1.217-1.296) | 45.6% | 88.1% | 7 | 1376 / 964 (+43%) |
| L3 expert stack | 8738 / 1700 | +414% | x1.097 (1.088-1.102) | 53.7% | 93.7% | 3 | 1258 / 1098 (+15%) |
| L3b expert stack, power-law baseline + forest residual | 8796 / 1700 | +417% | x1.081 (1.077-1.084) | 53.4% | 94.7% | 3 | 1317 / 1098 (+20%) |
| L3 without the ok head | 25993 / 1700 | +1429% | x1.104 (1.102-1.109) | 53.7% | 93.7% | 8 | 506 / 402 (+26%) |
| L3 expert stack, risk-aware (lambda 1) | 8802 / 1700 | +418% | x1.102 (1.091-1.119) | 52.0% | 93.5% | 3 | 1323 / 1098 (+20%) |
| L3 expert stack, risk-aware (lambda 2) | 8766 / 1700 | +416% | x1.118 (1.116-1.120) | 48.9% | 92.0% | 3 | 1287 / 1098 (+17%) |
