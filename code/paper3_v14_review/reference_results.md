# Independent numerical reference results

These are recorded results from the independent numerical
review, not an execution log of the archive builder itself.

## Three-qubit chain

| Quantity | Value |
|---|---:|
| lambda_1 | 0.712556710 |
| lambda_2 | 0.262134964 |
| lambda_3 | 0.013050931 |
| T_2 | 0.025308325345 |
| Original delta_0 | 0.051536054663 |
| Original delta_0 squared | 0.002655964930 |
| Original theoretical PL | 1.54351914 |
| Improved PL at original radius | 1.88404388 |
| Empirical minimum PL | 1.98629517 |
| Sample count | 294 |
| Final mean L_set | 1.926159e-12 |
| Final mean direct excess squared | 6.292793e-4 |

## GDA

| Quantity | Value |
|---|---:|
| Alternating minimum, t >= 50 | 0.039395577 |
| Alternating maximum, t >= 50 | 0.298544952 |
| BM threshold | 0.012852547 |
| BM determinant | 1.309230752 |
| Locking index | 91 |
| Leakage at switching | 0.014882557 |
| Discriminator leading norm | 0.614857916 |
| J_lock at switching | 0.009554995 |
| Center distance at switching | 0.097181529 |
| Corrected PL tube index | 94 |
| Corrected local sublevel index | 101 |

## Direct trace-gradient curvature

Maximum transverse curvature at the center: 76.18136215.

Upper linear stability endpoint: 0.02625314.

Minimum spectral gap over samples 50–79:
approximately 0.00170393.

Minimum leading-block margin:
approximately 0.01023184.

Minimum raw-step endpoint margin:
approximately 0.01030117.

## Stage 1 without switching

| Step | Trace excess | Center distance |
|---:|---:|---:|
| 219 | 2.7270e-4 | 3.2697e-3 |
| 300 | 1.7385e-6 | 2.6200e-4 |
| 400 | 3.3605e-9 | 1.1681e-5 |
| 500 | 6.5758e-12 | 5.2426e-7 |
| 750 | roundoff | 2.3037e-10 |
| 1000 | roundoff | 1.0528e-13 |

## LiH

| Quantity | Value |
|---|---:|
| E_HF | -7.862023860126 Ha |
| E_FCI | -7.881241971024 Ha |
| E_dual | -7.881294487951 Ha |
| Gap upper estimate | 0.052516927 mHa |
| Primal residual | 1.259813e-5 |
| Objective diagnostic | 6.516711e-6 |

| K | Lower estimate | Numerical FCI |
|---:|---:|---:|
| 1 | 0.9200251785 | 0.9229554887 |
| 2 | 0.8400503569 | 0.8542810384 |
| 4 | 0.6801007139 | 0.7169321378 |
| 8 | 0.3602014278 | 0.4943220402 |

The exact post-check succeeded on the independently
generated numerical matrices.

The author's saved NPZ file must be checked separately.

## Frustrated 2x3 cluster

| Quantity | Value |
|---|---:|
| Exact ground energy | -10.7115450133 |
| Plaquette bound | -12.4994271146 |
| Bond bound | -27.0133222448 |
| log Z_GB | 4.6676536979 |
| log Z | 4.8323979251 |
| beta_var | 0.2506355932 |

| K | Plaquette bound | Exact ED |
|---:|---:|---:|
| 1 | 0.7862176675 | 0.8840401968 |
| 2 | 0.5724353349 | 0.8134444496 |
| 4 | 0.1448706698 | 0.7126152445 |
| 8 | 0 | 0.5588489051 |

Temperature transitions for the 60-point variational grid:

| Method | Crossing 0.20 | Crossing 0 |
|---|---:|---:|
| Bond | 0.15304745 | 0.16217974 |
| Plaquette | 0.42435235 | 0.45929128 |
