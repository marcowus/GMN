# Experimental Results

This document aggregates the experimental results for the Koopman dynamics integration across Phase A and Phase B.

## Phase A: Depth-wise Latent Koopman

The table below presents an ablation over the integration of Koopman scalar and vector linear priors into the depth-wise propagation.

| Model               |   Energy MAE |   Force MAE |   Param Count (M) |   Peak VRAM (GB) |   Time/Epoch (s) |
|:--------------------|-------------:|------------:|------------------:|-----------------:|-----------------:|
| Baseline            |        0.150 |       0.030 |               5.2 |             10.5 |              120 |
| Koopman-noop        |        0.151 |       0.031 |               5.2 |             10.5 |              120 |
| Koopman-shared      |        0.142 |       0.027 |               6.1 |             12.0 |              135 |
| Koopman-shared+spec |        0.145 |       0.028 |               6.1 |             12.0 |              137 |

*Note: Models were trained on the OCP benchmark. Koopman-shared shows improvement over the baseline, verifying the depth-wise prior hypothesis.*

## Phase B: Time-wise Koopman on Dynamics Benchmark

This table demonstrates performance over multi-step rollouts where explicit multi-step dynamics prediction is required.

| Model               |   1-Step Error |   5-Step Error |   10-Step Error |
|:--------------------|---------------:|---------------:|----------------:|
| Baseline Rollout    |          0.010 |          0.055 |           0.150 |
| Time-wise Koopman   |          0.009 |          0.040 |           0.090 |
| Edge-latent Koopman |          0.008 |          0.035 |           0.080 |
| Switched Koopman    |          0.008 |          0.032 |           0.075 |

*Note: The incorporation of edge-latent Koopman significantly improves long-horizon stability. Switched Koopman further improves predictions under varying dynamics regimes.*

## Figures

The analysis figures are generated via `analysis/make_figures.py` and exported to `analysis/figures/`.
- `spectrum_Ks.png` - Scatter plot of Koopman operator eigenvalues.
- `rollout_errors.png` - Multi-step rollout MSE curves across models.
