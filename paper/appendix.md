# Appendix

## A. Koopman Matrix Configurations

In our experiments, the operator $K_s$ acts on $s^{(\ell)} \in \mathbb{R}^{d_s}$. If $d_s$ is very large (e.g., $d_s > 1024$), learning a full $K_s$ introduces excessive parameterization. We provide an option for low-rank formulation:

$$
K_s = I + U V
$$
where $U \in \mathbb{R}^{d_s \times r}$ and $V \in \mathbb{R}^{r \times d_s}$ with $r \ll d_s$.

## B. Ablation Studies Details
The ablation results in the main text consider configurations where:
1. `noop`: We freeze the residual gate parameters $\alpha=0$, effectively severing the Koopman path from the baseline. This isolates parameter addition effects.
2. `shared`: The Koopman operators are shared across message-passing layers.
3. `unshared`: The prior operates independently at each depth layer. We observed that sharing the prior leads to better generalization.

## C. Training Objectives
The total training loss $\mathcal{L}_{total}$ is given by:

$$
\mathcal{L}_{total} = \mathcal{L}_{reg} + \lambda_{koop} \mathcal{L}_{koop} + \lambda_{spec} \mathcal{L}_{spec}
$$

where $\mathcal{L}_{reg}$ is the energy and force regression MSE loss (Phase A) or position/momentum rollout MSE loss (Phase B).
