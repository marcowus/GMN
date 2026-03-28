# Method

## 1. Overview
In this paper, we extend the Graph Mechanics Networks (GMN) architecture with principles from Koopman operator theory. By mapping complex non-linear dynamics into a higher-dimensional latent space where the temporal evolution is approximately linear, our approach enables stable long-horizon rollouts and explicit incorporation of physical priors.

We propose a phased integration:
1. **Depth-wise Latent Koopman (Phase A)**: Acting as a structural prior, we enforce linear propagation across the layers (depth) of the message-passing network.
2. **Time-wise Koopman on Dynamics (Phase B)**: This explicitly targets time-series rollouts, treating the evolving graph embeddings as a dynamical system driven by a learned linear operator $K$.

## 2. Lifting Function
The physical state of the system $x_t$ is lifted into a set of node and edge latent features through an equivariant encoder $\Psi_\theta$.
$$
z_t = \Psi_\theta(x_t)
$$
where $z_t$ encapsulates the scalar embeddings $s_t$ and vector features $v_t$.

## 3. Equivariant Koopman Propagation
To advance the state in time, we learn independent Koopman operators for scalar and vector components:
$$
s_{t+1} = K_s s_t + r_\theta(s_t)
$$
$$
v_{t+1} = v_t K_v + \rho_\theta(v_t)
$$
The right-multiplication on $v_t$ (which has shape `[BN, 3, vH]`) ensures that the linear mixing happens solely over the channel dimension `vH`, preserving $SO(3)$ equivariance along the spatial axis. The residual terms $r_\theta$ account for non-linearities and approximation errors.

## 4. Stability Constraints
To enforce stable dynamics during long rollouts, we constrain the spectral radii of the learned operators $K_s$ and $K_v$. A spectral penalty is added to the training objective:
$$
\mathcal{L}_{\text{spec}} = \max(0, \rho(K_s) - 1)^2 + \max(0, \rho(K_v) - 1)^2
$$
This soft-constrains the eigenvalues to lie within or on the unit circle.

## 5. Edge-Latent Memory
Node-centric representations may struggle to capture complex multi-body interactions that evolve over time (e.g., bonds breaking/forming or collision regimes). We thus persist the edge messages $e_{ij}^t$ as latent memory units. A dedicated `EdgeKoopman` operator linearly propagates these interactions:
$$
e^{t+1}_{ij} = K_e e^{t}_{ij} + r_{e}(e^{t}_{ij})
$$

## 6. Switched Koopman Operator
Dynamics often shift between drastically different regimes (e.g., free-flight vs. contact). We use a conditional formulation, where a gating network selects amongst $M$ mode-specific Koopman operators:
$$
z_{t+1} = \sum_{m=1}^M \alpha_m(z_t) K^{(m)} z_t
$$
This allows the system to seamlessly switch between local linear approximations.
