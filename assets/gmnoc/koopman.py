import torch
import torch.nn as nn

def pack_scalar_state(h, c):
    """
    Packs scalar features `h` and `c` into a single state vector `s`.
    """
    if c.dim() == 3:
        # c is [BN, n_r, H_out]
        BN, n_r, H_out = c.size()
        c = c.reshape(BN, n_r * H_out)
    return torch.cat([h, c], dim=-1)

def unpack_scalar_state(s, h_dim, c_shape):
    """
    Unpacks the state vector `s` into `h` and `c`.
    """
    h = s[:, :h_dim]
    c = s[:, h_dim:]
    if len(c_shape) == 3:
        BN, n_r, H_out = c_shape
        c = c.reshape(BN, n_r, H_out)
    return h, c

def pack_vector_state(Z, V):
    """
    Packs vector features `Z` and `V` into a single state vector `v`.
    """
    return torch.cat([Z, V], dim=-1)

def unpack_vector_state(v, Z_dim):
    """
    Unpacks `v` into `Z` and `V`.
    """
    Z = v[:, :, :Z_dim]
    V = v[:, :, Z_dim:]
    return Z, V

class KoopmanScalar(nn.Module):
    """
    Depth-wise linear propagation prior on scalar state.
    """
    def __init__(self, dim, low_rank=False, rank=16, identity_init=True):
        super().__init__()
        self.dim = dim
        self.low_rank = low_rank

        if low_rank:
            self.U = nn.Parameter(torch.randn(dim, rank))
            self.V = nn.Parameter(torch.randn(rank, dim))
            if identity_init:
                nn.init.zeros_(self.U)
                nn.init.zeros_(self.V)
        else:
            self.K = nn.Parameter(torch.randn(dim, dim))
            if identity_init:
                nn.init.eye_(self.K)

    def forward(self, s):
        if self.low_rank:
            return s + (s @ self.U) @ self.V
        else:
            return s @ self.K

    def get_matrix(self):
        if self.low_rank:
            return torch.eye(self.dim, device=self.U.device) + self.U @ self.V
        else:
            return self.K

class SwitchedKoopman(nn.Module):
    """
    Multi-operator Koopman for regime switching (contact, constraints, free flight).
    z_{t+1} = K_{\alpha_t} z_t + r_\theta(z_t)
    """
    def __init__(self, dim, num_modes=3, low_rank=False, rank=16):
        super().__init__()
        self.num_modes = num_modes
        self.mode_scalars = nn.ModuleList([
            KoopmanScalar(dim, low_rank=low_rank, rank=rank) for _ in range(num_modes)
        ])
        # Simple gating network to select mode
        self.gate = nn.Sequential(
            nn.Linear(dim, 64),
            nn.ReLU(),
            nn.Linear(64, num_modes),
            nn.Softmax(dim=-1)
        )

    def forward(self, s):
        """
        s: [BN, dim]
        """
        # [BN, num_modes]
        weights = self.gate(s)

        # Calculate each mode
        s_next = 0
        for i in range(self.num_modes):
            # weights[:, i] is [BN, 1]
            mode_weight = weights[:, i].unsqueeze(-1)
            s_next += mode_weight * self.mode_scalars[i](s)

        return s_next, weights

class KoopmanVector(nn.Module):
    """
    Depth-wise linear propagation prior on vector state.
    Operates ONLY on the channel dimension to preserve SO(3) equivariance.
    """
    def __init__(self, dim, low_rank=False, rank=16, identity_init=True):
        super().__init__()
        self.dim = dim
        self.low_rank = low_rank

        if low_rank:
            self.U = nn.Parameter(torch.randn(dim, rank))
            self.V = nn.Parameter(torch.randn(rank, dim))
            if identity_init:
                nn.init.zeros_(self.U)
                nn.init.zeros_(self.V)
        else:
            self.K = nn.Parameter(torch.randn(dim, dim))
            if identity_init:
                nn.init.eye_(self.K)

    def forward(self, v):
        if self.low_rank:
            return v + (v @ self.U) @ self.V
        else:
            return v @ self.K

    def get_matrix(self):
        if self.low_rank:
            return torch.eye(self.dim, device=self.U.device) + self.U @ self.V
        else:
            return self.K

def koopman_consistency_loss(s_next, s_pred, v_next, v_pred, lambda_v=1.0):
    s_next_target = s_next.detach()
    v_next_target = v_next.detach()
    loss_koop_scalar = nn.functional.mse_loss(s_pred, s_next_target)
    loss_koop_vector = nn.functional.mse_loss(v_pred, v_next_target)
    loss_koop_total = loss_koop_scalar + lambda_v * loss_koop_vector
    return loss_koop_scalar, loss_koop_vector, loss_koop_total

def power_iteration(A, num_iterations=10):
    dim = A.size(0)
    v = torch.randn(dim, 1, device=A.device)
    v = v / torch.norm(v)
    for _ in range(num_iterations):
        v = A @ v
        v = v / torch.norm(v)
    rho = (v.t() @ A @ v).squeeze()
    return torch.abs(rho)

def spectral_penalty(Ks, Kv):
    rho_s = power_iteration(Ks)
    rho_v = power_iteration(Kv)
    penalty_s = torch.nn.functional.relu(rho_s - 1.0) ** 2
    penalty_v = torch.nn.functional.relu(rho_v - 1.0) ** 2
    return penalty_s + penalty_v, rho_s, rho_v
