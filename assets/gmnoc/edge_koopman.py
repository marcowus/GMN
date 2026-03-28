import torch
import torch.nn as nn
from .koopman import KoopmanScalar

class EdgeKoopman(nn.Module):
    """
    Applies Koopman propagation on edge latent features (edge memory).
    According to the issue, repeated process steps or evolving edge embeddings
    serve as a latent memory unit that provides better multi-step rollout stability.
    """
    def __init__(self, edge_dim, low_rank=False, rank=16):
        super().__init__()
        self.edge_koopman = KoopmanScalar(edge_dim, low_rank=low_rank, rank=rank)

        # Residual network for non-linear correction on edges
        self.residual = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim)
        )

    def forward(self, e_t):
        """
        e_t: [num_edges, edge_dim]
        returns: e_{t+1} = K e_t + r(e_t)
        """
        e_next_linear = self.edge_koopman(e_t)
        e_next_res = self.residual(e_t)
        return e_next_linear + e_next_res
