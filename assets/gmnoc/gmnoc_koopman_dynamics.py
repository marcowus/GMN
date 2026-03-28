import torch
import torch.nn as nn
from .koopman import KoopmanScalar, KoopmanVector, SwitchedKoopman
from .gmnoc import GMNOC, GMNOCConfig
from .edge_koopman import EdgeKoopman

class GMNOCKoopmanDynamics(nn.Module):
    """
    Time-wise Koopman dynamics model.
    It maps physical states x_t to latent space z_t, applies the linear Koopman
    operator K, adds residual r_theta, and decodes back to physical space.
    """
    def __init__(self, config: GMNOCConfig, node_feat_dim=1, use_switched=False, num_modes=3):
        super().__init__()
        self.config = config
        self.use_switched = use_switched

        # 1. Lifting encoder (Psi)
        self.encoder = GMNOC(num_atoms=None, bond_feat_dim=None, num_targets=None, **config.__dict__)

        # We assume encoder output provides a latent representation.
        z_dim = config.hidden_dim
        v_dim = config.vec_dim

        # 2. Koopman operators (K)
        if use_switched:
            self.K_node = SwitchedKoopman(z_dim, num_modes=num_modes, low_rank=config.koopman_low_rank, rank=config.koopman_rank)
        else:
            self.K_node = KoopmanScalar(z_dim, low_rank=config.koopman_low_rank, rank=config.koopman_rank)

        self.K_vec = KoopmanVector(v_dim, low_rank=config.koopman_low_rank, rank=config.koopman_rank)

        # 3. Residual networks (r_theta)
        self.residual_scalar = nn.Sequential(
            nn.Linear(z_dim, z_dim),
            nn.SiLU(),
            nn.Linear(z_dim, z_dim)
        )

        # 4. Edge Koopman
        self.use_edge_latent = getattr(config, 'use_edge_latent', False)
        if self.use_edge_latent:
            # We assume message dimension is equal to hidden_dim for simplicity
            self.K_edge = EdgeKoopman(z_dim, low_rank=config.koopman_low_rank, rank=config.koopman_rank)

        # 5. Decoder (D)
        self.decoder_scalar = nn.Sequential(
            nn.Linear(z_dim, z_dim),
            nn.SiLU(),
            nn.Linear(z_dim, 3)
        )

    def forward(self, data):
        """
        Forward step for 1-step dynamics prediction
        """
        # Encode
        self.config.return_latent_traj = True

        if self.use_edge_latent:
            for layer in self.encoder.backbone_layers:
                layer.return_edge_memory = True

        output, latent_traj = self.encoder(data)

        # Extract last layer's representation
        last_state = latent_traj[-1]
        h_t = last_state['h']
        Z_t = last_state['Z']

        # Apply Koopman + residual
        e_next = None
        if self.use_edge_latent:
            # Re-run the last backbone layer to extract edge memory properly
            # We assume e_t is the message passed in the last backbone layer
            with torch.no_grad():
                h_concat = torch.cat((h_t, last_state['integral_scalar']), dim=-1)
                Z_concat = torch.cat((Z_t, last_state['integral_vec']), dim=-1)
                # prepare_graph
                from ocpmodels.common.utils import get_pbc_distances, radius_graph_pbc
                from torch_geometric.nn import radius_graph

                pos = data.pos
                if self.config.use_pbc:
                    out = get_pbc_distances(pos, data.edge_index, data.cell, data.cell_offsets, data.neighbors, return_distance_vec=True)
                    edge_index = out["edge_index"]
                    edge_distance_vec = out["distance_vec"]
                    edge_distance = out["distances"]
                else:
                    edge_index = radius_graph(pos, r=self.config.cutoff, batch=data.batch)
                    edge_distance_vec = pos[edge_index[0]] - pos[edge_index[1]]
                    edge_distance = edge_distance_vec.norm(dim=-1)

                edge_distance_feature = self.encoder.distance_expansion(edge_distance)

                _, _, e_t = self.encoder.backbone_layers[-1](Z_concat, h_concat, edge_index, edge_distance_feature, edge_distance_vec, edge_distance)

            e_next = self.K_edge(e_t)

        if self.use_switched:
            h_next_linear, mode_weights = self.K_node(h_t)
            # Store mode_weights if we need to track usage frequencies
            self.last_mode_weights = mode_weights
        else:
            h_next_linear = self.K_node(h_t)

        h_next = h_next_linear + self.residual_scalar(h_t)
        Z_next = self.K_vec(Z_t)

        # Decode
        x_next_delta = self.decoder_scalar(h_next)

        if self.use_edge_latent:
            return x_next_delta, h_next, Z_next, e_next

        return x_next_delta, h_next, Z_next
