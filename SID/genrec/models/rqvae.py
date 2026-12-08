import torch
import gin
from typing import List
from typing import NamedTuple
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from enum import Enum
from einops import rearrange
from functools import cached_property

from genrec.modules.encoder import MLP
from genrec.modules.loss import CategoricalReconstructionLoss
from genrec.modules.loss import ReconstructionLoss
from genrec.modules.loss import QuantizeLoss
from genrec.modules.normalize import l2norm
from genrec.modules.gumbel import gumbel_softmax_sample
from genrec.modules.kmeans import kmeans_init_
from genrec.modules.normalize import L2Norm

@gin.constants_from_enum
class QuantizeForwardMode(Enum):
    """
    Quantize forward modes.
    """
    GUMBEL_SOFTMAX = 1
    STE = 2
    ROTATION_TRICK = 3
    SINKHORN = 4


class QuantizeDistance(Enum):
    """
    Quantize distance modes.
    """
    L2 = 1
    COSINE = 2


class QuantizeOutput(NamedTuple):
    """
    Quantize output.
    """
    embeddings: Tensor
    ids: Tensor
    loss: Tensor


def efficient_rotation_trick_transform(u, q, e):
    e = rearrange(e, "b d -> b 1 d")
    w = F.normalize(u + q, p=2, dim=1, eps=1e-6).detach()

    return (
        e -
        2 * (e @ rearrange(w, "b d -> b d 1") @ rearrange(w, "b d -> b 1 d")) +
        2 * (e @ rearrange(u, "b d -> b d 1").detach() @ rearrange(q, "b d -> b 1 d").detach())
    ).squeeze()


def _sinkhorn_knopp(
        cost: Tensor,
        row_marginals: Tensor,
        col_marginals: Tensor,
        eps: float = 0.05,
        max_iter: int = 50
) -> Tensor:
    log_r = torch.log(row_marginals + 1e-8).unsqueeze(1)  # (B, 1)
    log_c = torch.log(col_marginals + 1e-8).unsqueeze(0)  # (1, K)

    log_K = -cost / eps

    log_u = torch.zeros_like(log_r)
    log_v = torch.zeros_like(log_c)

    for _ in range(max_iter):
        M = log_K + log_u + log_v
        log_u = log_r - torch.logsumexp(M, dim=1, keepdim=True)

        M = log_K + log_u + log_v
        log_v = log_c - torch.logsumexp(M, dim=0, keepdim=True)

    log_P = log_u + log_K + log_v
    P = torch.exp(log_P)
    return P


class Quantize(nn.Module):
    """
    Quantize module.
    """
    def __init__(
        self,
        embed_dim: int,
        n_embed: int,
        ot_start: int = 200,
        do_kmeans_init: bool = True,
        codebook_normalize: bool = False,
        sim_vq: bool = False,
        commitment_weight: float = 0.25,
        forward_mode: QuantizeForwardMode = QuantizeForwardMode.STE,
        distance_mode: QuantizeDistance = QuantizeDistance.L2,
        ot_temperature: float = 0.6,
        ot_weight: float = 0.1,
        ot_warmup_epochs: int = 3000,
        sinkhorn_eps: float = 1e-3,
        layer: int = 0,
    ) -> None:
        super().__init__()

        self.embed_dim = embed_dim
        self.n_embed = n_embed
        self.embedding = nn.Embedding(n_embed, embed_dim)
        self.forward_mode = forward_mode
        self.distance_mode = distance_mode
        self.do_kmeans_init = do_kmeans_init
        self.kmeans_initted = False
        self.ot_weight = ot_weight
        self.sinkhorn_eps = sinkhorn_eps
        self.ot_temperature = ot_temperature
        self.ot_warmup_epochs = ot_warmup_epochs
        self.layer=layer
        self.ot_start=ot_start

        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False) if sim_vq else nn.Identity(),
            L2Norm(dim=-1) if codebook_normalize else nn.Identity()
        )

        self.quantize_loss = QuantizeLoss(commitment_weight)
        self._init_weights()

    @property
    def weight(self) -> Tensor:
        """
        Get embedding weight.
        """
        return self.embedding.weight

    @property
    def device(self) -> torch.device:
        """
        Get device.
        """
        return self.embedding.weight.device

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.uniform_(m.weight)

    @torch.no_grad()
    def _kmeans_init(self, x: Tensor) -> None:
        kmeans_init_(self.embedding.weight, x=x)
        self.kmeans_initted = True

    def get_item_embeddings(self, item_ids) -> Tensor:
        """
        Get item embeddings by ids.
        """
        return self.out_proj(self.embedding(item_ids))

    def get_ot_weight(self, epoch, max_weight, start_epoch, full_epoch):
        if epoch < start_epoch:
            return -1
        if epoch >= full_epoch:
            return max_weight
        ratio = (
                (epoch - start_epoch)
                / (full_epoch - start_epoch)
        )
        return ratio * max_weight


    def forward(self, x, temperature, current_epoch=0) -> QuantizeOutput:
        """
        Quantize forward pass.
        """
        assert x.shape[-1] == self.embed_dim

        if self.do_kmeans_init and not self.kmeans_initted:
            self._kmeans_init(x=x)

        codebook = self.out_proj(self.embedding.weight)
        if self.distance_mode == QuantizeDistance.L2:
            dist = (
                (x ** 2).sum(axis=1, keepdim=True) +
                (codebook.T ** 2).sum(axis=0, keepdim=True) -
                2 * x @ codebook.T
            )
        elif self.distance_mode == QuantizeDistance.COSINE:
            dist = -(
                x / x.norm(dim=1, keepdim=True) @
                (codebook.T / codebook.T.norm(dim=0, keepdim=True))
            )
        else:
            raise ValueError(f"Unsupported Quantize distance mode: {self.distance_mode}")
        _, ids = (dist.detach()).min(axis=1)

        if self.training:
            if self.forward_mode == QuantizeForwardMode.GUMBEL_SOFTMAX:
                weights = gumbel_softmax_sample(
                    -dist, temperature=temperature, device=self.device
                )
                emb = weights @ codebook
                emb_out = emb
            elif self.forward_mode == QuantizeForwardMode.STE:
                emb = self.get_item_embeddings(ids)
                emb_out = x + (emb - x).detach()
            elif self.forward_mode == QuantizeForwardMode.ROTATION_TRICK:
                emb = self.get_item_embeddings(ids)
                emb_out = efficient_rotation_trick_transform(
                    x / (x.norm(dim=-1, keepdim=True) + 1e-8),
                    emb / (emb.norm(dim=-1, keepdim=True) + 1e-8),
                    x
                )
            else:
                raise ValueError(f"Unsupported Quantize forward mode: {self.forward_mode}")

            quantize_loss = self.quantize_loss(query=x, value=emb)

            if self.ot_weight > 0:
                ot_weight = self.get_ot_weight(epoch = current_epoch, max_weight = self.ot_weight,
                                               start_epoch = 600 + 200 * (self.layer - 1),
                                               full_epoch = self.ot_warmup_epochs + 100 * (self.layer - 1))

            else:
                ot_weight = -1
            if ot_weight > 0:
                B, K = dist.shape
                dist_norm = dist / (dist.mean(dim=-1, keepdim=True).detach() + 1e-8)
                # target balanced marginals
                row_marginals = torch.full((B,), 1. / B,
                                           device=self.device) 
                col_marginals = torch.full((K,), 1. / K,
                                           device=self.device) 
                with torch.no_grad():
                    P_target = _sinkhorn_knopp(
                        cost=dist_norm,
                        row_marginals=row_marginals,
                        col_marginals=col_marginals,
                        eps=0.05,
                        max_iter=100
                    )
                Q = F.softmax(-dist / self.ot_temperature, dim=-1) 
                ot_loss = F.kl_div(
                    (Q + 1e-8).log(),
                    P_target.detach(),
                    reduction='batchmean'
                )
            else:
                ot_loss = 0
            loss = quantize_loss + ot_loss * ot_weight
        else:
            emb_out = self.get_item_embeddings(ids)
            loss = self.quantize_loss(query=x, value=emb_out)

        return QuantizeOutput(
            embeddings=emb_out,
            ids=ids,
            loss=loss
        )


class RqVaeOutput(NamedTuple):
    """
    RqVae output.
    """
    embeddings: Tensor
    residuals: Tensor
    sem_ids: Tensor
    quantize_loss: Tensor


class RqVaeComputedLosses(NamedTuple):
    """
    RqVae computed losses.
    """
    loss: Tensor
    reconstruction_loss: Tensor
    rqvae_loss: Tensor
    embs_norm: Tensor
    p_unique_ids: Tensor


class RqVae(nn.Module):
    """
    RqVae model.
    """
    def __init__(
        self,
        input_dim: int,
        embed_dim: int,
        hidden_dims: List[int],
        codebook_size: int,
        ot_start: int = 200,
        codebook_kmeans_init: bool = True,
        codebook_normalize: bool = False,
        codebook_sim_vq: bool = False,
        codebook_mode: QuantizeForwardMode = QuantizeForwardMode.STE,
        ot_temperature: float = 0.5,
        ot_warmup_epochs: int = 3000,
        ot_weight: float = 0.1,
        sinkhorn_eps: float = 1e-3,
        n_layers: int = 4,
        commitment_weight: float = 0.25,
        n_cat_features: int = 18,
        reinit_layer: str = None
    ) -> None:
        self._config = locals()

        super().__init__()

        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.hidden_dims = hidden_dims
        self.n_layers = n_layers
        self.codebook_size = codebook_size
        self.commitment_weight = commitment_weight
        self.n_cat_feats = n_cat_features
        self.reinit_layer = reinit_layer

        self.layers = []
        for i in range(n_layers):
            self.layers.append(
                Quantize(
                    embed_dim=embed_dim,
                    n_embed=codebook_size,
                    forward_mode=codebook_mode,
                    do_kmeans_init=codebook_kmeans_init,
                    codebook_normalize=i == 0 and codebook_normalize,
                    sim_vq=codebook_sim_vq,
                    commitment_weight=commitment_weight,
                    distance_mode=QuantizeDistance.L2,
                    ot_temperature=ot_temperature,
                    ot_warmup_epochs=ot_warmup_epochs,
                    ot_weight=ot_weight,
                    ot_start=ot_start,
                    sinkhorn_eps=sinkhorn_eps,
                    layer=i+1
                )
            )

        self.layers = nn.ModuleList(modules=self.layers)

        self.encoder = MLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            out_dim=embed_dim,
            normalize=codebook_normalize
        )

        self.decoder = MLP(
            input_dim=embed_dim,
            hidden_dims=hidden_dims[-1::-1],
            out_dim=input_dim,
            normalize=True
        )

        self.reconstruction_loss = (
            CategoricalReconstructionLoss(n_cat_features) if n_cat_features != 0
            else ReconstructionLoss()
        )

    @cached_property
    def config(self) -> dict:
        """
        Get the config of the model.
        """
        return self._config

    @property
    def device(self) -> torch.device:
        """
        Get the device of the model.
        """
        return next(self.encoder.parameters()).device

    def load_pretrained(self, path: str) -> None:
        """
        Load a pretrained RQVAE model.
        """
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.load_state_dict(state["model"])
        # Handle both iter-based and epoch-based checkpoints
        if "iter" in state:
            print(f"---Loaded RQVAE Iter {state['iter']}---")
        elif "epoch" in state:
            print(f"---Loaded RQVAE Epoch {state['epoch']}---")
        else:
            print(f"---Loaded RQVAE from {path}---")

    def encode(self, x: Tensor) -> Tensor:
        """
        Encode a batch of data.
        """
        return self.encoder(x)

    def decode(self, x: Tensor) -> Tensor:
        """
        Decode a batch of data.
        """
        return self.decoder(x)

 

    def DCR(self, x, gumbel_t: float = 0.001, threshold=1.0, ema_alpha=0.1,
                                void_ratio: float = 0.6):
        target_layer_indices = [int(idx.strip()) for idx in self.reinit_layer.split(',')]

        with torch.no_grad():
            res = self.encode(x)

            for layer_idx in range(self.n_layers):
                layer = self.layers[layer_idx]

                quantized = layer(res, temperature=gumbel_t)
                ids = quantized.ids
                usage_count = torch.bincount(ids, minlength=layer.n_embed).float()

                if layer_idx in target_layer_indices:
                    dead_mask = usage_count < threshold
                    if dead_mask.any():
                        dead_indices = dead_mask.nonzero(as_tuple=True)[0]
                        num_dead = dead_indices.numel()
                        codebook = layer.out_proj(layer.embedding.weight)
                        if layer.distance_mode == QuantizeDistance.L2:
                            dist = (
                                    (res ** 2).sum(axis=1, keepdim=True) +
                                    (codebook.T ** 2).sum(axis=0, keepdim=True) -
                                    2 * res @ codebook.T
                            )
                        else:
                            raise NotImplementedError("DCR currently supports L2 distance.")

                        B, K = dist.shape
                        dist_norm = dist / (dist.mean(dim=-1, keepdim=True).detach() + 1e-8)
                        row_marginals = torch.full((B,), 1. / B, device=res.device)
                        col_marginals = torch.full((K,), 1. / K, device=res.device)

                        P_target = _sinkhorn_knopp(
                            cost=dist_norm,
                            row_marginals=row_marginals,
                            col_marginals=col_marginals,
                            eps=0.05,
                            max_iter=100
                        )

                        num_void = int(num_dead * void_ratio)
                        num_demand = num_dead - num_void

                        selected_indices_list = []

                        # A
                        if num_void > 0:
                            point_ot_costs = (P_target * dist).sum(dim=1)  # (B,)
                            pool_size = min(num_void * 10, B)
                            _, void_candidates = point_ot_costs.topk(pool_size, largest=True)
                            perm = torch.randperm(pool_size, device=res.device)[:num_void]
                            selected_void_indices = void_candidates[perm]
                            selected_indices_list.append(selected_void_indices)

                        #B
                        if num_demand > 0:
                            point_demand = usage_count[ids]
                            if point_demand.sum() == 0:
                                probs = torch.ones_like(point_demand) / B
                            else:
                                probs = point_demand / point_demand.sum()
                            if num_void > 0:
                                probs[selected_void_indices] = 0.0
                                if probs.sum() > 0:
                                    probs = probs / probs.sum()
                                else:
                                    probs = torch.ones_like(point_demand) / B

                            demand_indices = torch.multinomial(probs, num_demand, replacement=False)
                            selected_indices_list.append(demand_indices)

                        selected_data_indices = torch.cat(selected_indices_list)
                        target_embs = res[selected_data_indices].detach()
                        layer.embedding.weight.data[dead_indices] = target_embs

                res = res - quantized.embeddings

    def get_semantic_ids(
        self,
        x: Tensor,
        gumbel_t: float = 0.001,
        current_epoch: int = 0
    ) -> RqVaeOutput:
        """
        Get the semantic ids of a batch of data.
        """
        res = self.encode(x)

        quantize_loss = 0
        embs, residuals, sem_ids = [], [], []
        for layer in self.layers:
            residuals.append(res)
            quantized = layer(res, temperature=gumbel_t, current_epoch=current_epoch)
            quantize_loss = quantize_loss + quantized.loss
            emb, id = quantized.embeddings, quantized.ids
            res = res - emb
            sem_ids.append(id)
            embs.append(emb)

        return RqVaeOutput(
            embeddings=rearrange(embs, "b h d -> h d b"),
            residuals=rearrange(residuals, "b h d -> h d b"),
            sem_ids=rearrange(sem_ids, "b d -> d b"),
            quantize_loss=quantize_loss
        )

    # @torch.compile(mode="reduce-overhead")
    def forward(self, batch: Tensor, gumbel_t: float, current_epoch: int = 0) -> RqVaeComputedLosses:
        """
        Forward pass.

        Args:
            batch (Tensor): input batch
            gumbel_t (float): gumbel temperature
        Returns:
            RqVaeComputedLosses: computed losses
        """
        x = batch
        quantized = self.get_semantic_ids(x, gumbel_t, current_epoch)
        embs, residuals = quantized.embeddings, quantized.residuals
        x_hat = self.decode(embs.sum(axis=-1))
        if self.n_cat_feats > 0:
            x_hat = torch.cat([
                l2norm(x_hat[..., :-self.n_cat_feats]),
                x_hat[..., -self.n_cat_feats:]
            ], dim=-1)
        else:
            x_hat = l2norm(x_hat)
        reconstruction_loss = self.reconstruction_loss(x_hat, x)
        rqvae_loss = quantized.quantize_loss
        loss = (reconstruction_loss + rqvae_loss).mean()

        with torch.no_grad():
            embs_norm = embs.norm(dim=1)
            p_unique_ids = (~torch.triu(
                (rearrange(quantized.sem_ids, "b d -> b 1 d") \
                == rearrange(quantized.sem_ids, "b d -> 1 b d")).all(axis=-1), diagonal=1)
            ).all(axis=1).sum() / quantized.sem_ids.shape[0]

        return RqVaeComputedLosses(
            loss=loss,
            reconstruction_loss=reconstruction_loss.mean(),
            rqvae_loss=rqvae_loss.mean(),
            embs_norm=embs_norm,
            p_unique_ids=p_unique_ids
        )
