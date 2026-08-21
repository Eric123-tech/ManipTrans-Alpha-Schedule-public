import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from hydra.utils import instantiate
from typing import Optional, Tuple


def create_sinusoidal_pos_embedding(num_positions: int, dimension: int) -> Tensor:
    """(num_positions, dimension) sinusoidal pos embedding."""
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / dimension) for hid_j in range(dimension)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(num_positions)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.from_numpy(sinusoid_table).float()


def get_activation_fn(name: str):
    name = name.lower()
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name == "elu":
        return F.elu
    raise ValueError(f"Unsupported activation: {name}")


class _EncoderLayer(nn.Module):
    def __init__(self, dim_model: int, n_heads: int, dim_ff: int, dropout: float, activation: str, pre_norm: bool):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim_model, n_heads, dropout=dropout, batch_first=False)

        self.linear1 = nn.Linear(dim_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, dim_model)
        self.dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = get_activation_fn(activation)
        self.pre_norm = pre_norm

    def forward(self, x: Tensor, pos: Optional[Tensor] = None, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        # x: (S,B,D)
        residual = x
        if self.pre_norm:
            x = self.norm1(x)

        q = k = x if pos is None else (x + pos)
        x = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)[0]
        x = residual + self.dropout1(x)

        residual = x
        if self.pre_norm:
            x = self.norm2(x)
        else:
            x = self.norm1(x)

        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = residual + self.dropout2(x)

        if not self.pre_norm:
            x = self.norm2(x)
        return x


class _Encoder(nn.Module):
    def __init__(self, num_layers: int, dim_model: int, n_heads: int, dim_ff: int, dropout: float, activation: str, pre_norm: bool):
        super().__init__()
        self.layers = nn.ModuleList([
            _EncoderLayer(dim_model, n_heads, dim_ff, dropout, activation, pre_norm)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(dim_model) if pre_norm else nn.Identity()

    def forward(self, x: Tensor, pos: Optional[Tensor] = None, key_padding_mask: Optional[Tensor] = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, pos=pos, key_padding_mask=key_padding_mask)
        return self.norm(x)


class _DecoderLayer(nn.Module):
    def __init__(self, dim_model: int, n_heads: int, dim_ff: int, dropout: float, activation: str, pre_norm: bool):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim_model, n_heads, dropout=dropout, batch_first=False)
        self.cross_attn = nn.MultiheadAttention(dim_model, n_heads, dropout=dropout, batch_first=False)

        self.linear1 = nn.Linear(dim_model, dim_ff)
        self.linear2 = nn.Linear(dim_ff, dim_model)
        self.dropout = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(dim_model)
        self.norm2 = nn.LayerNorm(dim_model)
        self.norm3 = nn.LayerNorm(dim_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.activation = get_activation_fn(activation)
        self.pre_norm = pre_norm

    @staticmethod
    def _add_pos(x: Tensor, pos: Optional[Tensor]) -> Tensor:
        return x if pos is None else (x + pos)

    def forward(self, x: Tensor, memory: Tensor, qpos: Optional[Tensor] = None, mpos: Optional[Tensor] = None) -> Tensor:
        # x: (T,B,D), memory: (S,B,D)
        residual = x
        if self.pre_norm:
            x = self.norm1(x)

        q = k = self._add_pos(x, qpos)
        x = self.self_attn(q, k, value=x)[0]
        x = residual + self.dropout1(x)

        residual = x
        if self.pre_norm:
            x = self.norm2(x)
        else:
            x = self.norm1(x)

        x = self.cross_attn(
            query=self._add_pos(x, qpos),
            key=self._add_pos(memory, mpos),
            value=memory,
        )[0]
        x = residual + self.dropout2(x)

        residual = x
        if self.pre_norm:
            x = self.norm3(x)
        else:
            x = self.norm2(x)

        x = self.linear2(self.dropout(self.activation(self.linear1(x))))
        x = residual + self.dropout3(x)

        if not self.pre_norm:
            x = self.norm3(x)
        return x


class _Decoder(nn.Module):
    def __init__(self, num_layers: int, dim_model: int, n_heads: int, dim_ff: int, dropout: float, activation: str, pre_norm: bool):
        super().__init__()
        self.layers = nn.ModuleList([
            _DecoderLayer(dim_model, n_heads, dim_ff, dropout, activation, pre_norm)
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(dim_model)

    def forward(self, x: Tensor, memory: Tensor, qpos: Optional[Tensor] = None, mpos: Optional[Tensor] = None) -> Tensor:
        for layer in self.layers:
            x = layer(x, memory, qpos=qpos, mpos=mpos)
        return self.norm(x)


class ACTCVAE(nn.Module):
    """
    Keep the class name ACTCVAE for compatibility.
    ACT/LeRobot-style Transformer CVAE:
      - VAE encoder over tokens: [CLS, cond, (img), action_1..K] -> mu/log_sigma_x2
      - Decoder uses memory tokens [z, cond, (img)] and DETR-style learnable queries -> action chunk
    """
    def __init__(
        self,
        *,
        dict_feature_encoder_cfg: dict,
        action_dim: int,
        chunk_size: int,
        latent_dim: int = 32,

        # transformer hyperparams
        dim_model: int = 256,
        n_heads: int = 8,
        dim_ff: int = 1024,
        dropout: float = 0.1,
        pre_norm: bool = True,
        activation: str = "gelu",
        n_vae_encoder_layers: int = 2,
        n_encoder_layers: int = 2,
        n_decoder_layers: int = 4,

        use_images: bool = True,
        img_emb_dim: int = 128,
    ):
        super().__init__()
        self.chunk_size = chunk_size
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.use_images = use_images
        self.img_emb_dim = img_emb_dim
        self.dim_model = dim_model

        # condition vector encoder (your existing dict encoder)
        self.dict_feature_encoder = instantiate(dict_feature_encoder_cfg)
        self.cond_vec_dim = self.dict_feature_encoder.output_dim

        # projections
        self.cond_token_proj = nn.Linear(self.cond_vec_dim, dim_model)
        self.img_token_proj = nn.Linear(img_emb_dim, dim_model) if use_images else None
        self.action_token_proj = nn.Linear(action_dim, dim_model)
        self.latent_token_proj = nn.Linear(latent_dim, dim_model)

        # VAE encoder
        self.vae_encoder = _Encoder(
            num_layers=n_vae_encoder_layers,
            dim_model=dim_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )
        self.vae_cls_embed = nn.Embedding(1, dim_model)
        self.vae_latent_out_proj = nn.Linear(dim_model, latent_dim * 2)

        # positions for VAE tokens: [CLS, cond, (img), actions...]
        n_vae_tokens = 1 + 1 + chunk_size + (1 if use_images else 0)
        self.register_buffer("vae_pos_enc", create_sinusoidal_pos_embedding(n_vae_tokens, dim_model).unsqueeze(0))

        # ACT-style encoder-decoder for generation
        self.encoder = _Encoder(
            num_layers=n_encoder_layers,
            dim_model=dim_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )
        self.decoder = _Decoder(
            num_layers=n_decoder_layers,
            dim_model=dim_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )

        # memory positions: [z, cond, (img)]
        n_mem_tokens = 1 + 1 + (1 if use_images else 0)
        self.mem_pos_embed = nn.Embedding(n_mem_tokens, dim_model)

        # DETR-style learnable queries for K-step action chunk
        self.query_pos_embed = nn.Embedding(chunk_size, dim_model)

        # output head
        self.action_head = nn.Linear(dim_model, action_dim)

        self._reset_parameters()

    def _reset_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _reparameterize(self, mu: Tensor, log_sigma_x2: Tensor) -> Tensor:
        # ACT convention: log_sigma_x2 = 2*log(sigma)
        std = (0.5 * log_sigma_x2).exp()
        eps = torch.randn_like(std)
        return mu + eps * std

    def _build_cond(self, obs_dict: dict) -> Tuple[Tensor, Optional[Tensor]]:
        obs = {k: v for k, v in obs_dict.items() if k != "images_emb"}
        cond_vec = self.dict_feature_encoder(obs)  # (B, cond_vec_dim)

        if self.use_images:
            img_emb = obs_dict.get("images_emb", None)
            if img_emb is None:
                img_emb = torch.zeros((cond_vec.shape[0], self.img_emb_dim), device=cond_vec.device, dtype=cond_vec.dtype)
            else:
                img_emb = img_emb.to(cond_vec.dtype)
        else:
            img_emb = None

        return cond_vec, img_emb

    def forward(self, obs_dict: dict, action_chunk: Tensor):
        # action_chunk: (B, K, A)
        B, K, A = action_chunk.shape
        assert K == self.chunk_size and A == self.action_dim

        cond_vec, img_emb = self._build_cond(obs_dict)

        # -------- VAE encoder --------
        cls_tok = self.vae_cls_embed.weight.unsqueeze(0).repeat(B, 1, 1)   # (B,1,D)
        cond_tok = self.cond_token_proj(cond_vec).unsqueeze(1)            # (B,1,D)
        toks = [cls_tok, cond_tok]
        if self.use_images:
            toks.append(self.img_token_proj(img_emb).unsqueeze(1))        # (B,1,D)
        toks.append(self.action_token_proj(action_chunk))                 # (B,K,D)

        vae_in = torch.cat(toks, dim=1)                                   # (B,S,D)
        S = vae_in.shape[1]

        pos = self.vae_pos_enc[:, :S, :].to(device=vae_in.device, dtype=vae_in.dtype)  # (1,S,D)
        vae_in = vae_in.transpose(0, 1)                                   # (S,B,D)
        pos = pos.transpose(0, 1)                                         # (S,1,D)

        vae_out = self.vae_encoder(vae_in, pos=pos)                       # (S,B,D)
        cls_out = vae_out[0]                                              # (B,D)

        latent_params = self.vae_latent_out_proj(cls_out)                 # (B,2L)
        mu = latent_params[:, : self.latent_dim]
        logvar = latent_params[:, self.latent_dim :]                      # (B,L)  (ACT-style: log_sigma_x2)

        z = self._reparameterize(mu, logvar)

        # -------- Decoder (ACT/DETR style) --------
        mem_tokens = [self.latent_token_proj(z), self.cond_token_proj(cond_vec)]
        if self.use_images:
            mem_tokens.append(self.img_token_proj(img_emb))
        mem = torch.stack(mem_tokens, dim=0)                              # (S_mem,B,D)

        mem_pos = self.mem_pos_embed.weight.unsqueeze(1)                  # (S_mem,1,D)
        mem = self.encoder(mem, pos=mem_pos)                              # (S_mem,B,D)

        dec_in = torch.zeros((self.chunk_size, B, self.dim_model), device=mem.device, dtype=mem.dtype)
        qpos = self.query_pos_embed.weight.unsqueeze(1)                   # (K,1,D)
        dec_out = self.decoder(dec_in, mem, qpos=qpos, mpos=mem_pos)      # (K,B,D)

        dec_out = dec_out.transpose(0, 1)                                 # (B,K,D)
        pred = self.action_head(dec_out)                                  # (B,K,A)
        return pred, mu, logvar

    @torch.no_grad()
    def sample(self, obs_dict: dict, z: Optional[Tensor] = None):
        cond_vec, img_emb = self._build_cond(obs_dict)
        B = cond_vec.shape[0]

        if z is None:
            z = torch.zeros((B, self.latent_dim), device=cond_vec.device, dtype=cond_vec.dtype)

        mem_tokens = [self.latent_token_proj(z), self.cond_token_proj(cond_vec)]
        if self.use_images:
            mem_tokens.append(self.img_token_proj(img_emb))
        mem = torch.stack(mem_tokens, dim=0)

        mem_pos = self.mem_pos_embed.weight.unsqueeze(1)
        mem = self.encoder(mem, pos=mem_pos)

        dec_in = torch.zeros((self.chunk_size, B, self.dim_model), device=mem.device, dtype=mem.dtype)
        qpos = self.query_pos_embed.weight.unsqueeze(1)
        dec_out = self.decoder(dec_in, mem, qpos=qpos, mpos=mem_pos)

        dec_out = dec_out.transpose(0, 1)
        return self.action_head(dec_out)
