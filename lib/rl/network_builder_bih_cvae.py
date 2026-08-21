import math
import torch
import torch.nn as nn
from typing import Dict, Any, Optional
import copy
import torch.nn.functional as F
from contextlib import contextmanager

class CustomMultiheadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.in_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, key, value, key_padding_mask=None, need_weights=True, attn_mask=None):
        # query, key, value are all the same 'src' [B, S, D]
        B, SeqLen, D = query.shape

        # 1. Project and Reshape to [B, H, S, HeadDim]
        # This layout is required for F.scaled_dot_product_attention
        qkv = self.in_proj(query)
        qkv = qkv.view(B, SeqLen, 3, self.num_heads, self.head_dim)

        # Permute to [B, H, S, HeadDim]
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        # 2. Use FlashAttention / Memory Efficient Attention
        # PyTorch 2.0 automatically selects the fastest kernel.
        # It natively handles the bias mask addition.

        # NOTE: SDPA prefers [B, H, S, S]. Accept [B, S, S] or [B*H, S, S].
        if attn_mask is not None and attn_mask.dim() == 3:
            if attn_mask.shape[0] == B:
                attn_mask = attn_mask.unsqueeze(1).expand(B, self.num_heads, SeqLen, SeqLen)
            elif attn_mask.shape[0] == B * self.num_heads:
                attn_mask = attn_mask.view(B, self.num_heads, SeqLen, SeqLen)
            else:
                raise ValueError(
                    f"Unexpected attn_mask batch: {attn_mask.shape[0]} (B={B}, H={self.num_heads})"
                )

        if hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.dropout.p if self.training else 0.0,
            )
        else:
            attn_score = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if attn_mask is not None:
                if attn_mask.dim() == 2:
                    attn_mask = attn_mask.view(1, 1, SeqLen, SeqLen)
                attn_score = attn_score + attn_mask
            attn_prob = F.softmax(attn_score, dim=-1)
            attn_prob = self.dropout(attn_prob)
            out = attn_prob @ v

        # 3. Output Projection
        # [B, H, S, HeadDim] -> [B, S, H, HeadDim] -> [B, S, D]
        out = out.transpose(1, 2).contiguous().view(B, SeqLen, D)
        return self.out_proj(out), None


class TransformerLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.0, activation="relu", layer_norm_eps=1e-5):
        super().__init__()
        # Standard Attention with batch_first=True
        #self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.self_attn = CustomMultiheadAttention(d_model, nhead, dropout=dropout)

        # Feed Forward Network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        # Norms (Pre-Norm architecture is more stable for RL)
        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        self.activation = getattr(F, activation)

    def forward(self, src, src_mask=None):
        # src: [Batch, SeqLen, D_model]
        # src_mask: [Batch * Heads, SeqLen, SeqLen] (The complex mask)

        # 1. Self Attention (Pre-Norm)
        src2 = self.norm1(src)
        # nn.MultiheadAttention supports the [B*H, S, S] mask natively!
        src2, _ = self.self_attn(src2, src2, src2, attn_mask=src_mask, need_weights=False)
        src = src + self.dropout1(src2)

        # 2. Feed Forward (Pre-Norm)
        src2 = self.norm2(src)
        src2 = self.linear2(self.dropout(self.activation(self.linear1(src2))))
        src = src + self.dropout2(src2)

        return src


class MLPDecoder(nn.Module):
    """
    Lightweight decoder that maps pooled part-obs tokens (+ optional z) to an action mean.

    Interface: forward(tokens, z, token_mask) -> (actions, mem)
      - actions: [B, 1, action_dim]
      - mem:     [B, 1, d_model]  (shared hidden used for value head)
    """

    def __init__(
        self,
        *,
        d_model: int = 64,
        action_dim: int = 56,
        latent_dim: int = 32,
        hidden_dim: int = 256,
        pool_mode: str = "policy_only",
        split_action_heads: bool = False,
        rh_action_dim: Optional[int] = None,
        lh_action_dim: Optional[int] = None,
        factorized_latent_dims: Optional[tuple] = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)
        self.pool_mode = str(pool_mode)
        if self.pool_mode not in {"policy_only", "policy_plus_mean"}:
            raise ValueError(f"Unsupported MLPDecoder pool_mode: {self.pool_mode}")
        self.split_action_heads = bool(split_action_heads)
        self.factorized_latent_dims = None
        if self.split_action_heads:
            if rh_action_dim is None or lh_action_dim is None:
                raise ValueError("rh_action_dim and lh_action_dim are required when split_action_heads=True")
            self.rh_action_dim = int(rh_action_dim)
            self.lh_action_dim = int(lh_action_dim)
            if self.rh_action_dim + self.lh_action_dim != self.action_dim:
                raise ValueError(
                    "Split action dims must sum to action_dim: "
                    f"{self.rh_action_dim} + {self.lh_action_dim} != {self.action_dim}"
                )
            if factorized_latent_dims is not None:
                self.factorized_latent_dims = tuple(int(dim) for dim in factorized_latent_dims)
                if len(self.factorized_latent_dims) != 3:
                    raise ValueError("factorized_latent_dims must be a 3-tuple (g, r, l)")
                if sum(self.factorized_latent_dims) != self.latent_dim:
                    raise ValueError(
                        "factorized_latent_dims must sum to latent_dim: "
                        f"{self.factorized_latent_dims} -> {sum(self.factorized_latent_dims)} != {self.latent_dim}"
                    )
        else:
            self.rh_action_dim = None
            self.lh_action_dim = None

        in_dim = self.d_model + self.latent_dim
        self.in_ln = nn.LayerNorm(in_dim)
        self.fc1 = nn.Linear(in_dim, self.hidden_dim)
        self.fc2 = nn.Linear(self.hidden_dim, self.d_model)
        self.act = nn.SiLU()
        if self.split_action_heads:
            if self.factorized_latent_dims is not None:
                g_dim, r_dim, l_dim = self.factorized_latent_dims
                self.rh_branch = nn.Sequential(
                    nn.Linear(2 * self.d_model + g_dim + r_dim, 128),
                    nn.SiLU(),
                    nn.Linear(128, self.d_model),
                    nn.SiLU(),
                )
                self.lh_branch = nn.Sequential(
                    nn.Linear(2 * self.d_model + g_dim + l_dim, 128),
                    nn.SiLU(),
                    nn.Linear(128, self.d_model),
                    nn.SiLU(),
                )
                self.rh_action_head = nn.Linear(self.d_model, self.rh_action_dim)
                self.lh_action_head = nn.Linear(self.d_model, self.lh_action_dim)
            else:
                self.rh_action_head = nn.Linear(self.d_model, self.rh_action_dim)
                self.lh_action_head = nn.Linear(self.d_model, self.lh_action_dim)
        else:
            self.action_head = nn.Linear(self.d_model, self.action_dim)

    def _pool_tokens(self, tokens: torch.Tensor, token_mask: Optional[torch.Tensor]) -> torch.Tensor:
        policy_tok = tokens[:, 0, :]
        if self.pool_mode == "policy_only":
            return policy_tok

        if tokens.shape[1] <= 1:
            return policy_tok

        other_tokens = tokens[:, 1:, :]
        if token_mask is None:
            mean_tok = other_tokens.mean(dim=1)
            return 0.5 * (policy_tok + mean_tok)

        other_mask = token_mask[:, 1:]
        valid_mask = (~other_mask).to(dtype=tokens.dtype)
        valid_count = valid_mask.sum(dim=1, keepdim=True)
        masked_sum = (other_tokens * valid_mask.unsqueeze(-1)).sum(dim=1)
        safe_count = valid_count.clamp_min(1.0)
        mean_tok = masked_sum / safe_count
        has_valid = valid_count.squeeze(-1) > 0
        mean_tok = torch.where(has_valid.unsqueeze(-1), mean_tok, policy_tok)
        return 0.5 * (policy_tok + mean_tok)

    def _masked_group_mean(
        self,
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor],
        token_indices,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        idx = torch.as_tensor(token_indices, device=tokens.device, dtype=torch.long)
        group_tokens = tokens.index_select(1, idx)
        if token_mask is None:
            return group_tokens.mean(dim=1)

        group_mask = token_mask.index_select(1, idx)
        valid_mask = (~group_mask).to(dtype=tokens.dtype)
        valid_count = valid_mask.sum(dim=1, keepdim=True)
        masked_sum = (group_tokens * valid_mask.unsqueeze(-1)).sum(dim=1)
        safe_count = valid_count.clamp_min(1.0)
        mean_tok = masked_sum / safe_count
        has_valid = valid_count.squeeze(-1) > 0
        return torch.where(has_valid.unsqueeze(-1), mean_tok, fallback)

    def forward(
        self,
        tokens: torch.Tensor,
        z: Optional[torch.Tensor],
        token_mask: Optional[torch.Tensor] = None,
    ) -> tuple:
        pooled = self._pool_tokens(tokens, token_mask)
        if z is None:
            z = torch.zeros((pooled.shape[0], self.latent_dim), device=pooled.device, dtype=pooled.dtype)
        x = torch.cat([pooled, z], dim=-1)
        x = self.in_ln(x)
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        if self.split_action_heads:
            if self.factorized_latent_dims is not None:
                z_g, z_r, z_l = torch.split(z, self.factorized_latent_dims, dim=-1)
                c_r = self._masked_group_mean(tokens, token_mask, [1, 2, 3, 7, 8], pooled)
                c_l = self._masked_group_mean(tokens, token_mask, [4, 5, 6, 7, 8], pooled)
                h_r = self.rh_branch(torch.cat([h, c_r, z_g, z_r], dim=-1))
                h_l = self.lh_branch(torch.cat([h, c_l, z_g, z_l], dim=-1))
                rh_mu = self.rh_action_head(h_r)
                lh_mu = self.lh_action_head(h_l)
            else:
                rh_mu = self.rh_action_head(h)
                lh_mu = self.lh_action_head(h)
            mu = torch.cat([rh_mu, lh_mu], dim=-1)
        else:
            mu = self.action_head(h)
        return mu.unsqueeze(1), h.unsqueeze(1)

class MLP_new(nn.Module):
    """Simple 2-layer MLP."""
    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 64),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class MLP_action(nn.Module):
    """Simple 2-layer MLP."""
    def __init__(self, out_dim: int = 56):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(64, 1024),
            nn.SiLU(),
            nn.Linear(1024, 512),
            nn.SiLU(),
            nn.Linear(512, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class MLP_value(nn.Module):
    """Simple 2-layer MLP."""
    def __init__(self, priv_dim: int = 118, latent_dim: int = 64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(latent_dim + priv_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

class LATENT_ENCODER(nn.Module):
    """
    Transformer-based policy for bimanual hand–tool–object manipulation
    with per-link tokens, per-modality encoders, and structured target tokens.
    """

    # Type ids for type_embedding
    TYPE_LINK        = 0
    TYPE_HAND        = 1
    TYPE_TOOL        = 2
    TYPE_OBJECT      = 3
    TYPE_HAND_TARGET = 4  # RH_target, LH_target
    #TYPE_TOOL_TARGET = 5
    #TYPE_OBJ_TARGET  = 6
    #TYPE_HISTORY     = 5
    TYPE_POLICY      = 5

    # Side ids for side_embedding
    SIDE_NONE  = 0
    SIDE_RIGHT = 1
    SIDE_LEFT  = 2

    def __init__(
        self,
        # Target obs dims (adapt to your packing)
        rh_target_in_dim: int = 256,
        lh_target_in_dim: int = 256,
        tool_target_in_dim: int = 128,
        obj_target_in_dim: int = 128,
        action_dim: int = 56, #28 per hand
        d_model: int = 64, #256,
        num_heads: int = 8,
        num_global_layers: int = 4,
        mlp_hidden_dim: int = 64
    ):
        super().__init__()

        self.d_model = d_model
        self.action_dim = action_dim

        self.rlink_tokenizer = MLP_new(243)
        self.llink_tokenizer = MLP_new(243)
        self.rh_tokenizer = MLP_new(137)
        self.lh_tokenizer = MLP_new(137)
        self.tool_tokenizer = MLP_new(129)
        self.obj_tokenizer = MLP_new(129)
        self.image_tokenizer = MLP_new(512)
        self.rh_target_tokenizer = MLP_new(76)
        self.lh_target_tokenizer = MLP_new(76)

        self.rh_curr_tokenizer = MLP_new(74) #(79)
        self.rlink_curr_tokenizer = MLP_new(9) #(243)
        self.lh_curr_tokenizer = MLP_new(74) #(79)
        self.llink_curr_tokenizer = MLP_new(9) #(243)
        self.palm_fuser = MLP_new(128)
        # ------------------------------------------------------------------
        # Type & side embeddings (optional but helpful)
        # ------------------------------------------------------------------
        self.type_embedding = nn.Embedding(6, d_model)
        self.side_embedding = nn.Embedding(3, d_model)
        self.id_embed = nn.Embedding(64, d_model)

        # ------------------------------------------------------------------
        # Learnable policy token
        # ------------------------------------------------------------------
        self.policy_token_param = nn.Parameter(torch.zeros(d_model))
        #nn.init.normal_(self.policy_token_param, mean=0.0, std=0.02)
        nn.init.trunc_normal_(self.policy_token_param, std=0.02)


        self.rlink_tok_ln = nn.LayerNorm(64)
        self.llink_tok_ln = nn.LayerNorm(64)
        self.rh_tok_ln    = nn.LayerNorm(64)
        self.lh_tok_ln    = nn.LayerNorm(64)
        self.tool_tok_ln  = nn.LayerNorm(64)
        self.obj_tok_ln   = nn.LayerNorm(64)
        self.image_tok_ln = nn.LayerNorm(64)
        self.rh_tgt_ln    = nn.LayerNorm(64)
        self.lh_tgt_ln    = nn.LayerNorm(64)
        # ------------------------------------------------------------------
        '''
        self.global_encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                d_model=64,
                nhead=8,
                dim_feedforward=512,
                dropout=0.0,
                activation="relu",
                layer_norm_eps=1e-5,
                batch_first=True,
                norm_first=False,
                #bias=True,
            ),
            num_layers=4,
        )'''

        self.layers = nn.ModuleList([
            TransformerLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=512,
                dropout=0.0,
                activation="relu"
            )
            for _ in range(4) # num_global_layers
        ])

        # Optional: Final Norm (Good practice for Pre-Norm transformers)
        self.final_norm = nn.LayerNorm(d_model)
        # Token-only debug mode (skip attention stack for now).
        self.enable_transformer = False
        self._printed_tokens = False

    def _ensure_bih_obs(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        if torch.is_tensor(obs):
            prop = obs
            if prop.dim() != 2:
                raise ValueError(f"Unexpected proprioception rank: {prop.dim()}")
            if prop.shape[1] == 79:
                self._last_single_hand = True
                priv = torch.zeros((prop.shape[0], 59), device=prop.device, dtype=prop.dtype)
                target = torch.zeros((prop.shape[0], 450), device=prop.device, dtype=prop.dtype)
            elif prop.shape[1] == 158:
                self._last_single_hand = False
                priv = torch.zeros((prop.shape[0], 118), device=prop.device, dtype=prop.dtype)
                target = torch.zeros((prop.shape[0], 900), device=prop.device, dtype=prop.dtype)
            else:
                raise ValueError(f"Unexpected proprioception dim: {prop.shape[1]}")
            obs = {"proprioception": prop, "privileged": priv, "target": target}
        # breakpoint()
        prop = obs.get("proprioception", None)
        priv = obs.get("privileged", None)
        target = obs.get("target", None)
        if prop is None or priv is None or target is None:
            raise KeyError("obs must contain proprioception, privileged, target")

        if prop.shape[1] == 79 and priv.shape[1] == 59 and target.shape[1] == 450: # privileged=59,proprioception=79,target=450
            self._last_single_hand = True
            zeros_prop = torch.zeros((prop.shape[0], 79), device=prop.device, dtype=prop.dtype)
            zeros_priv = torch.zeros((priv.shape[0], 59), device=priv.device, dtype=priv.dtype)
            zeros_target = torch.zeros((target.shape[0], 450), device=target.device, dtype=target.dtype)
            obs = dict(obs)
            obs["proprioception"] = torch.cat([prop, zeros_prop], dim=1)
            obs["privileged"] = torch.cat([priv, zeros_priv], dim=1)
            obs["target"] = torch.cat([target, zeros_target], dim=1)
            return obs

        if prop.shape[1] != 158 or priv.shape[1] != 118 or target.shape[1] != 900:
            raise ValueError(
                "Unexpected obs dims for tokenization: "
                f"proprioception={prop.shape[1]} privileged={priv.shape[1]} target={target.shape[1]}"
            )
        self._last_single_hand = False

        return obs

    # ======================================================================
    # Helpers: type+side embeddings and token builders
    # ======================================================================
    def add_type_side_emb(self, x: torch.Tensor, type_id: int, side_id: int) -> torch.Tensor:
        dev = x.device
        type_tensor = torch.full((1,), type_id, dtype=torch.long, device=dev)
        side_tensor = torch.full((1,), side_id, dtype=torch.long, device=dev)
        type_emb = self.type_embedding(type_tensor)[0]  # [D]
        side_emb = self.side_embedding(side_tensor)[0]  # [D]
        return x + type_emb + side_emb

    def build_rlink_tokens(self, link_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.rlink_tok_ln(self.rlink_tokenizer(link_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_LINK, side_id=side_id)
        return feat[:, None, :]

    def build_llink_tokens(self, link_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.llink_tok_ln(self.llink_tokenizer(link_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_LINK, side_id=side_id)
        return feat[:, None, :]

    def build_rh_token(self, hand_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.rh_tok_ln(self.rh_tokenizer(hand_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_HAND, side_id=side_id)
        return feat.unsqueeze(1)  # [B,1,D]

    def build_lh_token(self, hand_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.lh_tok_ln(self.lh_tokenizer(hand_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_HAND, side_id=side_id)
        return feat.unsqueeze(1)  # [B,1,D]

    def build_rh_curr_token(self, hand_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.rh_tok_ln(self.rh_curr_tokenizer(hand_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_HAND_TARGET, side_id=side_id)
        return feat  # [B,1,D]

    def build_lh_curr_token(self, hand_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.lh_tok_ln(self.lh_curr_tokenizer(hand_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_HAND_TARGET, side_id=side_id)
        return feat  # [B,1,D]

    def build_rlink_curr_token(self, hand_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.rh_tok_ln(self.rlink_curr_tokenizer(hand_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_LINK, side_id=side_id)
        return feat  # [B,1,D]

    def build_llink_curr_token(self, hand_obs: Dict[str, torch.Tensor], side_id: int) -> torch.Tensor:
        feat = self.lh_tok_ln(self.llink_curr_tokenizer(hand_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_LINK, side_id=side_id)
        return feat  # [B,1,D]

    def build_tool_token(self, tool_obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        feat = self.tool_tok_ln(self.tool_tokenizer(tool_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_TOOL, side_id=self.SIDE_NONE)
        return feat.unsqueeze(1)

    def build_object_token(self, obj_obs: Dict[str, torch.Tensor]) -> torch.Tensor:
        feat = self.obj_tok_ln(self.obj_tokenizer(obj_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_OBJECT, side_id=self.SIDE_NONE)
        return feat.unsqueeze(1)

    def build_image_token(self, image_emb: torch.Tensor) -> torch.Tensor:
        feat = self.image_tok_ln(self.image_tokenizer(image_emb))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_OBJECT, side_id=self.SIDE_NONE)
        return feat.unsqueeze(1)

    def build_rh_target_token(self, rh_target_obs: torch.Tensor) -> torch.Tensor:
        feat = self.rh_tgt_ln(self.rh_target_tokenizer(rh_target_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_HAND_TARGET, side_id=self.SIDE_RIGHT)
        return feat.unsqueeze(1)

    def build_lh_target_token(self, lh_target_obs: torch.Tensor) -> torch.Tensor:
        feat = self.lh_tgt_ln(self.lh_target_tokenizer(lh_target_obs))
        feat = self.add_type_side_emb(feat, type_id=self.TYPE_HAND_TARGET, side_id=self.SIDE_LEFT)
        return feat.unsqueeze(1)

    def build_history_token(self, prev_action: torch.Tensor) -> torch.Tensor:
        feat = self.history_encoder(prev_action)  # [B,D]
        #feat = self.add_type_side_emb(feat, type_id=self.TYPE_HISTORY, side_id=self.SIDE_NONE)
        return feat.unsqueeze(1)

    def build_policy_token(self, batch_size: int, device: torch.device) -> torch.Tensor:
        policy_vec = self.policy_token_param.view(1, 1, -1).expand(batch_size, 1, -1)
        #policy_vec = self.add_type_side_emb(policy_vec, type_id=self.TYPE_POLICY, side_id=self.SIDE_NONE)
        return policy_vec  # [B,1,D]

    # ======================================================================
    # Forward: obs -> tokens -> attention stages -> action/value
    # ======================================================================
    def tokenize(self, obs: Dict[str, Any], return_mask: bool = False):
        obs = self._ensure_bih_obs(obs)
        r_prop = obs['proprioception'][:, :79]
        l_prop = obs['proprioception'][:, 79:]
        r_priv = obs['privileged'][:, :59]
        l_priv = obs['privileged'][:, 59:]
        #r_target = obs['target'][:, 1:, :450]
        #l_target = obs['target'][:, 1:, 450:]
        #r_curr = obs['target'][:, :1, :450]
        #l_curr = obs['target'][:, :1, 450:]
        r_curr = obs['target'][:, None, :450]
        l_curr = obs['target'][:, None, 450:]

        r_q = r_prop[:, :22]
        r_cosq = r_prop[:, 22:44]
        r_sinq = r_prop[:, 44:66]
        r_base_state = r_prop[::, 66:]
        l_q = l_prop[:, :22]
        l_cosq = l_prop[:, 22:44]
        l_sinq = l_prop[:, 44:66]
        l_base_state = l_prop[::, 66:]

        r_dq = r_priv[:, :22]
        r_manip_obj_pos = r_priv[:, 22:25]
        r_manip_obj_quat = r_priv[:, 25:29]
        r_manip_obj_vel = r_priv[:, 29:32]
        r_manip_obj_ang_vel = r_priv[:, 32:35]
        r_tip_force = r_priv[:, 35:55]
        r_manip_obj_com = r_priv[:, 55:58]
        r_manip_obj_weight = r_priv[:, -1:]
        l_dq = l_priv[:, :22]
        l_manip_obj_pos = l_priv[:, 22:25]
        l_manip_obj_quat = l_priv[:, 25:29]
        l_manip_obj_vel = l_priv[:, 29:32]
        l_manip_obj_ang_vel = l_priv[:, 32:35]
        l_tip_force = l_priv[:, 35:55]
        l_manip_obj_com = l_priv[:, 55:58]
        l_manip_obj_weight = l_priv[:, -1:]

        r_delta_wrist_pos_curr = r_curr[:, :, :3]
        r_wrist_vel_curr = r_curr[:, :, 3:6]
        r_delta_wrist_vel_curr = r_curr[:, :, 6:9]
        r_wrist_quat_curr = r_curr[:, :, 9:13]
        r_delta_wrist_quat_curr = r_curr[:, :, 13:17]
        r_wrist_ang_vel_curr = r_curr[:, :, 17:20]
        r_delta_wrist_ang_vel_curr = r_curr[:, :, 20:23]
        r_delta_joints_pos_curr = r_curr[:, :, 23:104]
        r_joints_vel_target_curr = r_curr[:, :, 104:185]
        r_delta_joints_vel_curr = r_curr[:, :, 185:266]
        r_delta_manip_obj_pos_curr = r_curr[:, :, 266:269]
        r_manip_obj_vel_target_curr = r_curr[:, :, 269:272]
        r_delta_manip_obj_vel_curr = r_curr[:, :, 272:275]
        r_manip_obj_quat_target_curr = r_curr[:, :, 275:279]
        r_delta_manip_obj_quat_curr = r_curr[:, :, 279:283]
        r_manip_obj_ang_vel_target_curr = r_curr[:, :, 283:286]
        r_delta_manip_obj_ang_vel_curr = r_curr[:, :, 286:289]
        r_obj_to_joints_curr = r_curr[:, :, 289:317]
        r_gt_tips_distance_curr = r_curr[:, :, 317:322]
        r_bps = r_curr[:, 0, 322:]
        l_delta_wrist_pos_curr = l_curr[:, :, :3]
        l_wrist_vel_curr = l_curr[:, :, 3:6]
        l_delta_wrist_vel_curr = l_curr[:, :, 6:9]
        l_wrist_quat_curr = l_curr[:, :, 9:13]
        l_delta_wrist_quat_curr = l_curr[:, :, 13:17]
        l_wrist_ang_vel_curr = l_curr[:, :, 17:20]
        l_delta_wrist_ang_vel_curr = l_curr[:, :, 20:23]
        l_delta_joints_pos_curr = l_curr[:, :, 23:104]
        l_joints_vel_target_curr = l_curr[:, :, 104:185]
        l_delta_joints_vel_curr = l_curr[:, :, 185:266]
        l_delta_manip_obj_pos_curr = l_curr[:, :, 266:269]
        l_manip_obj_vel_target_curr = l_curr[:, :, 269:272]
        l_delta_manip_obj_vel_curr = l_curr[:, :, 272:275]
        l_manip_obj_quat_target_curr = l_curr[:, :, 275:279]
        l_delta_manip_obj_quat_curr = l_curr[:, :, 279:283]
        l_manip_obj_ang_vel_target_curr = l_curr[:, :, 283:286]
        l_delta_manip_obj_ang_vel_curr = l_curr[:, :, 286:289]
        l_obj_to_joints_curr = l_curr[:, :, 289:317]
        l_gt_tips_distance_curr = l_curr[:, :, 317:322]
        l_bps = l_curr[:, 0, 322:]

        rh_obs = torch.cat([r_q, r_cosq, r_sinq, r_base_state, r_dq, r_manip_obj_pos, r_manip_obj_quat,
                            r_manip_obj_vel, r_manip_obj_ang_vel, r_tip_force, r_manip_obj_com], dim=-1)
        #rh_links_obs_target = torch.cat([r_delta_joints_pos, r_joints_vel_target, r_delta_joints_vel], dim=-1) #.reshape(4096, 27, -1)
        lh_obs = torch.cat([l_q, l_cosq, l_sinq, l_base_state, l_dq, l_manip_obj_pos, l_manip_obj_quat,
                            l_manip_obj_vel, l_manip_obj_ang_vel, l_tip_force, l_manip_obj_com], dim=-1)
        #lh_links_obs_target = torch.cat([l_delta_joints_pos, l_joints_vel_target, l_delta_joints_vel], dim=-1) #.reshape(4096, 27, -1)
        rh_links_obs_curr = torch.cat([r_delta_joints_pos_curr, r_joints_vel_target_curr, r_delta_joints_vel_curr], dim=-1) #.reshape(4096, 27, -1)
        lh_links_obs_curr = torch.cat([l_delta_joints_pos_curr, l_joints_vel_target_curr, l_delta_joints_vel_curr], dim=-1) #.reshape(4096, 27, -1)
        #print("rh_links_obs_curr", rh_links_obs_curr.shape)
        rh_links_obs_curr = rh_links_obs_curr.view(rh_links_obs_curr.shape[0], 3, 27, 3)
        rh_links_obs_curr = torch.stack([rh_links_obs_curr[:, 0], rh_links_obs_curr[:, 1], rh_links_obs_curr[:, 2],], dim=2)
        rh_links_obs_curr = rh_links_obs_curr.view(rh_links_obs_curr.shape[0], rh_links_obs_curr.shape[1], -1)
        #print("rh_links_obs_curr", rh_links_obs_curr.shape)
        lh_links_obs_curr = lh_links_obs_curr.view(lh_links_obs_curr.shape[0], 3, 27, 3)
        lh_links_obs_curr = torch.stack([lh_links_obs_curr[:, 0], lh_links_obs_curr[:, 1], lh_links_obs_curr[:, 2],], dim=2)
        lh_links_obs_curr = lh_links_obs_curr.view(lh_links_obs_curr.shape[0], lh_links_obs_curr.shape[1], -1)
        #print("lh_links_obs_curr", lh_links_obs_curr.shape)
        rh_curr_obs = torch.cat([r_delta_wrist_pos_curr, r_wrist_vel_curr, r_delta_wrist_vel_curr, r_wrist_quat_curr,
                                   r_delta_wrist_quat_curr, r_wrist_ang_vel_curr, r_delta_wrist_ang_vel_curr,
                                    r_delta_manip_obj_pos_curr, r_manip_obj_vel_target_curr, r_delta_manip_obj_vel_curr,
                                    r_manip_obj_quat_target_curr, r_delta_manip_obj_quat_curr, r_manip_obj_ang_vel_target_curr,
                                    r_delta_manip_obj_ang_vel_curr, r_obj_to_joints_curr], dim=-1)
        lh_curr_obs = torch.cat([l_delta_wrist_pos_curr, l_wrist_vel_curr, l_delta_wrist_vel_curr, l_wrist_quat_curr,
                                   l_delta_wrist_quat_curr, l_wrist_ang_vel_curr, l_delta_wrist_ang_vel_curr,
                                    l_delta_manip_obj_pos_curr, l_manip_obj_vel_target_curr, l_delta_manip_obj_vel_curr,
                                    l_manip_obj_quat_target_curr, l_delta_manip_obj_quat_curr, l_manip_obj_ang_vel_target_curr,
                                    l_delta_manip_obj_ang_vel_curr, l_obj_to_joints_curr], dim=-1)
        tool_obs = torch.cat([r_manip_obj_weight, r_bps], dim=-1)
        obj_obs = torch.cat([l_manip_obj_weight, l_bps], dim=-1)
        image_emb = obs.get("images_emb", None)


        device = tool_obs.device
        B = tool_obs.shape[0]

        # 1) Build tokens
        rh_hand_tok = self.build_rh_token(rh_obs, side_id=self.SIDE_RIGHT)  # [B,1,D]
        lh_hand_tok = self.build_lh_token(lh_obs, side_id=self.SIDE_LEFT)   # [B,1,D]

        tool_tok = self.build_tool_token(tool_obs)     # [B,1,D]
        obj_tok  = self.build_object_token(obj_obs) # [B,1,D]
        image_tok = self.build_image_token(image_emb) if image_emb is not None else None

        rh_curr_tok = self.build_rh_curr_token(rh_curr_obs, side_id=self.SIDE_RIGHT)
        lh_curr_tok = self.build_lh_curr_token(lh_curr_obs, side_id=self.SIDE_LEFT)
        rh_links_curr_tok = self.build_rlink_curr_token(rh_links_obs_curr, side_id=self.SIDE_RIGHT)
        #print("rh_links_curr_tok", rh_links_curr_tok.shape)
        lh_links_curr_tok = self.build_llink_curr_token(lh_links_obs_curr, side_id=self.SIDE_LEFT)

        rh_curr_tok_exp = rh_curr_tok.unsqueeze(1) if rh_curr_tok.dim() == 2 else rh_curr_tok
        lh_curr_tok_exp = lh_curr_tok.unsqueeze(1) if lh_curr_tok.dim() == 2 else lh_curr_tok
        rh_hand_tok = rh_hand_tok + self.palm_fuser(torch.cat([rh_hand_tok, rh_curr_tok_exp], dim=-1))
        lh_hand_tok = lh_hand_tok + self.palm_fuser(torch.cat([lh_hand_tok, lh_curr_tok_exp], dim=-1))

        #history_tok = self.build_history_token(obs["prev_action"])  # [B,1,D] will use this finally not now
        policy_tok  = self.build_policy_token(B, device)            # [B,1,D]


        #curr_tok = torch.cat([rh_hand_tok, lh_hand_tok, tool_tok, obj_tok, rh_curr_tok, lh_curr_tok, rh_links_curr_tok, lh_links_curr_tok], dim=-1)
        #curr_tok = curr_tok.reshape(curr_tok.shape[0], -1)

        # 5) Stage 3: Global Transformer
        token_parts = [
            policy_tok,
            rh_hand_tok,
            rh_curr_tok,
            rh_links_curr_tok,
            lh_hand_tok,
            lh_curr_tok,
            lh_links_curr_tok,
            tool_tok,
            obj_tok,
        ]
        if image_tok is not None:
            token_parts.append(image_tok)
        tokens = torch.cat(token_parts, dim=1)  # [B, N_total, D]
        ids = torch.arange(tokens.shape[1], device=device).unsqueeze(0).expand(B, -1)
        tokens = tokens + self.id_embed(ids)
        if not self._printed_tokens:
            token_shapes = {
                "rh_hand": tuple(rh_hand_tok.shape),
                "rh_curr": tuple(rh_curr_tok.shape),
                "rh_links": tuple(rh_links_curr_tok.shape),
                "lh_hand": tuple(lh_hand_tok.shape),
                "lh_curr": tuple(lh_curr_tok.shape),
                "lh_links": tuple(lh_links_curr_tok.shape),
                "tool": tuple(tool_tok.shape),
                "obj": tuple(obj_tok.shape),
                "image": None if image_tok is None else tuple(image_tok.shape),
                "policy": tuple(policy_tok.shape),
                "tokens": tuple(tokens.shape),
            }
            print(f"[CVAE][TOKENS] {token_shapes}", flush=True)
            self._printed_tokens = True

        if not return_mask:
            return tokens

        mask = None
        if getattr(self, "_last_single_hand", False):
            B = tokens.shape[0]
            rh_hand_len = rh_hand_tok.shape[1]
            rh_curr_len = rh_curr_tok.shape[1]
            rh_links_len = rh_links_curr_tok.shape[1]
            lh_hand_len = lh_hand_tok.shape[1]
            lh_curr_len = lh_curr_tok.shape[1]
            lh_links_len = lh_links_curr_tok.shape[1]
            tool_len = tool_tok.shape[1]
            obj_len = obj_tok.shape[1]
            mask = torch.zeros((B, tokens.shape[1]), device=tokens.device, dtype=torch.bool)
            idx = 1
            idx += rh_hand_len
            idx += rh_curr_len
            idx += rh_links_len
            mask[:, idx : idx + lh_hand_len] = True
            idx += lh_hand_len
            mask[:, idx : idx + lh_curr_len] = True
            idx += lh_curr_len
            mask[:, idx : idx + lh_links_len] = True
            idx += lh_links_len
            idx += tool_len
            mask[:, idx : idx + obj_len] = True

        return tokens, mask

    def forward(
        self,
        obs: Dict[str, Any],
        pre_action=None,
        return_tokens: bool = False,
        return_mask: bool = False,
    ):
        tokens, token_mask = self.tokenize(obs, return_mask=True)
        if not self.enable_transformer:
            if return_mask:
                return tokens, token_mask
            return tokens if return_tokens else tokens[:, 0, :]

        attn_mask = None
        if token_mask is not None:
            attn_mask = token_mask[:, None, :].expand(tokens.shape[0], tokens.shape[1], tokens.shape[1])
            attn_mask = attn_mask.to(dtype=tokens.dtype)
            attn_mask = attn_mask.masked_fill(attn_mask > 0, float("-inf"))
        for layer in self.layers:
            tokens = layer(tokens, src_mask=attn_mask)
        tokens = self.final_norm(tokens)
        if token_mask is not None:
            tokens = tokens.masked_fill(token_mask.unsqueeze(-1), 0.0)

        if return_mask:
            return tokens, token_mask
        return tokens if return_tokens else tokens[:, 0, :]


class BimanualHandToolPolicy(nn.Module):
    def __init__(self,
                 action_dim: int = 56,):
        super().__init__()
        self.tau = 0.01
        self.latent_encoder = LATENT_ENCODER()

        try:
            self.latent_encoder = torch.compile(self.latent_encoder)
            print("[INFO] Successfully compiled LATENT_ENCODER with torch.compile!")
        except Exception as e:
            print(f"[WARNING] Could not compile encoder: {e}")
        self.action_miu_head = MLP_action()
        self.value_head  = MLP_value()
        self.sigma = nn.Parameter(-torch.ones(action_dim, dtype=torch.float),
                                  requires_grad=True)

    def forward(self, obs: Dict[str, Any], pre_action=None) -> Dict[str, torch.Tensor]:
        z = self.latent_encoder(obs, pre_action)
        action_miu = self.action_miu_head(z)
        sigma = self.sigma
        value  = self.value_head(torch.cat([z, obs['privileged']], dim=-1))

        return (action_miu,
                sigma,
                value,
                None,
                None
                )


class SharedCore(nn.Module):
    """
    Shared core used by teacher/student:
      - tokenizer_part: encodes partial observation into tokens_p (+ mask)
      - decoder: MLPDecoder that consumes pooled tokens (+ optional z) to produce action means

    IMPORTANT: This module must be instantiated exactly once in the overall model
    so that optimizer sees shared parameters only once.
    """

    def __init__(
        self,
        *,
        action_dim: int,
        latent_dim: int = 32,
        d_model: int = 64,
        backbone: Optional["LATENT_ENCODER"] = None,
        decoder_pool_mode: str = "policy_only",
        split_action_heads: bool = False,
        rh_action_dim: Optional[int] = None,
        lh_action_dim: Optional[int] = None,
        factorized_latent_dims: Optional[tuple] = None,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.latent_dim = int(latent_dim)
        self.d_model = int(d_model)
        self.tokenizer_part = backbone if backbone is not None else LATENT_ENCODER(action_dim=self.action_dim)
        self.tokenizer_part.enable_transformer = True
        self.decoder = MLPDecoder(
            d_model=self.d_model,
            action_dim=self.action_dim,
            latent_dim=self.latent_dim,
            pool_mode=decoder_pool_mode,
            split_action_heads=split_action_heads,
            rh_action_dim=rh_action_dim,
            lh_action_dim=lh_action_dim,
            factorized_latent_dims=factorized_latent_dims,
        )

    def encode_part(self, obs_part):
        tokens_p, mask_p = self.tokenizer_part(obs_part, return_tokens=True, return_mask=True)
        policy_tok_p = tokens_p[:, 0, :]
        return tokens_p, mask_p, policy_tok_p

    @staticmethod
    def _masked_group_mean(
        tokens: torch.Tensor,
        token_mask: Optional[torch.Tensor],
        token_indices,
        fallback: torch.Tensor,
    ) -> torch.Tensor:
        idx = torch.as_tensor(token_indices, device=tokens.device, dtype=torch.long)
        group_tokens = tokens.index_select(1, idx)
        if token_mask is None:
            return group_tokens.mean(dim=1)

        group_mask = token_mask.index_select(1, idx)
        valid_mask = (~group_mask).to(dtype=tokens.dtype)
        valid_count = valid_mask.sum(dim=1, keepdim=True)
        masked_sum = (group_tokens * valid_mask.unsqueeze(-1)).sum(dim=1)
        safe_count = valid_count.clamp_min(1.0)
        mean_tok = masked_sum / safe_count
        has_valid = valid_count.squeeze(-1) > 0
        return torch.where(has_valid.unsqueeze(-1), mean_tok, fallback)

    def encode_part_with_groups(self, obs_part):
        tokens_p, mask_p, policy_tok_p = self.encode_part(obs_part)
        group_feats = {
            "g": policy_tok_p,
            "r": self._masked_group_mean(tokens_p, mask_p, [1, 2, 3, 7, 8], policy_tok_p),
            "l": self._masked_group_mean(tokens_p, mask_p, [4, 5, 6, 7, 8], policy_tok_p),
        }
        return tokens_p, mask_p, policy_tok_p, group_feats

    @contextmanager
    def freeze_decoder_params(self):
        """
        Temporarily freeze decoder parameters so auxiliary losses can backprop to inputs (tokens/z)
        without updating decoder weights (prevents coupling that can indirectly pull PPO path).
        """
        params = list(self.decoder.parameters())
        old_flags = [p.requires_grad for p in params]
        try:
            for p in params:
                p.requires_grad = False
            yield
        finally:
            for p, flag in zip(params, old_flags):
                p.requires_grad = flag


class PriorHead(nn.Module):
    """
    Prior head for encoder1:
      - consumes policy token from proprioception encoder
      - predicts p(z|o_part) = N(mu_p, logvar_p)
    """

    def __init__(self, *, latent_dim: int = 32, d_model: int = 64):
        super().__init__()
        self.latent_dim = int(latent_dim)
        self.d_model = int(d_model)

        self.mu_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.latent_dim),
        )
        self.logvar_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.ReLU(),
            nn.Linear(self.d_model, self.latent_dim),
        )

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, policy_tok_p: torch.Tensor, *, return_dist: bool = False):
        mu = self.mu_head(policy_tok_p)
        logvar = self.logvar_head(policy_tok_p).clamp(min=-6.0, max=2.0)
        z = self._reparameterize(mu, logvar)
        if return_dist:
            return mu, logvar, z
        return z


class FactorizedPriorHead(nn.Module):
    """
    BiH-only prior head that factorizes the latent into [z_g, z_r, z_l]
    while keeping the external interface as one concatenated Gaussian.
    """

    def __init__(self, *, latent_dims=(16, 8, 8), d_model: int = 64):
        super().__init__()
        self.latent_dims = tuple(int(dim) for dim in latent_dims)
        self.latent_dim = int(sum(self.latent_dims))
        self.d_model = int(d_model)

        def build_branch(out_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, out_dim),
            )

        self.mu_heads = nn.ModuleList([build_branch(dim) for dim in self.latent_dims])
        self.logvar_heads = nn.ModuleList([build_branch(dim) for dim in self.latent_dims])

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, group_feats: Dict[str, torch.Tensor], *, return_dist: bool = False):
        feats = [group_feats["g"], group_feats["r"], group_feats["l"]]
        mu_parts = [head(feat) for head, feat in zip(self.mu_heads, feats)]
        logvar_parts = [head(feat).clamp(min=-6.0, max=2.0) for head, feat in zip(self.logvar_heads, feats)]
        mu = torch.cat(mu_parts, dim=-1)
        logvar = torch.cat(logvar_parts, dim=-1)
        z = self._reparameterize(mu, logvar)
        if return_dist:
            return mu, logvar, z
        return z


class ExtrasResidualHead(nn.Module):
    """
    Residual posterior head for privileged + target observations:
      - predicts residual latent z_res ~ N(mu_r, logvar_r)
    """

    def __init__(
        self,
        *,
        priv_dim: int,
        target_dim: int,
        latent_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.priv_dim = int(priv_dim)
        self.target_dim = int(target_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)

        in_dim = self.priv_dim + self.target_dim
        self.input_ln = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.mu_head = nn.Linear(self.hidden_dim, self.latent_dim)
        self.logvar_head = nn.Linear(self.hidden_dim, self.latent_dim)

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        obs_or_privileged: Any,
        target: Optional[torch.Tensor] = None,
        *,
        return_dist: bool = False,
    ):
        if isinstance(obs_or_privileged, dict):
            privileged = obs_or_privileged["privileged"]
            target = obs_or_privileged["target"]
        else:
            privileged = obs_or_privileged
            if target is None:
                raise ValueError("target tensor is required when passing privileged tensor directly")

        x = torch.cat([privileged, target], dim=-1)
        x = self.input_ln(x)
        h = self.trunk(x)
        mu = self.mu_head(h)
        logvar = self.logvar_head(h).clamp(min=-6.0, max=2.0)
        z = self._reparameterize(mu, logvar)
        if return_dist:
            return mu, logvar, z
        return z


class FactorizedExtrasResidualHead(nn.Module):
    """
    BiH-only residual posterior head with a shared privileged+target trunk and
    factorized [z_g, z_r, z_l] outputs exposed as one concatenated Gaussian.
    """

    def __init__(
        self,
        *,
        priv_dim: int,
        target_dim: int,
        latent_dims=(16, 8, 8),
        hidden_dim: int = 256,
        rh_priv_dim: Optional[int] = None,
        lh_priv_dim: Optional[int] = None,
        rh_target_dim: Optional[int] = None,
        lh_target_dim: Optional[int] = None,
    ):
        super().__init__()
        self.priv_dim = int(priv_dim)
        self.target_dim = int(target_dim)
        self.latent_dims = tuple(int(dim) for dim in latent_dims)
        self.latent_dim = int(sum(self.latent_dims))
        self.hidden_dim = int(hidden_dim)
        self.rh_priv_dim = int(rh_priv_dim) if rh_priv_dim is not None else self.priv_dim // 2
        self.lh_priv_dim = int(lh_priv_dim) if lh_priv_dim is not None else self.priv_dim - self.rh_priv_dim
        self.rh_target_dim = int(rh_target_dim) if rh_target_dim is not None else self.target_dim // 2
        self.lh_target_dim = int(lh_target_dim) if lh_target_dim is not None else self.target_dim - self.rh_target_dim

        global_in_dim = self.priv_dim + self.target_dim
        right_in_dim = self.rh_priv_dim + self.rh_target_dim
        left_in_dim = self.lh_priv_dim + self.lh_target_dim

        def build_trunk(in_dim: int) -> nn.Sequential:
            return nn.Sequential(
                nn.LayerNorm(in_dim),
                nn.Linear(in_dim, self.hidden_dim),
                nn.SiLU(),
                nn.LayerNorm(self.hidden_dim),
                nn.Linear(self.hidden_dim, self.hidden_dim),
                nn.SiLU(),
            )

        self.g_trunk = build_trunk(global_in_dim)
        self.r_trunk = build_trunk(right_in_dim)
        self.l_trunk = build_trunk(left_in_dim)

        g_dim, r_dim, l_dim = self.latent_dims
        self.g_mu_head = nn.Linear(self.hidden_dim, g_dim)
        self.g_logvar_head = nn.Linear(self.hidden_dim, g_dim)
        self.r_mu_head = nn.Linear(self.hidden_dim, r_dim)
        self.r_logvar_head = nn.Linear(self.hidden_dim, r_dim)
        self.l_mu_head = nn.Linear(self.hidden_dim, l_dim)
        self.l_logvar_head = nn.Linear(self.hidden_dim, l_dim)

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        obs_or_privileged: Any,
        target: Optional[torch.Tensor] = None,
        *,
        return_dist: bool = False,
    ):
        if isinstance(obs_or_privileged, dict):
            privileged = obs_or_privileged["privileged"]
            target = obs_or_privileged["target"]
        else:
            privileged = obs_or_privileged
            if target is None:
                raise ValueError("target tensor is required when passing privileged tensor directly")

        r_priv, l_priv = privileged[:, : self.rh_priv_dim], privileged[:, self.rh_priv_dim :]
        r_target, l_target = target[:, : self.rh_target_dim], target[:, self.rh_target_dim :]

        g_h = self.g_trunk(torch.cat([privileged, target], dim=-1))
        r_h = self.r_trunk(torch.cat([r_priv, r_target], dim=-1))
        l_h = self.l_trunk(torch.cat([l_priv, l_target], dim=-1))

        mu = torch.cat(
            [
                self.g_mu_head(g_h),
                self.r_mu_head(r_h),
                self.l_mu_head(l_h),
            ],
            dim=-1,
        )
        logvar = torch.cat(
            [
                self.g_logvar_head(g_h).clamp(min=-6.0, max=2.0),
                self.r_logvar_head(r_h).clamp(min=-6.0, max=2.0),
                self.l_logvar_head(l_h).clamp(min=-6.0, max=2.0),
            ],
            dim=-1,
        )
        z = self._reparameterize(mu, logvar)
        if return_dist:
            return mu, logvar, z
        return z


class FactorizedDeployableLatentAdapterHead(nn.Module):
    """
    BiH-only deterministic adapter that predicts a deployable residual latent
    from frozen prior features.
    """

    def __init__(self, *, latent_dims=(16, 8, 8), d_model: int = 64, hidden_dim: int = 256):
        super().__init__()
        self.latent_dims = tuple(int(dim) for dim in latent_dims)
        self.latent_dim = int(sum(self.latent_dims))
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim)
        in_dim = self.d_model * 3 + self.latent_dim

        self.input_ln = nn.LayerNorm(in_dim)
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
        )
        self.out_ln = nn.LayerNorm(self.hidden_dim)
        self.out = nn.Linear(self.hidden_dim, self.latent_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, group_feats: Dict[str, torch.Tensor], z_basic: torch.Tensor) -> torch.Tensor:
        x = torch.cat([group_feats["g"], group_feats["r"], group_feats["l"], z_basic], dim=-1)
        x = self.input_ln(x)
        h = self.trunk(x)
        h = self.out_ln(h)
        return self.out(h)


def combine_prior_residual_posterior(
    mu_prior: torch.Tensor,
    logvar_prior: torch.Tensor,
    mu_residual: torch.Tensor,
    logvar_residual: torch.Tensor,
):
    """
    Combine independent prior and residual Gaussians:
      z_post = z_pri + z_res
    so:
      mu_post = mu_p + mu_r
      var_post = var_p + var_r
    """
    mu_post = mu_prior + mu_residual
    var_post = torch.exp(logvar_prior.clamp(min=-6.0, max=2.0)) + torch.exp(logvar_residual.clamp(min=-6.0, max=2.0))
    logvar_post = torch.log(var_post.clamp_min(1e-8))
    return mu_post, logvar_post


class TeacherLatentHead(nn.Module):
    """
    Teacher latent head:
      - prior p(z|o_part) from policy_tok_p (from SharedCore)
      - posterior q(z|o_full) from policy_tok_full (from encoder_full)

    NOTE: No tokenizer_part or decoder in this module.
    """

    def __init__(
        self,
        *,
        action_dim: int,
        priv_dim: int,
        latent_dim: int = 32,
        d_model: int = 64,
        encoder_full: Optional["LATENT_ENCODER"] = None,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.priv_dim = int(priv_dim)
        self.latent_dim = int(latent_dim)
        self.d_model = int(d_model)
        self.encoder_full = encoder_full if encoder_full is not None else LATENT_ENCODER(action_dim=self.action_dim)
        self.encoder_full.enable_transformer = True

        def _z_head():
            return nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.latent_dim),
            )

        self.prior_mu_head = _z_head()
        self.prior_logvar_head = _z_head()
        self.post_mu_head = _z_head()
        self.post_logvar_head = _z_head()

        # Policy logstd for teacher PPO path (shared for both x1/x2 in teacher stage).
        self.logstd = nn.Parameter(-torch.ones(self.action_dim, dtype=torch.float), requires_grad=True)
        self.value_head = MLP_value(priv_dim=self.priv_dim, latent_dim=self.d_model)

        self.last_prior_mu = None
        self.last_prior_logvar = None
        self.last_post_mu = None
        self.last_post_logvar = None

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def compute_prior(self, policy_tok_p: torch.Tensor, *, return_dist: bool = False):
        mu = self.prior_mu_head(policy_tok_p)
        logvar = self.prior_logvar_head(policy_tok_p)
        z = self._reparameterize(mu, logvar)
        self.last_prior_mu = mu
        self.last_prior_logvar = logvar
        if return_dist:
            return mu, logvar, z
        return z

    def compute_posterior(self, obs_full: Dict[str, Any], *, return_dist: bool = False):
        # Posterior uses full obs. We use encoder_full policy token + MLP heads (no extra posterior transformer).
        tokens_full = self.encoder_full(obs_full, return_tokens=True)
        policy_tok_full = tokens_full[:, 0, :]
        mu = self.post_mu_head(policy_tok_full)
        logvar = self.post_logvar_head(policy_tok_full)
        z = self._reparameterize(mu, logvar)
        self.last_post_mu = mu
        self.last_post_logvar = logvar
        if return_dist:
            return mu, logvar, z
        return z

    def kld(self):
        """
        KL(q(z|full) || p(z|part)) using cached (mu/logvar).
        Returns per-sample KL (shape [B]) or None if caches missing.
        """
        if self.last_post_mu is None or self.last_post_logvar is None:
            return None
        if self.last_prior_mu is None or self.last_prior_logvar is None:
            return None
        mu_q, lv_q = self.last_post_mu, self.last_post_logvar
        mu_p, lv_p = self.last_prior_mu, self.last_prior_logvar
        lv_q = lv_q.clamp(min=-6.0, max=2.0)
        lv_p = lv_p.clamp(min=-6.0, max=2.0)
        var_q = torch.exp(lv_q)
        var_p = torch.exp(lv_p)
        kl = 0.5 * ((lv_p - lv_q) + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)
        return kl.sum(dim=-1)


class StudentLatentHead(nn.Module):
    """
    Student latent head p_student(z|o_part):
      - consumes policy_tok_p from SharedCore
      - outputs z_hat and caches its distribution params for distillation losses

    NOTE: No tokenizer_part or decoder in this module.
    """

    def __init__(
        self,
        *,
        action_dim: int,
        priv_dim: int,
        latent_dim: int = 32,
        d_model: int = 64,
    ):
        super().__init__()
        self.action_dim = int(action_dim)
        self.priv_dim = int(priv_dim)
        self.latent_dim = int(latent_dim)
        self.d_model = int(d_model)

        def _z_head():
            return nn.Sequential(
                nn.LayerNorm(self.d_model),
                nn.Linear(self.d_model, self.d_model),
                nn.ReLU(),
                nn.Linear(self.d_model, self.latent_dim),
            )

        self.mu_head = _z_head()
        self.logvar_head = _z_head()
        self.logstd = nn.Parameter(-torch.ones(self.action_dim, dtype=torch.float), requires_grad=True)
        self.value_head = MLP_value(priv_dim=self.priv_dim, latent_dim=self.d_model)

        self.last_mu = None
        self.last_logvar = None

    def _reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, policy_tok_p: torch.Tensor, *, return_dist: bool = False):
        mu = self.mu_head(policy_tok_p)
        logvar = self.logvar_head(policy_tok_p)
        z = self._reparameterize(mu, logvar)
        self.last_mu = mu
        self.last_logvar = logvar
        if return_dist:
            return mu, logvar, z
        return z
