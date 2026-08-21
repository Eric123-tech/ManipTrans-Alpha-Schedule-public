import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from hydra.utils import instantiate
from rl_games.algos_torch.network_builder import A2CBuilder, NetworkBuilder
from .network_builder import DictObsNetwork, DictObsBuilder
from rl_games.algos_torch import model_builder
from rl_games.algos_torch.model_builder import NetworkBuilder as ModelNetworkBuilder
from lib.utils.torch_utils import recurse_freeze, freeze_batchnorm_stats
from lib.rl.models import BaseModelNetwork


class ResRHDictObsNetwork(A2CBuilder.Network):
    side_checkpoint = "rh_checkpoint"

    def __init__(self, params, **kwargs):
        actions_num = kwargs.pop("actions_num")
        self.value_size = kwargs.pop("value_size", 1)
        self.num_seqs = kwargs.pop("num_seqs", 1)

        NetworkBuilder.BaseNetwork.__init__(self)
        self.load(params)
        self.actor_cnn = nn.Sequential() # initial void container
        self.critic_cnn = nn.Sequential()
        self.actor_mlp = nn.Sequential()
        self.critic_mlp = nn.Sequential()

        self.dict_feature_encoder = instantiate(params["dict_feature_encoder"])
        mlp_input_shape = self.dict_feature_encoder.output_dim

        in_mlp_shape = mlp_input_shape
        if len(self.units) == 0:
            out_size = mlp_input_shape
        else:
            out_size = self.units[-1]

        mlp_args = {
            "input_size": in_mlp_shape
            + (params["base_model"]["action_size"] + (3 if kwargs["use_pid_control"] else 0)),
            "units": self.units,
            "activation": self.activation,
            "norm_func_name": self.normalization,
            "dense_func": torch.nn.Linear,
            "d2rl": self.is_d2rl,
            "norm_only_first_layer": self.norm_only_first_layer,
        }
        self.actor_mlp = self._build_mlp(**mlp_args)
        if self.separate:
            self.critic_mlp = self._build_mlp(**mlp_args)

        self.value = self._build_value_layer(out_size, self.value_size)
        self.value_act = self.activations_factory.create(self.value_activation)

        if self.is_discrete:
            self.logits = torch.nn.Linear(out_size, actions_num)
        """
            for multidiscrete actions num is a tuple
        """
        if self.is_multi_discrete:
            self.logits = torch.nn.ModuleList([torch.nn.Linear(out_size, num) for num in actions_num])
        if self.is_continuous:
            self.mu = torch.nn.Linear(out_size, actions_num)
            self.mu_act = self.activations_factory.create(self.space_config["mu_activation"])
            mu_init = self.init_factory.create(**self.space_config["mu_init"])
            self.sigma_act = self.activations_factory.create(self.space_config["sigma_activation"])
            sigma_init = self.init_factory.create(**self.space_config["sigma_init"])

            if self.fixed_sigma:
                self.sigma = nn.Parameter(
                    torch.zeros(actions_num, requires_grad=True, dtype=torch.float32),
                    requires_grad=True,
                )
            else:
                self.sigma = torch.nn.Linear(out_size, actions_num)

        mlp_init = self.init_factory.create(**self.initializer)
        if self.has_cnn:
            cnn_init = self.init_factory.create(**self.cnn["initializer"])

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                cnn_init(m.weight)
                if getattr(m, "bias", None) is not None:
                    torch.nn.init.zeros_(m.bias)
            if isinstance(m, nn.Linear):
                mlp_init(m.weight)
                if getattr(m, "bias", None) is not None:
                    torch.nn.init.zeros_(m.bias)

        if self.is_continuous:
            mu_init(self.mu.weight)
            if self.fixed_sigma:
                sigma_init(self.sigma)
            else:
                sigma_init(self.sigma.weight)

        config = {
            "actions_num": actions_num + (3 if kwargs["use_pid_control"] else 0),
            "input_shape": None,
            "num_seqs": self.num_seqs,
            "value_size": self.value_size,
            "normalize_value": kwargs["normalize_value"],
            "normalize_input": kwargs["normalize_input"],
            "normalize_input_excluded_keys": kwargs["normalize_input_excluded_keys"],
        }
        builder = ModelNetworkBuilder()
        self.base_net = builder.load(params["base_model"])
        self.base_model = self.base_net.build(params["name"], **config)
        if params["base_model"][self.side_checkpoint] is not None:
            base_model_ckp = torch.load(params["base_model"][self.side_checkpoint])
            self.base_model.load_state_dict(
                {k.replace("a2c_network.", ""): v for k, v in base_model_ckp["model"].items() if "a2c_network" in k}
            )
            self.loaded_checkpoint = True
        else:
            from termcolor import cprint

            cprint("\nWARNING: The first-stage imitator model is not loaded, using random weights instead.", "red")
            cprint("WARNING: This may slow convergence. Consider pretraining the imitator model.\n", "red")
            self.loaded_checkpoint = False
        recurse_freeze(self.base_model)
        freeze_batchnorm_stats(self.base_model)
        self.base_model.eval()

    def train(self, mode: bool = True):
        self.training = mode
        for name, module in self.named_children():
            if name in ["base_model"]:
                module.train(False)  # always eval
            else:
                module.train(mode)
        return self

    def forward(self, obs_dict, base_obs_dict):
        obs = obs_dict["obs"]
        states = obs_dict.get("rnn_states", None)
        dones = obs_dict.get("dones", None)
        bptt_len = obs_dict.get("bptt_len", 0)

        obs = self.dict_feature_encoder(obs)

        if self.separate:
            raise NotImplementedError("separate not implemented")
        else:
            base_mu, base_logstd, base_value, base_states = self.base_model(base_obs_dict)
            out = obs
            out = self.actor_cnn(out)
            out = out.flatten(1)

            base_sigma = torch.exp(base_logstd)
            base_distr = torch.distributions.Normal(base_mu, base_sigma, validate_args=False)
            base_action = base_distr.sample()

            if not self.loaded_checkpoint:
                base_action = torch.zeros_like(base_action)

            out = torch.cat([out, base_action], dim=1) # concatenate observation and base action(same from GaussianPolicy)

            out = self.actor_mlp(out)
            value = self.value_act(self.value(out))

            if self.central_value:
                raise NotImplementedError("central_value not implemented")

            if self.is_discrete:
                raise NotImplementedError("is_discrete not implemented")
            if self.is_multi_discrete:
                raise NotImplementedError("is_multi_discrete not implemented")
            if self.is_continuous:
                mu = self.mu_act(self.mu(out))
                if self.fixed_sigma:
                    sigma = self.sigma_act(self.sigma)
                else:
                    sigma = self.sigma_act(self.sigma(out))
                return (
                    torch.nan_to_num(mu),
                    torch.nan_to_num(mu * 0 + sigma),
                    torch.nan_to_num(value),
                    states,
                    base_action,
                )


class ResLHDictObsNetwork(ResRHDictObsNetwork):
    side_checkpoint = "lh_checkpoint"


class ResRHDictObsBuilder(A2CBuilder):
    def build(self, name, **kwargs):
        net = ResRHDictObsNetwork(self.params, **kwargs)
        return net


class ResLHDictObsBuilder(A2CBuilder):
    def build(self, name, **kwargs):
        net = ResLHDictObsNetwork(self.params, **kwargs)
        return net


class ResRHDictObsBuilderCVAE(ResRHDictObsBuilder):
    def build(self, name, **kwargs):
        net = ResRHDictObsNetworkCVAE(self.params, **kwargs)
        print("[DEBUG] build() returns:", net.__class__.__name__)
        return net

class ResRHDictObsNetworkCVAE(ResRHDictObsNetwork):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)

        out_dim = self.mu.in_features
        cond_dim = self.actor_mlp[0].in_features  # = dict_feat_dim + base_action_dim (+pid)

        cvae_cfg = params.get("cvae", {})
        latent_dim = cvae_cfg.get("latent_dim", 32)
        enc_hidden = cvae_cfg.get("enc_hidden", 256)
        dec_hidden = cvae_cfg.get("dec_hidden", 256)
        dim_model = int(cvae_cfg.get("dim_model", 256))
        n_heads = int(cvae_cfg.get("n_heads", 8))
        dim_ff = int(cvae_cfg.get("dim_ff", 1024))
        dropout = float(cvae_cfg.get("dropout", 0.1))
        pre_norm = bool(cvae_cfg.get("pre_norm", True))
        activation = cvae_cfg.get("activation", "gelu")
        n_enc_layers = int(cvae_cfg.get("n_encoder_layers", cvae_cfg.get("n_enc_layers", 2)))
        n_dec_layers = int(cvae_cfg.get("n_decoder_layers", cvae_cfg.get("n_dec_layers", 2)))
        n_cond_tokens = int(cvae_cfg.get("n_cond_tokens", 4))
        use_images = bool(cvae_cfg.get("use_images", False))
        img_emb_dim = int(cvae_cfg.get("img_emb_dim", 128))

        self.actor_mlp = CVAEHead(
            cond_dim=cond_dim,
            out_dim=out_dim,
            latent_dim=latent_dim,
            dim_model=dim_model,
            n_heads=n_heads,
            n_enc_layers=n_enc_layers,
            n_dec_layers=n_dec_layers,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
            n_cond_tokens=n_cond_tokens,
        )

        self._token_keys = []
        self._token_projs = nn.ModuleDict()
        if hasattr(self.dict_feature_encoder, "_extractors"):
            self._token_keys = sorted(list(self.dict_feature_encoder._extractors.keys()))
            for k in self._token_keys:
                out_dim_k = self.dict_feature_encoder._extractors[k].output_dim
                self._token_projs[k] = nn.Linear(out_dim_k, dim_model)
        self._use_images_token = use_images
        self._img_token_proj = nn.Linear(img_emb_dim, dim_model) if use_images else None

        base_action_dim = params["base_model"]["action_size"] + (3 if kwargs["use_pid_control"] else 0)
        self._base_action_proj = nn.Linear(base_action_dim, dim_model)
        self._teacher_action_proj = nn.Linear(self.mu.out_features, dim_model)
        self._rollout_use_student = bool(cvae_cfg.get("rollout_use_student", False))

        print(
            "[DEBUG] replaced actor_mlp with:",
            type(self.actor_mlp),
            "cond_dim=",
            cond_dim,
            "out=",
            out_dim,
            "z=",
            latent_dim,
            "transformer=True",
            "inference_use_student=",
            self._rollout_use_student,
        )
        self._distill_stage = "joint"

    @staticmethod
    def _set_module_trainable(module, trainable: bool):
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad_(trainable)

    def set_distill_stage(self, stage: str):
        stage = str(stage).lower()
        if stage == self._distill_stage:
            return
        self._distill_stage = stage
        if stage == "teacher":
            self._set_module_trainable(self.dict_feature_encoder, True)
            self._set_module_trainable(self._token_projs, True)
            self._set_module_trainable(self._img_token_proj, True)
            self._set_module_trainable(self._base_action_proj, True)
            self._set_module_trainable(self._teacher_action_proj, True)
            if hasattr(self.actor_mlp, "set_teacher_trainable"):
                self.actor_mlp.set_teacher_trainable(True)
            if hasattr(self.actor_mlp, "set_student_trainable"):
                self.actor_mlp.set_student_trainable(False)
        elif stage == "student":
            self._set_module_trainable(self.dict_feature_encoder, False)
            self._set_module_trainable(self._token_projs, False)
            self._set_module_trainable(self._img_token_proj, True)
            self._set_module_trainable(self._base_action_proj, False)
            self._set_module_trainable(self._teacher_action_proj, False)
            if hasattr(self.actor_mlp, "set_teacher_trainable"):
                self.actor_mlp.set_teacher_trainable(False)
            if hasattr(self.actor_mlp, "set_student_trainable"):
                self.actor_mlp.set_student_trainable(True)
        else:
            self._set_module_trainable(self.dict_feature_encoder, True)
            self._set_module_trainable(self._token_projs, True)
            self._set_module_trainable(self._img_token_proj, True)
            self._set_module_trainable(self._base_action_proj, True)
            self._set_module_trainable(self._teacher_action_proj, True)
            if hasattr(self.actor_mlp, "set_teacher_trainable"):
                self.actor_mlp.set_teacher_trainable(True)
            if hasattr(self.actor_mlp, "set_student_trainable"):
                self.actor_mlp.set_student_trainable(True)

    def _build_cond_tokens(self, obs, base_action, img_emb=None):
        B = base_action.shape[0]
        device = base_action.device
        dtype = base_action.dtype
        tokens = []

        if self._token_keys:
            obs_grouped = self.dict_feature_encoder._group_obs(obs)
            for k in self._token_keys:
                if k not in obs_grouped:
                    tokens.append(torch.zeros((B, self._base_action_proj.out_features), device=device, dtype=dtype))
                    continue
                feat = self.dict_feature_encoder._extractors[k](obs_grouped[k])
                feat = feat.to(device=device, dtype=dtype)
                tokens.append(self._token_projs[k](feat))

        if self._use_images_token:
            if img_emb is None:
                img_emb = torch.zeros((B, self._img_token_proj.in_features), device=device, dtype=dtype)
            else:
                img_emb = img_emb.to(device=device, dtype=dtype)
            tokens.append(self._img_token_proj(img_emb))

        tokens.append(self._base_action_proj(base_action))
        return torch.stack(tokens, dim=1)

    def _build_student_tokens(self, img_emb, batch_size, device, dtype):
        if self._use_images_token:
            if img_emb is None:
                img_emb = torch.zeros((batch_size, self._img_token_proj.in_features), device=device, dtype=dtype)
            else:
                img_emb = img_emb.to(device=device, dtype=dtype)
            return self._img_token_proj(img_emb).unsqueeze(1)
        return torch.zeros((batch_size, 1, self._base_action_proj.out_features), device=device, dtype=dtype)

    def forward(self, obs_dict, base_obs_dict):
        obs = obs_dict["obs"]
        states = obs_dict.get("rnn_states", None)
        is_train = bool(obs_dict.get("is_train", True))

        obs_feat = self.dict_feature_encoder(obs)

        base_mu, base_logstd, _, _ = self.base_model(base_obs_dict)
        base_sigma = torch.exp(base_logstd)
        base_distr = torch.distributions.Normal(base_mu, base_sigma, validate_args=False)
        base_action = base_distr.sample()
        if not self.loaded_checkpoint:
            base_action = torch.zeros_like(base_action)

        out = obs_feat
        out = self.actor_cnn(out)
        out = out.flatten(1)
        cond = torch.cat([out, base_action], dim=1)

        img_emb = None
        if self._use_images_token and isinstance(obs, dict) and ("images_emb" in obs):
            img_emb = obs["images_emb"]

        teacher_tokens = self._build_cond_tokens(obs, base_action, img_emb=img_emb)
        student_tokens = self._build_student_tokens(img_emb, cond.shape[0], cond.device, cond.dtype)
        teacher_action_tokens = None
        prev_actions = obs_dict.get("prev_actions", None)
        if prev_actions is not None:
            teacher_action_tokens = self._teacher_action_proj(prev_actions).unsqueeze(1)
        feat = self.actor_mlp(
            cond,
            teacher_tokens=teacher_tokens,
            student_tokens=student_tokens,
            teacher_action_tokens=teacher_action_tokens,
        )
        student_feat = getattr(self.actor_mlp, "last_student_feat", None)
        policy_feat = feat
        if not is_train:
            if self._rollout_use_student and student_feat is not None:
                policy_feat = student_feat

        value = self.value_act(self.value(feat))
        if self.is_continuous:
            mu = self.mu_act(self.mu(policy_feat))
            if self.fixed_sigma:
                sigma = self.sigma_act(self.sigma)
            else:
                sigma = self.sigma_act(self.sigma(policy_feat))
            self.last_student_mu = None
            self.last_student_sigma = None
            kl_z = getattr(self.actor_mlp, "last_kl_z", None)
            self.last_kl_ts = torch.nan_to_num(kl_z) if kl_z is not None else None
            return (
                torch.nan_to_num(mu),
                torch.nan_to_num(mu * 0 + sigma),
                torch.nan_to_num(value),
                states,
                base_action,
            )
        raise NotImplementedError("Only continuous action supported here.")


class MlpCVAEHead(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        out_dim: int,
        latent_dim: int = 32,
        enc_hidden: int = 256,
        dec_hidden: int = 256,
        activation: str = "elu",
    ):
        super().__init__()
        act = nn.ELU if activation.lower() == "elu" else nn.ReLU

        # q(z | cond)
        self.encoder = nn.Sequential(
            nn.Linear(cond_dim, enc_hidden),
            act(),
            nn.Linear(enc_hidden, enc_hidden),
            act(),
        )
        self.enc_mu = nn.Linear(enc_hidden, latent_dim)
        self.enc_logvar = nn.Linear(enc_hidden, latent_dim)

        # p(feature | cond, z)
        self.decoder = nn.Sequential(
            nn.Linear(cond_dim + latent_dim, dec_hidden),
            act(),
            nn.Linear(dec_hidden, dec_hidden),
            act(),
            nn.Linear(dec_hidden, out_dim),
        )

        self.latent_dim = latent_dim
        self.last_mu = None
        self.last_logvar = None

    def reparameterize(self, mu, logvar):
        # same spirit as ACT: z = mu + sigma * eps  (ACT uses log_sigma_x2; here we use logvar)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(self, cond: torch.Tensor):
        h = self.encoder(cond)
        mu = self.enc_mu(h)
        logvar = self.enc_logvar(h)

        z = self.reparameterize(mu, logvar)
        feat = self.decoder(torch.cat([cond, z], dim=-1))

        # store for optional KL regularization later
        self.last_mu = mu
        self.last_logvar = logvar
        return feat

    def kld(self):
        """Return per-sample KL(q(z|x)||N(0,1)) as (B,)"""
        if self.last_mu is None:
            return None
        mu, logvar = self.last_mu, self.last_logvar
        # -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
        return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1))


def create_sinusoidal_pos_embedding(num_positions, dimension):
    def get_position_angle_vec(position):
        return [position / np.power(10000, 2 * (hid_j // 2) / dimension) for hid_j in range(dimension)]

    sinusoid_table = np.array([get_position_angle_vec(pos_i) for pos_i in range(num_positions)])
    sinusoid_table[:, 0::2] = np.sin(sinusoid_table[:, 0::2])
    sinusoid_table[:, 1::2] = np.cos(sinusoid_table[:, 1::2])
    return torch.from_numpy(sinusoid_table).float()


def get_activation_fn(name):
    name = name.lower()
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name == "elu":
        return F.elu
    raise ValueError("Unsupported activation: %s" % name)


class _EncoderLayer(nn.Module):
    def __init__(self, dim_model, n_heads, dim_ff, dropout, activation, pre_norm):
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

    def forward(self, x, pos=None, key_padding_mask=None):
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
    def __init__(self, num_layers, dim_model, n_heads, dim_ff, dropout, activation, pre_norm):
        super().__init__()
        self.layers = nn.ModuleList(
            [_EncoderLayer(dim_model, n_heads, dim_ff, dropout, activation, pre_norm) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(dim_model) if pre_norm else nn.Identity()

    def forward(self, x, pos=None, key_padding_mask=None):
        for layer in self.layers:
            x = layer(x, pos=pos, key_padding_mask=key_padding_mask)
        return self.norm(x)


class _DecoderLayer(nn.Module):
    def __init__(self, dim_model, n_heads, dim_ff, dropout, activation, pre_norm):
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
    def _add_pos(x, pos):
        return x if pos is None else (x + pos)

    def forward(self, x, memory, qpos=None, mpos=None):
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
    def __init__(self, num_layers, dim_model, n_heads, dim_ff, dropout, activation, pre_norm):
        super().__init__()
        self.layers = nn.ModuleList(
            [_DecoderLayer(dim_model, n_heads, dim_ff, dropout, activation, pre_norm) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(dim_model)

    def forward(self, x, memory, qpos=None, mpos=None):
        for layer in self.layers:
            x = layer(x, memory, qpos=qpos, mpos=mpos)
        return self.norm(x)


class CVAEHead(nn.Module):
    def __init__(
        self,
        cond_dim: int,
        out_dim: int,
        latent_dim: int = 32,
        dim_model: int = 256,
        n_heads: int = 8,
        n_enc_layers: int = 2,
        n_dec_layers: int = 2,
        dim_ff: int = 1024,
        dropout: float = 0.1,
        activation: str = "gelu",
        pre_norm: bool = True,
        n_cond_tokens: int = 1,
    ):
        super().__init__()
        self.n_cond_tokens = int(n_cond_tokens)
        self.cond_proj = nn.Linear(cond_dim, self.n_cond_tokens * dim_model)
        self.vae_cls_embed = nn.Embedding(1, dim_model)
        self.vae_encoder = _Encoder(
            num_layers=n_enc_layers,
            dim_model=dim_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )
        self.vae_latent_out_proj = nn.Linear(dim_model, latent_dim * 2)
        n_vae_tokens = 1 + self.n_cond_tokens
        self.register_buffer("vae_pos_enc", create_sinusoidal_pos_embedding(n_vae_tokens, dim_model).unsqueeze(0))

        self.student_cls_embed = nn.Embedding(1, dim_model)
        self.student_encoder = _Encoder(
            num_layers=n_enc_layers,
            dim_model=dim_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )
        self.student_latent_out_proj = nn.Linear(dim_model, latent_dim * 2)

        self.latent_token_proj = nn.Linear(latent_dim, dim_model)
        self.mem_encoder = _Encoder(
            num_layers=n_enc_layers,
            dim_model=dim_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )
        self.decoder = _Decoder(
            num_layers=n_dec_layers,
            dim_model=dim_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            activation=activation,
            pre_norm=pre_norm,
        )
        self.mem_pos_embed = nn.Embedding(1 + self.n_cond_tokens, dim_model)
        self.query_pos_embed = nn.Embedding(1, dim_model)
        self.out_proj = nn.Linear(dim_model, out_dim)

        self.latent_dim = latent_dim
        self.last_mu = None
        self.last_logvar = None
        self.last_student_mu = None
        self.last_student_logvar = None
        self.last_kl_z = None

    @staticmethod
    def _set_module_trainable(module, trainable: bool):
        if module is None:
            return
        for param in module.parameters():
            param.requires_grad_(trainable)

    def set_teacher_trainable(self, trainable: bool):
        self._set_module_trainable(self.cond_proj, trainable)
        self._set_module_trainable(self.vae_cls_embed, trainable)
        self._set_module_trainable(self.vae_encoder, trainable)
        self._set_module_trainable(self.vae_latent_out_proj, trainable)

    def set_student_trainable(self, trainable: bool):
        self._set_module_trainable(self.student_cls_embed, trainable)
        self._set_module_trainable(self.student_encoder, trainable)
        self._set_module_trainable(self.student_latent_out_proj, trainable)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + std * eps

    def forward(
        self,
        cond: torch.Tensor,
        teacher_tokens: Optional[torch.Tensor] = None,
        student_tokens: Optional[torch.Tensor] = None,
        teacher_action_tokens: Optional[torch.Tensor] = None,
    ):
        B = cond.shape[0]
        if teacher_tokens is None:
            teacher_tokens = self.cond_proj(cond).view(B, self.n_cond_tokens, -1)
        elif teacher_tokens.dim() == 2:
            teacher_tokens = teacher_tokens.unsqueeze(1)
        if student_tokens is not None and student_tokens.dim() == 2:
            student_tokens = student_tokens.unsqueeze(1)

        cls_tok = self.vae_cls_embed.weight.unsqueeze(0).expand(B, 1, -1)
        if teacher_action_tokens is not None and teacher_action_tokens.dim() == 2:
            teacher_action_tokens = teacher_action_tokens.unsqueeze(1)
        tokens = [cls_tok, teacher_tokens]
        if teacher_action_tokens is not None:
            tokens.append(teacher_action_tokens)
        vae_in = torch.cat(tokens, dim=1)
        total_tokens = vae_in.shape[1]
        if total_tokens == self.vae_pos_enc.shape[1]:
            pos = self.vae_pos_enc
        else:
            pos = create_sinusoidal_pos_embedding(total_tokens, vae_in.shape[-1]).unsqueeze(0)
        pos = pos.to(device=vae_in.device, dtype=vae_in.dtype)

        vae_in = vae_in.transpose(0, 1)
        pos = pos.transpose(0, 1)
        vae_out = self.vae_encoder(vae_in, pos=pos)
        cls_out = vae_out[0]

        latent_params = self.vae_latent_out_proj(cls_out)
        mu = latent_params[:, : self.latent_dim]
        logvar = latent_params[:, self.latent_dim :]
        z = self.reparameterize(mu, logvar)

        if student_tokens is None:
            student_tokens = torch.zeros((B, 1, teacher_tokens.shape[-1]), device=cond.device, dtype=cond.dtype)
        student_cls_tok = self.student_cls_embed.weight.unsqueeze(0).expand(B, 1, -1)
        student_in = torch.cat([student_cls_tok, student_tokens], dim=1)
        student_total_tokens = student_in.shape[1]
        student_pos = create_sinusoidal_pos_embedding(student_total_tokens, student_in.shape[-1]).unsqueeze(0)
        student_pos = student_pos.to(device=student_in.device, dtype=student_in.dtype)
        student_in = student_in.transpose(0, 1)
        student_pos = student_pos.transpose(0, 1)
        student_out = self.student_encoder(student_in, pos=student_pos)
        student_cls_out = student_out[0]
        student_latent_params = self.student_latent_out_proj(student_cls_out)
        student_mu = student_latent_params[:, : self.latent_dim]
        student_logvar = student_latent_params[:, self.latent_dim :]
        z_student = self.reparameterize(student_mu, student_logvar)

        var_q = torch.exp(logvar)
        var_p = torch.exp(student_logvar)
        kl = 0.5 * (
            student_logvar
            - logvar
            + (var_q + (mu - student_mu).pow(2)) / (var_p + 1e-8)
            - 1.0
        )
        self.last_kl_z = kl.sum(dim=-1)

        z_token = self.latent_token_proj(z).unsqueeze(0)
        mem = torch.cat([z_token, teacher_tokens.transpose(0, 1)], dim=0)
        if mem.shape[0] == self.mem_pos_embed.num_embeddings:
            mem_pos = self.mem_pos_embed.weight.unsqueeze(1)
        else:
            mem_pos = create_sinusoidal_pos_embedding(mem.shape[0], mem.shape[-1]).unsqueeze(1)
        mem_pos = mem_pos.to(device=mem.device, dtype=mem.dtype)
        mem = self.mem_encoder(mem, pos=mem_pos)

        dec_in = torch.zeros((1, B, mem.shape[-1]), device=mem.device, dtype=mem.dtype)
        qpos = self.query_pos_embed.weight.unsqueeze(1)
        dec_out = self.decoder(dec_in, mem, qpos=qpos, mpos=mem_pos)
        feat = self.out_proj(dec_out[0])
        self.last_student_feat = None
        z_token_student = self.latent_token_proj(z_student).unsqueeze(0)
        mem_s = torch.cat([z_token_student, student_tokens.transpose(0, 1)], dim=0)
        mem_pos_s = (
            self.mem_pos_embed.weight[: mem_s.shape[0]].unsqueeze(1)
            if mem_s.shape[0] <= self.mem_pos_embed.num_embeddings
            else create_sinusoidal_pos_embedding(mem_s.shape[0], mem_s.shape[-1]).unsqueeze(1)
        )
        mem_pos_s = mem_pos_s.to(device=mem.device, dtype=mem.dtype)
        mem_s = self.mem_encoder(mem_s, pos=mem_pos_s)
        dec_out_s = self.decoder(dec_in, mem_s, qpos=qpos, mpos=mem_pos_s)
        self.last_student_feat = self.out_proj(dec_out_s[0])
        self.last_mu = mu
        self.last_logvar = logvar
        self.last_student_mu = student_mu
        self.last_student_logvar = student_logvar
        return feat

    def kld(self):
        if self.last_mu is None:
            return None
        mu, logvar = self.last_mu, self.last_logvar
        return (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1))
