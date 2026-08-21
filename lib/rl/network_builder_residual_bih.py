import math
import torch
import torch.nn as nn
from hydra.utils import instantiate
from rl_games.algos_torch.network_builder import A2CBuilder, NetworkBuilder
from .network_builder import DictObsNetwork, DictObsBuilder
from rl_games.algos_torch import model_builder
from rl_games.algos_torch.model_builder import NetworkBuilder as ModelNetworkBuilder
from lib.utils.torch_utils import recurse_freeze, freeze_batchnorm_stats
from lib.rl.models import BaseModelNetwork
from .network_builder_residual_sh import CVAEHead, MlpCVAEHead



class ResBiHDictObsNetwork(A2CBuilder.Network):
    def __init__(self, params, **kwargs):
        actions_num = kwargs.pop("actions_num")
        self.value_size = kwargs.pop("value_size", 1)
        self.num_seqs = kwargs.pop("num_seqs", 1)

        NetworkBuilder.BaseNetwork.__init__(self)
        self.load(params)
        self.actor_cnn = nn.Sequential()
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
            + (params["base_model"]["action_size"] + (3 if kwargs["use_pid_control"] else 0)) * 2,
            "units": self.units,
            "activation": self.activation,
            "norm_func_name": self.normalization,
            "dense_func": torch.nn.Linear,
            "d2rl": self.is_d2rl,
            "norm_only_first_layer": self.norm_only_first_layer,
        }
        self.actor_mlp = self._build_mlp(**mlp_args)
        if self.separate:
            raise NotImplementedError("separate not implemented")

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
            # nn.init.xavier_normal_(self.mu.weight, 0.0001)
            # nn.init.zeros_(self.mu.bias)
            if self.fixed_sigma:
                sigma_init(self.sigma)
            else:
                sigma_init(self.sigma.weight)

        # ! very important to init the base model after init residual network
        config = {
            "actions_num": actions_num // 2 + (3 if kwargs["use_pid_control"] else 0),
            "input_shape": None,
            "num_seqs": self.num_seqs,
            "value_size": self.value_size,
            "normalize_value": kwargs["normalize_value"],
            "normalize_input": kwargs["normalize_input"],
            "normalize_input_excluded_keys": kwargs["normalize_input_excluded_keys"],
        }

        builder = ModelNetworkBuilder()
        self.rh_base_net = builder.load(params["base_model"])
        self.rh_base_model = self.rh_base_net.build(params["name"], **config)
        self.loaded_checkpoint = True
        if params["base_model"]["rh_checkpoint"] is not None:
            rh_base_model_ckp = torch.load(params["base_model"]["rh_checkpoint"])
            self.rh_base_model.load_state_dict(
                {k.replace("a2c_network.", ""): v for k, v in rh_base_model_ckp["model"].items() if "a2c_network" in k}
            )
        else:
            from termcolor import cprint

            cprint("\nWARNING: The first-stage imitator model is not loaded, using random weights instead.", "red")
            cprint("WARNING: This may slow convergence. Consider pretraining the imitator model.\n", "red")
            self.loaded_checkpoint = False
        recurse_freeze(self.rh_base_model)
        freeze_batchnorm_stats(self.rh_base_model)
        self.rh_base_model.eval()

        builder = ModelNetworkBuilder()
        self.lh_base_net = builder.load(params["base_model"])
        self.lh_base_model = self.lh_base_net.build(params["name"], **config)
        if params["base_model"]["lh_checkpoint"] is not None:
            lh_base_model_ckp = torch.load(params["base_model"]["lh_checkpoint"])
            self.lh_base_model.load_state_dict(
                {k.replace("a2c_network.", ""): v for k, v in lh_base_model_ckp["model"].items() if "a2c_network" in k}
            )
        else:
            from termcolor import cprint

            cprint("\nWARNING: The first-stage imitator model is not loaded, using random weights instead.", "red")
            cprint("WARNING: This may slow convergence. Consider pretraining the imitator model.\n", "red")
            self.loaded_checkpoint = False
        recurse_freeze(self.lh_base_model)
        freeze_batchnorm_stats(self.lh_base_model)
        self.lh_base_model.eval()

    def train(self, mode: bool = True):
        self.training = mode
        for name, module in self.named_children():
            if name in ["base_model", "rh_base_model", "lh_base_model"]:
                module.train(False)  # always eval
            else:
                module.train(mode)
        return self

    def forward(self, obs_dict, rh_base_obs_dict, lh_base_obs_dict):
        obs = obs_dict["obs"]
        states = obs_dict.get("rnn_states", None)
        dones = obs_dict.get("dones", None)
        bptt_len = obs_dict.get("bptt_len", 0)

        obs = self.dict_feature_encoder(obs)

        if self.separate:
            raise NotImplementedError("separate not implemented")
        else:
            rh_base_mu, rh_base_logstd, rh_base_value, rh_base_states = self.rh_base_model(rh_base_obs_dict)
            lh_base_mu, lh_base_logstd, lh_base_value, lh_base_states = self.lh_base_model(lh_base_obs_dict)
            out = obs
            out = self.actor_cnn(out)
            out = out.flatten(1)

            rh_base_sigma = torch.exp(rh_base_logstd)
            rh_base_distr = torch.distributions.Normal(rh_base_mu, rh_base_sigma, validate_args=False)
            rh_base_action = rh_base_distr.sample()
            lh_base_sigma = torch.exp(lh_base_logstd)
            lh_base_distr = torch.distributions.Normal(lh_base_mu, lh_base_sigma, validate_args=False)
            lh_base_action = lh_base_distr.sample()

            if not self.loaded_checkpoint:
                rh_base_action = torch.zeros_like(rh_base_action)
                lh_base_action = torch.zeros_like(lh_base_action)

            out = torch.cat([out, rh_base_action, lh_base_action], dim=1)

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
                    torch.cat([rh_base_action, lh_base_action], dim=1),
                )


class ResBiHDictObsBuilder(A2CBuilder):
    def build(self, name, **kwargs):
        net = ResBiHDictObsNetwork(self.params, **kwargs)
        return net

class ResBiHDictObsBuilderCVAE(A2CBuilder):
    def build(self, name, **kwargs):
        net = ResBiHDictObsNetworkCVAE(self.params, **kwargs)
        import sys
        mod = sys.modules.get(net.__class__.__module__, None)
        _file = getattr(mod, "__file__", "?") if mod else "?"
        print(
            "[DEBUG] BiH-CVAE network built: class=%s module=%s file=%s"
            % (net.__class__.__name__, net.__class__.__module__, _file),
            flush=True,
        )
        return net


class ResBiHDictObsNetworkCVAE(ResBiHDictObsNetwork):
    def __init__(self, params, **kwargs):
        super().__init__(params, **kwargs)

        out_dim = self.mu.in_features
        base_cond_dim = self.actor_mlp[0].in_features  # 原本 out = [dict_feat, rh_base_action, lh_base_action]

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

        # ---- NEW: image encoder config ----
        self.use_images = bool(cvae_cfg.get("use_images", True))
        self.img_emb_dim = int(cvae_cfg.get("img_emb_dim", 512))
        self.vision_debug_zero_emb = bool(cvae_cfg.get("vision_debug_zero_emb", False))
        self._vision_stats_printed = set()

        if self.use_images:
            self.img_encoder = nn.Sequential(
                nn.Conv2d(3, 32, 5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv2d(32, 64, 5, stride=2, padding=2),
                nn.ReLU(),
                nn.Conv2d(64, 128, 5, stride=2, padding=2),
                nn.ReLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Linear(128, self.img_emb_dim),
                nn.ReLU(),
            )
        else:
            self.img_encoder = None

        cond_dim = base_cond_dim + (self.img_emb_dim if self.use_images else 0)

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
        self._img_token_proj = nn.Linear(self.img_emb_dim, dim_model) if self.use_images else None

        base_action_dim = params["base_model"]["action_size"] + (3 if kwargs["use_pid_control"] else 0)
        self._rh_base_action_proj = nn.Linear(base_action_dim, dim_model)
        self._lh_base_action_proj = nn.Linear(base_action_dim, dim_model)
        self._teacher_action_proj = nn.Linear(self.mu.out_features, dim_model)

        print(
            "[DEBUG] BiH replaced actor_mlp with CVAEHead:",
            "base_cond_dim=", base_cond_dim,
            "img_emb_dim=", self.img_emb_dim,
            "cond_dim=", cond_dim,
            "out_dim=", out_dim,
            "z=", latent_dim,
            "transformer=True",
            flush=True,
        )

    def _check_finite(self, x, name):
        if x is None:
            return
        if not torch.isfinite(x).all():
            raise RuntimeError(f"Non-finite tensor in {name}: shape={tuple(x.shape)}")

    def _print_stats_once(self, x, name):
        if x is None or name in self._vision_stats_printed:
            return
        with torch.no_grad():
            abs_max = float(x.abs().max().detach().cpu())
            mean_norm = float(x.reshape(x.shape[0], -1).norm(dim=-1).mean().detach().cpu()) if x.dim() >= 2 else float(x.abs().mean().detach().cpu())
        print(f"[VISION][{name}] shape={tuple(x.shape)} abs_max={abs_max:.6f} mean_norm={mean_norm:.6f}", flush=True)
        self._vision_stats_printed.add(name)

    def _zero_image_token(self, batch_size, device, dtype):
        return torch.zeros((batch_size, self._img_token_proj.out_features), device=device, dtype=dtype)

    def _build_cond_tokens(self, obs, rh_base_action, lh_base_action, img_emb=None):
        B = rh_base_action.shape[0]
        device = rh_base_action.device
        dtype = rh_base_action.dtype
        tokens = []

        if self._token_keys:
            obs_grouped = self.dict_feature_encoder._group_obs(obs)
            for k in self._token_keys:
                if k not in obs_grouped:
                    tokens.append(torch.zeros((B, self._rh_base_action_proj.out_features), device=device, dtype=dtype))
                    continue
                feat = self.dict_feature_encoder._extractors[k](obs_grouped[k])
                feat = feat.to(device=device, dtype=dtype)
                tokens.append(self._token_projs[k](feat))

        if self.use_images:
            if img_emb is None:
                img_emb = torch.zeros((B, self._img_token_proj.in_features), device=device, dtype=dtype)
            else:
                img_emb = img_emb.to(device=device, dtype=dtype)
            if self.vision_debug_zero_emb:
                img_token = self._zero_image_token(B, device, dtype)
            else:
                img_token = self._img_token_proj(img_emb)
            self._check_finite(img_token, "teacher_image_token")
            tokens.append(img_token)

        tokens.append(self._rh_base_action_proj(rh_base_action))
        tokens.append(self._lh_base_action_proj(lh_base_action))
        teacher_tokens = torch.stack(tokens, dim=1)
        self._check_finite(teacher_tokens, "teacher_tokens")
        return teacher_tokens

    def _build_student_tokens(self, img_emb, batch_size, device, dtype):
        if self.use_images:
            if img_emb is None:
                img_emb = torch.zeros((batch_size, self._img_token_proj.in_features), device=device, dtype=dtype)
            else:
                img_emb = img_emb.to(device=device, dtype=dtype)
            if self.vision_debug_zero_emb:
                student_tokens = self._zero_image_token(batch_size, device, dtype).unsqueeze(1)
            else:
                student_tokens = self._img_token_proj(img_emb).unsqueeze(1)
            self._check_finite(student_tokens, "student_tokens")
            return student_tokens
        return torch.zeros((batch_size, 1, self._rh_base_action_proj.out_features), device=device, dtype=dtype)
    def forward(self, obs_dict, rh_base_obs_dict, lh_base_obs_dict):
        obs = obs_dict["obs"]  # dict of tensors: proprioception, privileged, target, optionally images
        states = obs_dict.get("rnn_states", None)
        if not getattr(self, "_forward_debug_printed", False):
            print(
                "[DEBUG] BiH-CVAE forward: obs_dict.keys=%s obs.keys=%s"
                % (list(obs_dict.keys()), list(obs.keys()) if isinstance(obs, dict) else type(obs).__name__),
                flush=True,
            )
            self._forward_debug_printed = True
        obs_feat = self.dict_feature_encoder(obs)

        rh_base_mu, rh_base_logstd, _, _ = self.rh_base_model(rh_base_obs_dict)
        lh_base_mu, lh_base_logstd, _, _ = self.lh_base_model(lh_base_obs_dict)
        self._check_finite(rh_base_mu, "rh_base_mu")
        self._check_finite(rh_base_logstd, "rh_base_logstd_raw")
        self._check_finite(lh_base_mu, "lh_base_mu")
        self._check_finite(lh_base_logstd, "lh_base_logstd_raw")
        rh_base_logstd = torch.nan_to_num(rh_base_logstd, nan=-1.0, posinf=2.0, neginf=-20.0)
        rh_base_logstd = torch.clamp(rh_base_logstd, min=-20.0, max=2.0)
        lh_base_logstd = torch.nan_to_num(lh_base_logstd, nan=-1.0, posinf=2.0, neginf=-20.0)
        lh_base_logstd = torch.clamp(lh_base_logstd, min=-20.0, max=2.0)

        out = obs_feat
        out = self.actor_cnn(out)
        out = out.flatten(1)

        rh_base_sigma = torch.exp(rh_base_logstd)
        lh_base_sigma = torch.exp(lh_base_logstd)
        rh_base_sigma = torch.nan_to_num(rh_base_sigma, nan=1.0, posinf=7.389056, neginf=1e-6)
        rh_base_sigma = torch.clamp(rh_base_sigma, min=1e-6)
        lh_base_sigma = torch.nan_to_num(lh_base_sigma, nan=1.0, posinf=7.389056, neginf=1e-6)
        lh_base_sigma = torch.clamp(lh_base_sigma, min=1e-6)
        self._check_finite(rh_base_sigma, "rh_base_sigma")
        self._check_finite(lh_base_sigma, "lh_base_sigma")
        rh_base_action = torch.distributions.Normal(rh_base_mu, rh_base_sigma, validate_args=False).sample()
        lh_base_action = torch.distributions.Normal(lh_base_mu, lh_base_sigma, validate_args=False).sample()

        if not self.loaded_checkpoint:
            rh_base_action = torch.zeros_like(rh_base_action)
            lh_base_action = torch.zeros_like(lh_base_action)

        # cond (原来 actor_mlp 的输入)
        cond = torch.cat([out, rh_base_action, lh_base_action], dim=1)

        # ---- NEW: image -> embedding -> concat to cond ----
        img_emb = None
        if self.use_images:
            if isinstance(obs, dict) and ("images_emb" in obs):
                img_emb = obs["images_emb"]
            elif "images_emb" in obs_dict:
                img_emb = obs_dict["images_emb"]

            if img_emb is not None:
                self._check_finite(img_emb, "images_emb")
                img_emb = img_emb.to(device=cond.device, dtype=cond.dtype)
                if img_emb.shape[-1] != self.img_emb_dim:
                    raise RuntimeError(
                        f"Unexpected images_emb dim in residual BiH CVAE: got {tuple(img_emb.shape)}, expected last dim {self.img_emb_dim}"
                    )
                if self.vision_debug_zero_emb:
                    if "vision_debug_zero_emb" not in self._vision_stats_printed:
                        print("[VISION] vision_debug_zero_emb=True, replacing img_emb with zeros before fusion", flush=True)
                        self._vision_stats_printed.add("vision_debug_zero_emb")
                    img_emb = torch.zeros_like(img_emb)
                if not hasattr(self, "_printed_img_shape"):
                    print("[DEBUG] got images_emb", tuple(img_emb.shape), flush=True)
                    self._printed_img_shape = True
                self._print_stats_once(img_emb, "img_emb")
            else:
                img = None
                # images 可能在 obs_dict 顶层，也可能在 obs_dict["obs"] 里
                if isinstance(obs, dict) and ("images" in obs):
                    img = obs["images"]
                elif "images" in obs_dict:
                    img = obs_dict["images"]

                if img is None:
                    if not hasattr(self, "_printed_no_img"):
                        print("[DEBUG] NO images. obs_dict keys:", list(obs_dict.keys()), flush=True)
                        if isinstance(obs, dict):
                            print("[DEBUG] obs keys:", list(obs.keys()), flush=True)
                        self._printed_no_img = True
                    img_emb = torch.zeros((cond.shape[0], self.img_emb_dim), device=cond.device, dtype=cond.dtype)
                else:
                    # 支持 (B, n_cam, n_t, 3, H, W) 或 (B, n_view, 3, H, W)
                    if img.dim() == 6:
                        B, n_cam, n_t, C, H, W = img.shape
                        img = img.reshape(B, n_cam * n_t, C, H, W)
                    elif img.dim() == 5:
                        B, n_view, C, H, W = img.shape
                    else:
                        raise RuntimeError(f"Unexpected images shape: {tuple(img.shape)}")

                    B, n_view, C, H, W = img.shape
                    img = img.reshape(B * n_view, C, H, W).float()  # conv 需要 float
                    self._check_finite(img, "images")
                    emb = self.img_encoder(img)                     # (B*n_view, E)
                    self._check_finite(emb, "img_encoder_emb")
                    img_emb = emb.reshape(B, n_view, -1).mean(1)    # (B, E)  简单 view pooling
                    if self.vision_debug_zero_emb:
                        if "vision_debug_zero_emb" not in self._vision_stats_printed:
                            print("[VISION] vision_debug_zero_emb=True, replacing img_emb with zeros before fusion", flush=True)
                            self._vision_stats_printed.add("vision_debug_zero_emb")
                        img_emb = torch.zeros_like(img_emb)

                    if not hasattr(self, "_printed_img_shape"):
                        print("[DEBUG] got images", tuple(img.shape), "img_emb", tuple(img_emb.shape), flush=True)
                        self._printed_img_shape = True
                    self._print_stats_once(img_emb, "img_emb")

            cond = torch.cat([cond, img_emb], dim=1)
            self._check_finite(cond, "cond_after_image_concat")
            self._print_stats_once(cond, "cond_after_image_concat")

        # semantic tokens for CVAEHead
        teacher_tokens = self._build_cond_tokens(obs, rh_base_action, lh_base_action, img_emb=img_emb)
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
        self._check_finite(feat, "actor_mlp_feat")
        self._print_stats_once(feat, "actor_mlp_feat")

        value = self.value_act(self.value(feat))

        if self.is_continuous:
            mu = self.mu_act(self.mu(feat))
            self._check_finite(mu, "policy_mu")
            if self.fixed_sigma:
                logstd = self.sigma_act(self.sigma)
            else:
                logstd = self.sigma_act(self.sigma(feat))
            self._check_finite(logstd, "policy_logstd_raw")
            logstd = torch.nan_to_num(logstd, nan=-1.0, posinf=2.0, neginf=-20.0)
            logstd = torch.clamp(logstd, min=-20.0, max=2.0)
            self.last_student_mu = None
            self.last_student_sigma = None
            kl_z = getattr(self.actor_mlp, "last_kl_z", None)
            self.last_kl_ts = torch.nan_to_num(kl_z) if kl_z is not None else None
            return (
                torch.nan_to_num(mu),
                logstd,
                torch.nan_to_num(value),
                states,
                torch.cat([rh_base_action, lh_base_action], dim=1),
            )

        raise NotImplementedError("Only continuous action supported here.")
