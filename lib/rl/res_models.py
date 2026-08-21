import numpy as np
import torch.nn as nn
import torch
from copy import deepcopy
from gym import spaces
import rl_games.common.divergence as divergence
from rl_games.common.extensions.distributions import CategoricalMasked
from lib.utils.torch_utils import recurse_freeze, freeze_batchnorm_stats
from lib.rl.moving_avg import RunningMeanStd, RunningMeanStdObs
from .models import BaseModel, BaseModelNetwork
from .network_builder_bih_cvae import (
    SharedCore,
    PriorHead,
    ExtrasResidualHead,
    FactorizedPriorHead,
    FactorizedExtrasResidualHead,
    FactorizedDeployableLatentAdapterHead,
    MLP_value,
    LATENT_ENCODER,
    combine_prior_residual_posterior,
)

CVAE_STAGE = "teacher_deploy"  # "teacher", "teacher_deploy", "student", "student_zero_res", "student_only", legacy RH aliases

BASELINE_ISOLATED = True
BIMANUAL_LATENT_DIMS = (16, 8, 8)

# Shared decoder:
# - MLPDecoder using pooled tokens (+z) (faster, often more stable).

class ModelA2CContinuousLogStdResRH(BaseModel):
    def __init__(self, network):
        BaseModel.__init__(self, "a2c")
        self.network_builder = network
        self.cvae_stage = CVAE_STAGE
        print("[DEBUG] Using Network class:", self.__class__)


    class Network(BaseModelNetwork):
        def __init__(self, a2c_network, **kwargs):
            BaseModelNetwork.__init__(self, **kwargs)
            self.a2c_network = a2c_network
            action_dim = None
            mu_layer = getattr(a2c_network, "mu", None)
            if mu_layer is not None and hasattr(mu_layer, "out_features"):
                action_dim = int(mu_layer.out_features)
            elif mu_layer is not None and hasattr(mu_layer, "weight"):
                action_dim = int(mu_layer.weight.shape[0])
            obs_shape = kwargs.get("obs_shape")
            priv_dim = None
            target_dim = None
            if obs_shape is not None:
                if hasattr(obs_shape, "spaces"):
                    priv_space = obs_shape.spaces.get("privileged", None)
                    target_space = obs_shape.spaces.get("target", None)
                    if priv_space is not None and hasattr(priv_space, "shape"):
                        priv_dim = int(priv_space.shape[0])
                    if target_space is not None and hasattr(target_space, "shape"):
                        target_dim = int(target_space.shape[0])
                elif isinstance(obs_shape, dict):
                    priv_space = obs_shape.get("privileged", None)
                    target_space = obs_shape.get("target", None)
                    if priv_space is not None:
                        if hasattr(priv_space, "shape"):
                            priv_dim = int(priv_space.shape[0])
                        elif isinstance(priv_space, (tuple, list)) and len(priv_space) > 0:
                            priv_dim = int(priv_space[0])
                    if target_space is not None:
                        if hasattr(target_space, "shape"):
                            target_dim = int(target_space.shape[0])
                        elif isinstance(target_space, (tuple, list)) and len(target_space) > 0:
                            target_dim = int(target_space[0])
            if action_dim is None:
                action_dim = 56
            if priv_dim is None:
                priv_dim = 118
            if target_dim is None:
                target_dim = 900

            latent_dim = 32
            # Teacher encoder1/tokenizer + decoder1 (shared core for teacher PPO path).
            self.shared_core = SharedCore(
                action_dim=action_dim,
                latent_dim=latent_dim,
                backbone=LATENT_ENCODER(action_dim=action_dim),
            )
            self.encoder1_prior = PriorHead(latent_dim=latent_dim, d_model=self.shared_core.d_model)
            self.extras_posterior = ExtrasResidualHead(
                priv_dim=priv_dim,
                target_dim=target_dim,
                latent_dim=latent_dim,
            )

            self.teacher_value_head = MLP_value(priv_dim=priv_dim, latent_dim=self.shared_core.d_model)
            self.teacher_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)

            # Student stage finetunes its own decoder/value/logstd, initialized from teacher decoder on demand.
            self.student_decoder = deepcopy(self.shared_core.decoder)
            self.student_value_head = MLP_value(priv_dim=priv_dim, latent_dim=self.shared_core.d_model)
            self.student_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)
            self._student_decoder_bootstrapped = False

            # Strict no-z control: teacher-initialized tokenizer stays frozen, while a separate decoder/value/logstd
            # is finetuned with an explicit zero latent.
            self.strict_decoder = deepcopy(self.shared_core.decoder)
            self.strict_value_head = MLP_value(priv_dim=priv_dim, latent_dim=self.shared_core.d_model)
            self.strict_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)
            self._strict_decoder_bootstrapped = False

            # Clean student-only baseline with isolated encoder/decoder modules.
            self.baseline_core = None
            if BASELINE_ISOLATED:
                self.baseline_core = SharedCore(
                    action_dim=action_dim,
                    latent_dim=latent_dim,
                    backbone=LATENT_ENCODER(action_dim=action_dim),
                )
            self.baseline_value_head = MLP_value(
                priv_dim=priv_dim,
                latent_dim=(self.baseline_core.d_model if self.baseline_core is not None else self.shared_core.d_model),
            )
            self.baseline_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)

            # Lazy frozen teacher policy copy used only during student-stage action distillation.
            self.teacher_core_copy = None
            self.teacher_prior_copy = None
            self.teacher_extras_copy = None
            self.teacher_logstd_copy = None
            self._teacher_policy_copy_ready = False
            self.cvae_stage = CVAE_STAGE
            self._apply_cvae_stage()

            self.base_model_obs_shape = kwargs["base_model_obs_shape"]
            base_model_kwargs = deepcopy(kwargs)
            base_model_kwargs["obs_shape"] = spaces.Dict(
                {
                    k: spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(v,),
                    )
                    for k, v in self.base_model_obs_shape.items()
                }
            )
            self.base_model = BaseModelNetwork(**base_model_kwargs)
            if kwargs["rh_base_model_checkpoint"] is not None:
                base_model_ckp = torch.load(kwargs["rh_base_model_checkpoint"])
                self.base_model.load_state_dict(
                    {k: v for k, v in base_model_ckp["model"].items() if "a2c_network" not in k}
                )
            else:
                from termcolor import cprint

                cprint("\nWARNING: The first-stage imitator model is not loaded, using random weights instead.", "red")
                cprint("WARNING: This may slow convergence. Consider pretraining the imitator model.\n", "red")
            recurse_freeze(self.base_model)
            freeze_batchnorm_stats(self.base_model)
            self.base_model.eval()

        @staticmethod
        def _set_requires_grad(module: nn.Module, flag: bool) -> None:
            for param in module.parameters():
                param.requires_grad = flag

        @staticmethod
        def _set_param_requires_grad(param: torch.nn.Parameter, flag: bool) -> None:
            if param is not None:
                param.requires_grad = flag

        @staticmethod
        def _value_from_mem(mem: torch.Tensor, priv: torch.Tensor, value_head: nn.Module) -> torch.Tensor:
            if mem.dim() == 3 and mem.shape[1] > 1:
                value_feat = mem[:, 1, :]
            elif mem.dim() == 3:
                value_feat = mem.mean(dim=1)
            else:
                value_feat = mem
            return value_head(torch.cat([value_feat, priv], dim=-1))

        def _bootstrap_student_decoder_from_teacher(self, force: bool = False) -> None:
            if self._student_decoder_bootstrapped and not force:
                return
            self.student_decoder.load_state_dict(deepcopy(self.shared_core.decoder.state_dict()))
            self.student_value_head.load_state_dict(deepcopy(self.teacher_value_head.state_dict()))
            with torch.no_grad():
                self.student_logstd.copy_(self.teacher_logstd)
            self._student_decoder_bootstrapped = True

        def _bootstrap_strict_decoder_from_teacher(self, force: bool = False) -> None:
            if self._strict_decoder_bootstrapped and not force:
                return
            self.strict_decoder.load_state_dict(deepcopy(self.shared_core.decoder.state_dict()))
            self.strict_value_head.load_state_dict(deepcopy(self.teacher_value_head.state_dict()))
            with torch.no_grad():
                self.strict_logstd.copy_(self.teacher_logstd)
            self._strict_decoder_bootstrapped = True

        def _invalidate_teacher_policy_copy(self) -> None:
            self.teacher_core_copy = None
            self.teacher_prior_copy = None
            self.teacher_extras_copy = None
            self.teacher_logstd_copy = None
            self._teacher_policy_copy_ready = False

        def _ensure_teacher_policy_copy(self) -> None:
            if self._teacher_policy_copy_ready:
                return
            self.teacher_core_copy = deepcopy(self.shared_core)
            self.teacher_prior_copy = deepcopy(self.encoder1_prior)
            self.teacher_extras_copy = deepcopy(self.extras_posterior)
            self.teacher_logstd_copy = self.teacher_logstd.detach().clone()
            self.teacher_core_copy.eval()
            self.teacher_prior_copy.eval()
            self.teacher_extras_copy.eval()
            self._set_requires_grad(self.teacher_core_copy, False)
            self._set_requires_grad(self.teacher_prior_copy, False)
            self._set_requires_grad(self.teacher_extras_copy, False)
            self._teacher_policy_copy_ready = True

        def _apply_cvae_stage(self) -> None:
            stage = getattr(self, "cvae_stage", "student_only")
            if stage == "teacher":
                self.shared_core.train(True)
                self._set_requires_grad(self.shared_core, True)
                self.encoder1_prior.train(True)
                self._set_requires_grad(self.encoder1_prior, True)
                self.extras_posterior.train(True)
                self._set_requires_grad(self.extras_posterior, True)
                self.teacher_value_head.train(True)
                self._set_requires_grad(self.teacher_value_head, True)
                self._set_param_requires_grad(self.teacher_logstd, True)

                self.student_decoder.train(False)
                self._set_requires_grad(self.student_decoder, False)
                self.student_value_head.train(False)
                self._set_requires_grad(self.student_value_head, False)
                self._set_param_requires_grad(self.student_logstd, False)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(False)
                    self._set_requires_grad(self.baseline_core, False)
                self.baseline_value_head.train(False)
                self._set_requires_grad(self.baseline_value_head, False)
                self._set_param_requires_grad(self.baseline_logstd, False)

                self._invalidate_teacher_policy_copy()
            elif stage == "student":
                self.shared_core.train(False)
                self._set_requires_grad(self.shared_core, False)
                self.encoder1_prior.train(False)
                self._set_requires_grad(self.encoder1_prior, False)
                self.extras_posterior.train(False)
                self._set_requires_grad(self.extras_posterior, False)
                self.teacher_value_head.train(False)
                self._set_requires_grad(self.teacher_value_head, False)
                self._set_param_requires_grad(self.teacher_logstd, False)

                self._bootstrap_student_decoder_from_teacher()
                self.student_decoder.train(True)
                self._set_requires_grad(self.student_decoder, True)
                self.student_value_head.train(True)
                self._set_requires_grad(self.student_value_head, True)
                self._set_param_requires_grad(self.student_logstd, True)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(False)
                    self._set_requires_grad(self.baseline_core, False)
                self.baseline_value_head.train(False)
                self._set_requires_grad(self.baseline_value_head, False)
                self._set_param_requires_grad(self.baseline_logstd, False)

                self._ensure_teacher_policy_copy()
            elif stage == "student_only":
                self.shared_core.train(False)
                self._set_requires_grad(self.shared_core, False)
                self.encoder1_prior.train(False)
                self._set_requires_grad(self.encoder1_prior, False)
                self.extras_posterior.train(False)
                self._set_requires_grad(self.extras_posterior, False)
                self.teacher_value_head.train(False)
                self._set_requires_grad(self.teacher_value_head, False)
                self._set_param_requires_grad(self.teacher_logstd, False)

                self.student_decoder.train(False)
                self._set_requires_grad(self.student_decoder, False)
                self.student_value_head.train(False)
                self._set_requires_grad(self.student_value_head, False)
                self._set_param_requires_grad(self.student_logstd, False)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(True)
                    self._set_requires_grad(self.baseline_core, True)
                self.baseline_value_head.train(True)
                self._set_requires_grad(self.baseline_value_head, True)
                self._set_param_requires_grad(self.baseline_logstd, True)

                self._invalidate_teacher_policy_copy()
            elif stage == "student_only_strict_distill":
                self.shared_core.train(False)
                self._set_requires_grad(self.shared_core, False)
                self.encoder1_prior.train(False)
                self._set_requires_grad(self.encoder1_prior, False)
                self.extras_posterior.train(False)
                self._set_requires_grad(self.extras_posterior, False)
                self.teacher_value_head.train(False)
                self._set_requires_grad(self.teacher_value_head, False)
                self._set_param_requires_grad(self.teacher_logstd, False)

                self.student_decoder.train(False)
                self._set_requires_grad(self.student_decoder, False)
                self.student_value_head.train(False)
                self._set_requires_grad(self.student_value_head, False)
                self._set_param_requires_grad(self.student_logstd, False)

                self._bootstrap_strict_decoder_from_teacher()
                self.strict_decoder.train(True)
                self._set_requires_grad(self.strict_decoder, True)
                self.strict_value_head.train(True)
                self._set_requires_grad(self.strict_value_head, True)
                self._set_param_requires_grad(self.strict_logstd, True)

                if self.baseline_core is not None:
                    self.baseline_core.train(False)
                    self._set_requires_grad(self.baseline_core, False)
                self.baseline_value_head.train(False)
                self._set_requires_grad(self.baseline_value_head, False)
                self._set_param_requires_grad(self.baseline_logstd, False)

                self._ensure_teacher_policy_copy()
            elif stage == "student_prior_only_distill":
                self.shared_core.train(False)
                self._set_requires_grad(self.shared_core, False)
                self.encoder1_prior.train(False)
                self._set_requires_grad(self.encoder1_prior, False)
                self.extras_posterior.train(False)
                self._set_requires_grad(self.extras_posterior, False)
                self.teacher_value_head.train(False)
                self._set_requires_grad(self.teacher_value_head, False)
                self._set_param_requires_grad(self.teacher_logstd, False)

                self._bootstrap_student_decoder_from_teacher()
                self.student_decoder.train(True)
                self._set_requires_grad(self.student_decoder, True)
                self.student_value_head.train(True)
                self._set_requires_grad(self.student_value_head, True)
                self._set_param_requires_grad(self.student_logstd, True)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(False)
                    self._set_requires_grad(self.baseline_core, False)
                self.baseline_value_head.train(False)
                self._set_requires_grad(self.baseline_value_head, False)
                self._set_param_requires_grad(self.baseline_logstd, False)

                self._ensure_teacher_policy_copy()
            else:
                print(f"[WARN] Unknown CVAE stage '{stage}', defaulting to student_only.", flush=True)
                self.cvae_stage = "student_only"
                self._apply_cvae_stage()

        def train(self, mode: bool = True):
            self.training = mode
            for name, module in self.named_children():
                if name in ["base_model"]:
                    module.train(False)  # always eval
                else:
                    module.train(mode)
            self._apply_cvae_stage()
            return self

        def is_rnn(self):
            return self.a2c_network.is_rnn()

        def get_value_layer(self):
            return self.a2c_network.get_value_layer()

        def get_default_rnn_state(self):
            return self.a2c_network.get_default_rnn_state()

        def load_state_dict(self, state_dict, strict=True):
            if "model" in state_dict and isinstance(state_dict["model"], dict):
                state_dict = state_dict["model"]
            model_sd = super().state_dict()
            filtered = {}
            dropped = []
            for k, v in state_dict.items():
                if k not in model_sd:
                    dropped.append(k)
                    continue
                try:
                    v_shape = v.shape if hasattr(v, "shape") else None
                    ms_shape = model_sd[k].shape if hasattr(model_sd[k], "shape") else None
                except RuntimeError:
                    # Uninitialized parameter/buffer: skip shape check and drop.
                    dropped.append(k)
                    continue
                if v_shape is not None and ms_shape is not None and v_shape == ms_shape:
                    filtered[k] = v
                else:
                    dropped.append(k)
            missing, unexpected = super().load_state_dict(filtered, strict=False)
            has_student_decoder_weights = any(
                k.startswith("student_decoder.")
                or k.startswith("student_value_head.")
                or k == "student_logstd"
                for k in filtered.keys()
            )
            has_strict_decoder_weights = any(
                k.startswith("strict_decoder.")
                or k.startswith("strict_value_head.")
                or k == "strict_logstd"
                for k in filtered.keys()
            )
            self._student_decoder_bootstrapped = has_student_decoder_weights
            self._strict_decoder_bootstrapped = has_strict_decoder_weights
            self._invalidate_teacher_policy_copy()
            return missing, unexpected


        def forward(self, input_dict):
            is_train = input_dict.get("is_train", True)
            prev_actions = input_dict.get("prev_actions", None)
            base_model_obs = {
                k: deepcopy(v[:, : self.base_model_obs_shape[k]])
                for k, v in input_dict["obs"].items()
                if k in self.base_model_obs_shape
            }
            # breakpoint()
            base_model_obs = self.base_model.norm_obs(base_model_obs)
            input_dict["obs"] = self.norm_obs(input_dict["obs"])
            obs_all = input_dict["obs"]
            obs_teacher = obs_all
            stage = getattr(self, "cvae_stage", "student_only")
            states = None
            base_action = None

            if stage == "teacher":
                tokens_p, mask_p, policy_tok_p = self.shared_core.encode_part(obs_teacher)
                mu_p, logvar_p, z_pri = self.encoder1_prior(policy_tok_p, return_dist=True)
                mu_r, logvar_r, z_res = self.extras_posterior(obs_teacher, return_dist=True)
                z_total = z_pri + z_res
                mu_post, logvar_post = combine_prior_residual_posterior(mu_p, logvar_p, mu_r, logvar_r)

                actions1, mem1 = self.shared_core.decoder(tokens_p, z_total, token_mask=mask_p)
                mu = actions1[:, 0, :] if actions1.dim() == 3 else actions1
                logstd = self.teacher_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem1, priv, self.teacher_value_head)

                teacher_z_prior_mu, teacher_z_prior_logvar = mu_p, logvar_p
                teacher_z_post_mu, teacher_z_post_logvar = mu_post, logvar_post

            elif stage == "student":
                if not self._student_decoder_bootstrapped:
                    self._bootstrap_student_decoder_from_teacher()
                self._ensure_teacher_policy_copy()

                with torch.no_grad():
                    tokens_p, mask_p, policy_tok_p = self.shared_core.encode_part(obs_teacher)
                    _, _, z4 = self.encoder1_prior(policy_tok_p, return_dist=True)
                    _, _, z3 = self.extras_posterior(obs_teacher, return_dist=True)
                    z_total = z3 + z4

                actions_hat, mem_hat = self.student_decoder(tokens_p, z_total, token_mask=mask_p)
                mu = actions_hat[:, 0, :] if actions_hat.dim() == 3 else actions_hat
                logstd = self.student_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem_hat, priv, self.student_value_head)

                with torch.no_grad():
                    t_tokens_p, t_mask_p, t_policy_tok_p = self.teacher_core_copy.encode_part(obs_teacher)
                    _, _, t_z4 = self.teacher_prior_copy(t_policy_tok_p, return_dist=True)
                    _, _, t_z3 = self.teacher_extras_copy(obs_teacher, return_dist=True)
                    t_z_total = t_z3 + t_z4
                    t_actions, _ = self.teacher_core_copy.decoder(t_tokens_p, t_z_total, token_mask=t_mask_p)
                    t_mu_act = t_actions[:, 0, :] if t_actions.dim() == 3 else t_actions
                    t_logstd = self.teacher_logstd_copy
                    if t_logstd.dim() == 1:
                        t_logstd = t_logstd.unsqueeze(0).expand_as(t_mu_act)

                teacher_mus = t_mu_act
                teacher_logstd = t_logstd

            elif stage == "student_only":
                baseline_core = self.baseline_core if self.baseline_core is not None else self.shared_core
                tokens_p, mask_p, _ = baseline_core.encode_part(obs_teacher)
                actions0, mem0 = baseline_core.decoder(tokens_p, None, token_mask=mask_p)
                mu = actions0[:, 0, :] if actions0.dim() == 3 else actions0
                logstd = self.baseline_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem0, priv, self.baseline_value_head)

            elif stage == "student_only_strict_distill":
                if not self._strict_decoder_bootstrapped:
                    self._bootstrap_strict_decoder_from_teacher()
                self._ensure_teacher_policy_copy()
                with torch.no_grad():
                    tokens_p, mask_p, _ = self.shared_core.encode_part(obs_teacher)
                z_zero = torch.zeros(
                    (tokens_p.shape[0], self.shared_core.latent_dim),
                    device=tokens_p.device,
                    dtype=tokens_p.dtype,
                )
                actions0, mem0 = self.strict_decoder(tokens_p, z_zero, token_mask=mask_p)
                mu = actions0[:, 0, :] if actions0.dim() == 3 else actions0
                logstd = self.strict_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem0, priv, self.strict_value_head)

                with torch.no_grad():
                    t_tokens_p, t_mask_p, t_policy_tok_p = self.teacher_core_copy.encode_part(obs_teacher)
                    _, _, t_z4 = self.teacher_prior_copy(t_policy_tok_p, return_dist=True)
                    _, _, t_z3 = self.teacher_extras_copy(obs_teacher, return_dist=True)
                    t_z_total = t_z3 + t_z4
                    t_actions, _ = self.teacher_core_copy.decoder(t_tokens_p, t_z_total, token_mask=t_mask_p)
                    t_mu_act = t_actions[:, 0, :] if t_actions.dim() == 3 else t_actions
                    t_logstd = self.teacher_logstd_copy
                    if t_logstd.dim() == 1:
                        t_logstd = t_logstd.unsqueeze(0).expand_as(t_mu_act)

                teacher_mus = t_mu_act
                teacher_logstd = t_logstd

            elif stage == "student_prior_only_distill":
                if not self._student_decoder_bootstrapped:
                    self._bootstrap_student_decoder_from_teacher()
                self._ensure_teacher_policy_copy()

                with torch.no_grad():
                    tokens_p, mask_p, policy_tok_p = self.shared_core.encode_part(obs_teacher)
                    _, _, z4 = self.encoder1_prior(policy_tok_p, return_dist=True)
                    _, _, z3 = self.extras_posterior(obs_teacher, return_dist=True)
                    z3_zero = torch.zeros_like(z3)
                    z_total = z4 + z3_zero

                actions_hat, mem_hat = self.student_decoder(tokens_p, z_total, token_mask=mask_p)
                mu = actions_hat[:, 0, :] if actions_hat.dim() == 3 else actions_hat
                logstd = self.student_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem_hat, priv, self.student_value_head)

                with torch.no_grad():
                    t_tokens_p, t_mask_p, t_policy_tok_p = self.teacher_core_copy.encode_part(obs_teacher)
                    _, _, t_z4 = self.teacher_prior_copy(t_policy_tok_p, return_dist=True)
                    _, _, t_z3 = self.teacher_extras_copy(obs_teacher, return_dist=True)
                    t_z_total = t_z3 + t_z4
                    t_actions, _ = self.teacher_core_copy.decoder(t_tokens_p, t_z_total, token_mask=t_mask_p)
                    t_mu_act = t_actions[:, 0, :] if t_actions.dim() == 3 else t_actions
                    t_logstd = self.teacher_logstd_copy
                    if t_logstd.dim() == 1:
                        t_logstd = t_logstd.unsqueeze(0).expand_as(t_mu_act)

                teacher_mus = t_mu_act
                teacher_logstd = t_logstd

            else:
                raise RuntimeError(f"Unknown CVAE stage: {stage}")

            sigma = torch.exp(logstd)
            sigma_invalid = (not torch.isfinite(sigma).all().item()) or (sigma < 0).any().item()
            if sigma_invalid and stage not in self._warned_invalid_policy_stats:
                print(
                    f"[WARN] Invalid sigma tensor in BiH stage '{stage}'. "
                    "Applying nan_to_num/clamp safeguards on sigma.",
                    flush=True,
                )
                self._warned_invalid_policy_stats.add(stage)
            sigma = torch.nan_to_num(sigma, nan=1.0, posinf=7.389056, neginf=1e-6)
            sigma = torch.clamp(sigma, min=1e-6)
            distr = torch.distributions.Normal(mu, sigma, validate_args=False)
            if is_train:
                entropy = distr.entropy().sum(dim=-1)
                prev_neglogp = self.neglogp(prev_actions, mu, sigma, logstd)
                result = {
                    "prev_neglogp": torch.squeeze(prev_neglogp),
                    "values": value,
                    "entropy": entropy,
                    "rnn_states": states,
                    "mus": mu,
                    "sigmas": sigma,
                }
                if stage in ("student", "student_only_strict_distill", "student_prior_only_distill"):
                    result["teacher_mus"] = teacher_mus
                    result["teacher_logstd"] = teacher_logstd
                if stage == "teacher":
                    result["teacher_z_prior_mu"] = teacher_z_prior_mu
                    result["teacher_z_prior_logvar"] = teacher_z_prior_logvar
                    result["teacher_z_post_mu"] = teacher_z_post_mu
                    result["teacher_z_post_logvar"] = teacher_z_post_logvar
                return result
            else:
                selected_action = distr.sample()
                neglogp = self.neglogp(selected_action, mu, sigma, logstd)
                result = {
                    "neglogpacs": torch.squeeze(neglogp),
                    "values": self.denorm_value(value),
                    "actions": selected_action,
                    "rnn_states": states,
                    "mus": mu,
                    "sigmas": sigma,
                    "base_actions": base_action,
                }
                return result

        def neglogp(self, x, mean, std, logstd):
            return (
                0.5 * (((x - mean) / std) ** 2).sum(dim=-1)
                + 0.5 * np.log(2.0 * np.pi) * x.size()[-1]
                + logstd.sum(dim=-1)
            )


class ModelA2CContinuousLogStdResLH(BaseModel):
    def __init__(self, network):
        BaseModel.__init__(self, "a2c")
        self.network_builder = network

    class Network(BaseModelNetwork):
        def __init__(self, a2c_network, **kwargs):
            BaseModelNetwork.__init__(self, **kwargs)
            self.a2c_network = a2c_network

            self.base_model_obs_shape = kwargs["base_model_obs_shape"]
            base_model_kwargs = deepcopy(kwargs)
            base_model_kwargs["obs_shape"] = spaces.Dict(
                {
                    k: spaces.Box(
                        low=-np.inf,
                        high=np.inf,
                        shape=(v,),
                    )
                    for k, v in self.base_model_obs_shape.items()
                }
            )
            self.base_model = BaseModelNetwork(**base_model_kwargs)
            if kwargs["lh_base_model_checkpoint"] is not None:
                base_model_ckp = torch.load(kwargs["lh_base_model_checkpoint"])
                self.base_model.load_state_dict(
                    {k: v for k, v in base_model_ckp["model"].items() if "a2c_network" not in k}
                )
            else:
                from termcolor import cprint

                cprint("\nWARNING: The first-stage imitator model is not loaded, using random weights instead.", "red")
                cprint("WARNING: This may slow convergence. Consider pretraining the imitator model.\n", "red")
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

        def is_rnn(self):
            return self.a2c_network.is_rnn()

        def get_value_layer(self):
            return self.a2c_network.get_value_layer()

        def get_default_rnn_state(self):
            return self.a2c_network.get_default_rnn_state()

        def load_state_dict(self, state_dict):
            return super().load_state_dict(state_dict)

        def forward(self, input_dict):
            is_train = input_dict.get("is_train", True)
            prev_actions = input_dict.get("prev_actions", None)
            base_model_obs = {
                k: deepcopy(v[:, : self.base_model_obs_shape[k]])
                for k, v in input_dict["obs"].items()
                if k in self.base_model_obs_shape
            }
            base_model_obs = self.base_model.norm_obs(base_model_obs)
            input_dict["obs"] = self.norm_obs(input_dict["obs"])
            mu, logstd, value, states, base_action = self.a2c_network(
                input_dict, {"obs": base_model_obs, **{k: v for k, v in input_dict.items() if k != "obs"}}
            )

            sigma = torch.exp(logstd)
            distr = torch.distributions.Normal(mu, sigma, validate_args=False)
            if is_train:
                entropy = distr.entropy().sum(dim=-1)
                prev_neglogp = self.neglogp(prev_actions, mu, sigma, logstd)
                result = {
                    "prev_neglogp": torch.squeeze(prev_neglogp),
                    "values": value,
                    "entropy": entropy,
                    "rnn_states": states,
                    "mus": mu,
                    "sigmas": sigma,
                }
                return result
            else:
                selected_action = distr.sample()
                neglogp = self.neglogp(selected_action, mu, sigma, logstd)
                result = {
                    "neglogpacs": torch.squeeze(neglogp),
                    "values": self.denorm_value(value),
                    "actions": selected_action,
                    "rnn_states": states,
                    "mus": mu,
                    "sigmas": sigma,
                    "base_actions": base_action,
                }
                return result

        def neglogp(self, x, mean, std, logstd):
            return (
                0.5 * (((x - mean) / std) ** 2).sum(dim=-1)
                + 0.5 * np.log(2.0 * np.pi) * x.size()[-1]
                + logstd.sum(dim=-1)
            )


class ModelA2CContinuousLogStdResBiH(BaseModel):
    def __init__(self, network):
        BaseModel.__init__(self, "a2c")
        self.network_builder = network
        self.cvae_stage = CVAE_STAGE

    class Network(ModelA2CContinuousLogStdResRH.Network):
        def __init__(self, a2c_network, **kwargs):
            BaseModelNetwork.__init__(self, **kwargs)
            self.a2c_network = a2c_network
            action_dim = None
            mu_layer = getattr(a2c_network, "mu", None)
            if mu_layer is not None and hasattr(mu_layer, "out_features"):
                action_dim = int(mu_layer.out_features)
            elif mu_layer is not None and hasattr(mu_layer, "weight"):
                action_dim = int(mu_layer.weight.shape[0])

            obs_shape = kwargs.get("obs_shape")
            priv_dim = None
            target_dim = None
            if obs_shape is not None:
                if hasattr(obs_shape, "spaces"):
                    priv_space = obs_shape.spaces.get("privileged", None)
                    target_space = obs_shape.spaces.get("target", None)
                    if priv_space is not None and hasattr(priv_space, "shape"):
                        priv_dim = int(priv_space.shape[0])
                    if target_space is not None and hasattr(target_space, "shape"):
                        target_dim = int(target_space.shape[0])
                elif isinstance(obs_shape, dict):
                    priv_space = obs_shape.get("privileged", None)
                    target_space = obs_shape.get("target", None)
                    if priv_space is not None:
                        if hasattr(priv_space, "shape"):
                            priv_dim = int(priv_space.shape[0])
                        elif isinstance(priv_space, (tuple, list)) and len(priv_space) > 0:
                            priv_dim = int(priv_space[0])
                    if target_space is not None:
                        if hasattr(target_space, "shape"):
                            target_dim = int(target_space.shape[0])
                        elif isinstance(target_space, (tuple, list)) and len(target_space) > 0:
                            target_dim = int(target_space[0])

            if action_dim is None:
                action_dim = 56
            if priv_dim is None:
                priv_dim = 118
            if target_dim is None:
                target_dim = 900

            latent_dims = BIMANUAL_LATENT_DIMS
            latent_dim = int(sum(latent_dims))
            rh_action_dim = action_dim // 2
            lh_action_dim = action_dim - rh_action_dim
            self.shared_core = SharedCore(
                action_dim=action_dim,
                latent_dim=latent_dim,
                backbone=LATENT_ENCODER(action_dim=action_dim),
                split_action_heads=True,
                rh_action_dim=rh_action_dim,
                lh_action_dim=lh_action_dim,
                factorized_latent_dims=latent_dims,
            )
            self.encoder1_prior = FactorizedPriorHead(latent_dims=latent_dims, d_model=self.shared_core.d_model)
            self.extras_posterior = FactorizedExtrasResidualHead(
                priv_dim=priv_dim,
                target_dim=target_dim,
                latent_dims=latent_dims,
                rh_priv_dim=priv_dim // 2,
                lh_priv_dim=priv_dim - (priv_dim // 2),
                rh_target_dim=target_dim // 2,
                lh_target_dim=target_dim - (target_dim // 2),
            )

            self.teacher_value_head = MLP_value(priv_dim=priv_dim, latent_dim=self.shared_core.d_model)
            self.teacher_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)

            self.student_decoder = deepcopy(self.shared_core.decoder)
            self.student_value_head = MLP_value(priv_dim=priv_dim, latent_dim=self.shared_core.d_model)
            self.student_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)
            self._student_decoder_bootstrapped = False

            # Keep these modules for checkpoint/bootstrap compatibility, but BiH main flow does not use them.
            self.strict_decoder = deepcopy(self.shared_core.decoder)
            self.strict_value_head = MLP_value(priv_dim=priv_dim, latent_dim=self.shared_core.d_model)
            self.strict_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)
            self._strict_decoder_bootstrapped = False

            self.baseline_core = None
            if BASELINE_ISOLATED:
                self.baseline_core = SharedCore(
                    action_dim=action_dim,
                    latent_dim=latent_dim,
                    backbone=LATENT_ENCODER(action_dim=action_dim),
                    split_action_heads=True,
                    rh_action_dim=rh_action_dim,
                    lh_action_dim=lh_action_dim,
                    factorized_latent_dims=latent_dims,
                )
            self.baseline_value_head = MLP_value(
                priv_dim=priv_dim,
                latent_dim=(self.baseline_core.d_model if self.baseline_core is not None else self.shared_core.d_model),
            )
            self.baseline_logstd = nn.Parameter(-torch.ones(action_dim, dtype=torch.float), requires_grad=True)
            self.deployable_latent_adapter = FactorizedDeployableLatentAdapterHead(
                latent_dims=latent_dims,
                d_model=self.shared_core.d_model,
            )

            self.teacher_core_copy = None
            self.teacher_prior_copy = None
            self.teacher_extras_copy = None
            self.teacher_logstd_copy = None
            self._teacher_policy_copy_ready = False
            self._warned_bih_stage_alias = set()
            self._warned_invalid_policy_stats = set()
            self._student_warmup_mode = False
            self._teacher_deploy_alpha = 1.0
            self.cvae_stage = self._canonical_bih_stage(CVAE_STAGE)
            self._apply_cvae_stage()

        def _canonical_bih_stage(self, stage: str) -> str:
            alias_map = {
                "student_only_strict_distill": "student_only",
                "student_prior_only_distill": "student",
            }
            canonical = alias_map.get(stage, stage)
            if stage != canonical and stage not in self._warned_bih_stage_alias:
                print(
                    f"[WARN] BiH CVAE stage '{stage}' is deprecated; using '{canonical}' instead.",
                    flush=True,
                )
                self._warned_bih_stage_alias.add(stage)
            if canonical not in ("teacher", "teacher_deploy", "student", "student_zero_res", "student_only"):
                if canonical not in self._warned_bih_stage_alias:
                    print(
                        f"[WARN] Unsupported BiH CVAE stage '{canonical}', falling back to 'student_only'.",
                        flush=True,
                    )
                    self._warned_bih_stage_alias.add(canonical)
                canonical = "student_only"
            return canonical

        @staticmethod
        def _build_student_partial_obs(obs: dict) -> torch.Tensor:
            # The BiH tokenizer accepts a proprioception tensor directly and pads
            # privileged/target inputs with zeros internally. This keeps the
            # prior base strictly aligned to deploy-time proprioception only.
            return obs["proprioception"]

        def set_student_warmup_mode(self, warmup: bool):
            warmup = bool(warmup)
            if getattr(self, "_student_warmup_mode", False) == warmup:
                return
            self._student_warmup_mode = warmup
            if getattr(self, "cvae_stage", None) == "student":
                self._apply_cvae_stage()

        def set_teacher_deploy_alpha(self, alpha: float):
            alpha = max(0.0, min(1.0, float(alpha)))
            self._teacher_deploy_alpha = alpha

        def _apply_cvae_stage(self) -> None:
            stage = self._canonical_bih_stage(getattr(self, "cvae_stage", "student_only"))
            self.cvae_stage = stage
            if stage in ("teacher", "teacher_deploy"):
                self.shared_core.train(True)
                self._set_requires_grad(self.shared_core, True)
                self.encoder1_prior.train(True)
                self._set_requires_grad(self.encoder1_prior, True)
                self.extras_posterior.train(True)
                self._set_requires_grad(self.extras_posterior, True)
                self.teacher_value_head.train(True)
                self._set_requires_grad(self.teacher_value_head, True)
                self._set_param_requires_grad(self.teacher_logstd, True)

                self.student_decoder.train(False)
                self._set_requires_grad(self.student_decoder, False)
                self.student_value_head.train(False)
                self._set_requires_grad(self.student_value_head, False)
                self._set_param_requires_grad(self.student_logstd, False)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(False)
                    self._set_requires_grad(self.baseline_core, False)
                self.baseline_value_head.train(False)
                self._set_requires_grad(self.baseline_value_head, False)
                self._set_param_requires_grad(self.baseline_logstd, False)

                self.deployable_latent_adapter.train(False)
                self._set_requires_grad(self.deployable_latent_adapter, False)
                self._invalidate_teacher_policy_copy()
            elif stage == "student":
                student_warmup = bool(getattr(self, "_student_warmup_mode", False))
                self.shared_core.train(True)
                self.shared_core.tokenizer_part.train(False)
                self._set_requires_grad(self.shared_core.tokenizer_part, False)

                self.encoder1_prior.train(False)
                self._set_requires_grad(self.encoder1_prior, False)
                self.extras_posterior.train(False)
                self._set_requires_grad(self.extras_posterior, False)
                if student_warmup:
                    self.shared_core.decoder.train(False)
                    self._set_requires_grad(self.shared_core.decoder, False)
                    self.teacher_value_head.train(False)
                    self._set_requires_grad(self.teacher_value_head, False)
                    self._set_param_requires_grad(self.teacher_logstd, False)
                else:
                    self.shared_core.decoder.train(True)
                    self._set_requires_grad(self.shared_core.decoder, True)
                    self.teacher_value_head.train(True)
                    self._set_requires_grad(self.teacher_value_head, True)
                    self._set_param_requires_grad(self.teacher_logstd, True)

                self.student_decoder.train(False)
                self._set_requires_grad(self.student_decoder, False)
                self.student_value_head.train(False)
                self._set_requires_grad(self.student_value_head, False)
                self._set_param_requires_grad(self.student_logstd, False)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(False)
                    self._set_requires_grad(self.baseline_core, False)
                self.baseline_value_head.train(False)
                self._set_requires_grad(self.baseline_value_head, False)
                self._set_param_requires_grad(self.baseline_logstd, False)

                self.deployable_latent_adapter.train(True)
                self._set_requires_grad(self.deployable_latent_adapter, True)
                # Build frozen teacher targets lazily after checkpoint restore.
                self._invalidate_teacher_policy_copy()
            elif stage == "student_zero_res":
                # Zero-residual deploy baseline: train the same live decoder/value/logstd, but no extra predictor.
                self.shared_core.train(True)
                self.shared_core.tokenizer_part.train(False)
                self.shared_core.decoder.train(True)
                self._set_requires_grad(self.shared_core.tokenizer_part, False)
                self._set_requires_grad(self.shared_core.decoder, True)

                self.encoder1_prior.train(False)
                self._set_requires_grad(self.encoder1_prior, False)
                self.extras_posterior.train(False)
                self._set_requires_grad(self.extras_posterior, False)
                self.teacher_value_head.train(True)
                self._set_requires_grad(self.teacher_value_head, True)
                self._set_param_requires_grad(self.teacher_logstd, True)

                self.student_decoder.train(False)
                self._set_requires_grad(self.student_decoder, False)
                self.student_value_head.train(False)
                self._set_requires_grad(self.student_value_head, False)
                self._set_param_requires_grad(self.student_logstd, False)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(False)
                    self._set_requires_grad(self.baseline_core, False)
                self.baseline_value_head.train(False)
                self._set_requires_grad(self.baseline_value_head, False)
                self._set_param_requires_grad(self.baseline_logstd, False)

                self.deployable_latent_adapter.train(False)
                self._set_requires_grad(self.deployable_latent_adapter, False)
                self._invalidate_teacher_policy_copy()
            elif stage == "student_only":
                self.shared_core.train(False)
                self._set_requires_grad(self.shared_core, False)
                self.encoder1_prior.train(False)
                self._set_requires_grad(self.encoder1_prior, False)
                self.extras_posterior.train(False)
                self._set_requires_grad(self.extras_posterior, False)
                self.teacher_value_head.train(False)
                self._set_requires_grad(self.teacher_value_head, False)
                self._set_param_requires_grad(self.teacher_logstd, False)

                self.student_decoder.train(False)
                self._set_requires_grad(self.student_decoder, False)
                self.student_value_head.train(False)
                self._set_requires_grad(self.student_value_head, False)
                self._set_param_requires_grad(self.student_logstd, False)

                self.strict_decoder.train(False)
                self._set_requires_grad(self.strict_decoder, False)
                self.strict_value_head.train(False)
                self._set_requires_grad(self.strict_value_head, False)
                self._set_param_requires_grad(self.strict_logstd, False)

                if self.baseline_core is not None:
                    self.baseline_core.train(True)
                    self._set_requires_grad(self.baseline_core, True)
                self.baseline_value_head.train(True)
                self._set_requires_grad(self.baseline_value_head, True)
                self._set_param_requires_grad(self.baseline_logstd, True)

                self.deployable_latent_adapter.train(False)
                self._set_requires_grad(self.deployable_latent_adapter, False)
                self._invalidate_teacher_policy_copy()
            else:
                print(f"[WARN] Unknown BiH CVAE stage '{stage}', defaulting to student_only.", flush=True)
                self.cvae_stage = "student_only"
                self._apply_cvae_stage()

        def _sanitize_policy_tensors(self, mu, logstd, value, stage: str):
            tag = f"{stage}"
            has_invalid = (
                (not torch.isfinite(mu).all().item())
                or (not torch.isfinite(logstd).all().item())
                or (not torch.isfinite(value).all().item())
            )
            if has_invalid and tag not in self._warned_invalid_policy_stats:
                print(
                    f"[WARN] Non-finite policy tensors in BiH stage '{stage}'. "
                    "Applying nan_to_num/clamp safeguards.",
                    flush=True,
                )
                self._warned_invalid_policy_stats.add(tag)

            mu = torch.nan_to_num(mu)
            value = torch.nan_to_num(value)
            logstd = torch.nan_to_num(logstd, nan=-1.0, posinf=2.0, neginf=-20.0)
            logstd = torch.clamp(logstd, min=-20.0, max=2.0)
            return mu, logstd, value

        def forward(self, input_dict):
            is_train = input_dict.get("is_train", True)
            prev_actions = input_dict.get("prev_actions", None)
            input_dict["obs"] = self.norm_obs(input_dict["obs"])
            obs_teacher = input_dict["obs"]
            stage = self._canonical_bih_stage(getattr(self, "cvae_stage", "student_only"))
            self.cvae_stage = stage
            states = None

            if stage == "teacher":
                obs_partial = self._build_student_partial_obs(obs_teacher)
                tokens_p, mask_p, policy_tok_p, group_feats = self.shared_core.encode_part_with_groups(obs_partial)
                mu_basic, logvar_basic, z_basic = self.encoder1_prior(group_feats, return_dist=True)
                mu_extra, logvar_extra, z_extra = self.extras_posterior(obs_teacher, return_dist=True)
                z_total = z_basic + z_extra
                mu_target, logvar_target = combine_prior_residual_posterior(
                    mu_basic,
                    logvar_basic,
                    mu_extra,
                    logvar_extra,
                )

                actions1, mem1 = self.shared_core.decoder(tokens_p, z_total, token_mask=mask_p)
                mu = actions1[:, 0, :] if actions1.dim() == 3 else actions1
                logstd = self.teacher_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem1, priv, self.teacher_value_head)

                teacher_z_basic_mu, teacher_z_basic_logvar = mu_basic, logvar_basic
                teacher_z_target_mu, teacher_z_target_logvar = mu_target, logvar_target

            elif stage == "teacher_deploy":
                obs_partial = self._build_student_partial_obs(obs_teacher)
                tokens_p, mask_p, policy_tok_p, group_feats = self.shared_core.encode_part_with_groups(obs_partial)
                mu_basic, logvar_basic, z_basic = self.encoder1_prior(group_feats, return_dist=True)
                alpha = float(getattr(self, "_teacher_deploy_alpha", 1.0))
                alpha = max(0.0, min(1.0, alpha))
                need_extra = is_train or alpha != 0.0
                if need_extra:
                    mu_extra, logvar_extra, z_extra = self.extras_posterior(obs_teacher, return_dist=True)
                    z_total = z_basic + alpha * z_extra
                else:
                    z_total = z_basic

                actions1, mem1 = self.shared_core.decoder(tokens_p, z_total, token_mask=mask_p)
                mu = actions1[:, 0, :] if actions1.dim() == 3 else actions1
                logstd = self.teacher_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem1, priv, self.teacher_value_head)

                if is_train:
                    var_basic = torch.exp(logvar_basic.clamp(min=-6.0, max=2.0))
                    var_extra = torch.exp(logvar_extra.clamp(min=-6.0, max=2.0))
                    mu_target = mu_basic + alpha * mu_extra
                    var_target = var_basic + (alpha ** 2) * var_extra
                    logvar_target = torch.log(var_target.clamp_min(1e-8))

                    teacher_z_basic_mu, teacher_z_basic_logvar = mu_basic, logvar_basic
                    teacher_z_target_mu, teacher_z_target_logvar = mu_target, logvar_target

            elif stage == "student":
                obs_partial = self._build_student_partial_obs(obs_teacher)
                tokens_p, mask_p, _, group_feats = self.shared_core.encode_part_with_groups(obs_partial)
                mu_p, logvar_p, z_basic = self.encoder1_prior(group_feats, return_dist=True)
                z_extra_hat = self.deployable_latent_adapter(group_feats, z_basic)
                z_deploy = z_basic + z_extra_hat

                actions_hat, mem_hat = self.shared_core.decoder(tokens_p, z_deploy, token_mask=mask_p)
                mu = actions_hat[:, 0, :] if actions_hat.dim() == 3 else actions_hat
                logstd = self.teacher_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem_hat, priv, self.teacher_value_head)

                if is_train:
                    self._ensure_teacher_policy_copy()
                    with torch.no_grad():
                        _, _, t_z_extra = self.teacher_extras_copy(obs_teacher, return_dist=True)
                        t_z_target = z_basic.detach() + t_z_extra
                        t_actions, _ = self.teacher_core_copy.decoder(tokens_p.detach(), t_z_target, token_mask=mask_p)
                        teacher_mus = t_actions[:, 0, :] if t_actions.dim() == 3 else t_actions
                        teacher_logstd = self.teacher_logstd_copy
                        if teacher_logstd.dim() == 1:
                            teacher_logstd = teacher_logstd.unsqueeze(0).expand_as(teacher_mus)

            elif stage == "student_zero_res":
                obs_partial = self._build_student_partial_obs(obs_teacher)
                tokens_p, mask_p, _, group_feats = self.shared_core.encode_part_with_groups(obs_partial)
                mu_p, logvar_p, z_basic = self.encoder1_prior(group_feats, return_dist=True)
                z_res_zero = torch.zeros_like(z_basic)
                z_deploy = z_basic + z_res_zero

                actions_hat, mem_hat = self.shared_core.decoder(tokens_p, z_deploy, token_mask=mask_p)
                mu = actions_hat[:, 0, :] if actions_hat.dim() == 3 else actions_hat
                logstd = self.teacher_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem_hat, priv, self.teacher_value_head)

            elif stage == "student_only":
                baseline_core = self.baseline_core if self.baseline_core is not None else self.shared_core
                tokens_p, mask_p, _ = baseline_core.encode_part(obs_teacher)
                actions0, mem0 = baseline_core.decoder(tokens_p, None, token_mask=mask_p)
                mu = actions0[:, 0, :] if actions0.dim() == 3 else actions0
                logstd = self.baseline_logstd
                priv = obs_teacher["privileged"]
                value = self._value_from_mem(mem0, priv, self.baseline_value_head)

            else:
                raise RuntimeError(f"Unknown BiH CVAE stage: {stage}")

            mu, logstd, value = self._sanitize_policy_tensors(mu, logstd, value, stage)
            sigma = torch.exp(logstd)
            sigma_invalid = (not torch.isfinite(sigma).all().item()) or (sigma < 0).any().item()
            if sigma_invalid and stage not in self._warned_invalid_policy_stats:
                print(
                    f"[WARN] Invalid sigma tensor in BiH stage '{stage}'. "
                    "Applying nan_to_num/clamp safeguards on sigma.",
                    flush=True,
                )
                self._warned_invalid_policy_stats.add(stage)
            sigma = torch.nan_to_num(sigma, nan=1.0, posinf=7.389056, neginf=1e-6)
            sigma = torch.clamp(sigma, min=1e-6)
            distr = torch.distributions.Normal(mu, sigma, validate_args=False)
            if is_train:
                entropy = distr.entropy().sum(dim=-1)
                prev_neglogp = self.neglogp(prev_actions, mu, sigma, logstd)
                result = {
                    "prev_neglogp": torch.squeeze(prev_neglogp),
                    "values": value,
                    "entropy": entropy,
                    "rnn_states": states,
                    "mus": mu,
                    "sigmas": sigma,
                }
                if stage == "student":
                    result["teacher_mus"] = teacher_mus
                    result["teacher_logstd"] = teacher_logstd
                    result["student_z_extra_hat"] = z_extra_hat
                    result["teacher_z_extra"] = t_z_extra
                if stage in ("teacher", "teacher_deploy"):
                    result["teacher_z_basic_mu"] = teacher_z_basic_mu
                    result["teacher_z_basic_logvar"] = teacher_z_basic_logvar
                    result["teacher_z_target_mu"] = teacher_z_target_mu
                    result["teacher_z_target_logvar"] = teacher_z_target_logvar
                    # Backward-compatible aliases for older KL readers.
                    result["teacher_z_prior_mu"] = teacher_z_basic_mu
                    result["teacher_z_prior_logvar"] = teacher_z_basic_logvar
                    result["teacher_z_post_mu"] = teacher_z_target_mu
                    result["teacher_z_post_logvar"] = teacher_z_target_logvar
                return result

            selected_action = distr.sample()
            neglogp = self.neglogp(selected_action, mu, sigma, logstd)
            return {
                "neglogpacs": torch.squeeze(neglogp),
                "values": self.denorm_value(value),
                "actions": selected_action,
                "rnn_states": states,
                "mus": mu,
                "sigmas": sigma,
                "base_actions": None,
            }
