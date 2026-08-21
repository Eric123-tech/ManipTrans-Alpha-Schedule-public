from functools import partial
import math
from rl_games.algos_torch import torch_ext
from rl_games.algos_torch.torch_ext import safe_filesystem_op

from rl_games.algos_torch import central_value
from rl_games.common import common_losses
from rl_games.common import datasets

from torch import optim
import torch

from lib.rl.base import MyContinuousA2CBase


TEACHER_KL_SR_START = 0.70
TEACHER_KL_SR_FULL = 0.75
TEACHER_KL_TARGET_BUDGET_MAX = 0.08
TEACHER_KL_EPS = 1e-8
TEACHER_KL_SCHEDULE_MODE = "online_budget"  # "constant_zero" or "online_budget"

TEACHER_DEPLOY_USE_KL_ONLINE_BUDGET = False
TEACHER_DEPLOY_KL_SR_START = 0.10
TEACHER_DEPLOY_KL_SR_FULL = 0.15
TEACHER_DEPLOY_KL_TARGET_BUDGET_MAX = 0.20
TEACHER_DEPLOY_KL_EPS = 1e-8
TEACHER_DEPLOY_KL_SCHEDULE_MODE = "online_budget"  # "constant_zero" or "online_budget"
TEACHER_DEPLOY_ALPHA_SR_START = 0.50
TEACHER_DEPLOY_ALPHA_SR_FULL = 0.60
TEACHER_DEPLOY_ALPHA_SCHEDULE = "cosine"   # "linear" or "cosine"
TEACHER_DEPLOY_ALPHA_EPS = 1e-8

STUDENT_RES_WARMUP_EPOCHS = 60
STUDENT_WARMUP_LATENT_COEF = 0.1
STUDENT_WARMUP_ACTION_COEF = 1e-2

STUDENT_FINETUNE_LATENT_COEF = 1e-3
STUDENT_FINETUNE_ACTION_COEF = 0.0

def safe_load(filename):
    return safe_filesystem_op(partial(torch.load, map_location="cpu"), filename)


def load_checkpoint(filename):
    print("=> loading checkpoint '{}'".format(filename))
    state = safe_load(filename)
    return state


class PPOAgent(MyContinuousA2CBase):
    def __init__(self, base_name, params):
        MyContinuousA2CBase.__init__(self, base_name, params)
        obs_shape = self.obs_shape
        build_config = {
            "actions_num": self.actions_num,
            "input_shape": obs_shape,
            "num_seqs": self.num_actors * self.num_agents,
            "value_size": self.env_info.get("value_size", 1),
            "normalize_value": self.normalize_value,
            "normalize_input": self.normalize_input,
            "normalize_input_excluded_keys": self.normalize_input_excluded_keys,
            "use_pid_control": self.config["use_pid_control"],
            **params,
        }

        self.model = self.network.build(build_config)
        self.model.to(self.ppo_device)
        self.is_bih_cvae = hasattr(self.model, "_canonical_bih_stage")
        self.states = None
        self.init_rnn_from_model(self.model)
        self.last_lr = float(self.last_lr)
        self.bound_loss_type = self.config.get("bound_loss_type", "bound")  # 'regularisation' or 'bound'
        # Stage-aware weights (set in code via CVAE_STAGE).
        self.cvae_stage = getattr(self.model, "cvae_stage", None)
        if self.cvae_stage is None:
            a2c_net = getattr(self.model, "a2c_network", None)
            self.cvae_stage = getattr(a2c_net, "cvae_stage", None)
        stage = self.cvae_stage or "student_only"
        if self.is_bih_cvae and stage == "student":
            self.teacher_kl_coef = 0.0
            if self._student_is_warmup(stage):
                self.mu_distill_coef = STUDENT_WARMUP_ACTION_COEF
                self.latent_distill_coef = STUDENT_WARMUP_LATENT_COEF
            else:
                self.mu_distill_coef = STUDENT_FINETUNE_ACTION_COEF
                self.latent_distill_coef = STUDENT_FINETUNE_LATENT_COEF
        elif self.is_bih_cvae and stage == "teacher_deploy":
            self.teacher_kl_coef = 0.0
            self.mu_distill_coef = 0.0
            self.latent_distill_coef = 0.0
        elif self.is_bih_cvae and stage == "student_zero_res":
            self.teacher_kl_coef = 0.0
            self.mu_distill_coef = 0.0
            self.latent_distill_coef = 0.0
        elif stage == "teacher":
            self.teacher_kl_coef = 0.0 #1e-3
            self.mu_distill_coef = 0.0
            self.latent_distill_coef = 0.0
        elif stage in ("student", "student_only_strict_distill", "student_prior_only_distill"):
            self.teacher_kl_coef = 0.0
            self.mu_distill_coef = 1e-3
            self.latent_distill_coef = 0.0
        elif stage == "student_only":
            self.teacher_kl_coef = 0.0
            self.mu_distill_coef = 0.0
            self.latent_distill_coef = 0.0
        else:
            self.teacher_kl_coef = 1.0
            self.mu_distill_coef = 0.0
            self.latent_distill_coef = 0.0
        # Backward-compat alias for older logging/helpers that still inspect reg_coef.
        self.reg_coef = self.teacher_kl_coef
        self.last_reg = None
        self.last_reg_source = None
        self.last_total_loss = None
        self.last_ppo_loss = None
        self.last_mse_loss = None
        self.last_mu_distill_loss = None
        self.last_latent_distill_loss = None
        self.last_student_res_warmup = None
        self.teacher_kl_sr_ema = None
        self.teacher_kl_reg_ema = None
        self.teacher_kl_budget = 0.0
        self.teacher_kl_activated = False
        self._teacher_kl_reg_window_sum = 0.0
        self._teacher_kl_reg_window_count = 0
        self.teacher_deploy_kl_sr_ema = None
        self.teacher_deploy_kl_reg_ema = None
        self.teacher_deploy_kl_budget = 0.0
        self.teacher_deploy_kl_activated = False
        self._teacher_deploy_kl_reg_window_sum = 0.0
        self._teacher_deploy_kl_reg_window_count = 0
        self.teacher_deploy_alpha = 1.0
        self._teacher_deploy_pure_announced = False
        self.optimizer = optim.Adam(
            self.model.parameters(),
            float(self.last_lr),
            eps=1e-08,
            weight_decay=self.weight_decay,
        )

        if self.has_central_value:
            cv_config = {
                "state_shape": self.state_shape,
                "value_size": self.value_size,
                "ppo_device": self.ppo_device,
                "num_agents": self.num_agents,
                "horizon_length": self.horizon_length,
                "num_actors": self.num_actors,
                "num_actions": self.actions_num,
                "seq_length": self.seq_length,
                "normalize_value": self.normalize_value,
                "network": self.central_value_config["network"],
                "config": self.central_value_config,
                "writter": self.writer,
                "max_epochs": self.max_epochs,
                "multi_gpu": self.multi_gpu,
                "zero_rnn_on_done": self.zero_rnn_on_done,
            }
            self.central_value_net = central_value.CentralValueTrain(**cv_config).to(self.ppo_device)

        self.use_experimental_cv = self.config.get("use_experimental_cv", True)
        self.dataset = datasets.PPODataset(
            self.batch_size,
            self.minibatch_size,
            self.is_discrete,
            self.is_rnn,
            self.ppo_device,
            self.seq_length,
        )
        if self.normalize_value:
            self.value_mean_std = (
                self.central_value_net.model.value_mean_std if self.has_central_value else self.model.value_mean_std
            )

        self.has_value_loss = self.use_experimental_cv or not self.has_central_value
        self._sync_bih_student_warmup_mode(stage)
        self._sync_teacher_deploy_alpha(stage)
        self.algo_observer.after_init(self)

    def _student_is_warmup(self, stage: str) -> bool:
        return bool(self.is_bih_cvae and stage == "student" and self.epoch_num < STUDENT_RES_WARMUP_EPOCHS)

    def _sync_bih_student_warmup_mode(self, stage: str):
        if not self.is_bih_cvae:
            return
        a2c_net = getattr(self.model, "a2c_network", None)
        if a2c_net is None or not hasattr(a2c_net, "set_student_warmup_mode"):
            return
        a2c_net.set_student_warmup_mode(self._student_is_warmup(stage))

    def _sync_teacher_deploy_alpha(self, stage: str):
        if not self.is_bih_cvae or stage != "teacher_deploy":
            return
        a2c_net = getattr(self.model, "a2c_network", None)
        if a2c_net is None or not hasattr(a2c_net, "set_teacher_deploy_alpha"):
            return
        a2c_net.set_teacher_deploy_alpha(self.teacher_deploy_alpha)

    def _refresh_cvae_stage(self):
        stage = getattr(self.model, "cvae_stage", None)
        if stage is None:
            a2c_net = getattr(self.model, "a2c_network", None)
            stage = getattr(a2c_net, "cvae_stage", None)
        self.cvae_stage = stage or "student_only"
        if self.is_bih_cvae:
            self._sync_bih_student_warmup_mode(self.cvae_stage)
            self._sync_teacher_deploy_alpha(self.cvae_stage)
            if self.cvae_stage == "student":
                self.teacher_kl_coef = 0.0
                if self._student_is_warmup(self.cvae_stage):
                    self.mu_distill_coef = STUDENT_WARMUP_ACTION_COEF
                    self.latent_distill_coef = STUDENT_WARMUP_LATENT_COEF
                else:
                    self.mu_distill_coef = STUDENT_FINETUNE_ACTION_COEF
                    self.latent_distill_coef = STUDENT_FINETUNE_LATENT_COEF
            elif self.cvae_stage == "teacher_deploy":
                self.teacher_kl_coef = self.teacher_kl_coef if TEACHER_DEPLOY_USE_KL_ONLINE_BUDGET else 0.0
                self.mu_distill_coef = 0.0
                self.latent_distill_coef = 0.0
            elif self.cvae_stage == "student_zero_res":
                self.teacher_kl_coef = 0.0
                self.mu_distill_coef = 0.0
                self.latent_distill_coef = 0.0
            else:
                self.teacher_kl_coef = 0.0
                self.mu_distill_coef = 0.0
                self.latent_distill_coef = 0.0
            self.reg_coef = self.teacher_kl_coef
        return self.cvae_stage

    @staticmethod
    def _to_float(value):
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            if value.numel() == 0:
                return None
            value = value.detach().float().mean().item()
        return float(value)

    def _teacher_budget_from_sr(self, success_rate):
        if success_rate is None or not math.isfinite(success_rate):
            return 0.0
        if success_rate < TEACHER_KL_SR_START:
            return 0.0
        if success_rate >= TEACHER_KL_SR_FULL:
            return TEACHER_KL_TARGET_BUDGET_MAX
        sr_span = max(TEACHER_KL_SR_FULL - TEACHER_KL_SR_START, TEACHER_KL_EPS)
        progress = (success_rate - TEACHER_KL_SR_START) / sr_span
        return TEACHER_KL_TARGET_BUDGET_MAX * (progress ** 2)

    def _teacher_deploy_budget_from_sr(self, success_rate):
        if success_rate is None or not math.isfinite(success_rate):
            return 0.0
        if success_rate < TEACHER_DEPLOY_KL_SR_START:
            return 0.0
        if success_rate >= TEACHER_DEPLOY_KL_SR_FULL:
            return TEACHER_DEPLOY_KL_TARGET_BUDGET_MAX
        sr_span = max(TEACHER_DEPLOY_KL_SR_FULL - TEACHER_DEPLOY_KL_SR_START, TEACHER_DEPLOY_KL_EPS)
        progress = (success_rate - TEACHER_DEPLOY_KL_SR_START) / sr_span
        return TEACHER_DEPLOY_KL_TARGET_BUDGET_MAX * (progress ** 2)

    def _teacher_deploy_alpha_from_sr(self, success_rate):
        if success_rate is None or not math.isfinite(success_rate):
            return 1.0
        if success_rate < TEACHER_DEPLOY_ALPHA_SR_START:
            return 1.0
        if success_rate >= TEACHER_DEPLOY_ALPHA_SR_FULL:
            return 0.0
        sr_span = max(TEACHER_DEPLOY_ALPHA_SR_FULL - TEACHER_DEPLOY_ALPHA_SR_START, TEACHER_DEPLOY_ALPHA_EPS)
        p = (success_rate - TEACHER_DEPLOY_ALPHA_SR_START) / sr_span
        p = max(0.0, min(1.0, p))
        if TEACHER_DEPLOY_ALPHA_SCHEDULE == "linear":
            alpha = 1.0 - p
        elif TEACHER_DEPLOY_ALPHA_SCHEDULE == "cosine":
            alpha = 0.5 * (1.0 + math.cos(math.pi * p))
        else:
            raise ValueError(f"Unsupported TEACHER_DEPLOY_ALPHA_SCHEDULE: {TEACHER_DEPLOY_ALPHA_SCHEDULE}")
        return max(0.0, min(1.0, alpha))

    def _update_teacher_kl_schedule(self):
        stage = self._refresh_cvae_stage()
        if stage != "teacher":
            return

        if TEACHER_KL_SCHEDULE_MODE == "constant_zero":
            self.teacher_kl_budget = 0.0
            self.teacher_kl_activated = False
            self.teacher_kl_coef = 0.0
            self.reg_coef = self.teacher_kl_coef
            self._teacher_kl_reg_window_sum = 0.0
            self._teacher_kl_reg_window_count = 0
            if getattr(self, "writer", None) is not None:
                frame = int(getattr(self, "frame", 0))
                self.writer.add_scalar("info/teacher_kl_coef", 0.0, frame)
                self.writer.add_scalar("info/teacher_kl_budget", 0.0, frame)
                self.writer.add_scalar("info/teacher_kl_reg_ema", 0.0, frame)
                self.writer.add_scalar(
                    "info/teacher_kl_sr_ema",
                    float(self.teacher_kl_sr_ema if self.teacher_kl_sr_ema is not None else 0.0),
                    frame,
                )
                self.writer.add_scalar("info/teacher_kl_activated", 0.0, frame)
            return

        if TEACHER_KL_SCHEDULE_MODE != "online_budget":
            raise ValueError(f"Unsupported TEACHER_KL_SCHEDULE_MODE: {TEACHER_KL_SCHEDULE_MODE}")

        current_sr = None
        if getattr(self, "game_success", None) is not None and self.game_success.current_size > 0:
            current_sr = self._to_float(self.game_success.get_mean())
            if current_sr is not None and math.isfinite(current_sr):
                self.teacher_kl_sr_ema = current_sr

        if self._teacher_kl_reg_window_count > 0:
            current_reg = self._teacher_kl_reg_window_sum / self._teacher_kl_reg_window_count
            if math.isfinite(current_reg):
                self.teacher_kl_reg_ema = current_reg

        budget = self._teacher_budget_from_sr(self.teacher_kl_sr_ema)
        coef = 0.0
        activated = budget > 0.0
        if activated and self.teacher_kl_reg_ema is not None and math.isfinite(self.teacher_kl_reg_ema):
            coef = budget / (self.teacher_kl_reg_ema + TEACHER_KL_EPS)
            if not math.isfinite(coef):
                coef = 0.0

        self.teacher_kl_budget = budget
        self.teacher_kl_activated = activated and coef > 0.0
        self.teacher_kl_coef = coef
        self.reg_coef = self.teacher_kl_coef
        self._teacher_kl_reg_window_sum = 0.0
        self._teacher_kl_reg_window_count = 0

        if getattr(self, "writer", None) is not None:
            frame = int(getattr(self, "frame", 0))
            self.writer.add_scalar("info/teacher_kl_coef", float(self.teacher_kl_coef), frame)
            self.writer.add_scalar("info/teacher_kl_budget", float(self.teacher_kl_budget), frame)
            self.writer.add_scalar(
                "info/teacher_kl_reg_ema",
                float(self.teacher_kl_reg_ema if self.teacher_kl_reg_ema is not None else 0.0),
                frame,
            )
            self.writer.add_scalar(
                "info/teacher_kl_sr_ema",
                float(self.teacher_kl_sr_ema if self.teacher_kl_sr_ema is not None else 0.0),
                frame,
            )
            self.writer.add_scalar("info/teacher_kl_activated", float(self.teacher_kl_activated), frame)

    def _update_teacher_deploy_schedule(self):
        stage = self._refresh_cvae_stage()
        if stage != "teacher_deploy":
            return

        current_sr = None
        if getattr(self, "game_success", None) is not None and self.game_success.current_size > 0:
            current_sr = self._to_float(self.game_success.get_mean())
            if current_sr is not None and math.isfinite(current_sr):
                self.teacher_deploy_kl_sr_ema = current_sr

        if self._teacher_deploy_kl_reg_window_count > 0:
            current_reg = self._teacher_deploy_kl_reg_window_sum / self._teacher_deploy_kl_reg_window_count
            if math.isfinite(current_reg):
                self.teacher_deploy_kl_reg_ema = current_reg

        prev_alpha = float(self.teacher_deploy_alpha)
        candidate_alpha = self._teacher_deploy_alpha_from_sr(self.teacher_deploy_kl_sr_ema)
        self.teacher_deploy_alpha = min(self.teacher_deploy_alpha, candidate_alpha)
        self.teacher_deploy_alpha = max(0.0, min(1.0, self.teacher_deploy_alpha))
        if self.teacher_deploy_kl_sr_ema is not None and self.teacher_deploy_kl_sr_ema >= TEACHER_DEPLOY_ALPHA_SR_FULL:
            self.teacher_deploy_alpha = 0.0
        if self.teacher_deploy_alpha == 0.0 and prev_alpha != 0.0 and not self._teacher_deploy_pure_announced:
            print("[teacher_deploy] Now it is pure: z_total = z_basic !!", flush=True)
            self._teacher_deploy_pure_announced = True
        elif self.teacher_deploy_alpha != 0.0:
            self._teacher_deploy_pure_announced = False

        if not TEACHER_DEPLOY_USE_KL_ONLINE_BUDGET:
            self.teacher_deploy_kl_budget = 0.0
            self.teacher_deploy_kl_activated = False
            self.teacher_kl_coef = 0.0
            self.reg_coef = self.teacher_kl_coef
            self._teacher_deploy_kl_reg_window_sum = 0.0
            self._teacher_deploy_kl_reg_window_count = 0
            if getattr(self, "writer", None) is not None:
                frame = int(getattr(self, "frame", 0))
                self.writer.add_scalar("info/teacher_deploy_alpha", float(self.teacher_deploy_alpha), frame)
                self.writer.add_scalar("info/teacher_deploy_is_pure_basic", float(self.teacher_deploy_alpha == 0.0), frame)
                self.writer.add_scalar("info/teacher_deploy_kl_coef", 0.0, frame)
                self.writer.add_scalar("info/teacher_deploy_kl_budget", 0.0, frame)
                self.writer.add_scalar(
                    "info/teacher_deploy_kl_reg_ema",
                    float(self.teacher_deploy_kl_reg_ema if self.teacher_deploy_kl_reg_ema is not None else 0.0),
                    frame,
                )
                self.writer.add_scalar(
                    "info/teacher_deploy_kl_sr_ema",
                    float(self.teacher_deploy_kl_sr_ema if self.teacher_deploy_kl_sr_ema is not None else 0.0),
                    frame,
                )
            return

        if TEACHER_DEPLOY_KL_SCHEDULE_MODE == "constant_zero":
            self.teacher_deploy_kl_budget = 0.0
            self.teacher_deploy_kl_activated = False
            self.teacher_kl_coef = 0.0
            self.reg_coef = self.teacher_kl_coef
        elif TEACHER_DEPLOY_KL_SCHEDULE_MODE == "online_budget":
            budget = self._teacher_deploy_budget_from_sr(self.teacher_deploy_kl_sr_ema)
            coef = 0.0
            activated = budget > 0.0
            if activated and self.teacher_deploy_kl_reg_ema is not None and math.isfinite(self.teacher_deploy_kl_reg_ema):
                coef = budget / (self.teacher_deploy_kl_reg_ema + TEACHER_DEPLOY_KL_EPS)
                if not math.isfinite(coef):
                    coef = 0.0
            self.teacher_deploy_kl_budget = budget
            self.teacher_deploy_kl_activated = activated and coef > 0.0
            self.teacher_kl_coef = coef
            self.reg_coef = self.teacher_kl_coef
        else:
            raise ValueError(f"Unsupported TEACHER_DEPLOY_KL_SCHEDULE_MODE: {TEACHER_DEPLOY_KL_SCHEDULE_MODE}")

        self._teacher_deploy_kl_reg_window_sum = 0.0
        self._teacher_deploy_kl_reg_window_count = 0

        if getattr(self, "writer", None) is not None:
            frame = int(getattr(self, "frame", 0))
            self.writer.add_scalar("info/teacher_deploy_alpha", float(self.teacher_deploy_alpha), frame)
            self.writer.add_scalar("info/teacher_deploy_is_pure_basic", float(self.teacher_deploy_alpha == 0.0), frame)
            self.writer.add_scalar("info/teacher_deploy_kl_coef", float(self.teacher_kl_coef), frame)
            self.writer.add_scalar("info/teacher_deploy_kl_budget", float(self.teacher_deploy_kl_budget), frame)
            self.writer.add_scalar(
                "info/teacher_deploy_kl_reg_ema",
                float(self.teacher_deploy_kl_reg_ema if self.teacher_deploy_kl_reg_ema is not None else 0.0),
                frame,
            )
            self.writer.add_scalar(
                "info/teacher_deploy_kl_sr_ema",
                float(self.teacher_deploy_kl_sr_ema if self.teacher_deploy_kl_sr_ema is not None else 0.0),
                frame,
            )

    def update_epoch(self):
        self._update_teacher_kl_schedule()
        self._update_teacher_deploy_schedule()
        self._sync_teacher_deploy_alpha(self.cvae_stage or "student_only")
        self.epoch_num += 1
        return self.epoch_num

    def get_full_state_weights(self):
        state = super().get_full_state_weights()
        state["teacher_deploy_state"] = {
            "teacher_deploy_kl_sr_ema": self.teacher_deploy_kl_sr_ema,
            "teacher_deploy_kl_reg_ema": self.teacher_deploy_kl_reg_ema,
            "teacher_deploy_kl_budget": self.teacher_deploy_kl_budget,
            "teacher_deploy_kl_activated": self.teacher_deploy_kl_activated,
            "teacher_deploy_kl_reg_window_sum": self._teacher_deploy_kl_reg_window_sum,
            "teacher_deploy_kl_reg_window_count": self._teacher_deploy_kl_reg_window_count,
            "teacher_deploy_alpha": self.teacher_deploy_alpha,
        }
        return state

    def set_full_state_weights(self, weights, set_epoch=True):
        super().set_full_state_weights(weights, set_epoch=set_epoch)
        deploy_state = weights.get("teacher_deploy_state", {})
        self.teacher_deploy_kl_sr_ema = deploy_state.get("teacher_deploy_kl_sr_ema", None)
        self.teacher_deploy_kl_reg_ema = deploy_state.get("teacher_deploy_kl_reg_ema", None)
        self.teacher_deploy_kl_budget = deploy_state.get("teacher_deploy_kl_budget", 0.0)
        self.teacher_deploy_kl_activated = deploy_state.get("teacher_deploy_kl_activated", False)
        self._teacher_deploy_kl_reg_window_sum = deploy_state.get("teacher_deploy_kl_reg_window_sum", 0.0)
        self._teacher_deploy_kl_reg_window_count = deploy_state.get("teacher_deploy_kl_reg_window_count", 0)
        self.teacher_deploy_alpha = float(deploy_state.get("teacher_deploy_alpha", 1.0))
        self._sync_teacher_deploy_alpha(self.cvae_stage or "student_only")

    def save(self, fn):
        state = self.get_full_state_weights()
        torch_ext.save_checkpoint(fn, state)

    def restore(self, fn, set_epoch=True):
        checkpoint = load_checkpoint(fn)
        self.set_full_state_weights(checkpoint, set_epoch=set_epoch)

    def get_masked_action_values(self, obs, action_masks):
        assert False

    def calc_gradients(self, input_dict):
        stage = self._refresh_cvae_stage()
        value_preds_batch = input_dict["old_values"]
        old_action_log_probs_batch = input_dict["old_logp_actions"]
        advantage = input_dict["advantages"]
        old_mu_batch = input_dict["mu"]
        old_sigma_batch = input_dict["sigma"]
        return_batch = input_dict["returns"]
        actions_batch = input_dict["actions"]
        obs_batch = input_dict["obs"]

        lr_mul = 1.0
        curr_e_clip = self.e_clip
        batch_dict = {
            "is_train": True,
            "prev_actions": actions_batch,
            "obs": obs_batch,
        }

        error_masks = input_dict.get("error_masks", None)

        rnn_masks = None
        if self.is_rnn:
            rnn_masks = input_dict["rnn_masks"]
            batch_dict["rnn_states"] = input_dict["rnn_states"]
            batch_dict["seq_length"] = self.seq_length

            if self.zero_rnn_on_done:
                batch_dict["dones"] = input_dict["dones"]

        if error_masks is not None and rnn_masks is not None:
            cur_mask = error_masks * rnn_masks
        elif error_masks is not None:
            cur_mask = error_masks
        elif rnn_masks is not None:
            cur_mask = rnn_masks
        else:
            cur_mask = None

        with torch.cuda.amp.autocast(enabled=self.mixed_precision):
            res_dict = self.model(batch_dict)
            student_is_warmup = self._student_is_warmup(stage)
            self.last_student_res_warmup = float(student_is_warmup)
            if getattr(self, "writer", None) is not None:
                self.writer.add_scalar("info/student_res_warmup", float(student_is_warmup), int(getattr(self, "frame", 0)))
            action_log_probs = res_dict["prev_neglogp"]
            values = res_dict["values"]
            entropy = res_dict["entropy"]
            mu = res_dict["mus"]
            sigma = res_dict["sigmas"]

            a_loss = self.actor_loss_func(
                old_action_log_probs_batch,
                action_log_probs,
                advantage,
                self.ppo,
                curr_e_clip,
            )

            if self.has_value_loss:
                c_loss = common_losses.critic_loss(
                    self.model,
                    value_preds_batch,
                    values,
                    curr_e_clip,
                    return_batch,
                    self.clip_value,
                )
            else:
                c_loss = torch.zeros(1, device=self.ppo_device)
            if self.bound_loss_type == "regularisation":
                b_loss = self.reg_loss(mu)
            elif self.bound_loss_type == "bound":
                b_loss = self.bound_loss(mu)
            else:
                b_loss = torch.zeros(1, device=self.ppo_device)
            losses, sum_mask = torch_ext.apply_masks(
                [
                    a_loss.unsqueeze(1),
                    c_loss,
                    entropy.unsqueeze(1),
                    b_loss.unsqueeze(1),
                ],
                cur_mask,
            )
            a_loss, c_loss, entropy, b_loss = losses[0], losses[1], losses[2], losses[3]

            ppo_loss = (
                a_loss + 0.5 * c_loss * self.critic_coef - entropy * self.entropy_coef + b_loss * self.bounds_loss_coef
            )
            loss = ppo_loss
            self.last_ppo_loss = ppo_loss.detach()

            self.last_total_loss = None
            self.last_mse_loss = None
            self.last_mu_distill_loss = None
            self.last_latent_distill_loss = None

            teacher_mu = res_dict.get("teacher_mus", None)
            teacher_logstd = res_dict.get("teacher_logstd", None)
            mu_distill = None
            if self.mu_distill_coef > 0 and teacher_mu is not None and teacher_logstd is not None:
                # KL(N(mu_s, sigma_s) || N(mu_t, sigma_t))
                s_logstd = torch.log(sigma + 1e-8)
                t_logstd = teacher_logstd.detach()
                teacher_mu = teacher_mu.detach()
                s_var = torch.exp(2.0 * s_logstd)
                t_var = torch.exp(2.0 * t_logstd)
                kl = (
                    t_logstd
                    - s_logstd
                    + (s_var + (mu - teacher_mu).pow(2)) / (2.0 * t_var + 1e-8)
                    - 0.5
                )
                mu_distill = kl.sum(dim=-1).mean()
                self.last_mu_distill_loss = mu_distill.detach()

            student_z_extra_hat = res_dict.get("student_z_extra_hat", None)
            teacher_z_extra = res_dict.get("teacher_z_extra", None)
            latent_distill = None
            if (
                self.is_bih_cvae
                and stage == "student"
                and self.latent_distill_coef > 0
                and student_z_extra_hat is not None
                and teacher_z_extra is not None
            ):
                latent_distill = torch.nn.functional.mse_loss(student_z_extra_hat, teacher_z_extra.detach())
                self.last_latent_distill_loss = latent_distill.detach()

            if self.is_bih_cvae and stage == "student":
                if student_is_warmup:
                    loss = ppo_loss * 0.0
                    if latent_distill is not None:
                        loss = loss + STUDENT_WARMUP_LATENT_COEF * latent_distill
                    if mu_distill is not None:
                        loss = loss + STUDENT_WARMUP_ACTION_COEF * mu_distill
                else:
                    loss = ppo_loss
                    if latent_distill is not None:
                        loss = loss + STUDENT_FINETUNE_LATENT_COEF * latent_distill
                    if mu_distill is not None and STUDENT_FINETUNE_ACTION_COEF > 0.0:
                        loss = loss + STUDENT_FINETUNE_ACTION_COEF * mu_distill
            else:
                if mu_distill is not None:
                    loss = loss + self.mu_distill_coef * mu_distill
                if latent_distill is not None:
                    loss = loss + self.latent_distill_coef * latent_distill

            self.last_reg = None
            self.last_reg_source = None
            reg = None
            reg_source = None
            try:
                teacher_latent = getattr(self.model, "teacher_latent", None)
                if teacher_latent is not None and hasattr(teacher_latent, "kld"):
                    reg = teacher_latent.kld()
                    reg_source = "model.teacher_latent"
                else:
                    a2c_net = getattr(self.model, "a2c_network", None)
                    teacher_latent = getattr(a2c_net, "teacher_latent", None) if a2c_net is not None else None
                    if teacher_latent is not None and hasattr(teacher_latent, "kld"):
                        reg = teacher_latent.kld()
                        reg_source = "model.a2c_network.teacher_latent"
            except Exception:
                reg = None
                reg_source = None
            if reg is None:
                # Fallback: compute KL(q||p) directly from forward outputs (teacher stage).
                # This makes KL_z robust even if cached state isn't available for some reason.
                tz_p_mu = res_dict.get("teacher_z_basic_mu", res_dict.get("teacher_z_prior_mu", None))
                tz_p_lv = res_dict.get("teacher_z_basic_logvar", res_dict.get("teacher_z_prior_logvar", None))
                tz_q_mu = res_dict.get("teacher_z_target_mu", res_dict.get("teacher_z_post_mu", None))
                tz_q_lv = res_dict.get("teacher_z_target_logvar", res_dict.get("teacher_z_post_logvar", None))
                if tz_p_mu is not None and tz_p_lv is not None and tz_q_mu is not None and tz_q_lv is not None:
                    tz_p_lv = tz_p_lv.clamp(min=-6.0, max=2.0)
                    tz_q_lv = tz_q_lv.clamp(min=-6.0, max=2.0)
                    var_q = torch.exp(tz_q_lv)
                    var_p = torch.exp(tz_p_lv)
                    reg = 0.5 * ((tz_p_lv - tz_q_lv) + (var_q + (tz_q_mu - tz_p_mu).pow(2)) / var_p - 1.0)
                    reg = reg.sum(dim=-1)
                    reg_source = "res_dict.teacher_z_kl"
            if reg is not None:
                reg = reg.mean()
                if stage == "teacher":
                    reg_value = self._to_float(reg)
                    if reg_value is not None and math.isfinite(reg_value):
                        self._teacher_kl_reg_window_sum += reg_value
                        self._teacher_kl_reg_window_count += 1
                elif stage == "teacher_deploy":
                    reg_value = self._to_float(reg)
                    if reg_value is not None and math.isfinite(reg_value):
                        self._teacher_deploy_kl_reg_window_sum += reg_value
                        self._teacher_deploy_kl_reg_window_count += 1
                if self.teacher_kl_coef > 0:
                    loss = loss + self.teacher_kl_coef * reg
                self.last_reg = reg.detach()
                self.last_reg_source = reg_source
            elif stage in ("teacher", "teacher_deploy"):
                # Warn once if teacher KL_z is not found; otherwise it's easy to silently train without it.
                if not hasattr(self, "_warned_missing_teacher_klz"):
                    print(
                        "[WARN] Teacher KL_z regularizer missing. Expected teacher_latent.kld() or "
                        "res_dict teacher_z_{prior,post}_{mu,logvar}.",
                        flush=True,
                    )
                    self._warned_missing_teacher_klz = True

            # Total loss (includes PPO + any distill/regularizers computed above).
            self.last_total_loss = loss.detach()

            if self.multi_gpu:
                self.optimizer.zero_grad()
            else:
                for param in self.model.parameters():
                    param.grad = None

        self.scaler.scale(loss).backward()
        # TODO: Refactor this ugliest code of they year
        self.trancate_gradients_and_step()

        with torch.no_grad():
            reduce_kl = cur_mask is None
            kl_dist = torch_ext.policy_kl(mu.detach(), sigma.detach(), old_mu_batch, old_sigma_batch, reduce_kl)
            if cur_mask is not None:
                kl_dist = (kl_dist * cur_mask).sum() / cur_mask.numel()  # / sum_mask

        self.diagnostics.mini_batch(
            self,
            {
                "values": value_preds_batch,
                "returns": return_batch,
                "new_neglogp": action_log_probs,
                "old_neglogp": old_action_log_probs_batch,
                "masks": cur_mask,
            },
            curr_e_clip,
            0,
        )

        self.train_result = (
            a_loss,
            c_loss,
            entropy,
            kl_dist,
            self.last_lr,
            lr_mul,
            mu.detach(),
            sigma.detach(),
            b_loss,
        )

    def train_actor_critic(self, input_dict):
        self.calc_gradients(input_dict)
        return self.train_result

    def reg_loss(self, mu):
        if self.bounds_loss_coef is not None:
            reg_loss = (mu * mu).sum(axis=-1)
        else:
            reg_loss = 0
        return reg_loss

    def bound_loss(self, mu):
        if self.bounds_loss_coef is not None:
            soft_bound = 1.1
            mu_loss_high = torch.clamp_min(mu - soft_bound, 0.0) ** 2
            mu_loss_low = torch.clamp_max(mu + soft_bound, 0.0) ** 2
            b_loss = (mu_loss_low + mu_loss_high).sum(axis=-1)
        else:
            b_loss = 0
        return b_loss
