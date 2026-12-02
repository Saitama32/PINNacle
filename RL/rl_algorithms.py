# Separate file for RL algorithms (e.g., rl_algorithms.py)

import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque, namedtuple
import math
from copy import copy
import matplotlib.pyplot as plt
from collections import defaultdict
from math import ceil
import statistics
from pathlib import Path
from contextlib import contextmanager
from RL.rl_utils.DQN_classes import DQN_optim, DQN_params
from comet_ml.integration.pytorch import watch
from RL.rl_utils.per_buffer import PrioritizedReplayBuffer, Transition, UniformReplayBuffer
from RL.rl_utils.per_offline import recalc_all_priorities_batched
from RL.rl_utils.metrics import collect_policy_metrics_by_seq_position
from RL.rl_utils.informativity_metrics import collect_chain_mc_metrics
from deepxde.optimizers.pytorch.soap import SOAP


EPS_START = 0.5
EPS_END = 0.05
EPS_DECAY = 100
TAU = 0.01

class DQNAgent:
    def __init__(self, n_observation=None, n_action=None, optimizer_dict=None, lr=1e-3, gamma=0.98, epsilon=1.0,
                 epsilon_decay=0.995, epsilon_min=0.01, memory_size=50000, batch_size=128, n_transitions_reinit = 2000, per_alpha =  0.6, per_beta0 = 0.4, device='cpu', exp=None,
                 warmup_updates: int = 100, recalc_batch_size: int = 32, success_frac = 0.2,
                 include_terminal_starts: bool = False,
                 use_prioritized_replay: bool = True,
                 use_soft_watkins: bool = True,
                 use_trust_region_masking: bool = True,
                 train_all_suffixes: bool = False,
                 parameter_target_mode: str = "legacy",
                 normalize_parameter_contribution: bool = False,
                 optimizer_loss_weight: float = 1.0,
                 parameter_loss_weight: float = 1.0,
                 network_normalization: str = "batchnorm",
                 group_norm_groups: int = 8,
                 model_snapshot_dir="rl_model_snapshots",
                 soft_watkins_lambda: float = 0.95,
                 soft_watkins_kappa: float = 0.9,
                 soft_watkins_seq_len: int = 12,
                 correct_optimizer_trace_index: bool = True,
                 agent_optimizer: str = "soap"):
        self.n_observation = n_observation
        self.n_action = n_action
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        self.batch_size = batch_size
        self.include_terminal_starts = include_terminal_starts
        self.use_prioritized_replay = use_prioritized_replay
        self.use_soft_watkins = use_soft_watkins
        self.use_trust_region_masking = use_trust_region_masking
        self.train_all_suffixes = bool(train_all_suffixes)
        self.parameter_target_mode = str(parameter_target_mode).lower()
        valid_parameter_target_modes = {
            "legacy",
            "global_one_step",
            "joint_soft_watkins",
            "per_parameter_soft_watkins",
        }
        if self.parameter_target_mode not in valid_parameter_target_modes:
            raise ValueError(
                "parameter_target_mode must be one of "
                f"{sorted(valid_parameter_target_modes)}, got "
                f"{parameter_target_mode!r}"
            )
        self.normalize_parameter_contribution = bool(
            normalize_parameter_contribution
        )
        self.optimizer_loss_weight = float(optimizer_loss_weight)
        self.parameter_loss_weight = float(parameter_loss_weight)
        for weight_name, weight_value in (
            ("optimizer_loss_weight", self.optimizer_loss_weight),
            ("parameter_loss_weight", self.parameter_loss_weight),
        ):
            if not math.isfinite(weight_value) or weight_value < 0.0:
                raise ValueError(
                    f"{weight_name} must be finite and non-negative, got "
                    f"{weight_value!r}"
                )
        if self.optimizer_loss_weight == 0.0 and self.parameter_loss_weight == 0.0:
            raise ValueError("At least one DQN loss weight must be positive")
        self.network_normalization = str(network_normalization).lower().replace(
            "_", ""
        )
        self.group_norm_groups = int(group_norm_groups)
        self.lambda_ = float(soft_watkins_lambda)
        self.kappa = float(soft_watkins_kappa)
        self.seq_len = int(soft_watkins_seq_len)
        if not 0.0 <= self.lambda_ < 1.0:
            raise ValueError(
                "soft_watkins_lambda must be in [0, 1), got "
                f"{soft_watkins_lambda!r}"
            )
        if not 0.0 <= self.kappa <= 1.0:
            raise ValueError(
                "soft_watkins_kappa must be in [0, 1], got "
                f"{soft_watkins_kappa!r}"
            )
        if self.seq_len < 1:
            raise ValueError(
                "soft_watkins_seq_len must be positive, got "
                f"{soft_watkins_seq_len!r}"
            )
        self.correct_optimizer_trace_index = bool(
            correct_optimizer_trace_index
        )
        self.agent_optimizer = str(agent_optimizer).lower()
        if self.agent_optimizer not in {"adam", "soap"}:
            raise ValueError(
                "agent_optimizer must be 'adam' or 'soap', got "
                f"{agent_optimizer!r}"
            )
        self.n_transitions_reinit = n_transitions_reinit
        self.steps_done = 0
        self.epsilon_step_offset = 0
        self.opt_count = 0
        self.opt_count_out = 0
        self.opt_count_for_reinit = 5
        self.model_snapshot_counter = 0
        self.optimizer_dict = optimizer_dict
        self.i2opt = {v: k for v, k in enumerate(optimizer_dict.keys())}
        uniq_params = list(set([x for xs in optimizer_dict.values() for x in xs]))
        self.i2params = {k: v for v, k in enumerate(uniq_params)}
        self.huberloss = nn.HuberLoss(reduction='none')
        self.opt_step = 0

        # e - greedly 
        self.slot_bootstrap_steps = 20     # первые N шагов нового запуска делаем повышенное ε
        self.slot_bootstrap_eps = 0.5

        # TD

        # --- TD-нормализация для параметров ---
        self.param_td_running_std = {}   # dict: key -> EMA(std)
        self.param_td_mom = 0.99
        self.param_td_eps = 1e-6

        # ---- Trust-region гиперпараметры ----
        self.tr_alpha = 2.0         # ширина «бокса» в σ TD-ошибки (2.0–3.0 ок)
        self.tr_eps   = 1e-6        # численная защита
        self.tr_mom   = 0.99        # EMA для бегущего std TD-ошибки
        self.td_running_std = 0.0   # буфер EMA(std(|δ|)) по батчам

        # PER
        self.per_alpha = per_alpha
        self.per_beta  = per_beta0
        self.per_beta_inc = (1.0 - per_beta0) / 100000.0
        if self.use_prioritized_replay:
            self.replay_buffer = PrioritizedReplayBuffer(memory_size, alpha=per_alpha)
        else:
            self.replay_buffer = UniformReplayBuffer(memory_size)

        # --- Success replay (один буфер, логическая подселекция) ---
        # Доля последовательностей, которые берем из успешных эпизодов
        self.success_frac = success_frac         # например, 30% батча
        # Порог по model_reward, > которого done==1 считаем успехом
        self.success_reward_threshold = 0.0
        # прокидываем порог в буфер
        self.replay_buffer.success_threshold = self.success_reward_threshold

        #warmup
        self.warmup_updates_total = warmup_updates
        self.warmup_updates_done = 0
        self.warmup_active = self.use_prioritized_replay and warmup_updates > 0
        self.recalc_done = not self.use_prioritized_replay
        self.recalc_batch_size = recalc_batch_size
        self.transition_counter = 0


        self.device = device
        self.exp = exp
        self.model_snapshot_dir = Path(model_snapshot_dir)
        epsilon_and_warmap_params = {
            "slot_bootstrap_steps": self.slot_bootstrap_steps,
            "slot_bootstrap_eps": self.slot_bootstrap_eps,
            "lambda": self.lambda_,
            "kappa": self.kappa,
            "seq_len": self.seq_len,
            "param_td_running_std": self.param_td_running_std,
            "param_td_mom": self.param_td_mom,
            "param_td_eps": self.param_td_eps,
            "tr_alpha": self.tr_alpha,
            "tr_eps": self.tr_eps,
            "tr_mom": self.tr_mom,
            "td_running_std": self.td_running_std,
            "warmup_updates": warmup_updates,
            "recalc_batch_size": recalc_batch_size,
            "EPS_START": EPS_START,
            "EPS_END": EPS_END,
            "EPS_DECAY": EPS_DECAY,
            "TAU": TAU,
            "use_prioritized_replay": self.use_prioritized_replay,
            "use_soft_watkins": self.use_soft_watkins,
            "use_trust_region_masking": self.use_trust_region_masking,
            "train_all_suffixes": self.train_all_suffixes,
            "parameter_target_mode": self.parameter_target_mode,
            "normalize_parameter_contribution": (
                self.normalize_parameter_contribution
            ),
            "optimizer_loss_weight": self.optimizer_loss_weight,
            "parameter_loss_weight": self.parameter_loss_weight,
            "network_normalization": self.network_normalization,
            "group_norm_groups": self.group_norm_groups,
            "correct_optimizer_trace_index": (
                self.correct_optimizer_trace_index
            ),
            "agent_optimizer": self.agent_optimizer,
        }
        if self.exp is not None:
            self.exp.log_parameters(epsilon_and_warmap_params)

        self.model_optim = DQN_optim(
            len(self.i2opt),
            normalization=self.network_normalization,
            group_norm_groups=self.group_norm_groups,
        ).to(device)
        self.model_params = DQN_params(self.optimizer_dict).to(device)
        # if self.exp is not None:
        #     watch(self.model_optim, log_step_interval = 200)
        #     watch(self.model_params, log_step_interval = 200)

        self.reinit_target()

        optimizer_class = SOAP if self.agent_optimizer == "soap" else optim.Adam
        self.optimizer_opt = optimizer_class(self.model_optim.parameters(), lr=lr)
        self.optimizer_params = optimizer_class(
            self.model_params.parameters(), lr=lr
        )

    @staticmethod
    @contextmanager
    def _evaluation_mode(*models):
        """Temporarily run inference without updating BatchNorm statistics."""
        unique_models = list(dict.fromkeys(models))
        training_modes = [model.training for model in unique_models]
        try:
            for model in unique_models:
                model.eval()
            yield
        finally:
            for model, was_training in zip(unique_models, training_modes):
                model.train(was_training)

    def reinit_target(self):
        self.target_model_optim = DQN_optim(
            len(self.i2opt),
            normalization=self.network_normalization,
            group_norm_groups=self.group_norm_groups,
        ).to(self.device)
        self.target_model_params = DQN_params(self.optimizer_dict).to(self.device)
        for param in self.target_model_optim.parameters():
            param.requires_grad = False
        for param in self.target_model_params.parameters():
            param.requires_grad = False
        self.target_model_optim.load_state_dict(self.model_optim.state_dict())
        self.target_model_optim.eval()
        self.target_model_params.load_state_dict(self.model_params.state_dict())
        self.target_model_params.eval()

    def start_epsilon_schedule(self):
        """Start epsilon decay from the current global metric step."""
        self.epsilon_step_offset = self.steps_done

    def get_epsilon_threshold(self):
        interaction_steps = max(0, self.steps_done - self.epsilon_step_offset)
        eps_threshold = EPS_END + (EPS_START - EPS_END) * math.exp(
            -1.0 * interaction_steps / EPS_DECAY
        )
        if interaction_steps < self.slot_bootstrap_steps:
            return self.slot_bootstrap_eps
        return eps_threshold

    def detach_transition(self, transition):
        def detach_item(item):
            if isinstance(item, torch.Tensor):
                return item.detach().clone()
            elif isinstance(item, tuple):
                return tuple(detach_item(subitem) for subitem in item)
            elif isinstance(item, dict):
                return {k: detach_item(v) for k, v in item.items()}
            elif isinstance(item, list): 
                return [detach_item(v) for v in item]
            else:
                return item

        return Transition(
            state=detach_item(transition.state),
            next_state=detach_item(transition.next_state),
            action=detach_item(transition.action),
            reward=detach_item(transition.reward),
            done=detach_item(transition.done),
            model_reward=detach_item(transition.model_reward),
            opt_model_i=detach_item(transition.opt_model_i)
        )
    
    def push_memory(self, rl_params, priority=None):
        tr = self.detach_transition(Transition(*rl_params))
        self.replay_buffer.push(
            tr.state, tr.next_state, tr.action, tr.reward, tr.done, tr.model_reward, tr.opt_model_i, coeff=1.5
        )

    def _stack_state(self, st):
        total = st['loss_total'].to(self.device)
        oper  = st['loss_oper'].to(self.device)
        bnd   = st['loss_bnd'].to(self.device)

        if 'delta' in st:
            delta = st['delta'].to(self.device)
        else:
            delta = torch.zeros_like(total)

        x = torch.stack((total, oper, bnd, delta), dim=0)   # (4,26,26)
        return x

    def _get_param_act_idx(self, action_i, pname):
        """
        Унифицируем разные форматы action:
        либо (optim_idx, {'epochs': idx, ...}), либо (optim_idx, epochs_idx, {param: idx})
        """
        if isinstance(action_i[1], dict):
            return int(action_i[1][pname])
        if pname == 'epochs':
            return int(action_i[1])
        return int(action_i[2][pname])

    # def deepcopy_replay_buffer_without_graph(self, buffer):
    #     clean_buffer = PrioritizedReplayBuffer(capacity=len(buffer.memory))
    #     for transition in buffer.memory:
    #         clean_buffer.push(*self.detach_transition(transition))
    #     return clean_buffer

    @staticmethod
    def _expand_all_suffixes(sequences, idxs, is_w, device):
        """Expand logical sequences into suffixes with unit total weight each."""
        expanded_sequences = []
        expanded_idxs = []
        expanded_is_w = []
        multiplicity_weights = []

        for sequence, start_idx, sequence_is_w in zip(
            sequences,
            idxs.detach().cpu().tolist(),
            is_w.detach().cpu().tolist(),
        ):
            suffix_count = len(sequence)
            if suffix_count == 0:
                raise RuntimeError("Cannot expand an empty replay sequence")
            suffix_weight = 1.0 / suffix_count
            for suffix_start in range(suffix_count):
                expanded_sequences.append(sequence[suffix_start:])
                expanded_idxs.append(start_idx + suffix_start)
                expanded_is_w.append(sequence_is_w)
                multiplicity_weights.append(suffix_weight)

        return (
            expanded_sequences,
            torch.tensor(expanded_idxs, dtype=torch.long, device=device),
            torch.tensor(expanded_is_w, dtype=torch.float, device=device),
            torch.tensor(
                multiplicity_weights, dtype=torch.float, device=device
            ),
        )

    @staticmethod
    def _aggregate_priorities_by_index(idxs, priorities, eps):
        """Keep the largest sampled TD priority for every replay index."""
        priority_by_index = {}
        for index, priority in zip(
            idxs.detach().cpu().tolist(),
            priorities.detach().cpu().tolist(),
        ):
            priority_by_index[index] = max(
                priority_by_index.get(index, eps),
                float(priority),
            )
        return (
            torch.tensor(list(priority_by_index.keys()), dtype=torch.long),
            torch.tensor(list(priority_by_index.values()), dtype=torch.float),
        )

    @staticmethod
    def _weighted_mean(values, weights):
        values = values.float()
        weights = weights.to(device=values.device, dtype=values.dtype)
        return (values * weights).sum() / weights.sum().clamp_min(1e-8)

    @staticmethod
    def _weighted_quantile(values, weights, quantile):
        values = values.detach().float().reshape(-1)
        weights = weights.detach().to(
            device=values.device, dtype=values.dtype
        ).reshape(-1)
        if values.numel() == 0:
            raise ValueError("Cannot calculate a weighted quantile of no values")
        order = torch.argsort(values)
        sorted_values = values[order]
        sorted_weights = weights[order]
        cutoff = float(quantile) * sorted_weights.sum()
        index = torch.searchsorted(
            sorted_weights.cumsum(dim=0), cutoff, right=False
        ).clamp_max(sorted_values.numel() - 1)
        return sorted_values[index]

    def _sample_sequences(self, batch_size, L, uniform: bool, beta=None):
        """
        Сэмплируем последовательности из буфера.
        - При uniform=True (warmup) берём только обычные sequence-выборки.
        - При uniform=False (основное обучение) мешаем:
            * часть батча из обычного PER (по приоритетам)
            * часть батча из успешных эпизодов (success_sequences),
              если такие есть и success_frac > 0.
        """
        rb = self.replay_buffer

        # --- Warmup: только uniform-выборка ---
        # PER warmup deliberately excludes success replay. In the no-PER
        # ablation uniform sampling is the main policy, so success replay is
        # still mixed below exactly as in the full agent.
        if uniform and self.use_prioritized_replay:
            seqs, idxs, is_w = rb.sample_sequences(
                batch_size,
                L,
                beta=None,
                uniform=True,
                device=self.device,
                include_terminal_starts=self.include_terminal_starts,
            )
            multiplicity_weights = torch.ones(
                batch_size, dtype=torch.float, device=self.device
            )
            return seqs, idxs, is_w, multiplicity_weights, seqs

        # --- Основной режим: PER + при необходимости success-эпизоды ---
        main_uniform = not self.use_prioritized_replay
        main_beta = None if main_uniform else beta

        if self.success_frac <= 0.0 or not rb.success_indexes:
            # если success-режим выключен или ещё нет успешных эпизодов
            seqs, idxs, is_w = rb.sample_sequences(
                batch_size,
                L,
                beta=main_beta,
                uniform=main_uniform,
                device=self.device,
                include_terminal_starts=self.include_terminal_starts,
            )
            multiplicity_weights = torch.ones(
                batch_size, dtype=torch.float, device=self.device
            )
            return seqs, idxs, is_w, multiplicity_weights, seqs

        # Сколько последовательностей взять из success-эпизодов
        n_succ = int(batch_size * self.success_frac)
        n_succ = max(1, n_succ)           # минимум одна
        n_succ = min(n_succ, batch_size)  # но не больше батча

        n_main = batch_size - n_succ
        if n_main <= 0:
            # крайний случай: весь батч из success
            n_main = 0
            n_succ = batch_size

        seqs_all = []
        idxs_all = []
        isw_all  = []
        multiplicity_all = []
        logical_seqs = []

        # 1) Основная часть — обычный PER по стартовым индексам
        if n_main > 0:
            main_seqs, main_idxs, main_is_w = rb.sample_sequences(
                n_main,
                L,
                beta=main_beta,
                uniform=main_uniform,
                device=self.device,
                include_terminal_starts=self.include_terminal_starts,
            )
            seqs_all.extend(main_seqs)
            logical_seqs.extend(main_seqs)
            idxs_all.append(main_idxs.to(torch.long))
            isw_all.append(main_is_w.to(self.device))
            multiplicity_all.append(torch.ones(
                n_main, dtype=torch.float, device=self.device
            ))

        # 2) Success-последовательности (равномерно по success_indexes)
        if n_succ > 0:
            (
                succ_seqs,
                succ_idxs,
                succ_is_w,
                succ_full_prefixes,
            ) = rb.sample_success_sequences(
                n_succ,
                L,
                device=self.device,
                include_terminal_starts=self.include_terminal_starts,
                full_prefix=self.train_all_suffixes,
                return_full_prefixes=True,
            )
            logical_seqs.extend(succ_full_prefixes)
            if self.train_all_suffixes:
                (
                    suffix_seqs,
                    suffix_idxs,
                    suffix_is_w,
                    suffix_multiplicity,
                ) = self._expand_all_suffixes(
                    succ_seqs, succ_idxs, succ_is_w, self.device
                )
                seqs_all.extend(suffix_seqs)
                idxs_all.append(suffix_idxs)
                isw_all.append(suffix_is_w)
                multiplicity_all.append(suffix_multiplicity)
            else:
                seqs_all.extend(succ_seqs)
                idxs_all.append(succ_idxs.to(torch.long))
                isw_all.append(succ_is_w.to(self.device))
                multiplicity_all.append(torch.ones(
                    n_succ, dtype=torch.float, device=self.device
                ))

        # 3) Склеиваем индексы и веса в тензоры
        idxs_cat = torch.cat(idxs_all, dim=0)
        isw_cat  = torch.cat(isw_all, dim=0)
        multiplicity_cat = torch.cat(multiplicity_all, dim=0)

        # На всякий случай контролируем длину
        if not self.train_all_suffixes:
            assert len(seqs_all) == batch_size, (
                f"Expected {batch_size} seqs, got {len(seqs_all)}"
            )
        expected_weight = torch.tensor(
            float(batch_size), dtype=torch.float, device=self.device
        )
        assert torch.isclose(multiplicity_cat.sum(), expected_weight), (
            "Expanded suffix weights must preserve the logical batch size"
        )
        assert len(logical_seqs) == batch_size, (
            f"Expected {batch_size} logical sequences, got {len(logical_seqs)}"
        )

        return seqs_all, idxs_cat, isw_cat, multiplicity_cat, logical_seqs

    

    def _greedy_mask(self, s_batch, a_batch):
    # s_batch: Tensor[B, ..., 26,26], a_batch: LongTensor[B]
        with self._evaluation_mode(self.model_optim), torch.no_grad():
            _, q_all = self.model_optim(s_batch)       # [B, A]
            a_star = q_all.argmax(dim=1)               # [B]
        return (a_batch == a_star)                     # [B] bool

    def _joint_greedy_mask(self, seq):
        """Return whether every component of each recorded action is greedy."""
        states = torch.stack([self._stack_state(tr.state) for tr in seq])
        optimizer_actions = torch.tensor(
            [tr.action[0] for tr in seq],
            dtype=torch.long,
            device=self.device,
        )
        optimizer_names = [
            self.i2opt[int(action.item())] for action in optimizer_actions
        ]

        with self._evaluation_mode(
            self.model_optim, self.model_params
        ), torch.no_grad():
            hidden, optimizer_q = self.model_optim(states)
            parameter_q = self.model_params(hidden, optimizer_names)

        joint_greedy = optimizer_actions == optimizer_q.argmax(dim=1)
        for index, transition in enumerate(seq):
            if not bool(joint_greedy[index].item()):
                continue
            for parameter_name, values in parameter_q[index].items():
                recorded_choice = self._get_param_act_idx(
                    transition.action, parameter_name
                )
                if recorded_choice != int(values.argmax().item()):
                    joint_greedy[index] = False
                    break
        return joint_greedy

    def _parameter_greedy_masks(self, seq, parameter_names):
        """Build optimizer-plus-parameter masks in one network forward."""
        states = torch.stack([self._stack_state(tr.state) for tr in seq])
        optimizer_actions = torch.tensor(
            [tr.action[0] for tr in seq],
            dtype=torch.long,
            device=self.device,
        )
        optimizer_names = [
            self.i2opt[int(action.item())] for action in optimizer_actions
        ]

        with self._evaluation_mode(
            self.model_optim, self.model_params
        ), torch.no_grad():
            hidden, optimizer_q = self.model_optim(states)
            parameter_q = self.model_params(hidden, optimizer_names)

        optimizer_greedy = optimizer_actions == optimizer_q.argmax(dim=1)
        masks = {}
        for parameter_name in parameter_names:
            parameter_greedy = optimizer_greedy.clone()
            for index, transition in enumerate(seq):
                if not bool(parameter_greedy[index].item()):
                    continue
                values = parameter_q[index].get(parameter_name)
                if values is None:
                    # The component is not part of this optimizer's action.
                    continue
                recorded_choice = self._get_param_act_idx(
                    transition.action, parameter_name
                )
                if recorded_choice != int(values.argmax().item()):
                    parameter_greedy[index] = False
            masks[parameter_name] = parameter_greedy
        return masks

    def _parameter_greedy_mask(self, seq, parameter_name):
        """Check optimizer and one named parameter against the greedy policy."""
        return self._parameter_greedy_masks(
            seq, [parameter_name]
        )[parameter_name]

    def _soft_watkins_target_from_mask(self, seq, gamma, greedy_mask):
        """Build one shared-reward return using the supplied trace mask."""
        return self._soft_watkins_targets_from_masks(
            seq, gamma, {"target": greedy_mask}
        )["target"]

    def _soft_watkins_trace_weights(self, greedy_mask):
        """Return the unnormalized lambda/Watkins weights for one trace."""
        trace_values = torch.where(
            greedy_mask,
            torch.ones_like(greedy_mask, dtype=torch.float),
            torch.full_like(greedy_mask, self.kappa, dtype=torch.float),
        )
        weights = []
        trace_prefix = torch.tensor(1.0, device=greedy_mask.device)
        for horizon in range(len(greedy_mask)):
            if horizon > 0:
                # The first action is being evaluated. Only subsequent
                # behavior determines how much distant credit reaches it.
                trace_prefix = trace_prefix * trace_values[horizon]
            weights.append(
                (1.0 - self.lambda_)
                * (self.lambda_ ** horizon)
                * trace_prefix
            )
        return torch.stack(weights)

    def _soft_watkins_targets_from_masks(
        self, seq, gamma, greedy_masks, return_diagnostics=False
    ):
        """Reuse n-step returns while mixing several independent traces."""
        next_states = torch.stack([
            self._stack_state(tr.next_state) for tr in seq
        ])
        rewards = torch.tensor(
            [tr.reward for tr in seq], dtype=torch.float, device=self.device
        )
        dones = torch.tensor(
            [tr.done != 0 for tr in seq],
            dtype=torch.bool,
            device=self.device,
        )

        n_step_returns = []
        discounted_reward = torch.zeros((), device=self.device)
        discount = torch.tensor(1.0, device=self.device)
        for horizon in range(len(seq)):
            discounted_reward = (
                discounted_reward + discount * rewards[horizon]
            )
            if dones[horizon]:
                bootstrap = torch.zeros((), device=self.device)
            else:
                with self._evaluation_mode(
                    self.model_optim, self.target_model_optim
                ), torch.no_grad():
                    _, online_q = self.model_optim(
                        next_states[horizon:horizon + 1]
                    )
                    next_action = online_q.argmax(dim=1)
                    _, target_q = self.target_model_optim(
                        next_states[horizon:horizon + 1]
                    )
                    bootstrap = target_q.gather(
                        1, next_action.view(-1, 1)
                    ).squeeze()
            n_step_returns.append(
                discounted_reward + (discount * gamma) * bootstrap
            )
            discount = discount * gamma

        targets = {}
        for name, greedy_mask in greedy_masks.items():
            weights = self._soft_watkins_trace_weights(greedy_mask)
            mixed_return = torch.zeros((), device=self.device)
            weight_sum = torch.zeros((), device=self.device)
            weighted_return_length = torch.zeros((), device=self.device)
            for horizon, (weight, n_step_return) in enumerate(
                zip(weights, n_step_returns)
            ):
                # Keep the target accumulation order unchanged; the new
                # diagnostic must not alter training numerics.
                mixed_return = mixed_return + weight * n_step_return
                weight_sum = weight_sum + weight
                weighted_return_length = (
                    weighted_return_length + weight * (horizon + 1)
                )
            mixed_return = mixed_return / weight_sum.clamp_min(1e-3)
            result = (
                mixed_return.detach(),
                weight_sum.detach(),
            )
            if return_diagnostics:
                effective_horizon = (
                    weighted_return_length / weight_sum.clamp_min(1e-3)
                )
                result = result + (effective_horizon.detach(),)
            targets[name] = result
        return targets

    def _joint_soft_watkins_target(self, seq, gamma):
        """Soft-Watkins return whose trace follows the complete joint policy."""
        joint_greedy = self._joint_greedy_mask(seq)
        return self._soft_watkins_target_from_mask(seq, gamma, joint_greedy)

    def _per_parameter_soft_watkins_target(
        self, seq, gamma, parameter_name
    ):
        """Soft-Watkins return for one factor of the composite action."""
        return self._per_parameter_soft_watkins_targets(
            seq, gamma, [parameter_name]
        )[parameter_name]

    def _per_parameter_soft_watkins_targets(
        self, seq, gamma, parameter_names, return_diagnostics=False
    ):
        """Calculate independent parameter traces for one sampled sequence."""
        masks = self._parameter_greedy_masks(seq, parameter_names)
        return self._soft_watkins_targets_from_masks(
            seq,
            gamma,
            masks,
            return_diagnostics=return_diagnostics,
        )

    @staticmethod
    def _gradient_affinity(loss_a, loss_b, parameters, eps=1e-12):
        """Cosine and norms of two losses on the same parameter collection."""
        parameters = tuple(
            parameter for parameter in parameters if parameter.requires_grad
        )
        gradients_a = torch.autograd.grad(
            loss_a,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )
        gradients_b = torch.autograd.grad(
            loss_b,
            parameters,
            retain_graph=True,
            allow_unused=True,
        )

        dot = torch.zeros((), device=loss_a.device)
        norm_a_sq = torch.zeros((), device=loss_a.device)
        norm_b_sq = torch.zeros((), device=loss_a.device)
        for gradient_a, gradient_b in zip(gradients_a, gradients_b):
            if gradient_a is not None:
                norm_a_sq = norm_a_sq + gradient_a.detach().pow(2).sum()
            if gradient_b is not None:
                norm_b_sq = norm_b_sq + gradient_b.detach().pow(2).sum()
            if gradient_a is not None and gradient_b is not None:
                dot = dot + (gradient_a.detach() * gradient_b.detach()).sum()

        norm_a = norm_a_sq.sqrt()
        norm_b = norm_b_sq.sqrt()
        denominator = norm_a * norm_b
        if float(denominator.item()) <= eps:
            cosine = torch.zeros((), device=loss_a.device)
        else:
            cosine = dot / denominator
        return (
            float(cosine.item()),
            float(norm_a.item()),
            float(norm_b.item()),
        )

    def _reduce_parameter_contributions(
        self, loss_sum, td_sum, parameter_count
    ):
        """Optionally make each joint action independent of its arity."""
        if not self.normalize_parameter_contribution:
            return loss_sum, td_sum
        denominator = max(int(parameter_count), 1)
        return loss_sum / denominator, td_sum / denominator

    def _soft_watkins_targets(
        self, seq, gamma, return_diagnostics=False
    ):
        states      = torch.stack([self._stack_state(tr.state)      for tr in seq])
        next_states = torch.stack([self._stack_state(tr.next_state) for tr in seq])
        actions     = torch.tensor([tr.action[0] for tr in seq], dtype=torch.long, device=self.device)
        rewards     = torch.tensor([tr.reward   for tr in seq], dtype=torch.float, device=self.device)
        dones       = torch.tensor([(tr.done!=0) for tr in seq], dtype=torch.bool, device=self.device)

        # --- ПРАВИЛЬНОЕ накапливание G^{(n)} ---
        Gn = []
        ret = torch.zeros((), device=self.device)
        pow_ = torch.tensor(1.0, device=self.device)            # = γ^0 на старте
        sum_w = torch.zeros((), device=self.device)
        weighted_return_length = torch.zeros((), device=self.device)
        for n in range(len(seq)):                               # n=0..N-1  => (n+1)-step
            ret = ret + pow_ * rewards[n]                       # += γ^n * r_{t+1+n}
            if not dones[n]:
                with self._evaluation_mode(
                    self.model_optim, self.target_model_optim
                ), torch.no_grad():
                    _, q_on_next  = self.model_optim(next_states[n:n+1])
                    a_star        = q_on_next.argmax(dim=1)
                    _, q_tg_next  = self.target_model_optim(next_states[n:n+1])
                    boot = q_tg_next.gather(1, a_star.view(-1,1)).squeeze()  
            else:
                boot = torch.zeros((), device=self.device)
            Gn.append(ret + (pow_ * gamma) * boot)              # + γ^{n+1} * boot
            pow_ = pow_ * gamma                                 # γ^{n+1} к следующему шагу

        greedy_mask = self._greedy_mask(states, actions)
        g_vals = torch.where(greedy_mask, torch.ones_like(rewards), torch.full_like(rewards, self.kappa))
        G_lambda = torch.zeros((), device=self.device)
        g_prefix = torch.tensor(1.0, device=self.device)
        for n in range(len(seq)):  # n=0..N-1  => (n+1)-step
            if n > 0:
                # Correct Watkins indexing gates a longer return with the
                # intervening action at t+n. The legacy branch is retained
                # only as an explicit ablation of the historical behavior.
                trace_index = (
                    n if self.correct_optimizer_trace_index else n - 1
                )
                g_prefix = g_prefix * g_vals[trace_index]
            w_n = (1.0 - self.lambda_) * (self.lambda_ ** n) * g_prefix
            G_lambda = G_lambda + w_n * Gn[n]
            sum_w = sum_w + w_n
            weighted_return_length = (
                weighted_return_length + w_n * (n + 1)
            )

        G_lambda = G_lambda / sum_w.clamp_min(1e-3)
        result = (G_lambda.detach(), sum_w.detach())
        if return_diagnostics:
            effective_horizon = (
                weighted_return_length / sum_w.clamp_min(1e-3)
            )
            result = result + (effective_horizon.detach(),)
        return result

    def _one_step_optimizer_targets(self, next_state, reward, done):
        """Historical one-step Double-DQN target used before soft Watkins."""
        with self._evaluation_mode(
            self.model_optim, self.target_model_optim
        ), torch.no_grad():
            _, q_next_online = self.model_optim(next_state)
            next_actions = q_next_online.argmax(dim=1)
            _, q_next_target = self.target_model_optim(next_state)
            q_next = q_next_target.gather(1, next_actions.view(-1, 1)).squeeze(1)
            return reward + (1.0 - done) * self.gamma * q_next

    def _trust_region_keep_mask(self, q_sa, y_opt, state, action_o):
        """Return the optimizer-loss keep mask and TD scale diagnostics."""
        delta = (y_opt - q_sa).detach()
        sigma_batch = delta.std().clamp_min(self.tr_eps).item()
        self.td_running_std = (
            self.tr_mom * self.td_running_std
            + (1.0 - self.tr_mom) * sigma_batch
        )
        sigma = max(sigma_batch, self.td_running_std, self.tr_eps)
        sigma_t = torch.full_like(q_sa, fill_value=sigma)

        if not self.use_trust_region_masking:
            drop = torch.zeros_like(q_sa, dtype=torch.bool)
            return drop, torch.ones_like(q_sa), sigma_t, sigma

        with self._evaluation_mode(
            self.target_model_optim
        ), torch.no_grad():
            _, q_opt_target = self.target_model_optim(state)
        q_target_sa = q_opt_target.gather(1, action_o.view(-1, 1)).squeeze(1)
        gap = q_sa.detach() - q_target_sa
        too_far = gap.abs() > (self.tr_alpha * sigma_t)
        moving_away = torch.sign(gap) != torch.sign(q_sa.detach() - y_opt.detach())
        drop = too_far & moving_away
        return drop, (~drop).float(), sigma_t, sigma

    
    def optim_(self, iters=1):
        """
        PER + Double DQN + Dueling.
        За один вызов делает `iters` батч-обновлений из приоритезированного буфера.
        Возвращает два списка средних лоссов (голова оптимизатора и суммарно по параметрам).
        """
        loss_arr_optim_class, loss_arr_param = [], []
        all_rewards, all_dones = [], []
        all_metric_weights = []
        model_reward_values = []
        model_reward_weights = []
        chain_mc_metric_values = defaultdict(list)
        encoder_grad_cosines = []
        encoder_grad_norms_optim = []
        encoder_grad_norms_param = []
        param_to_optim_loss_ratios = []
        encoder_grad_norm_ratios = []
        priority_opt_means = []
        priority_param_means = []
        optimizer_effective_horizons = []
        ppsw_effective_horizons = []

        for _ in range(iters):
            if len(self.replay_buffer) < self.batch_size:
                break

            if self.warmup_active:
                (
                    seqs,
                    idxs,
                    is_w,
                    multiplicity_weights,
                    logical_seqs,
                ) = self._sample_sequences(
                    self.batch_size, self.seq_len, uniform=True, beta=None
                )
                is_w = is_w.to(self.device)           # единицы
            else:
                (
                    seqs,
                    idxs,
                    is_w,
                    multiplicity_weights,
                    logical_seqs,
                ) = self._sample_sequences(
                    self.batch_size,
                    self.seq_len,
                    uniform=not self.use_prioritized_replay,
                    beta=self.per_beta if self.use_prioritized_replay else None,
                )
                if self.use_prioritized_replay:
                    self.per_beta = min(1.0, self.per_beta + self.per_beta_inc)
                is_w = is_w.to(self.device)
            multiplicity_weights = multiplicity_weights.to(self.device)

            policy_position_metrics = collect_policy_metrics_by_seq_position(
                self, logical_seqs
            )

            first_trs = [seq[0] for seq in seqs]

            state, next_state, action, reward, done, model_reward, opt_model_i = zip(*[
                (tr.state, tr.next_state, tr.action, tr.reward, tr.done, tr.model_reward, tr.opt_model_i)
                for tr in first_trs
            ])

            B = len(first_trs)

            state  = torch.stack([self._stack_state(s)  for s in state])      # (B,2,26,26)
            next_state = torch.stack([self._stack_state(s2) for s2 in next_state])
            reward   = torch.tensor(reward, dtype=torch.float, device=self.device)              # (B,)
            done_raw = torch.tensor(done, dtype=torch.int8, device=self.device)    # сохраняем знак для метрик
            done = (done_raw != 0).float()        
            action_o = torch.tensor([a[0] for a in action], dtype=torch.long, device=self.device)
            model_reward = torch.FloatTensor(model_reward).to(self.device)
            opt_model_i = torch.IntTensor(opt_model_i).to(self.device)

            # --- OPTIMIZER HEAD: текущие Q(s_t,a_t)
            hidden_cur, q_opt_cur = self.model_optim(state)
            q_sa = q_opt_cur.gather(1, action_o.view(-1,1)).squeeze(1)

            # --- SOFT/WATKINS G^{λ,κ} на каждый элемент батча из своей последовательности ---
            if self.use_soft_watkins:
                with torch.no_grad():
                    soft_watkins_targets = [
                        self._soft_watkins_targets(
                            seq, self.gamma, return_diagnostics=True
                        )
                        for seq in seqs
                    ]
                    (
                        y_opt_list,
                        lambda_weight_list,
                        optimizer_horizon_list,
                    ) = zip(*soft_watkins_targets)
                y_opt = torch.stack(y_opt_list, dim=0)
                lambda_weight = torch.stack(lambda_weight_list, dim=0)
                optimizer_effective_horizons.append(float(
                    self._weighted_mean(
                        torch.stack(optimizer_horizon_list),
                        multiplicity_weights,
                    ).item()
                ))
            else:
                y_opt = self._one_step_optimizer_targets(next_state, reward, done)
                lambda_weight = torch.ones(B, dtype=torch.float, device=self.device)

            tr_mask_drop, tr_keep, sigma_t, sigma = self._trust_region_keep_mask(
                q_sa, y_opt, state, action_o
            )

            # --- применяем маску к лоссу оптимизаторной головы ---
            per_sample_loss_opt = self.huberloss(input=q_sa, target=y_opt) * is_w
            weighted_keep = tr_keep * multiplicity_weights
            loss_denominator = weighted_keep.sum().clamp_min(1.0)
            loss_opt = (
                per_sample_loss_opt * weighted_keep
            ).sum() / loss_denominator


            td_opt_abs = (q_sa - y_opt).abs().detach()
            td_opt_abs = td_opt_abs * tr_keep + self.tr_eps  

            # --- PARAM HEADS: Double per-parameter ---
            opt_names = [self.i2opt[int(i.item())] for i in action_o]
            q_params_cur = self.model_params(hidden_cur, opt_names)
            q_params_next_on = None
            q_params_next_tg = None
            shared_parameter_targets = None
            if self.parameter_target_mode == "legacy":
                with self._evaluation_mode(
                    self.model_optim,
                    self.target_model_optim,
                    self.model_params,
                    self.target_model_params,
                ), torch.no_grad():
                    hidden_next_on, _ = self.model_optim(next_state)
                    hidden_next_tg, _ = self.target_model_optim(next_state)
                    q_params_next_on = self.model_params(
                        hidden_next_on, opt_names
                    )
                    q_params_next_tg = self.target_model_params(
                        hidden_next_tg, opt_names
                    )
            elif self.parameter_target_mode == "global_one_step":
                shared_parameter_targets = self._one_step_optimizer_targets(
                    next_state, reward, done
                )
            elif self.parameter_target_mode == "joint_soft_watkins":
                with torch.no_grad():
                    joint_targets = [
                        self._joint_soft_watkins_target(seq, self.gamma)
                        for seq in seqs
                    ]
                    shared_parameter_targets = torch.stack([
                        target for target, _ in joint_targets
                    ])

            per_parameter_targets = None
            if self.parameter_target_mode == "per_parameter_soft_watkins":
                with torch.no_grad():
                    per_parameter_targets = []
                    sample_effective_horizons = []
                    for index, seq in enumerate(seqs):
                        target_results = (
                            self._per_parameter_soft_watkins_targets(
                                seq,
                                self.gamma,
                                self.optimizer_dict[opt_names[index]],
                                return_diagnostics=True,
                            )
                        )
                        per_parameter_targets.append({
                            parameter_name: result[0]
                            for parameter_name, result in target_results.items()
                        })
                        sample_effective_horizons.append(torch.stack([
                            result[2] for result in target_results.values()
                        ]).mean())
                    ppsw_effective_horizons.append(float(
                        self._weighted_mean(
                            torch.stack(sample_effective_horizons),
                            multiplicity_weights,
                        ).item()
                    ))

            loss_param_items, td_param_items = [], []
            for i in range(B):
                lp_sum = torch.tensor(0.0, device=self.device)
                td_sum = 0.0
                for pname in self.optimizer_dict[opt_names[i]]:
                    act_idx = self._get_param_act_idx(action[i], pname)
                    q_curr  = q_params_cur[i][pname][act_idx]

                    if self.parameter_target_mode == "legacy":
                        q_next_on = q_params_next_on[i][pname]
                        a_next_p = int(q_next_on.argmax().item())
                        q_next_tg = q_params_next_tg[i][pname][a_next_p]
                        y_p = (
                            reward[i]
                            + (1.0 - done[i]) * self.gamma * q_next_tg
                        )
                    elif self.parameter_target_mode == (
                        "per_parameter_soft_watkins"
                    ):
                        y_p = per_parameter_targets[i][pname]
                    else:
                        y_p = shared_parameter_targets[i]
                    delta_p_raw = (y_p - q_curr).detach()  

                    sigma_batch_p = float(delta_p_raw.abs().clamp_min(self.param_td_eps).item())
                    key = (opt_names[i], pname) 
                    prev = self.param_td_running_std.get(key, sigma_batch_p)
                    ema  = self.param_td_mom * prev + (1.0 - self.param_td_mom) * sigma_batch_p
                    self.param_td_running_std[key] = ema
                    sigma_p = max(ema, sigma_batch_p, self.param_td_eps)

                    delta_p_norm = (y_p - q_curr) / sigma_p
                    lp = self.huberloss(input=delta_p_norm, target=torch.zeros_like(delta_p_norm)) * is_w[i]
                    lp_sum = lp_sum + (lp * tr_keep[i])
                    td_sum += float((q_curr - y_p).abs().item() / sigma_p)
                lp_sum, td_sum = self._reduce_parameter_contributions(
                    lp_sum,
                    td_sum,
                    len(self.optimizer_dict[opt_names[i]]),
                )
                loss_param_items.append(lp_sum)
                td_param_items.append(td_sum)

            loss_param = (
                torch.stack(loss_param_items) * multiplicity_weights
            ).sum() / loss_denominator

            # --- шаг оптимизации ---
            self.optimizer_opt.zero_grad()
            self.optimizer_params.zero_grad()
            (
                encoder_grad_cosine,
                encoder_grad_norm_optim,
                encoder_grad_norm_param,
            ) = self._gradient_affinity(
                loss_opt,
                loss_param,
                self.model_optim.encoder.parameters(),
            )
            encoder_grad_cosines.append(encoder_grad_cosine)
            encoder_grad_norms_optim.append(encoder_grad_norm_optim)
            encoder_grad_norms_param.append(encoder_grad_norm_param)
            param_to_optim_loss_ratios.append(
                float(loss_param.detach().item())
                / max(float(loss_opt.detach().item()), self.tr_eps)
            )
            encoder_grad_norm_ratios.append(
                encoder_grad_norm_param
                / max(encoder_grad_norm_optim, self.tr_eps)
            )
            total_loss = (
                self.optimizer_loss_weight * loss_opt
                + self.parameter_loss_weight * loss_param
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model_optim.parameters(), 10.0)
            torch.nn.utils.clip_grad_norm_(self.model_params.parameters(), 10.0)
            self.optimizer_opt.step()
            self.optimizer_params.step()

            new_priors = None
            if self.use_prioritized_replay:
                with torch.no_grad():
                    td_param_abs = torch.as_tensor(
                        td_param_items, dtype=torch.float, device=self.device
                    )
                    td_param_abs = td_param_abs * tr_keep + self.tr_eps
                    priority_opt_means.append(float(
                        self._weighted_mean(
                            td_opt_abs, multiplicity_weights
                        ).item()
                    ))
                    priority_param_means.append(float(
                        self._weighted_mean(
                            td_param_abs, multiplicity_weights
                        ).item()
                    ))
                    new_priors = td_opt_abs + td_param_abs
                if self.train_all_suffixes:
                    unique_idxs, unique_priors = self._aggregate_priorities_by_index(
                        idxs, new_priors, self.tr_eps
                    )
                    self.replay_buffer.update_priorities(
                        unique_idxs, unique_priors
                    )
                else:
                    self.replay_buffer.update_priorities(idxs, new_priors.cpu())

            if self.warmup_active:
                self.warmup_updates_done += 1
                if self.warmup_updates_done >= self.warmup_updates_total and not self.recalc_done:
                    print(f"Warmup finished: {self.warmup_updates_done} updates. Recalculating priorities offline...")
                    recalc_all_priorities_batched(self, batch_size=self.recalc_batch_size)
                    self.recalc_done = True
                    self.warmup_active = False

            # --- периодическое обновление таргет-сетей (как у тебя) ---
            print("\nRL optimization is complete!\n")
            self.transition_counter += self.batch_size
            

            # периодическая реинициализация таргет-сетей (как у тебя)
            if self.transition_counter >= self.n_transitions_reinit:
                print("REINIT TARGET")
                self.reinit_target()
                self.transition_counter = 0

            loss_arr_optim_class.append(float(loss_opt.item()))
            loss_arr_param.append(float(loss_param.item()))

            with torch.no_grad():
                delta_raw  = (y_opt - q_sa).detach()
                delta_norm = (delta_raw / sigma_t)

                mean_abs_delta_norm = float(
                    self._weighted_mean(
                        delta_norm.abs(), multiplicity_weights
                    ).item()
                )
                sigma_td = float(sigma)
                q_abs_mean = float(
                    self._weighted_mean(q_sa.abs(), multiplicity_weights).item()
                )
                y_opt_mean = float(
                    self._weighted_mean(y_opt.abs(), multiplicity_weights).item()
                )
                lambda_weight_mean = float(
                    self._weighted_mean(
                        lambda_weight, multiplicity_weights
                    ).item()
                )
                lambda_weight_min = float(lambda_weight.min().item())
                lambda_weight_max = float(lambda_weight.max().item())

                # tr_drop_frac у тебя уже есть как drop_frac
                # seq_avg_len у тебя уже есть как avg_len

                prio_p95 = None
                if new_priors is not None:
                    prio_p95 = float(self._weighted_quantile(
                        new_priors, multiplicity_weights, 0.95
                    ).item())

                greedy_actions = q_opt_cur.argmax(dim=1)
                action_diagnostics = {}
                for action_idx, optim_name in self.i2opt.items():
                    action_mask = action_o == action_idx
                    action_count = int(action_mask.sum().item())
                    action_diagnostics[
                        f"train_policy/greedy_frac/{optim_name}"
                    ] = float(self._weighted_mean(
                        (greedy_actions == action_idx).float(),
                        multiplicity_weights,
                    ).item())
                    action_diagnostics[
                        f"train_q/{optim_name}/mean_all_states"
                    ] = float(self._weighted_mean(
                        q_opt_cur[:, action_idx], multiplicity_weights
                    ).item())

                    if action_count == 0:
                        continue

                    action_diagnostics[
                        f"train_action/{optim_name}/target_mean"
                    ] = float(self._weighted_mean(
                        y_opt[action_mask], multiplicity_weights[action_mask]
                    ).item())

                chain_mc_metrics = collect_chain_mc_metrics(
                    self,
                    seqs,
                    q_sa,
                    self.gamma,
                    weights=multiplicity_weights,
                )
                for metric_name, metric_value in chain_mc_metrics.items():
                    chain_mc_metric_values[metric_name].append(metric_value)


            print(f"Loss for params: {loss_param}")
            print(f"Loss for optim: {loss_opt}")
            print(f"Weighted loss for both: {total_loss}")

            all_rewards.append(reward.detach().cpu())
            all_dones.append(done_raw.detach().cpu())
            all_metric_weights.append(multiplicity_weights.detach().cpu())

            agent_action_mask = opt_model_i >= 0
            model_reward_values.append(
                model_reward[agent_action_mask].detach().cpu().reshape(-1)
            )
            model_reward_weights.append(
                multiplicity_weights[agent_action_mask]
                .detach()
                .cpu()
                .reshape(-1)
            )


            drop_frac = float(self._weighted_mean(
                tr_mask_drop.float(), multiplicity_weights
            ).item())

            delta_raw = (y_opt - q_sa).detach()
            mean_abs_delta = float(self._weighted_mean(
                delta_raw.abs(), multiplicity_weights
            ).item())

            lens = [len(seq) for seq in logical_seqs]
            frac_len_gt1 = sum(l > 1 for l in lens) / max(len(lens), 1)
            avg_len = (sum(lens) / max(len(lens), 1))


            # seqs: список последовательностей, каждая <= L
            # Посчитаем, сколько из них заканчиваются success-терминалом

            count_seq_success = 0
            count_seq_total   = len(logical_seqs)

            for seq in logical_seqs:
                last = seq[-1]
                # тот же критерий успеха, что использует буфер
                if (last.done == 1) and (last.model_reward > self.success_reward_threshold):
                    count_seq_success += 1

            frac_seq_success = count_seq_success / max(count_seq_total, 1)


        metrics_to_log = {
            "mean_abs_delta_norm": mean_abs_delta_norm,
            "sigma_td": sigma_td,
            "q_abs_mean": q_abs_mean,
            "y_opt_mean": y_opt_mean,
            "tr_drop_frac": drop_frac,
            "mean_abs_delta": mean_abs_delta,
            "seq_frac_len_gt1": frac_len_gt1,
            "seq_avg_len": avg_len,
            "seq_frac_success": frac_seq_success,
            "lambda_weight_mean": lambda_weight_mean,
            "lambda_weight_min": lambda_weight_min,
            "lambda_weight_max": lambda_weight_max,
            "encoder_grad_cosine": statistics.mean(encoder_grad_cosines),
            "encoder_grad_norm_optim": statistics.mean(
                encoder_grad_norms_optim
            ),
            "encoder_grad_norm_param": statistics.mean(
                encoder_grad_norms_param
            ),
            "param_to_optim_loss_ratio": statistics.mean(
                param_to_optim_loss_ratios
            ),
            "encoder_grad_norm_param_to_optim_ratio": statistics.mean(
                encoder_grad_norm_ratios
            ),
            "encoder_grad_conflict_fraction": statistics.mean([
                float(value < 0.0) for value in encoder_grad_cosines
            ]),
        }
        if prio_p95 is not None:
            metrics_to_log["prio_p95"] = prio_p95
        if ppsw_effective_horizons:
            metrics_to_log["ppsw_effective_horizon_mean"] = statistics.mean(
                ppsw_effective_horizons
            )
        if optimizer_effective_horizons:
            metrics_to_log[
                "optimizer_effective_horizon_mean"
            ] = statistics.mean(optimizer_effective_horizons)
        if priority_opt_means:
            metrics_to_log["priority_opt_mean"] = statistics.mean(
                priority_opt_means
            )
        if priority_param_means:
            metrics_to_log["priority_param_mean"] = statistics.mean(
                priority_param_means
            )

        metrics_to_log.update({
            metric_name: statistics.mean(values) if values else 0.0
            for metric_name, values in chain_mc_metric_values.items()
        })
        metrics_to_log.update(policy_position_metrics)
        metrics_to_log.update(action_diagnostics)

        if self.exp is not None:
            self.exp.log_metrics(metrics_to_log, step=self.steps_done)

        self.opt_step += 1

        reward_tensor = torch.cat(all_rewards)
        done_tensor = torch.cat(all_dones)
        metric_weight_tensor = torch.cat(all_metric_weights).float()

        # Подсчёт: хорошее завершение — done == 1 и reward > 0
        count_good_end = float(metric_weight_tensor[
            (done_tensor == 1) & (reward_tensor > 0)
        ].sum().item())

        # Подсчёт: плохое завершение — done == -1 и reward < 0
        count_bad_end = float(metric_weight_tensor[
            (done_tensor == -1) & (reward_tensor < 0)
        ].sum().item())

        # матрица сопряжённости, чтобы сразу увидеть, почему пересечений нет
        sign_reward = torch.sign(reward_tensor).clamp(min=-1, max=1)  # -1, 0, 1
        for d in (-1, 0, 1):
            row_mask = (done_tensor == d)
            c_neg = metric_weight_tensor[row_mask & (sign_reward == -1)].sum().item()
            c_zero = metric_weight_tensor[row_mask & (sign_reward == 0)].sum().item()
            c_pos = metric_weight_tensor[row_mask & (sign_reward == 1)].sum().item()
            print(
                f"done={d}: reward<0={c_neg:.3f}, "
                f"reward==0={c_zero:.3f}, reward>0={c_pos:.3f}"
            )


        print(f"Count of good ends: {count_good_end}")
        print(f"Count of bad ends: {count_bad_end}") 

        print(
            "weighted done counts:",
            metric_weight_tensor[done_tensor == 1].sum().item(),
            metric_weight_tensor[done_tensor == -1].sum().item(),
        )
        print(
            "weighted reward counts:",
            metric_weight_tensor[reward_tensor > 0].sum().item(),
            metric_weight_tensor[reward_tensor < 0].sum().item(),
        )
   
        
        # mean_batch_loss_optim_class = 0
        # for el in loss_arr_optim_class:
        #     mean_batch_loss_optim_class += el
        # mean_batch_loss_optim_class = mean_batch_loss_optim_class / len(loss_arr_optim_class)
        # if loss_arr_param != []:
        #     mean_batch_loss_param = 0
        #     for el in loss_arr_param:
        #         mean_batch_loss_param += el
        #     mean_batch_loss_param = mean_batch_loss_param / len(loss_arr_param)
        agent_reward_tensor = torch.cat(model_reward_values).float()
        agent_reward_weight_tensor = torch.cat(model_reward_weights).float()
        agent_reward_count = float(agent_reward_weight_tensor.sum().item())

        optim_batch_loss_mean = statistics.mean(loss_arr_optim_class)
        param_batch_loss_mean = statistics.mean(loss_arr_param) 

        print(f"Mean batch loss optim class: {optim_batch_loss_mean}")
        print(f"Mean batch loss param: {param_batch_loss_mean}")

        self.model_snapshot_counter += 1

        if self.exp is not None:

            self.exp.log_metric("optim_batch_loss_mean", optim_batch_loss_mean, step=self.steps_done)
            self.exp.log_metric("optim_batch_loss_median", statistics.median(loss_arr_optim_class), step=self.steps_done)
            self.exp.log_metric("param_batch_loss_mean", param_batch_loss_mean, step=self.steps_done)
            self.exp.log_metric("param_batch_loss_median", statistics.median(loss_arr_param), step=self.steps_done)
            self.exp.log_metric("steps_done", self.steps_done, step=self.steps_done)
            self.exp.log_metric(
                "all_rewards_mean",
                float(self._weighted_mean(
                    reward_tensor, metric_weight_tensor
                ).item()),
                step=self.steps_done,
            )
            self.exp.log_metric("agent_reward_count", agent_reward_count, step=self.steps_done)
            if agent_reward_count > 0:
                self.exp.log_metric(
                    "agent_reward_mean",
                    float(self._weighted_mean(
                        agent_reward_tensor, agent_reward_weight_tensor
                    ).item()),
                    step=self.steps_done,
                )
                self.exp.log_metric(
                    "agent_reward_median",
                    float(self._weighted_quantile(
                        agent_reward_tensor,
                        agent_reward_weight_tensor,
                        0.5,
                    ).item()),
                    step=self.steps_done,
                )
                self.exp.log_metric(
                    "bad_action_procent",
                    float(agent_reward_weight_tensor[
                        agent_reward_tensor <= 0
                    ].sum().item() / agent_reward_count),
                    step=self.steps_done,
                )
            self.exp.log_metric("count_good_end", count_good_end, step=self.steps_done)
            self.exp.log_metric("count_bad_end", count_bad_end, step=self.steps_done)
            # Save and upload only every fifth trained model.
            if self.model_snapshot_counter % 10 == 0:
                self.model_snapshot_dir.mkdir(parents=True, exist_ok=True)
                optim_path = self.model_snapshot_dir / f"model_optim_step_{self.steps_done}.pt"
                params_path = self.model_snapshot_dir / f"model_params_step_{self.steps_done}.pt"

                torch.save(self.model_optim.state_dict(), optim_path)
                torch.save(self.model_params.state_dict(), params_path)

                self.exp.log_asset(
                    str(optim_path),
                    file_name=f"rl_model_snapshots/model_optim_step_{self.steps_done}.pt",
                    step=self.steps_done,
                    overwrite=True,
                )
                self.exp.log_asset(
                    str(params_path),
                    file_name=f"rl_model_snapshots/model_params_step_{self.steps_done}.pt",
                    step=self.steps_done,
                    overwrite=True,
                )
                self.exp.log_other("model_snapshot_step", self.steps_done)
                self.exp.log_other("model_snapshot_local_dir", str(self.model_snapshot_dir))


        return loss_arr_optim_class, loss_arr_param

    
    def post_proc_model(self, optim_class, epochs_class, param_class):
        class_name = self.i2opt[optim_class]
        epochs = self.optimizer_dict[class_name]['epochs'][epochs_class]
        params = {}
        for param_name, param_val in param_class.items():
            params[param_name] = self.optimizer_dict[class_name][param_name][param_val]
        action_dict = {
            'type': class_name,
            'epochs': epochs,
            'params': params
        }
        return action_dict


    def get_random_action(self):
        optim_class = random.randint(0, len(self.i2opt) - 1)
        class_name = self.i2opt[optim_class]
        param_class = {}
        optim_class_dict = self.optimizer_dict[class_name]

        for key in optim_class_dict:
            if key == 'epochs': epochs_class = random.randint(0, len(optim_class_dict['epochs']) - 1)
            else:
                param_class[key] = random.randint(0, len(optim_class_dict[key]) - 1)

        return optim_class, epochs_class, param_class
    
    # Action function stub
    def select_greedy_action(self, state):
        """Select greedily without epsilon sampling or advancing steps_done."""
        delta = state.get("delta", torch.zeros_like(state["loss_total"]))
        state_tensor = torch.stack([
            state["loss_total"],
            state["loss_oper"],
            state["loss_bnd"],
            delta,
        ], dim=0).to(self.device).unsqueeze(0)

        with self._evaluation_mode(
            self.model_optim, self.model_params
        ), torch.no_grad():
            hidden, q_opt = self.model_optim(state_tensor)
            optim_class = int(torch.argmax(q_opt).item())
            optim_name = self.i2opt[optim_class]
            param_class = {}
            param_dict = self.model_params(hidden, [optim_name])[0]
            for key in param_dict:
                if key == 'epochs':
                    epochs_class = int(torch.argmax(param_dict[key]).item())
                else:
                    param_class[key] = int(torch.argmax(param_dict[key]).item())

        action_raw = (optim_class, epochs_class, param_class)
        return self.post_proc_model(*action_raw), action_raw

    def select_action(self, state):

        # собрать 4-канальное состояние
        if "delta" not in state:
            delta = torch.zeros_like(state["loss_total"])
        else:
            delta = state["delta"]

        state_tensor = torch.stack([
            state["loss_total"],
            state["loss_oper"],
            state["loss_bnd"],
            delta
        ], dim=0).to(self.device)

        # сделать батч: (1,4,26,26)
        state_tensor = state_tensor.unsqueeze(0)

        # eps-greedy
        sample = random.random()
        eps_threshold = self.get_epsilon_threshold()
        self.steps_done += 1

        # --- GREEDY ---
        if sample > eps_threshold:
            with self._evaluation_mode(
                self.model_optim, self.model_params
            ), torch.no_grad():
                hidden, q_opt = self.model_optim(state_tensor)
                optim_class = int(torch.argmax(q_opt).item())

                optim_name = self.i2opt[optim_class]

                param_class = {}
                param_dict = self.model_params(hidden, [optim_name])[0]

                for key in param_dict:
                    if key == 'epochs':
                        epochs_class = int(torch.argmax(param_dict[key]).item())
                    else:
                        param_class[key] = int(torch.argmax(param_dict[key]).item())

        # --- EPSILON RANDOM ---
        else:
            optim_class, epochs_class, param_class = self.get_random_action()

        # оформить action в формате твоего пайплайна
        action_dict = self.post_proc_model(optim_class, epochs_class, param_class)

        return action_dict, (optim_class, epochs_class, param_class), sample > eps_threshold


    def render_Q_function(self):            
        
        get_weights = lambda model_lair: nn.Sigmoid()(torch.sum(model_lair.weight, dim=1)).detach().cpu().numpy()
        optim_weights = get_weights(self.model_optim.fc_optim_class)

        plt.figure(figsize=(10, 6))
        plt.title('Optimizers')
        x = [i for i in range(len(optim_weights))]
        plt.bar(x, optim_weights, align='center')
        labes_optim = [self.i2opt[i] for i in range(len(self.i2opt))]
        plt.xticks(x, labes_optim)
        plt.savefig(f'Optimizers_{self.opt_count_out}.png')

        for optim_name in self.model_params.fc_param_by_opt:
            n_params = len(self.model_params.fc_param_by_opt[optim_name])
            n_rows = ceil(n_params/2)
            fig, axes = plt.subplots(nrows=n_rows, ncols=2, figsize=(10, 6))
            fig.suptitle(f'{optim_name}_params')
            i_subplot = 0
            for param_name in self.model_params.fc_param_by_opt[optim_name]:
                fc_ = self.model_params.fc_param_by_opt[optim_name][param_name][-1]
                weights = get_weights(fc_)
                x = [i for i in range(len(weights))]
                labes_optim = [str(el) for el in self.optimizer_dict[optim_name][param_name]]
                if n_rows > 1:
                    i_subplot_cord = (ceil(i_subplot/2), i_subplot%2)
                else:
                    i_subplot_cord = i_subplot
                axes[i_subplot_cord].bar(x, weights, align='center')
                axes[i_subplot_cord].set_xticks(x, labes_optim)
                axes[i_subplot_cord].set_title(param_name)
                i_subplot += 1
            fig.savefig(f'{optim_name}_params_{self.opt_count_out}.png')
