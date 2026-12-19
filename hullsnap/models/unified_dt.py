# Code backbone: Decision Transformer https://github.com/kzl/decision-transformer/
# Decision Transformer License: https://github.com/kzl/decision-transformer/blob/master/LICENSE.md
# HULLSNAP unified DT, forked from prompt_dt/prompt_decision_transformer.py of the Prompt-DT release.
#
# mode:
#   'prompt_attention' - Prompt-DT: trajectory prompt tokens prepended to the
#                        (R, s, a) stream with full cross-episode attention (D0).
#   'context_z' - fix arm:
#                        the prompt tokens are still prepended (identical
#                        sequence geometry / causal-mask layout to
#                        prompt_attention) but the cross-episode attention is
#                        masked out (mask_prompt_attention forced True), so the
#                        ONLY route for prompt information into the main stream
#                        is a code z produced by a small context encoder over
#                        the prompt transitions and injected via per-block FiLM
#                        (gamma, beta = affine(z), small-normal init so the
#                        modulation starts near identity). Two z heads:
#                          context_encoder='gru'   - arm B: mean-pooled GRU over
#                                                    (s_norm, a, r) prompt steps
#                          context_encoder='stats' - arm C: z = affine(phi),
#                                                    where phi is a family-specific
#                                                    hand-designed prompt statistic
#                                                    (STATS_SPECS below). This is
#                                                    an empirical intervention, not
#                                                    an implementation of Theorem 2.
#   'dpt_style'        - DPT-style transition-token conditioning (stub).
#
# forward returns (state_preds, action_preds, return_preds) and, when
# return_hidden_states=True, a 4th element: list of n_layer+1 tensors, each
# (batch, seq_length, hidden_size) = the residual stream at the s_t token
# positions of the MAIN sequence only (prompt positions stripped).
#   hidden_states[0]  = post-embed_ln token embeddings (input to block 0)
#   hidden_states[l]  = residual stream entering block l (= output of block l-1)
#   hidden_states[-1] = ln_f(output of last block)

import numpy as np
import torch
import torch.nn as nn

from .trajectory_gpt2 import GPT2Config, GPT2Model


# Family-specific hand-designed statistics phi(prompt) for the 'stats' context
# encoder (arm C). The paper does not assume that these empirical summaries
# satisfy Theorem 2. Design notes:
#  - cheetah-vel-custom: theta = target velocity; reward = -|v - theta| - ctrl,
#    so for a near-expert prompt the achieved forward velocity v_t is a direct
#    proxy for theta. Its bias and sampling rate are not proved. v_t = obs[8]
#    (= qvel[0]; obs = qpos[1:](8) + qvel(9) + com(3)),
#    de-normalized from the normalized prompt states via the train-task
#    state_mean/std. phi = masked mean of v_t over valid prompt steps (1-dim).
#  - ant-goal-custom: theta = 2-D goal (x, y); reward = -|pos - goal|_1 -
#    ctrl - contact, and obs[0:2] = qpos[0:2] = torso (x, y) (AntGoalEnvCustom
#    ._get_obs uses the FULL qpos, unlike the plain AntEnv). For an expert
#    prompt (end-of-episode steady state at/near the goal) the reward-weighted
#    position phi = sum_t w_t * pos_t with w = softmax(r_t / tau) emphasizes
#    the closest-to-goal transitions. It is not proved unbiased or independent
#    of hull distance (2-dim; tau = 0.5, chosen
#    against the ~[-4, -0.5] reward range of the converted expert data; the
#    plain masked mean is the tau -> inf limit). NOT yet validated by a run:
#    smoke/grid covers cheetah-vel only, per launch order.
#  - ant-dir-custom (D6): theta = target heading (rad) and
#    the reward is the velocity projected on (cos theta, sin theta), so the
#    prompt's MEAN VELOCITY VECTOR points along theta. The heading itself is a
#    NONLINEAR (atan2) readout of that vector. The statistic handed to arm C is
#    the 2-D vector phi = masked mean of (v_x, v_y) over valid prompt steps,
#    NOT the angle: z = affine(phi) is then affine in a statistic that itself
#    extrapolates. Velocity dims verified on expert data by the inversion
#    instrument: obs[13] = v_x (corr +0.916 with cos theta), obs[14] = v_y
#    (corr +0.992 with sin theta); mean angular error of atan2(obs14, obs13)
#    against theta is 2.62 deg on expert rollouts.
STATS_SPECS = {
    'cheetah-vel-custom': {'kind': 'mean_obs', 'obs_dims': (8,), 'tau': None},
    'ant-goal-custom': {'kind': 'reward_weighted_obs', 'obs_dims': (0, 1),
                        'tau': 0.5},
    'ant-dir-custom': {'kind': 'mean_obs', 'obs_dims': (13, 14), 'tau': None},
    # D6: dims chosen by leave-one-task-out search over the 376-d humanoid
    # observation, on TRAINING tasks only (scripts/scan_stats_dims.py); the
    # held-out splits were not consulted while choosing.
    'humanoid-dir-custom': {'kind': 'mean_obs', 'obs_dims': (219, 224), 'tau': None},
    # D6 MetaWorld: selected observation coordinates are averaged. These are
    # empirical hand-designed summaries, not reward-weighted positions and not
    # assumed sufficient. Dims come from the same leave-one-task-out search.
    'mw-reach': {'kind': 'mean_obs', 'obs_dims': (18, 19, 20), 'tau': None},
    'mw-push': {'kind': 'mean_obs', 'obs_dims': (7, 23, 25), 'tau': None},
    # D6 dynamics families: theta is a mass/friction multiplier that never
    # appears in the observation, so the statistic is the mean state response
    # over the prompt (dims from the same train-only leave-one-task-out search).
    'hopper-mass': {'kind': 'mean_dobs', 'obs_dims': (5, 7), 'tau': None},
    'walker-mass': {'kind': 'mean_dobs', 'obs_dims': (1, 8), 'tau': None},
    'hopper-friction': {'kind': 'mean_dobs', 'obs_dims': (6, 9), 'tau': None},
    'walker-friction': {'kind': 'mean_dobs', 'obs_dims': (3, 11), 'tau': None},
    # D6 remaining MetaWorld families
    'mw-reach-wall': {'kind': 'mean_obs', 'obs_dims': (18, 19, 20), 'tau': None},
    'mw-pick-place': {'kind': 'mean_obs', 'obs_dims': (4, 5, 6), 'tau': None},
    'mw-soccer': {'kind': 'mean_obs', 'obs_dims': (4, 5, 28), 'tau': None},
    'mw-plate-slide': {'kind': 'mean_obs', 'obs_dims': (5, 22, 23), 'tau': None},
}


class ContextEncoderGRU(nn.Module):
    """Fix arm B: mean-pooled single-layer GRU over the prompt transitions
    (normalized state, action, raw reward per step) -> z (batch, z_dim).
    Padding steps (mask 0) are excluded from the pooling."""

    def __init__(self, state_dim, act_dim, z_dim, hidden=64):
        super().__init__()
        self.gru = nn.GRU(state_dim + act_dim + 1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, z_dim)

    def forward(self, prompt_states, prompt_actions, prompt_rewards, prompt_mask):
        x = torch.cat([prompt_states, prompt_actions, prompt_rewards], dim=-1)
        out, _ = self.gru(x)
        m = prompt_mask.to(out.dtype).unsqueeze(-1)
        pooled = (out * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        return self.head(pooled)


class ContextEncoderStats(nn.Module):
    """Arm C: z = affine(phi), where phi is a family-specific hand-designed
    statistic from STATS_SPECS. The state_mean/std slices used to
    de-normalize the selected obs dims are registered as buffers, so they are
    saved in / restored from checkpoints (a loader without meta access can
    build with the default zeros/ones and load_state_dict restores them)."""

    def __init__(self, family, z_dim, state_mean=None, state_std=None):
        super().__init__()
        from hullsnap.data_common import base_family
        family = base_family(family)  # the -n10/-n39 task-count variants: base spec
        if family not in STATS_SPECS:
            raise ValueError(f'no hand-designed-statistic spec for family '
                             f'{family!r}; have {sorted(STATS_SPECS)}')
        spec = STATS_SPECS[family]
        self.family = family
        self.kind = spec['kind']
        self.obs_dims = tuple(spec['obs_dims'])
        self.tau = spec['tau']
        n = len(self.obs_dims)
        if state_mean is not None:
            sel_mean = torch.as_tensor(
                np.asarray(state_mean, dtype=np.float32)[list(self.obs_dims)])
            sel_std = torch.as_tensor(
                np.asarray(state_std, dtype=np.float32)[list(self.obs_dims)])
        else:
            sel_mean = torch.zeros(n)
            sel_std = torch.ones(n)
        self.register_buffer('sel_mean', sel_mean)
        self.register_buffer('sel_std', sel_std)
        self.affine = nn.Linear(n, z_dim)

    def forward(self, prompt_states, prompt_actions, prompt_rewards, prompt_mask):
        # de-normalize the selected obs dims back to raw env units
        raw = prompt_states[..., list(self.obs_dims)] * self.sel_std + self.sel_mean
        m = prompt_mask.to(raw.dtype)
        if self.kind in ('mean_dobs', 'mean_dobs_ratio'):
            # response statistics for dynamics families: the task parameter is
            # a mass or friction multiplier, absent from the observation and
            # identifiable only from how the state answers an action.
            d = raw[:, 1:, :] - raw[:, :-1, :]
            mm = (m[:, 1:] * m[:, :-1])
            if self.kind == 'mean_dobs_ratio':
                anorm = prompt_actions[:, :-1, :].abs().sum(-1).clamp(min=1e-3)
                d = d / anorm.unsqueeze(-1)
            w = mm / mm.sum(dim=1, keepdim=True).clamp(min=1.0)
            phi = (w.unsqueeze(-1) * d).sum(dim=1)
            return self.affine(phi)
        if self.kind == 'mean_obs':
            w = m / m.sum(dim=1, keepdim=True).clamp(min=1.0)
        elif self.kind == 'reward_weighted_obs':
            logits = prompt_rewards.squeeze(-1) / self.tau
            logits = logits.masked_fill(m <= 0, -1e9)
            w = torch.softmax(logits, dim=1)
        else:
            raise ValueError(f'unknown stats kind {self.kind!r}')
        phi = (w.unsqueeze(-1) * raw).sum(dim=1)
        return self.affine(phi)


class FiLMHead(nn.Module):
    """z -> per-block (gamma, beta), each (batch, 1, hidden_size), consumed by
    GPT2Model.forward(film_params=...) which computes h * (1 + gamma) + beta
    after every block. Init: GPT2-style small-normal weights (std 0.02) + zero
    bias, so the modulation starts NEAR identity but the gradient path into the
    context encoder is alive from step 0 (an exactly-zero init would make
    dL/dz = 0 at init and stall the encoder for the first optimizer step)."""

    def __init__(self, z_dim, hidden_size, n_layer):
        super().__init__()
        self.heads = nn.ModuleList(
            [nn.Linear(z_dim, 2 * hidden_size) for _ in range(n_layer)])
        for h in self.heads:
            nn.init.normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)

    def forward(self, z):
        params = []
        for h in self.heads:
            gamma, beta = h(z).chunk(2, dim=-1)
            params.append((gamma.unsqueeze(1), beta.unsqueeze(1)))
        return params


class UnifiedDT(nn.Module):

    MODES = ('prompt_attention', 'context_z', 'dpt_style')

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size,
            mode='prompt_attention',
            max_length=None,
            max_ep_len=4096,
            action_tanh=True,
            mask_prompt_attention=False,
            z_dim=8,
            context_encoder='gru',
            context_hidden=64,
            stats_family=None,
            state_mean=None,
            state_std=None,
            **kwargs
    ):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"unknown mode {mode}, expected one of {self.MODES}")
        self.mode = mode
        # context_z = fix arm: cross-episode attention is ALWAYS masked there
        self.mask_prompt_attention = mask_prompt_attention or (mode == 'context_z')
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.max_length = max_length
        self.hidden_size = hidden_size
        config = GPT2Config(vocab_size=1, n_embd=hidden_size, **kwargs)

        # note: the only difference between this GPT2Model and the default Huggingface version
        # is that the positional embeddings are removed (since we'll add those ourselves)
        self.transformer = GPT2Model(config)

        self.embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.embed_return = torch.nn.Linear(1, hidden_size)
        self.embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.embed_action = torch.nn.Linear(self.act_dim, hidden_size)

        self.prompt_embed_timestep = nn.Embedding(max_ep_len, hidden_size)
        self.prompt_embed_return = torch.nn.Linear(1, hidden_size)
        self.prompt_embed_state = torch.nn.Linear(self.state_dim, hidden_size)
        self.prompt_embed_action = torch.nn.Linear(self.act_dim, hidden_size)

        self.embed_ln = nn.LayerNorm(hidden_size)

        # FiLM injection hook point (fix arm): a context encoder produces z and
        # self.film maps z -> per-block (gamma, beta) modulating the GPT2 stream
        # (applied inside GPT2Model.forward via film_params). None = no-op (D0).
        self.film = None

        # note: we don't predict states or returns for the paper
        self.predict_state = torch.nn.Linear(hidden_size, self.state_dim)
        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, self.act_dim)] + ([nn.Tanh()] if action_tanh else []))
        )
        self.predict_return = torch.nn.Linear(hidden_size, 1)

        # Fix-arm modules are constructed LAST and ONLY in context_z mode, so
        # that prompt_attention-mode construction consumes the exact same RNG
        # stream as the D0 code (bit-identical init/training, parity-checked).
        self.context_encoder = None
        if mode == 'context_z':
            self.z_dim = z_dim
            self.context_encoder_kind = context_encoder
            if context_encoder == 'gru':
                self.context_encoder = ContextEncoderGRU(
                    state_dim, act_dim, z_dim, hidden=context_hidden)
            elif context_encoder == 'stats':
                self.context_encoder = ContextEncoderStats(
                    stats_family, z_dim, state_mean=state_mean,
                    state_std=state_std)
            else:
                raise ValueError(f'unknown context_encoder {context_encoder!r}'
                                 " (expected 'gru' or 'stats')")
            self.film = FiLMHead(z_dim, hidden_size, config.n_layer)

    def encode_prompt(self, prompt):
        """Prompt tuple -> code z (batch, z_dim); None outside context_z mode
        or with an empty (zero-shot) prompt. This is THE loggable z of the
        z-probe: it is a pure function of the prompt, constant over a rollout."""
        if self.mode != 'context_z' or prompt is None:
            return None
        (prompt_states, prompt_actions, prompt_rewards, _prompt_dones,
         _prompt_rtg, _prompt_timesteps, prompt_attention_mask) = prompt
        return self.context_encoder(prompt_states, prompt_actions,
                                    prompt_rewards, prompt_attention_mask)

    def _film_params(self, z):
        # FiLM injection hook point: fix arm returns [(gamma_i, beta_i)] * n_layer
        # computed from z; no-op (None) when there is no film head or no z.
        if self.film is None or z is None:
            return None
        return self.film(z)

    def forward(self, states, actions, rewards, returns_to_go, timesteps,
                attention_mask=None, prompt=None, z=None, return_hidden_states=False):
        if self.mode == 'prompt_attention':
            return self._forward_prompt_attention(
                states, actions, rewards, returns_to_go, timesteps,
                attention_mask=attention_mask, prompt=prompt, z=z,
                return_hidden_states=return_hidden_states)
        elif self.mode == 'context_z':
            # Same backbone forward as prompt_attention; the prompt tokens are
            # still prepended (identical geometry) but masked out of the
            # attention (self.mask_prompt_attention True), and the prompt
            # information enters ONLY as z -> FiLM.
            if z is None:
                z = self.encode_prompt(prompt)
            return self._forward_prompt_attention(
                states, actions, rewards, returns_to_go, timesteps,
                attention_mask=attention_mask, prompt=prompt, z=z,
                return_hidden_states=return_hidden_states)
        else:
            raise NotImplementedError('dpt_style mode is not implemented yet')

    def _forward_prompt_attention(self, states, actions, rewards, returns_to_go, timesteps,
                                  attention_mask=None, prompt=None, z=None,
                                  return_hidden_states=False):
        batch_size, seq_length = states.shape[0], states.shape[1]
        if attention_mask is None:
            # attention mask for GPT: 1 if can be attended to, 0 if not
            attention_mask = torch.ones((batch_size, seq_length), dtype=torch.long, device=states.device)

        # embed each modality with a different head
        state_embeddings = self.embed_state(states)
        action_embeddings = self.embed_action(actions)
        returns_embeddings = self.embed_return(returns_to_go)
        time_embeddings = self.embed_timestep(timesteps)

        # time embeddings are treated similar to positional embeddings
        state_embeddings = state_embeddings + time_embeddings
        action_embeddings = action_embeddings + time_embeddings
        returns_embeddings = returns_embeddings + time_embeddings

        # this makes the sequence look like (R_1, s_1, a_1, R_2, s_2, a_2, ...)
        # which works nice in an autoregressive sense since states predict actions
        stacked_inputs = torch.stack(
            (returns_embeddings, state_embeddings, action_embeddings), dim=1
        ).permute(0, 2, 1, 3).reshape(batch_size, 3*seq_length, self.hidden_size)
        stacked_inputs = self.embed_ln(stacked_inputs)

        # to make the attention mask fit the stacked inputs, have to stack it as well
        stacked_attention_mask = torch.stack(
            (attention_mask, attention_mask, attention_mask), dim=1
        ).permute(0, 2, 1).reshape(batch_size, 3*seq_length)

        # process prompt the same as d-t
        if prompt is not None:
            prompt_states, prompt_actions, prompt_rewards, prompt_dones, prompt_returns_to_go, prompt_timesteps, prompt_attention_mask = prompt
            prompt_seq_length = prompt_states.shape[1]
            prompt_state_embeddings = self.prompt_embed_state(prompt_states)
            prompt_action_embeddings = self.prompt_embed_action(prompt_actions)
            if prompt_returns_to_go.shape[1] % 10 == 1:
                prompt_returns_embeddings = self.prompt_embed_return(prompt_returns_to_go[:,:-1])
            else:
                prompt_returns_embeddings = self.prompt_embed_return(prompt_returns_to_go)
            prompt_time_embeddings = self.prompt_embed_timestep(prompt_timesteps)

            prompt_state_embeddings = prompt_state_embeddings + prompt_time_embeddings
            prompt_action_embeddings = prompt_action_embeddings + prompt_time_embeddings
            prompt_returns_embeddings = prompt_returns_embeddings + prompt_time_embeddings

            prompt_stacked_inputs = torch.stack(
                (prompt_returns_embeddings, prompt_state_embeddings, prompt_action_embeddings), dim=1
            ).permute(0, 2, 1, 3).reshape(prompt_states.shape[0], 3 * prompt_seq_length, self.hidden_size)

            # to make the attention mask fit the stacked inputs, have to stack it as well
            prompt_stacked_attention_mask = torch.stack(
                (prompt_attention_mask, prompt_attention_mask, prompt_attention_mask), dim=1
            ).permute(0, 2, 1).reshape(prompt_states.shape[0], 3 * prompt_seq_length)

            # cross-episode attention masking switch (fix arm): zero the prompt
            # block so main tokens cannot attend to prompt tokens
            if self.mask_prompt_attention:
                prompt_stacked_attention_mask = torch.zeros_like(prompt_stacked_attention_mask)

            # stacked_inputs add prompted sequence
            if prompt_stacked_inputs.shape[1] == 3 * seq_length: # if only smaple one prompt
                prompt_stacked_inputs = prompt_stacked_inputs.reshape(1, -1, self.hidden_size)
                prompt_stacked_attention_mask = prompt_stacked_attention_mask.reshape(1, -1)
                stacked_inputs = torch.cat((prompt_stacked_inputs.repeat(batch_size, 1, 1), stacked_inputs), dim=1)
                stacked_attention_mask = torch.cat((prompt_stacked_attention_mask.repeat(batch_size, 1), stacked_attention_mask), dim=1)
            else: # if sample one prompt for each traj in batch
                stacked_inputs = torch.cat((prompt_stacked_inputs, stacked_inputs), dim=1)
                stacked_attention_mask = torch.cat((prompt_stacked_attention_mask, stacked_attention_mask), dim=1)

        # we feed in the input embeddings (not word indices as in NLP) to the model
        transformer_outputs = self.transformer(
            inputs_embeds=stacked_inputs,
            attention_mask=stacked_attention_mask,
            output_hidden_states=return_hidden_states,
            film_params=self._film_params(z),
        )
        x = transformer_outputs['last_hidden_state']

        if prompt is None:
            # reshape x so that the second dimension corresponds to the original
            # returns (0), states (1), or actions (2); i.e. x[:,1,t] is the token for s_t
            x = x.reshape(batch_size, seq_length, 3, self.hidden_size).permute(0, 2, 1, 3)
        else:
            x = x.reshape(batch_size, -1, 3, self.hidden_size).permute(0, 2, 1, 3)

        # note here all the prompt are pre-append to x, but when return only return the last [:, -seq_length:, :] corresponding to batch data
        # get predictions
        return_preds = self.predict_return(x[:,2])[:, -seq_length:, :]  # predict next return given state and action
        state_preds = self.predict_state(x[:,2])[:, -seq_length:, :]    # predict next state given state and action
        action_preds = self.predict_action(x[:,1])[:, -seq_length:, :]  # predict next action given state

        if return_hidden_states:
            # per-layer residual stream at the s_t token positions of the main
            # (non-prompt) sequence: strip the prompt prefix, then x[:,1] convention
            hidden_states = []
            for h in transformer_outputs['hidden_states']:
                h = h[:, -3 * seq_length:]
                h = h.reshape(batch_size, seq_length, 3, self.hidden_size).permute(0, 2, 1, 3)
                hidden_states.append(h[:, 1])
            return state_preds, action_preds, return_preds, hidden_states

        return state_preds, action_preds, return_preds

    def get_action(self, states, actions, rewards, returns_to_go, timesteps, **kwargs):
        # we don't care about the past rewards in this model

        states = states.reshape(1, -1, self.state_dim)
        actions = actions.reshape(1, -1, self.act_dim)
        returns_to_go = returns_to_go.reshape(1, -1, 1)
        timesteps = timesteps.reshape(1, -1)

        if self.max_length is not None:
            states = states[:,-self.max_length:]
            actions = actions[:,-self.max_length:]
            returns_to_go = returns_to_go[:,-self.max_length:]
            timesteps = timesteps[:,-self.max_length:]

            # pad all tokens to sequence length
            attention_mask = torch.cat([torch.zeros(self.max_length-states.shape[1]), torch.ones(states.shape[1])])
            attention_mask = attention_mask.to(dtype=torch.long, device=states.device).reshape(1, -1)
            states = torch.cat(
                [torch.zeros((states.shape[0], self.max_length-states.shape[1], self.state_dim), device=states.device), states],
                dim=1).to(dtype=torch.float32)
            actions = torch.cat(
                [torch.zeros((actions.shape[0], self.max_length - actions.shape[1], self.act_dim),
                             device=actions.device), actions],
                dim=1).to(dtype=torch.float32)
            returns_to_go = torch.cat(
                [torch.zeros((returns_to_go.shape[0], self.max_length-returns_to_go.shape[1], 1), device=returns_to_go.device), returns_to_go],
                dim=1).to(dtype=torch.float32)
            timesteps = torch.cat(
                [torch.zeros((timesteps.shape[0], self.max_length-timesteps.shape[1]), device=timesteps.device), timesteps],
                dim=1
            ).to(dtype=torch.long)
        else:
            attention_mask = None

        # Note: prompt within kwargs
        outputs = self.forward(
            states, actions, None, returns_to_go, timesteps, attention_mask=attention_mask, **kwargs)

        if kwargs.get('return_hidden_states', False):
            _, action_preds, _, hidden_states = outputs
            # last (current) state-token position of each layer, shape (hidden_size,)
            return action_preds[0,-1], [h[0,-1] for h in hidden_states]

        _, action_preds, return_preds = outputs
        return action_preds[0,-1]
