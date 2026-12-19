# HULLSNAP mini-DPT: Decision-Pretrained Transformer
# (Lee et al. 2023, "Supervised Pretraining Can Learn In-Context
# Reinforcement Learning", arXiv:2306.14892) adapted to the continuous-action
# offline meta-RL suite. Reference implementation (provenance):
# net.py of the DPT reference implementation (class Transformer, bandit/darkroom version).
#
# Recipe: the model takes ONE query state plus an in-context dataset of
# (s, a, r, s') transitions from the evaluation task and predicts the OPTIMAL
# action for the query state. Trained supervised on train tasks with
# optimal-action labels relabeled by the per-task SAC expert actors
# (hullsnap/experts.py); at test time it acts greedily, conditioning either on
# offline transitions of the eval task (few-shot) or on self-collected
# transitions (zero-shot-ish). See scripts/train_dpt.py.
#
# Token layout (batch, 1 + H, n_embd):
#   position 0     = query token   (s_q ; 0_a ; 0_{s'} ; 0_r)
#   positions 1..H = context token (s_j ; a_j ; s'_j ; r_j)
# Causal attention => the prediction read at position j conditions on the
# query state + the first j context transitions; reading at the LAST position
# = full-context prediction (vendor convention, kept).
#
# Deviations from the vendor reference (full list in
# the implementation notes):
#   1. Backbone = hullsnap/models/trajectory_gpt2.py (the transformers-free
#      GPT2 fork shared with UnifiedDT, positional embeddings REMOVED)
#      instead of HF GPT2Model. The environment has no transformers
#      package, and an unordered context dataset should carry no order
#      signal; this also gives the exact same probe hookpoints
#      (output_hidden_states per layer) as the other HULLSNAP arms.
#   2. Continuous-action head: Linear(n_embd, act_dim), loss = MSE in the
#      trainer (vendor: same Linear but CrossEntropy over discrete actions).
#      No tanh on the head by default (spec: "Linear + MSE"); expert labels
#      are tanh-squashed so they live in (-1, 1) anyway.
#   3. embed_ln (LayerNorm) after embed_transition, as in the DT arms and the
#      vendor's own ImageTransformer variant.
#   4. The trainer supervises ALL prefix positions 0..H (vendor trains 1..H
#      only), so the empty-context prediction used at the start of the
#      self-collected rollout mode is trained too.
#
# Probe interface: forward(..., return_hidden_states=True) returns a list of
# n_layer+1 tensors, each (batch, 1 + H, n_embd) = the residual stream at ALL
# token positions (query at index 0, context tokens at 1..H):
#   hidden_states[0]  = post-embed_ln token embeddings (input to block 0)
#   hidden_states[l]  = residual stream entering block l (= output of l-1)
#   hidden_states[-1] = ln_f(output of last block)
# (same layer indexing convention as UnifiedDT).

import torch
import torch.nn as nn

from .trajectory_gpt2 import GPT2Config, GPT2Model


class MiniDPT(nn.Module):

    def __init__(
            self,
            state_dim,
            act_dim,
            hidden_size=128,
            context_horizon=100,
            action_tanh=False,
            **kwargs
    ):
        super().__init__()
        self.state_dim = state_dim
        self.act_dim = act_dim
        self.hidden_size = hidden_size
        self.context_horizon = context_horizon

        config = GPT2Config(vocab_size=1, n_embd=hidden_size, **kwargs)
        self.transformer = GPT2Model(config)

        # one whole transition per token: s + a + s' + r
        self.embed_transition = nn.Linear(
            2 * state_dim + act_dim + 1, hidden_size)
        self.embed_ln = nn.LayerNorm(hidden_size)

        self.predict_action = nn.Sequential(
            *([nn.Linear(hidden_size, act_dim)]
              + ([nn.Tanh()] if action_tanh else [])))

    def _tokens(self, query_states, context_states, context_actions,
                context_next_states, context_rewards):
        """(B, 1 + h, 2S + A + 1) stacked raw token features. h may be 0
        (empty context) or any length <= trained horizon."""
        b = query_states.shape[0]
        dev = query_states.device
        query_tok = torch.cat([
            query_states,
            torch.zeros((b, self.act_dim + self.state_dim + 1), device=dev,
                        dtype=query_states.dtype)], dim=1)[:, None, :]
        if context_states is None or context_states.shape[1] == 0:
            return query_tok
        if context_rewards.dim() == 2:
            context_rewards = context_rewards[:, :, None]
        context_tok = torch.cat([
            context_states, context_actions, context_next_states,
            context_rewards], dim=2)
        return torch.cat([query_tok, context_tok], dim=1)

    def forward(self, query_states, context_states, context_actions,
                context_next_states, context_rewards,
                return_hidden_states=False):
        """query_states (B, S); context_* (B, h, .) with h >= 0 (or None).
        Returns action_preds (B, 1 + h, A) - one prediction per prefix
        length - and, when return_hidden_states=True, the per-layer residual
        stream list described in the module docstring."""
        seq = self._tokens(query_states, context_states, context_actions,
                           context_next_states, context_rewards)
        inputs = self.embed_ln(self.embed_transition(seq))
        out = self.transformer(
            inputs_embeds=inputs,
            output_hidden_states=return_hidden_states,
        )
        preds = self.predict_action(out['last_hidden_state'])
        if return_hidden_states:
            return preds, list(out['hidden_states'])
        return preds

    @torch.no_grad()
    def get_action(self, query_state, context_states=None,
                   context_actions=None, context_next_states=None,
                   context_rewards=None, return_hidden_states=False):
        """Greedy rollout readout: prediction at the LAST token (= full
        provided context; the bare query token when context is empty).

        query_state: (S,) normalized state. context_*: (1, h, .) or None.
        Returns action (A,) and, when return_hidden_states=True, a list of
        n_layer+1 vectors (hidden_size,) = the residual stream at the last
        token position per layer (for rollout-state probes)."""
        q = query_state.reshape(1, self.state_dim)
        out = self.forward(q, context_states, context_actions,
                           context_next_states, context_rewards,
                           return_hidden_states=return_hidden_states)
        if return_hidden_states:
            preds, hidden = out
            return preds[0, -1], [h[0, -1] for h in hidden]
        return out[0, -1]
