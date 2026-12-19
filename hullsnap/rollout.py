# Shared DT eval-rollout loop for the HULLSNAP scripts.
#
# Task I refactor: evaluate_episode_rtg moved verbatim out of
# scripts/train_pdt.py (itself forked from
# prompt_dt.prompt_evaluate_episodes.prompt_evaluate_episode_rtg) so that
# eval_rollout.py logs rollouts through the EXACT code path the trainer's
# in-training evals use. Only addition: collect=True returns the per-timestep
# trajectory (raw un-normalized s_t, emitted a_t, reward r_t) on top of the
# unchanged (episode_return, episode_length) - default behavior identical.
#
# Task B, D3: opt-in collect_hidden=True (requires collect=True)
# additionally logs, per timestep, the residual stream at the CURRENT s_t token
# of the main sequence for every layer (UnifiedDT.get_action with
# return_hidden_states=True: n_layer+1 vectors, index 0 = post-embed_ln input
# to block 0 = the layer-0 input baseline, index -1 = ln_f output). The action
# taken is bit-identical to the default path (same forward, extra readout
# only); defaults unchanged.
#
# D4, MW families: opt-in collect_success=True (requires
# collect=True) additionally reads info['success'] from the 4th element of
# env.step's return every timestep (the vendored MetaWorldRandVecBase.step
# exposes it; NormalizedBoxEnv passes info through) into traj['successes'].
# Envs whose step returns no info dict / no 'success' key yield 0.0 rows.
# Defaults unchanged.
import numpy as np
import torch


def evaluate_episode_rtg(env, state_dim, act_dim, model, max_ep_len, scale,
                         state_mean, state_std, device, target_return, prompt,
                         collect=False, collect_hidden=False,
                         collect_success=False):
    # forked from prompt_dt.prompt_evaluate_episodes.prompt_evaluate_episode_rtg
    model.eval()
    state_mean = torch.from_numpy(state_mean).to(device=device)
    state_std = torch.from_numpy(state_std).to(device=device)

    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]
    states = torch.from_numpy(np.asarray(state, dtype=np.float32)).reshape(1, state_dim).to(device)
    actions = torch.zeros((0, act_dim), device=device, dtype=torch.float32)
    rewards = torch.zeros(0, device=device, dtype=torch.float32)
    target_returns = torch.tensor(target_return / scale, device=device,
                                  dtype=torch.float32).reshape(1, 1)
    timesteps = torch.tensor(0, device=device, dtype=torch.long).reshape(1, 1)

    episode_return, episode_length = 0., 0
    hidden_rows = [] if (collect and collect_hidden) else None
    success_rows = [] if (collect and collect_success) else None
    for t in range(max_ep_len):
        actions = torch.cat([actions, torch.zeros((1, act_dim), device=device)], dim=0)
        rewards = torch.cat([rewards, torch.zeros(1, device=device)])
        with torch.no_grad():
            if hidden_rows is not None:
                action, hs = model.get_action(
                    (states - state_mean) / state_std,
                    actions,
                    rewards,
                    target_returns,
                    timesteps,
                    prompt=prompt,
                    return_hidden_states=True,
                )
                # hs: list of n_layer+1 tensors (hidden_size,) at the current
                # s_t token -> one (n_layer+1, H) row per timestep
                hidden_rows.append(torch.stack(hs, dim=0).detach().cpu().numpy())
            else:
                action = model.get_action(
                    (states - state_mean) / state_std,
                    actions,
                    rewards,
                    target_returns,
                    timesteps,
                    prompt=prompt,
                )
        actions[-1] = action
        action = action.detach().cpu().numpy()

        step_result = env.step(action)
        state, reward, done = step_result[0], step_result[1], step_result[2]
        if success_rows is not None:
            info = step_result[3] if len(step_result) > 3 else {}
            success_rows.append(float(info.get('success', 0.0))
                                if isinstance(info, dict) else 0.0)

        cur_state = torch.from_numpy(np.asarray(state, dtype=np.float32)).reshape(1, state_dim).to(device)
        states = torch.cat([states, cur_state], dim=0)
        rewards[-1] = reward

        pred_return = target_returns[0, -1] - (reward / scale)
        target_returns = torch.cat([target_returns, pred_return.reshape(1, 1)], dim=1)
        timesteps = torch.cat(
            [timesteps, torch.ones((1, 1), device=device, dtype=torch.long) * (t + 1)], dim=1)

        episode_return += reward
        episode_length += 1
        if done:
            break

    if collect:
        # states holds [s_0 .. s_T] (raw, un-normalized); a_t was computed on
        # states[t], so per-timestep rows are (states[t], actions[t], rewards[t]).
        traj = {
            'states': states[:episode_length].detach().cpu().numpy().astype(np.float32),
            'actions': actions[:episode_length].detach().cpu().numpy().astype(np.float32),
            'rewards': rewards[:episode_length].detach().cpu().numpy().astype(np.float32),
        }
        if hidden_rows is not None:
            # (episode_length, n_layer+1, hidden_size)
            traj['hidden'] = np.stack(
                hidden_rows[:episode_length], axis=0).astype(np.float32)
        if success_rows is not None:
            # (episode_length,) per-timestep info['success']; the MW episode
            # success convention is max over timesteps (any-time success)
            traj['successes'] = np.asarray(
                success_rows[:episode_length], dtype=np.float32)
        return episode_return, episode_length, traj

    return episode_return, episode_length
