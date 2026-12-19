# Vendored (trimmed) from rlkit/envs/wrappers.py
# (NormalizedBoxEnv). Data collection wrapped every env in
# NormalizedBoxEnv(env, obs_absmax=None): actions rescaled from [-1,1] to the
# wrapped action space and clipped, observations untouched, rewards unscaled.
# Eval rollouts must use the same wrapper so stored actions/rewards match.
import numpy as np
from gym.spaces import Box


class NormalizedBoxEnv:

    def __init__(self, env, reward_scale=1.):
        self._wrapped_env = env
        self._reward_scale = reward_scale
        ub = np.ones(env.action_space.shape)
        self.action_space = Box(-1 * ub, ub)

    @property
    def observation_space(self):
        return self._wrapped_env.observation_space

    def step(self, action):
        lb = self._wrapped_env.action_space.low
        ub = self._wrapped_env.action_space.high
        scaled_action = lb + (action + 1.) * 0.5 * (ub - lb)
        scaled_action = np.clip(scaled_action, lb, ub)
        next_obs, reward, done, info = self._wrapped_env.step(scaled_action)
        return next_obs, reward * self._reward_scale, done, info

    def reset(self, **kwargs):
        return self._wrapped_env.reset(**kwargs)

    def seed(self, seed=None):
        return self._wrapped_env.seed(seed)

    def __getattr__(self, attrname):
        if attrname == '_wrapped_env':
            raise AttributeError(attrname)
        return getattr(self._wrapped_env, attrname)

    def __str__(self):
        return "Normalized: %s" % self._wrapped_env
