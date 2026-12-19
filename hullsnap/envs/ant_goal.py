# Vendored from rlkit/envs/ant_goal.py
# (AntGoalEnvCustom, registered 'ant-goal-custom') and
# rlkit/envs/mujoco/ant.py (AntEnv). The rlkit
# MujocoEnv wrapper (automatically_set_obs_and_action_space=True) reduces to a
# plain gym MujocoEnv init on the rlkit ant.xml, copied to assets/ant.xml.
# Env math is byte-identical to the data-collection env.
import os

import numpy as np
from gym.envs.mujoco import mujoco_env

ENV_ASSET_DIR = os.path.join(os.path.dirname(__file__), 'assets')


class AntEnv(mujoco_env.MujocoEnv):
    def __init__(self, use_low_gear_ratio=False):
        if use_low_gear_ratio:
            xml_path = 'low_gear_ratio_ant.xml'
        else:
            xml_path = 'ant.xml'
        super().__init__(
            os.path.join(ENV_ASSET_DIR, xml_path),
            frame_skip=5,
        )

    def step(self, a):
        torso_xyz_before = self.get_body_com("torso")
        self.do_simulation(a, self.frame_skip)
        torso_xyz_after = self.get_body_com("torso")
        torso_velocity = torso_xyz_after - torso_xyz_before
        forward_reward = torso_velocity[0] / self.dt
        ctrl_cost = 0.
        contact_cost = 0.5 * 1e-3 * np.sum(
            np.square(np.clip(self.sim.data.cfrc_ext, -1, 1)))
        survive_reward = 0.
        reward = forward_reward - ctrl_cost - contact_cost + survive_reward
        state = self.state_vector()
        notdone = np.isfinite(state).all() \
                  and state[2] >= 0.2 and state[2] <= 1.0
        done = not notdone
        ob = self._get_obs()
        return ob, reward, done, dict(
            reward_forward=forward_reward,
            reward_ctrl=-ctrl_cost,
            reward_contact=-contact_cost,
            reward_survive=survive_reward,
            torso_velocity=torso_velocity,
        )

    def _get_obs(self):
        return np.concatenate([
            self.sim.data.qpos.flat[2:],
            self.sim.data.qvel.flat,
        ])

    def reset_model(self):
        qpos = self.init_qpos + self.np_random.uniform(size=self.model.nq, low=-.1, high=.1)
        qvel = self.init_qvel + self.np_random.randn(self.model.nv) * .1
        self.set_state(qpos, qvel)
        return self._get_obs()

    def viewer_setup(self):
        self.viewer.cam.distance = self.model.stat.extent * 0.5


class AntGoalEnvCustom(AntEnv):
    def __init__(self, idx=0, **kwargs):
        self.num_tasks = 40
        self.num_train = 20
        self.num_moderate = 10
        self.num_extreme = 10

        self._goal_idx = idx
        self.tasks = self.sample_tasks()
        self._task = self.tasks[self._goal_idx]
        self._goal = self._task['goal']
        self._max_episode_steps = 200
        self._step = 0
        super(AntGoalEnvCustom, self).__init__()

    def step(self, action):
        self.do_simulation(action, self.frame_skip)
        xposafter = np.array(self.get_body_com("torso"))

        goal_reward = -np.sum(np.abs(xposafter[:2] - self._goal))

        ctrl_cost = .1 * np.square(action).sum()
        contact_cost = 0.5 * 1e-3 * np.sum(
            np.square(np.clip(self.sim.data.cfrc_ext, -1, 1)))
        survive_reward = 0.0
        reward = goal_reward - ctrl_cost - contact_cost + survive_reward
        state = self.state_vector()
        done = False
        ob = self._get_obs()
        self._step += 1
        if self._step >= self._max_episode_steps:
            done = True
        return ob, reward, done, dict(
            goal_forward=goal_reward,
            reward_ctrl=-ctrl_cost,
            reward_contact=-contact_cost,
            reward_survive=survive_reward,
        )

    def sample_tasks(self):
        angle = np.linspace(-np.pi / 2, np.pi / 2, 10)
        radius = [0.8, 1.2]
        training_goals = [(r * np.cos(a), r * np.sin(a)) for r in radius for a in angle]
        moderate_goals = [(1.6 * np.cos(a), 1.6 * np.sin(a)) for a in angle]
        angle = np.linspace(np.pi / 2, 3 * np.pi / 2)
        extreme_goals = [(1.6 * np.cos(a), 1.6 * np.sin(a)) for a in angle]
        goals = training_goals + moderate_goals + extreme_goals
        tasks = [{'goal': goal} for goal in goals]
        return tasks

    def _get_obs(self):
        return np.concatenate([
            self.sim.data.qpos.flat,
            self.sim.data.qvel.flat,
        ])

    def get_all_task_idx(self):
        return range(self.num_tasks)

    def reset(self):
        self._step = 0
        return super().reset()

    def reset_task(self, idx):
        self._goal_idx = idx
        self._task = self.tasks[idx]
        self._goal = self._task['goal']
        self.reset()

    def get_task(self, ):
        return self._task

    def get_idx(self,):
        return self._goal_idx

    def task_modes(self,):
        return {
            'train': list(range(0, 20)),
            'moderate': list(range(20, 30)),
            'extreme': list(range(30, 40))
        }

    def get_mode(self, ):
        idx = self._goal_idx
        for k, v in self.task_modes().items():
            if idx in v:
                return k
