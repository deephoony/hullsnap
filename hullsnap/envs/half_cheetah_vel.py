# Vendored from rlkit/envs/half_cheetah_vel.py
# (HalfCheetahVelEnvCustom, registered 'cheetah-vel-custom') and
# rlkit/envs/mujoco/half_cheetah.py (HalfCheetahEnv
# obs override). Only the rlkit register_env decorator was dropped; the env
# math is byte-identical to the data-collection env.
import numpy as np
from gym.envs.mujoco import HalfCheetahEnv as HalfCheetahEnv_


class HalfCheetahEnv(HalfCheetahEnv_):
    def _get_obs(self):
        return np.concatenate([
            self.sim.data.qpos.flat[1:],
            self.sim.data.qvel.flat,
            self.get_body_com("torso").flat,
        ]).astype(np.float32).flatten()

    def viewer_setup(self):
        camera_id = self.model.camera_name2id('track')
        self.viewer.cam.type = 2
        self.viewer.cam.fixedcamid = camera_id
        self.viewer.cam.distance = self.model.stat.extent * 0.35
        self.viewer._hide_overlay = True


class HalfCheetahVelEnvCustom(HalfCheetahEnv):
    def __init__(self, idx=0, **kwargs):
        self.num_tasks = 40
        self.num_train = 20
        self.num_moderate = 10
        self.num_extreme = 10

        self._goal_idx = idx
        self.tasks = self.sample_tasks()
        self._task = self.tasks[self._goal_idx]
        self._goal_vel = self._task['velocity']
        self._goal = self._goal_vel
        self._max_episode_steps = 200
        self._step = 0
        super(HalfCheetahVelEnvCustom, self).__init__()

    def step(self, action):
        xposbefore = self.sim.data.qpos[0]
        self.do_simulation(action, self.frame_skip)
        xposafter = self.sim.data.qpos[0]

        forward_vel = (xposafter - xposbefore) / self.dt
        forward_reward = -1.0 * abs(forward_vel - self._goal_vel)
        ctrl_cost = 0.5 * 1e-1 * np.sum(np.square(action))

        observation = self._get_obs()
        reward = forward_reward - ctrl_cost
        self._step += 1
        done = False
        infos = dict(reward_forward=forward_reward,
            reward_ctrl=-ctrl_cost, task=self._task)
        if self._step >= self._max_episode_steps:
            done = True
        return (observation, reward, done, infos)

    def sample_tasks(self, ):
        velocities = np.linspace(0.1, 4.0, num=self.num_tasks)
        tasks = [{'velocity': velocity} for velocity in velocities]
        return tasks

    def get_all_task_idx(self):
        return range(self.num_tasks)

    def reset(self):
        self._step = 0
        return super().reset()

    def reset_task(self, idx):
        self._goal_idx = idx
        self._task = self.tasks[idx]
        self._goal_vel = self._task['velocity']
        self._goal = self._goal_vel
        self.reset()

    def get_task(self, ):
        return self._task

    def get_idx(self,):
        return self._goal_idx

    def task_modes(self,):
        return {
            'train': list(range(10, 30)),
            'moderate': list(range(5, 10)) + list(range(30, 35)),
            'extreme': list(range(0, 5)) + list(range(35, 40))
        }

    def get_mode(self, ):
        idx = self._goal_idx
        for k, v in self.task_modes().items():
            if idx in v:
                return k


# ---------------------------------------------------------------------------
# D5 "widened" variant for the wall move-or-dissolve diagnostic.
#
# Same physics, same reward, same obs as HalfCheetahVelEnvCustom -- ONLY the
# task list is extended: ids 0..39 are the original linspace(0.1, 4.0, 40)
# velocities (bit-identical), ids 40..49 are the VIRTUAL near-band targets
# 3.05, 3.10, ..., 3.50 whose offline data is produced by exact reward
# relabeling (scripts/make_widened_dataset.py), never by new data collection.
#
# Split semantics of this variant (see the widened manifest):
#   train    = 10..29 (theta 1.1-3.0, unchanged) + 40..49 (virtual 3.05-3.5)
#   moderate = 5..9 (theta 0.6-1.0, genuine OOD below)
#              + 30..34 (theta 3.1-3.5, NOW INSIDE the widened coverage:
#                        an in-coverage sanity band, NOT an OOD test)
#   extreme  = 0..4 (theta 0.1-0.5, genuine OOD below)
#              + 35..39 (theta 3.6-4.0, THE far band: never relabeled, never
#                        used as a relabel source, the only legitimate
#                        beyond-hull test for the widened agent)
# ---------------------------------------------------------------------------
VIRTUAL_VELOCITIES = [3.05, 3.10, 3.15, 3.20, 3.25, 3.30, 3.35, 3.40, 3.45, 3.50]


class HalfCheetahVelEnvWidened(HalfCheetahVelEnvCustom):
    def __init__(self, idx=0, **kwargs):
        super(HalfCheetahVelEnvWidened, self).__init__(idx=idx, **kwargs)

    def sample_tasks(self, ):
        self.num_tasks = 40 + len(VIRTUAL_VELOCITIES)
        velocities = list(np.linspace(0.1, 4.0, num=40)) + list(VIRTUAL_VELOCITIES)
        return [{'velocity': float(v)} for v in velocities]

    def task_modes(self,):
        return {
            'train': list(range(10, 30)) + list(range(40, 50)),
            'moderate': list(range(5, 10)) + list(range(30, 35)),
            'extreme': list(range(0, 5)) + list(range(35, 40)),
        }


# ---------------------------------------------------------------------------
# E4 "dense" variant: does hull-snap depend on the NUMBER
# of training tasks? Same physics, same reward, same obs as
# HalfCheetahVelEnvCustom -- ONLY the task list is extended: ids 0..39 are the
# original linspace(0.1, 4.0, 40) velocities (bit-identical), ids 40..58 are 19
# VIRTUAL in-hull MIDPOINT targets 1.15, 1.25, ..., 2.95 (between consecutive
# training velocities) whose offline data is produced by exact reward
# relabeling of a neighboring real train task's trajectories
# (scripts/make_dense_dataset.py), never by new data collection.
#
# Split semantics of this variant (see the cheetah-vel-n39 manifest):
#   train    = 10..29 (theta 1.1-3.0, unchanged) + 40..58 (virtual midpoints)
#              -> 39 training tasks on the UNCHANGED hull [1.1, 3.0]
#   moderate = 5..9 + 30..34, extreme = 0..4 + 35..39 (unchanged, genuine OOD)
# ---------------------------------------------------------------------------
VIRTUAL_MIDPOINTS = [round(1.15 + 0.1 * k, 2) for k in range(19)]


class HalfCheetahVelEnvDense(HalfCheetahVelEnvCustom):
    def __init__(self, idx=0, **kwargs):
        super(HalfCheetahVelEnvDense, self).__init__(idx=idx, **kwargs)

    def sample_tasks(self, ):
        self.num_tasks = 40 + len(VIRTUAL_MIDPOINTS)
        velocities = list(np.linspace(0.1, 4.0, num=40)) + list(VIRTUAL_MIDPOINTS)
        return [{'velocity': float(v)} for v in velocities]

    def task_modes(self,):
        return {
            'train': list(range(10, 30)) + list(range(40, 40 + len(VIRTUAL_MIDPOINTS))),
            'moderate': list(range(5, 10)) + list(range(30, 35)),
            'extreme': list(range(0, 5)) + list(range(35, 40)),
        }
