# Vendored from rlkit/envs/metaworld_randvec.py
# (MetaWorldRandVecBase + the mw-reach / mw-push families used by the
# HULLSNAP core grid; the other six mw-* classes live in the same read-only
# source file and can be vendored the same way if needed). Only the rlkit
# register_env import/decorators were dropped. Requires metaworld 3.0
# (v3 gymnasium API). Every task is a frozen
# custom-rand_vec metaworld.Task; obs is the 39-D metaworld obs with the
# 3-D goal stripped (36-D), the cheetah-vel analog: theta = goal alone,
# hidden from obs, inferable only through reward and behavior.
#
# Protocol note: MW OOD = moderate only; the extreme band
# (idx 30-39) is constructible here for provenance/diagnostics but is
# excluded from all paper evaluation (manifest use_extreme=false).
import pickle

import numpy as np
from gym import Env
from gym.spaces import Box


def _band_points(rng, n, lo, hi):
    """n deterministic, well-spread points inside an axis-aligned box:
    greedy farthest-point selection over a seeded uniform candidate cloud,
    axis-normalized so degenerate axes don't dominate the metric."""
    lo = np.asarray(lo, dtype=np.float64)
    hi = np.asarray(hi, dtype=np.float64)
    cand = lo + (hi - lo) * rng.random_sample((4096, lo.size))
    cand[0] = (lo + hi) / 2.0  # anchor: band center
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    chosen = [0]
    d = np.linalg.norm((cand - cand[0]) / span, axis=1)
    while len(chosen) < n:
        i = int(np.argmax(d))
        chosen.append(i)
        d = np.minimum(d, np.linalg.norm((cand - cand[i]) / span, axis=1))
    return cand[chosen]


class MetaWorldRandVecBase(Env):
    """Common wrapper: 40 frozen rand_vec tasks, goal-stripped 36-D obs."""
    METAWORLD_NAME = None
    OBJ_NOMINAL = None
    GOAL_BOX = None
    TRAIN_BAND = None
    MODERATE_BAND = None
    EXTREME_BAND = None
    SUCCESS_RADIUS = None
    MIN_GAP_MODERATE = 0.0
    MIN_GAP_EXTREME = 0.0
    MIN_OBJ_GOAL_XY = 0.0
    GRID_SEED = 20260814
    _GOAL_DIMS = 3

    def __init__(self, idx=0, n_tasks=40, max_episode_steps=200, **kwargs):
        assert n_tasks == 40, "Only n_tasks=40 supported"
        assert self.METAWORLD_NAME is not None

        import metaworld
        from metaworld.env_dict import ENV_CLS_MAP

        goals = self._build_goals()
        obj = np.asarray(self.OBJ_NOMINAL, dtype=np.float64)
        self._rand_vecs = [np.concatenate([obj, g]) for g in goals]
        if self.MIN_OBJ_GOAL_XY > 0:
            for k, v in enumerate(self._rand_vecs):
                d = float(np.linalg.norm(v[0:2] - v[3:5]))
                assert d >= self.MIN_OBJ_GOAL_XY, (
                    f"{self.METAWORLD_NAME} task {k}: obj-goal xy dist {d:.4f} "
                    f"< {self.MIN_OBJ_GOAL_XY} \u2014 would hang the reset rejection loop")

        env_cls = ENV_CLS_MAP[self.METAWORLD_NAME]
        self._inner_env = env_cls()
        self._mw_tasks = [
            metaworld.Task(
                env_name=self.METAWORLD_NAME,
                data=pickle.dumps(dict(rand_vec=v, env_cls=env_cls,
                                       partially_observable=False)))
            for v in self._rand_vecs
        ]

        self._goal_points = goals
        self.tasks = [{"goal": g.copy()} for g in goals]
        self._goal_idx = idx
        self._goal = self.tasks[idx]["goal"]

        self.num_tasks = 40
        self._max_episode_steps = max_episode_steps
        self._step = 0
        self._pending_seed = None

        full_low = self._inner_env.observation_space.low[:-self._GOAL_DIMS]
        full_high = self._inner_env.observation_space.high[:-self._GOAL_DIMS]
        self.observation_space = Box(full_low.astype(np.float32),
                                     full_high.astype(np.float32),
                                     dtype=np.float32)
        self.action_space = self._inner_env.action_space

    # ---- task grid ----

    @classmethod
    def _build_goals(cls):
        rng = np.random.RandomState(cls.GRID_SEED)
        train = _band_points(rng, 20, *cls.TRAIN_BAND)
        moderate = _band_points(rng, 10, *cls.MODERATE_BAND)
        extreme = _band_points(rng, 10, *cls.EXTREME_BAND)
        goals = np.concatenate([train, moderate, extreme], axis=0)
        box_lo = np.asarray(cls.GOAL_BOX[0], dtype=np.float64) - 1e-9
        box_hi = np.asarray(cls.GOAL_BOX[1], dtype=np.float64) + 1e-9
        assert (goals >= box_lo).all() and (goals <= box_hi).all(), \
            f"{cls.METAWORLD_NAME}: band point outside the native goal box"
        for i, g in getattr(cls, '_GOAL_REMAP', {}).items():
            goals[i] = np.asarray(g, dtype=np.float64)
        gap_mod, gap_ext = cls._nearest_train_gaps(goals)
        assert gap_mod >= cls.MIN_GAP_MODERATE - 1e-9, \
            f"{cls.METAWORLD_NAME}: moderate gap {gap_mod:.4f} < {cls.MIN_GAP_MODERATE}"
        assert gap_ext >= cls.MIN_GAP_EXTREME - 1e-9, \
            f"{cls.METAWORLD_NAME}: extreme gap {gap_ext:.4f} < {cls.MIN_GAP_EXTREME}"
        return goals

    @staticmethod
    def _nearest_train_gaps(goals):
        """Minimum held-out-to-training-point distances, not hull distances."""
        train, moderate, extreme = goals[:20], goals[20:30], goals[30:40]
        d = lambda held: float(min(
            np.linalg.norm(train - h, axis=1).min() for h in held))
        return d(moderate), d(extreme)

    @classmethod
    def split_audit(cls):
        """Radius-normalized nearest-training-point separation achieved."""
        goals = cls._build_goals()
        gap_mod, gap_ext = cls._nearest_train_gaps(goals)
        r = float(cls.SUCCESS_RADIUS)
        return dict(env=cls.METAWORLD_NAME, success_radius=r,
                    metric='minimum_nearest_training_point_distance',
                    nearest_train_gap_moderate_m=gap_mod,
                    nearest_train_gap_extreme_m=gap_ext,
                    nearest_train_gap_moderate_r=gap_mod / r,
                    nearest_train_gap_extreme_r=gap_ext / r)

    # ---- task management (rlkit convention) ----

    def reset_task(self, idx):
        self._goal_idx = idx
        self._goal = self.tasks[idx]["goal"]
        self.reset()

    def get_all_task_idx(self):
        return list(range(self.num_tasks))

    def get_idx(self):
        return self._goal_idx

    def get_task(self):
        return self.tasks[self._goal_idx]

    def task_modes(self):
        return {
            "train":    list(range(0, 20)),
            "moderate": list(range(20, 30)),
            "extreme":  list(range(30, 40)),
        }

    def get_mode(self):
        for name, idxs in self.task_modes().items():
            if self._goal_idx in idxs:
                return name
        return "unknown"

    # ---- gym interface ----

    def _strip_goal(self, obs):
        return obs[:-self._GOAL_DIMS].astype(np.float32)

    def reset(self, **_):
        self._step = 0
        self._inner_env.set_task(self._mw_tasks[self._goal_idx])
        if self._pending_seed is not None:
            if hasattr(self._inner_env, "seed"):
                self._inner_env.seed(self._pending_seed)
            self._pending_seed = None
        result = self._inner_env.reset()
        obs = result[0] if isinstance(result, tuple) else result
        # X9 tripwire: the env must actually be running our frozen rand_vec
        applied = np.asarray(self._inner_env._last_rand_vec, dtype=np.float64)
        expected = self._rand_vecs[self._goal_idx]
        assert applied.shape == expected.shape and np.allclose(applied, expected), (
            f"{self.METAWORLD_NAME} task {self._goal_idx}: rand_vec not applied "
            f"(got {applied}, expected {expected}) \u2014 degenerate-task bug")
        return self._strip_goal(obs)

    def step(self, action):
        result = self._inner_env.step(action)
        if len(result) == 5:
            obs, reward, term, trunc, info = result
        else:
            obs, reward, term, info = result
        self._step += 1
        done = bool(term) or self._step >= self._max_episode_steps
        out_info = {
            "success": float(info.get("success", 0.0)),
            "near_object": float(info.get("near_object", 0.0)),
            "grasp_success": float(info.get("grasp_success", 0.0)),
            "obj_to_target": float(info.get("obj_to_target", 0.0)),
            "goal_idx": int(self._goal_idx),
            "goal_xyz": np.asarray(self._goal, dtype=np.float64).tolist(),
        }
        return self._strip_goal(obs), np.float32(reward), bool(done), out_info

    def seed(self, seed=None):
        self._pending_seed = seed
        return [seed]

    def render(self, *args, **kwargs):
        return self._inner_env.render(*args, **kwargs)


class MWReach(MetaWorldRandVecBase):
    METAWORLD_NAME = "reach-v3"
    SUCCESS_RADIUS = 0.05
    OBJ_NOMINAL = (0.0, 0.62, 0.02)
    GOAL_BOX      = ((-0.10, 0.80, 0.05),  (0.10, 0.90, 0.30))
    TRAIN_BAND    = ((-0.10, 0.80, 0.05),  (0.10, 0.90, 0.125))
    MODERATE_BAND = ((-0.10, 0.80, 0.135), (0.10, 0.90, 0.185))   # adjacent: gap 0.2r, width 1r
    EXTREME_BAND  = ((-0.10, 0.80, 0.275), (0.10, 0.90, 0.30))
    MIN_GAP_MODERATE = 0.010   # 0.2 r - adjacent extrapolation
    MIN_GAP_EXTREME = 0.15     # 3.0 r
    MIN_OBJ_GOAL_XY = 0.158


class MWPush(MetaWorldRandVecBase):
    METAWORLD_NAME = "push-v3"
    SUCCESS_RADIUS = 0.05
    OBJ_NOMINAL = (0.0, 0.62, 0.02)
    GOAL_BOX      = ((-0.10, 0.80, 0.015),   (0.10, 0.90, 0.015))
    TRAIN_BAND    = ((-0.10, 0.80, 0.015),   (-0.05, 0.90, 0.015))
    MODERATE_BAND = ((-0.04, 0.80, 0.015),   (0.01, 0.90, 0.015))   # adjacent: gap 0.2r, width 1r
    EXTREME_BAND  = ((0.075, 0.80, 0.015),   (0.10, 0.90, 0.015))
    MIN_GAP_MODERATE = 0.010   # 0.2 r - adjacent extrapolation
    MIN_GAP_EXTREME = 0.125    # 2.5 r
    MIN_OBJ_GOAL_XY = 0.158




# D6: four more MW families vendored verbatim from the read-only
# rlkit/envs/metaworld_randvec.py (register_env decorators dropped).

class MWReachWall(MetaWorldRandVecBase):
    METAWORLD_NAME = "reach-wall-v3"
    SUCCESS_RADIUS = 0.05
    OBJ_NOMINAL = (0.0, 0.62, 0.015)
    GOAL_BOX      = ((-0.05, 0.85, 0.05),  (0.05, 0.90, 0.30))
    TRAIN_BAND    = ((-0.05, 0.85, 0.05),  (0.05, 0.90, 0.125))
    MODERATE_BAND = ((-0.05, 0.85, 0.135), (0.05, 0.90, 0.185))   # adjacent: gap 0.2r, width 1r
    EXTREME_BAND  = ((-0.05, 0.85, 0.275), (0.05, 0.90, 0.30))
    MIN_GAP_MODERATE = 0.010   # 0.2 r - adjacent extrapolation
    MIN_GAP_EXTREME = 0.15     # 3.0 r
    MIN_OBJ_GOAL_XY = 0.158


class MWPickPlace(MetaWorldRandVecBase):
    METAWORLD_NAME = "pick-place-v3"
    SUCCESS_RADIUS = 0.07
    OBJ_NOMINAL = (0.0, 0.60, 0.02)
    GOAL_BOX      = ((-0.10, 0.80, 0.05),  (0.10, 0.90, 0.30))
    TRAIN_BAND    = ((-0.10, 0.80, 0.05),  (0.10, 0.90, 0.09))
    MODERATE_BAND = ((-0.10, 0.80, 0.10),  (0.10, 0.90, 0.15))    # adjacent: gap 0.14r (hardest family, tightest gap)
    EXTREME_BAND  = ((-0.10, 0.80, 0.265), (0.10, 0.90, 0.30))
    MIN_GAP_MODERATE = 0.010   # 0.14 r - adjacent extrapolation
    MIN_GAP_EXTREME = 0.175    # 2.5 r
    MIN_OBJ_GOAL_XY = 0.158


class MWSoccer(MetaWorldRandVecBase):
    METAWORLD_NAME = "soccer-v3"
    SUCCESS_RADIUS = 0.07
    OBJ_NOMINAL = (0.0, 0.65, 0.03)
    GOAL_BOX      = ((-0.10, 0.80, 0.0),   (0.10, 0.90, 0.0))
    TRAIN_BAND    = ((-0.10, 0.80, 0.0),   (-0.055, 0.90, 0.0))
    MODERATE_BAND = ((0.028, 0.80, 0.0),   (0.055, 0.90, 0.0))
    EXTREME_BAND  = ((0.075, 0.80, 0.0),   (0.10, 0.90, 0.0))
    MIN_GAP_MODERATE = 0.083   # 1.19 r - documented MARGINAL family
    MIN_GAP_EXTREME = 0.13     # 1.86 r


class MWPlateSlide(MetaWorldRandVecBase):
    METAWORLD_NAME = "plate-slide-v3"
    SUCCESS_RADIUS = 0.07
    OBJ_NOMINAL = (0.0, 0.6, 0.0)   # physically inert (env places the puck)
    GOAL_BOX      = ((-0.10, 0.85, 0.0),   (0.10, 0.90, 0.0))
    TRAIN_BAND    = ((-0.10, 0.85, 0.0),   (-0.055, 0.90, 0.0))
    MODERATE_BAND = ((-0.045, 0.85, 0.0),  (0.025, 0.90, 0.0))    # adjacent: gap 0.14r, width 1r
    EXTREME_BAND  = ((0.075, 0.85, 0.0),   (0.10, 0.90, 0.0))
    MIN_GAP_MODERATE = 0.010   # 0.14 r - adjacent extrapolation
    MIN_GAP_EXTREME = 0.13     # 1.86 r


MW_CLASSES = {
    'mw-reach': MWReach,
    'mw-push': MWPush,
    'mw-reach-wall': MWReachWall,
    'mw-pick-place': MWPickPlace,
    'mw-soccer': MWSoccer,
    'mw-plate-slide': MWPlateSlide,
}
