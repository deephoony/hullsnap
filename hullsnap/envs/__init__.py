# Env factory for eval rollouts on the converted offline suite.
# Construction recipe mirrors data collection
# (the collect_data.py script of the offline-data collection):
#   env = NormalizedBoxEnv(ENVS[env_name](**env_params)); env.reset_task(goal_idx)
# MW families go through the vendored metaworld_randvec mechanism only
# (36-dim goal-stripped obs, metaworld v3) - never metaworld_base.
#
# E4: task-count variants (<base>-n10, cheetah-vel-n39)
# are dispatched through hullsnap.data_common.base_family -- a -n10 subset uses
# the base family's env class verbatim (same 40 tasks, only the dataset splits
# differ); cheetah-vel-n39 has its own extended task list
# (HalfCheetahVelEnvDense). Existing family names resolve exactly as before.


def make_env(family, idx):
    from .wrappers import NormalizedBoxEnv
    from ..data_common import base_family
    base = base_family(family)
    if family == 'cheetah-vel-n39':
        # E4 dense variant: ids 0-39 identical to cheetah-vel-custom,
        # ids 40-58 = virtual in-hull midpoints 1.15..2.95 (relabeled data).
        from .half_cheetah_vel import HalfCheetahVelEnvDense
        env = NormalizedBoxEnv(HalfCheetahVelEnvDense(idx=idx))
    elif base == 'cheetah-vel-custom':
        from .half_cheetah_vel import HalfCheetahVelEnvCustom
        env = NormalizedBoxEnv(HalfCheetahVelEnvCustom(idx=idx))
    elif base == 'cheetah-vel-widened':
        # D5 diagnostic variant: ids 0-39 identical to cheetah-vel-custom,
        # ids 40-49 = virtual near-band targets 3.05..3.50 (relabeled data).
        from .half_cheetah_vel import HalfCheetahVelEnvWidened
        env = NormalizedBoxEnv(HalfCheetahVelEnvWidened(idx=idx))
    elif base == 'ant-goal-custom':
        from .ant_goal import AntGoalEnvCustom
        env = NormalizedBoxEnv(AntGoalEnvCustom(idx=idx))
    elif base == 'ant-dir-custom':
        from .ant_dir import AntDirEnvCustom
        env = NormalizedBoxEnv(AntDirEnvCustom(idx=idx))
    elif base == 'walker-mass':
        from .walker_mass import WalkerParamsMass
        env = NormalizedBoxEnv(WalkerParamsMass(idx=idx))
    elif base == 'hopper-mass':
        from .hopper_mass import HopperParamsMass
        env = NormalizedBoxEnv(HopperParamsMass(idx=idx))
    elif base == 'walker-friction':
        from .walker_friction import WalkerParamsFriction
        env = NormalizedBoxEnv(WalkerParamsFriction(idx=idx))
    elif base == 'hopper-friction':
        from .hopper_friction import HopperParamsFriction
        env = NormalizedBoxEnv(HopperParamsFriction(idx=idx))
    elif base == 'humanoid-dir-custom':
        from .humanoid_dir import HumanoidDirEnvCustom
        env = NormalizedBoxEnv(HumanoidDirEnvCustom(idx=idx))
    elif base.startswith('mw-'):
        from .mw_randvec import MW_CLASSES
        if base not in MW_CLASSES:
            raise NotImplementedError(
                f'MW family {base} not vendored yet (add it to mw_randvec.py '
                f'from the read-only rlkit/envs/metaworld_randvec.py)')
        env = NormalizedBoxEnv(MW_CLASSES[base](idx=idx))
    else:
        raise NotImplementedError(f'no env class vendored for family {family}')
    env.reset_task(idx)
    return env
