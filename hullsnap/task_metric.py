"""Task parameters and distances between tasks, per family.

theta_of        the parameter vector of a task dict (speed, unit heading vector, goal,
                log mass or friction scale, MetaWorld goal)
param_dist      the distance used to find the nearest training task
reward_sup_dist the largest reward difference between two tasks where the reward form
                gives it in closed form, None otherwise
nearest_train   the nearest training task and its distance
hull_dist       the Euclidean distance to the convex hull of the training parameters
                (a true projection, not the nearest-task distance)
"""
import numpy as np

from .data_common import base_family  # the task-count variants share the base geometry

REWARD_SHIFT = {'cheetah-vel-custom', 'ant-dir-custom', 'ant-goal-custom', 'humanoid-dir-custom'}
DYN_SHIFT = {'hopper-mass', 'hopper-friction', 'walker-mass', 'walker-friction'}

def theta_of(env_name, task):
    env_name = base_family(env_name)
    if env_name == 'cheetah-vel-custom':
        return np.array([float(task['velocity'])])
    if env_name in ('ant-dir-custom', 'humanoid-dir-custom'):
        ang = float(task['goal'])
        return np.array([np.cos(ang), np.sin(ang)])          # unit vector (circular geometry)
    if env_name == 'ant-goal-custom':
        return np.asarray(task['goal'], dtype=float).reshape(2)
    if env_name in DYN_SHIFT:
        return np.array([np.log(float(task['scale']))])       # log-scale
    if env_name.startswith('mw-'):
        return np.asarray(task['goal'], dtype=float).reshape(-1)  # 3-D goal (obj start frozen)
    raise ValueError(env_name)

def param_dist(env_name, a, b):
    env_name = base_family(env_name)
    a = np.asarray(a, float); b = np.asarray(b, float)
    if env_name == 'ant-goal-custom':
        return float(np.abs(a - b).sum())                    # L1: matches reward -|x-g|_1
    return float(np.linalg.norm(a - b))

def reward_sup_dist(env_name, a, b):
    """Largest reward difference between the tasks a and b over states and actions, where the
    reward form gives it in closed form: the speed gap on HalfCheetah-Vel, the L1 goal gap on
    Ant-Goal, and for the heading families only the factor |u_a - u_b| of the unit headings.
    None for the mass and friction families."""
    env_name = base_family(env_name)
    a = np.asarray(a, float); b = np.asarray(b, float)
    if env_name == 'cheetah-vel-custom':
        return float(abs(a[0] - b[0]))
    if env_name == 'ant-goal-custom':
        return float(np.abs(a - b).sum())
    if env_name in ('ant-dir-custom', 'humanoid-dir-custom'):
        return float(np.linalg.norm(a - b))                  # geometric factor only
    return None

def nearest_train(env_name, theta_star, train_thetas):
    """train_thetas: dict idx -> theta. Returns (idx, dist)."""
    best = None
    for i, th in train_thetas.items():
        d = param_dist(env_name, theta_star, th)
        if best is None or d < best[1]:
            best = (i, d)
    return best

def hull_dist(env_name, theta_star, train_thetas):
    """Euclidean distance from theta* to the finite training-parameter hull.

    The one-dimensional case is the distance to the training interval. In
    higher dimensions we solve the simplex-constrained projection problem
    ``min_w ||sum_i w_i theta_i - theta_star||_2``. This is intentionally
    distinct from :func:`nearest_train`, whose distance can be strictly larger.
    """
    ths = np.stack(list(train_thetas.values()))
    t = np.asarray(theta_star, float)
    if ths.shape[1] == 1:
        lo, hi = ths.min(), ths.max()
        return float(max(lo - t[0], 0.0, t[0] - hi))

    # Import locally so utilities that need only scalar metrics keep their
    # lightweight import path.
    from scipy.optimize import minimize

    n = ths.shape[0]
    w0 = np.full(n, 1.0 / n)

    def objective(w):
        residual = w @ ths - t
        return 0.5 * float(residual @ residual)

    def gradient(w):
        return ths @ (w @ ths - t)

    result = minimize(
        objective,
        w0,
        jac=gradient,
        method='SLSQP',
        bounds=[(0.0, 1.0)] * n,
        constraints={'type': 'eq', 'fun': lambda w: float(w.sum() - 1.0),
                     'jac': lambda w: np.ones_like(w)},
        options={'ftol': 1e-12, 'maxiter': 1000},
    )
    if not result.success:
        raise RuntimeError('convex-hull projection failed: %s' % result.message)
    distance = float(np.linalg.norm(result.x @ ths - t))
    return 0.0 if distance < 1e-9 else distance
