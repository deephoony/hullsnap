"""Per-seed expert-relative gap of the MetaWorld rollouts, for rounding in centimeters.

The grid files (snap_grid_{pdt,dpt}.csv) and the ledger hold the across-seed mean and standard
deviation of this gap in meters, rounded to three or four decimals.  One decimal of a centimeter
would be a second rounding of that value, and a value such as 0.0145 m then sits exactly on a half.
This module returns the mean and the population standard deviation of the six per-seed values that
the grid was merged from, so that tools/make_tables.py and
tools/make_numbers.py round once and agree.  Both callers check the result against the rounded value
of the grid or the ledger before they use it.
"""
import json
import math
import os

DATA_ROOT = os.environ.get('HULLSNAP_DATA',
                           os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data', 'unpacked'))
ROOTS = [os.path.join(DATA_ROOT, 'analysis_grid'), os.path.join(DATA_ROOT, 'analysis')]


def seeds(fam, arch, split):
    """fam such as 'mw-push', arch 'pdt' or 'dpt', split 'train' or 'moderate' (the held-out band)."""
    for root in ROOTS:
        f = os.path.join(root, fam, 'd4_%s' % arch, 'd4_summary.json')
        if os.path.exists(f):
            with open(f) as fh:
                return [float(x) for x in json.load(fh)['dt_minus_expert_readout_gap_m']['few_shot'][split]['per_seed']]
    raise FileNotFoundError('no d4 summary for %s %s' % (fam, arch))


def mean_sd(fam, arch, split):
    """Mean and population standard deviation (ddof 0, the paper's convention) in meters."""
    v = seeds(fam, arch, split)
    if len(v) != 6:
        raise ValueError('expected six seeds for %s %s %s, got %d' % (fam, arch, split, len(v)))
    m = math.fsum(v) / len(v)
    return m, math.sqrt(math.fsum((x - m) ** 2 for x in v) / len(v))
