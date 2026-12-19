#!/usr/bin/env python3
"""Regenerate the tables, the number macros and the figures of the paper from the shipped result
files (CPU only, no checkpoint, no dataset, no simulator).

    python reproduce.py <target> [--check] [--out DIR]

targets (table, figure and appendix numbers of the paper)
  numbers     the number macros of the text: results/numbers.tex (main text, paper/tools/make_numbers.py)
              and results/app_numbers.tex (appendix, paper/tools/make_app_numbers.py), and the cells of
              the self-context table (table_sources/appselfcontext.tex)
  tables      the 44 table bodies of Tables 1 to 43 (paper/tools/make_tables.py): results/tab_*.tex,
              and tables_verification.log with the counts of the values re-read and matched
  table<N>    the body of Table N
  figures     Figures 1 to 3 (paper/tools/make_figures.py): pdf and png into figures/, and the
              values drawn with the count of the checks into results/figlogs/fig_numbers.log
  figure<N>   the values drawn in Figure N
  selfcontext Appendix G.7, the self-context agents: scripts/aggregate_self_context.py aggregates
              the shipped per-task outputs again (t1_summary.json, t1_long.csv, t1_summary.md), and
              paper/selfcontext_numbers.py prints the numbers of the appendix
  all         everything above

--check compares every generated text file byte for byte with the expected file shipped in
expected/ (and the self-context cells with paper/tools/table_sources/appselfcontext.tex). The
figure images are not compared, since their bytes depend on the matplotlib version and the fonts.

The result files are read from $HULLSNAP_DATA if it is set, otherwise from data/unpacked/,
which the first run creates from data/results.tar.xz and checks against data/MANIFEST.sha256.
Outputs go to out/ (or --out DIR). The selfcontext target needs torch (CPU is enough),
because the aggregation imports the shared geometry of scripts/aggregate_probes.py, which
imports the package; the other targets need numpy, pandas, matplotlib and scipy.
"""
import argparse
import glob
import hashlib
import os
import subprocess
import sys
import tarfile

ROOT = os.path.dirname(os.path.abspath(__file__))
EXPECTED = os.path.join(ROOT, 'expected')
ARCHIVE = os.path.join(ROOT, 'data', 'results.tar.xz')
MANIFEST = os.path.join(ROOT, 'data', 'MANIFEST.sha256')

# printed table number -> the body files of that table (results/tab_<name>.tex)
TABLES = {
    1: ['fixedstate'],
    2: ['snapgrid', 'metaworld'],
    3: ['scale'],
    4: ['swap'],
    5: ['appfamilies'],
    6: ['appsplits'],
    7: ['appsplitsmw'],
    8: ['apphyper'],
    9: ['appparams'],
    10: ['apppositive'],
    11: ['apppositiveseeds'],
    12: ['appattain'],
    13: ['appgates'],
    14: ['appprecheck'],
    15: ['appfixedstate'],
    16: ['appinputcontrol'],
    17: ['appfixedmw'],
    18: ['appbehavior'],
    19: ['appbehslopes'],
    20: ['appreturns'],
    21: ['appreturnsmw'],
    22: ['appmetaworld'],
    23: ['appsweep'],
    24: ['appsweepseeds'],
    25: ['appn10'],
    26: ['appn10beh'],
    27: ['appn10lookup'],
    28: ['apprtg'],
    29: ['apprtgtf'],
    30: ['appnoprompt'],
    31: ['appclassical8'],
    32: ['appmwswap'],
    33: ['apporacle'],
    34: ['appdecomp'],
    35: ['appbehav'],
    36: ['appwidefar'],
    37: ['appaudit'],
    38: ['appnegctrl'],
    39: ['appnegctrlgain'],
    40: ['appthm1'],
    41: ['appthm1slack'],
    42: ['appthm1bound'],
    43: ['appselfcontext'],
}
# printed figure number -> file stem under figures/
FIGURES = {1: 'fig1_concept_rev', 2: 'fig2_readouts_rev', 3: 'fig3_walls_rev'}
# job -> the scripts it runs, in order ({data}: the result files, {out}: the output directory)
JOBS = {
    'numbers': [['paper/tools/make_app_numbers.py'], ['paper/tools/make_numbers.py']],
    'tables': [['paper/tools/make_tables.py']],
    'figures': [['paper/tools/make_figures.py']],
    'selfcontext': [['scripts/aggregate_self_context.py', '--in_root',
                     '{data}/rebuttal/analysis/cheetah-vel-custom/self_context',
                     '--agg', '{data}/rebuttal/agg', '--out', '{out}/selfcontext'],
                    ['paper/selfcontext_numbers.py', '--summary', '{out}/selfcontext/t1_summary.json',
                     '--out', '{out}/selfcontext/selfcontext_numbers.txt']],
}
ORDER = ['numbers', 'tables', 'figures', 'selfcontext']


def outputs(job):
    """(file under the output directory, the file it is compared with, relative to the repository)."""
    if job == 'numbers':
        return [('results/app_numbers.tex', 'expected/results/app_numbers.tex'),
                ('results/numbers.tex', 'expected/results/numbers.tex'),
                ('table_sources/appselfcontext.tex', 'paper/tools/table_sources/appselfcontext.tex')]
    if job == 'tables':
        names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(EXPECTED, 'results', 'tab_*.tex')))
        return [('results/' + n, 'expected/results/' + n) for n in names] + \
               [('tables_verification.log', 'expected/tables_verification.log')]
    if job == 'figures':
        return [('results/figlogs/fig_numbers.log', 'expected/results/figlogs/fig_numbers.log')]
    return [('selfcontext/' + n, 'expected/selfcontext/' + n)
            for n in ('t1_summary.json', 't1_long.csv', 't1_summary.md', 'selfcontext_numbers.txt')]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def data_dir():
    if os.environ.get('HULLSNAP_DATA'):
        return os.path.abspath(os.environ['HULLSNAP_DATA'])
    dest = os.path.join(ROOT, 'data', 'unpacked')
    done = os.path.join(dest, '.verified')
    stamp = sha256(MANIFEST)
    if os.path.exists(done) and open(done).read().split()[:1] == [stamp]:
        return dest
    print(f'[reproduce] unpacking {os.path.relpath(ARCHIVE, ROOT)} ...', flush=True)
    os.makedirs(dest, exist_ok=True)
    with tarfile.open(ARCHIVE, 'r:xz') as tar:
        members = tar.getmembers()
        for m in members:
            if m.name.startswith('/') or '..' in m.name.split('/') or not (m.isfile() or m.isdir()):
                raise SystemExit(f'refusing archive member {m.name!r}')
        if hasattr(tarfile, 'data_filter'):
            tar.extractall(dest, filter='data')
        else:
            tar.extractall(dest)
    n = 0
    for line in open(MANIFEST):
        if not line.strip() or line.startswith('#'):
            continue
        digest, name = line.rstrip('\n').split('  ', 1)
        if sha256(os.path.join(dest, name)) != digest:
            raise SystemExit(f'checksum mismatch: {name}')
        n += 1
    with open(done, 'w') as f:
        f.write(f'{stamp} {n} files verified\n')
    print(f'[reproduce] {n} result files verified against data/MANIFEST.sha256', flush=True)
    return dest


def run(job, out, data):
    env = dict(os.environ, HULLSNAP_DATA=data, HULLSNAP_OUT=out, PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg',
               SOURCE_DATE_EPOCH='315532800')
    os.makedirs(os.path.join(out, 'logs'), exist_ok=True)
    log = os.path.join(out, 'logs', job + '.log')
    if job == 'tables':     # a body file left by an earlier run must not pass for a new one
        for p in glob.glob(os.path.join(out, 'results', 'tab_*.tex')):
            os.remove(p)
    with open(log, 'w') as f:
        for argv in JOBS[job]:
            cmd = [sys.executable, os.path.join(ROOT, argv[0])] + [a.format(data=data, out=out) for a in argv[1:]]
            r = subprocess.run(cmd, cwd=out, env=env, stdout=f, stderr=subprocess.STDOUT)
            if r.returncode:
                raise SystemExit(f'{argv[0]} failed (exit {r.returncode}); see {log}')
    return outputs(job)


def check(job, pairs, out):
    ok, n = True, 0
    for rel, exp in pairs:
        p, e = os.path.join(out, rel), os.path.join(ROOT, exp)
        same = os.path.exists(p) and os.path.exists(e) and open(p, 'rb').read() == open(e, 'rb').read()
        if not same:
            print(f'[check] DIFFERS {rel}  ({exp})')
        ok &= same
        n += same
    if job == 'tables':
        made = {os.path.basename(p) for p in glob.glob(os.path.join(out, 'results', 'tab_*.tex'))}
        extra = sorted(made - {os.path.basename(rel) for rel, _ in pairs})
        for name in extra:
            print(f'[check] NOT EXPECTED results/{name}')
        ok &= not extra
    print(f'[check] {job}: {n} of {len(pairs)} files identical to the expected files')
    return ok


def show(target, out):
    if target == 'numbers':
        for name in ('numbers.tex', 'app_numbers.tex'):
            n = sum(1 for line in open(os.path.join(out, 'results', name)) if line.startswith('\\newcommand'))
            print(f'[reproduce] {n} macros in {os.path.join(out, "results", name)}')
    elif target == 'tables':
        print(open(os.path.join(out, 'tables_verification.log')).read().strip())
        n = len(glob.glob(os.path.join(out, 'results', 'tab_*.tex')))
        print(f'[reproduce] {n} table bodies in {os.path.join(out, "results")}')
    elif target.startswith('table'):
        for name in TABLES[int(target[5:])]:
            print(f'% results/tab_{name}.tex')
            print(open(os.path.join(out, 'results', f'tab_{name}.tex')).read().rstrip('\n'))
    elif target == 'figures':
        print(open(os.path.join(out, 'results', 'figlogs', 'fig_numbers.log')).read().splitlines()[-1])
        print(f'[reproduce] figures in {os.path.join(out, "figures")}')
    elif target.startswith('figure'):
        pre = 'fig%d ' % int(target[6:])
        stem = FIGURES[int(target[6:])]
        for line in open(os.path.join(out, 'results', 'figlogs', 'fig_numbers.log')):
            if line.startswith(pre) or stem in line:
                print(line.rstrip('\n'))
    elif target == 'selfcontext':
        print(open(os.path.join(out, 'selfcontext', 'selfcontext_numbers.txt')).read().strip())


def main():
    targets = ['numbers', 'tables'] + [f'table{n}' for n in TABLES] + ['figures'] + \
              [f'figure{n}' for n in FIGURES] + ['selfcontext', 'all']
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('target', choices=targets, metavar='target',
                    help='numbers, tables, table<N>, figures, figure<N>, selfcontext or all')
    ap.add_argument('--check', action='store_true', help='compare generated text files with the expected files')
    ap.add_argument('--out', default=os.path.join(ROOT, 'out'), help='output directory (default: out/)')
    a = ap.parse_args()
    data = data_dir()
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    todo = ORDER if a.target == 'all' else [a.target]
    ok = True
    for t in todo:
        job = 'tables' if t.startswith('table') else 'figures' if t.startswith('figure') else t
        pairs = run(job, out, data)
        print(f'==== {t} ====')
        show(t, out)
        if a.check:
            ok &= check(job, pairs, out)
    print(f'[reproduce] outputs under {out}')
    if a.check and not ok:
        raise SystemExit('some outputs differ from the expected files')
    if a.check:
        print('[reproduce] every checked output is identical to its expected file')


if __name__ == '__main__':
    main()
