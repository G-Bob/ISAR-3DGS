"""Single-day SC-GS source models on the fitted-SGP4 BSAT data (2026-12-04).

Six data sets (period jul17_24 / sep13_20 / nov10_17 x CAD goesR / skynet5d, 295-305 GHz, Kaiser beta 8) and two source
sets each: d1 = CPIs of the first UTC day of the period (row 1 of day_index.csv), d1to8 = CPIs of UTC days 1-8 (rows 1-8,
the whole period). 12 runs, named <period>_<model>_d1 / _d1to8. (v1 of 2026-12-04 18:07 used day 8 alone; those runs were cancelled.)
Fitting uses the native 751x751 images (image_size 751, native_dr/dd unchanged: 1.5 cm range, 1.929 deg aperture).
Method = current main model (M_nosurf): SH3 + echo mask, lambda_support_binary 1.0, geometric surface terms off
(lambda_surface, local_plane, normal_consistency, reference_normal, bidirectional_plane, scale_smoothness, coverage_band = 0),
bbox kept; 6000 iterations with every absolute interval halved (as d6_day7_20261130). Initializer per run: backprojection
+ multi-CPI tracks from that run's own training images (goes_suite.initialize recipe).
Usage (from ISAR-3DGS root):  python outputs/src_d1d8_20261204/src_d1d8.py list|prep|run [--workers 4] [--smoke]
Creates new files only; an existing run directory is renamed, never deleted."""
import csv, glob, json, os, sys, threading, time
from pathlib import Path

sys.path.insert(0, 'outputs/goes_main_20261025')
import goes_suite as gs

BASE = Path('outputs/src_d1d8_20261204')
G6 = '/rds/projects/g/gashinms-1005113/Yao/programs/GEIST-6/'
PERIODS = ['jul17_24', 'sep13_20', 'nov10_17']; MODELS = ['goesR', 'skynet5d']; DAYS = {'d1': 1, 'd1to8': 8}  # number of leading UTC days (rows of day_index.csv) in the training set
GTS = {'goesR': Path('outputs/goes_main_20261025/goes_gt_blender_5000.npy').resolve(),
       'skynet5d': Path('outputs/bsat_observation_days_20261004/skynet_gt_blender_5000.npy').resolve()}
ITERS = 6000; SCALE = ITERS / 12000; SIZE = 751
GLOCK = threading.Lock()
KEYS = ('surface_field_projection_interval', 'lr_decay_interval', 'adaptive_interval', 'split_cooldown_iterations')
NOSURF = ('lambda_surface', 'lambda_local_plane', 'lambda_normal_consistency', 'lambda_reference_normal', 'lambda_bidirectional_plane',
          'lambda_scale_smoothness', 'lambda_coverage_band')


def data_root(p, m): return f'{G6}datasets/bsat_sgp4_fit_{m}_295_305_beta8/bsat_{p}_fitted_continuous_1min'
def day_index(p): return list(csv.DictReader(open(f'{G6}orbit_inputs/bsat_{p}_fitted_continuous_1min/day_index.csv')))


def runs():
    return [(p, m, d) for p in PERIODS for m in MODELS for d in DAYS]


def train_names(p, m, d):
    rows = day_index(p)[:DAYS[d]]; assert len(rows) == DAYS[d]; root = data_root(p, m)
    names = [f'cpi_{k:06d}' for k in range(int(rows[0]['global_K_start']), int(rows[-1]['global_K_end']) + 1)]
    ok = [n for n in names if os.path.exists(f'{root}/{n}/_COMPLETE.json') and glob.glob(f'{root}/{n}/isar_images_noaxis/*.png')]
    return rows[0]['day_utc'] + '..' + rows[-1]['day_utc'], names, ok


def config(r, p, m, names_file, init):
    gs.DATA = data_root(p, m)
    c = gs.gs_config(r, names_file, init)
    c.update(lambda_support_binary=1.0, image_size=SIZE, iters=ITERS, budget_scaling=f'iters {ITERS}, absolute intervals x{SCALE}')
    for k in KEYS: c[k] = max(1, int(round(c[k] * SCALE)))
    for k in NOSURF: c[k] = 0.0
    return c


def point(p, m):
    gs.DATA, gs.GT = data_root(p, m), GTS[m]


def prep(p, m, d):
    r = BASE / f'{p}_{m}_{d}'; i = r / 'init'; i.mkdir(parents=True, exist_ok=True); point(p, m)
    day, names, ok = train_names(p, m, d); assert ok == names, (r.name, sorted(set(names) - set(ok))[:5])
    (r / 'train_cpis.txt').write_text('\n'.join(ok) + '\n')
    if not (i / 'initializer.npz').exists():
        gs.write(i / 'config.json', config(i, p, m, r / 'train_cpis.txt', i / 'initializer.npz')); gs.initialize(i, ok)
    gs.write(r / 'PLAN.json', dict(period=p, model=m, source_day=d, day_utc=day, cpis=f'{len(ok)} ({ok[0]}..{ok[-1]})', data_root=gs.DATA,
             gt=str(GTS[m]), image_size=SIZE, iters=ITERS, method='M_nosurf: SH3+echo mask, lambda_support_binary 1, geometric surface terms 0, bbox kept',
             init=str(i / 'initializer.npz')))
    print('PREPARED', r.name, day, len(ok), flush=True)


def train(p, m, d, smoke=False):
    r = BASE / f'{p}_{m}_{d}'; t = r / ('smoke' if smoke else 'run')
    if t.exists():
        if smoke or (t / 'exit.json').exists(): t.rename(t.with_name(t.name + '.old%d' % int(time.time())))
        else: print('SKIP', t, 'running elsewhere', flush=True); return None
    t.mkdir(parents=True); iters = 2 if smoke else ITERS; data = data_root(p, m)
    with GLOCK:  # gs.DATA is module-global and the queue runs threads
        point(p, m); gs.write(t / 'config.json', config(t, p, m, r / 'train_cpis.txt', r / 'init' / 'initializer.npz')); env = gs.env_gs()
    assert json.loads((t / 'config.json').read_text())['data_root'] == data
    cmd = [gs.PY, '-u', str(gs.GEN), '--config', str(t / 'config.json'), '--data_root', data, '--out_dir', str(t / 'training'),
           '--encounter_names_file', str((r / 'train_cpis.txt').resolve()), '--frames_per_encounter', '1', '--images_per_encounter', '1',
           '--iters', str(iters), '--views_per_batch', '8', '--checkpoint_interval', '500', '--preview_interval', '500', '--seed', '42', '--device', 'cuda']
    t0 = time.time(); gs.write(t / 'started.json', dict(time=t0, command=cmd))
    code = gs.run_logged(cmd, env, t / 'train.log'); gs.write(t / 'exit.json', dict(code=code, seconds=time.time() - t0))
    print(time.strftime('%H:%M:%S'), 'RUN_DONE', r.name, 'smoke' if smoke else '', 'code', code, '%.0f s' % (time.time() - t0), flush=True)
    return code


def queue(workers, smoke):
    todo = runs(); lock = threading.Lock()
    def w():
        while True:
            with lock:
                if not todo: return
                job = todo.pop(0)
            try: train(*job, smoke=smoke)
            except Exception as e: print('CRASH', job, repr(e), flush=True)
    ts = [threading.Thread(target=w) for _ in range(workers)]
    for t in ts: t.start(); time.sleep(20)
    for t in ts: t.join()
    print('ALL_DONE', 'smoke' if smoke else '', flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]; smoke = '--smoke' in sys.argv
    workers = int(sys.argv[sys.argv.index('--workers') + 1]) if '--workers' in sys.argv else 4
    if cmd == 'list':
        for p, m, d in runs():
            day, names, ok = train_names(p, m, d); print(p, m, d, day, len(names), 'complete', len(ok), names[0], names[-1])
    elif cmd == 'prep':
        for job in runs(): prep(*job)
    else: queue(workers, smoke)
