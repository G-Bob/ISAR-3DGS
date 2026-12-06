"""Comparison methods on jul17_24 Skynet-5D days 1-8 (fitted-SGP4 BSAT, 467 CPIs, 751 px), 2026-12-04.
Efficient-3DGS (B_Pei_uniform), ISAR-GS (B_ISARGS) and ISAR-NeRF (isar_nerf_reconstruction_framework --method isarnerf;
replaces RNSplat at the user's request). Same CPI list and initializer as src_d1d8 jul17_24_skynet5d_d1to8, 6000 iterations,
seed 42, image_size 751 (native). Gaussian baselines run through goes_suite.execute with the 6000-iteration loop patches of
d6_day7_20261130/s8/src (copied); ISAR-NeRF uses the RaNeRF command of goes_main_20261025/ranerf/ranerf.sbatch with
--method isarnerf, 6000 iterations, image 256 as RaNeRF (751 px ran out of memory on a 40 GB A100 in estimate_los_attenuation;
user chose 256 px, 2026-12-04).
Usage (ISAR-3DGS root): python outputs/src_d1d8_20261204/baselines_d1to8.py prep | run NAME [ITERS] [--smoke] | eval
NAME in B_Pei_uniform, B_ISARGS, isarnerf. Creates new files only; existing run dirs are renamed, never deleted."""
import json, os, shutil, sys, time
from pathlib import Path
sys.path.insert(0, 'outputs/src_d1d8_20261204')
import src_d1d8 as S
gs = S.gs
P, M, D = 'jul17_24', 'skynet5d', 'd1to8'
SRCRUN = S.BASE / f'{P}_{M}_{D}'; R = S.BASE / f'baselines_{P}_{M}_{D}'
NAMES = SRCRUN / 'train_cpis.txt'; INIT = SRCRUN / 'init' / 'initializer.npz'
FW = Path('/rds/projects/g/gashinms-1005113/Yao/programs/isar_nerf_reconstruction_framework')
ITERS = 6000; SIZE = 751

_write = gs.write
def write(p, v):  # every baseline config passes through here: native image size
    if isinstance(v, dict) and 'image_size' in v and 'native_dr' in v: v = dict(v, image_size=SIZE)
    return _write(p, v)
gs.write = write


def point():
    gs.ROOT, gs.DATA, gs.GT, gs.PSRC = R, S.data_root(P, M), S.GTS[M], R / 'src' / 'psrc'


def prep():
    R.mkdir(exist_ok=True)
    if not (R / 'src').exists(): shutil.copytree('outputs/d6_day7_20261130/s8/src', R / 'src', ignore=shutil.ignore_patterns('__pycache__'))
    a = R / 'init' / 'ALL'; a.mkdir(parents=True, exist_ok=True)  # goes_suite.execute reads ROOT/init/ALL/initializer.npz for ISAR-GS
    if not (a / 'initializer.npz').exists(): (a / 'initializer.npz').symlink_to(INIT.resolve())
    shutil.copy2(NAMES, a / 'train_cpis.txt')
    out = R / 'isarnerf' / 'data_train'
    if not out.exists():
        out.mkdir(parents=True); src = Path(S.data_root(P, M)); names = NAMES.read_text().split()
        for k, n in enumerate(names, 1):
            d = out / ('starlink%04d' % k); (d / 'Es').mkdir(parents=True)
            os.symlink(src / n / 'view_angle.npy', d / 'Es' / 'view_angle.npy'); os.symlink(src / n / 'isar_images_noaxis', d / 'isar_images_noaxis')
        (out / 'cpi_order.txt').write_text('\n'.join(names) + '\n')
    gs.write(R / 'PLAN.json', dict(data=S.data_root(P, M), cpis=f'{len(NAMES.read_text().split())} from {NAMES}', init=str(INIT), iters=ITERS, image_size=SIZE,
             methods=['B_Pei_uniform', 'B_ISARGS', 'isarnerf'], note='RNSplat replaced by ISAR-NeRF (user, 2026-12-04)'))
    print('PREPARED', R, flush=True)


def run(name, iters=ITERS, smoke=False):
    point(); r = (R / 'smoke' / name) if smoke else (R / name)
    if r.exists():
        if smoke or (r / 'exit.json').exists(): r.rename(r.with_name(r.name + '.old%d' % int(time.time())))
        else: raise SystemExit(f'{r} exists without exit.json (running elsewhere?)')
    r.mkdir(parents=True)
    if name != 'isarnerf': code = gs.execute(name, r, iters=iters, names_file=R / 'init' / 'ALL' / 'train_cpis.txt')
    else:
        cmd = [gs.PY, '-u', 'run_reconstruction.py', '--method', 'isarnerf', '--data_root', str((R / 'isarnerf' / 'data_train').resolve()), '--out_dir', str(r.resolve() / 'out'),
               '--iters', str(iters), '--num_rays', '4096', '--image_size', '256', '--sample_count', '64', '--bbox', '6', '--no_complex', '--seed', '42',
               '--density_resolution', '192', '--save_every', '1000', '--preview_every', '1000']
        gs.write(r / 'started.json', dict(time=time.time(), cwd=str(FW), command=cmd))
        with open(r / 'train.log', 'w') as f: code = __import__('subprocess').call(cmd, cwd=FW, stdout=f, stderr=__import__('subprocess').STDOUT)
        gs.write(r / 'exit.json', dict(code=code))
    print(time.strftime('%H:%M:%S'), 'RUN_DONE', name, 'smoke' if smoke else '', 'code', code, flush=True); return code


def evaluate():
    import numpy as np, torch, glob
    from scipy.spatial import cKDTree
    sys.path.insert(0, 'outputs/q_main_20261017'); from plyread import read_ply
    GT = np.load(S.GTS[M]); TG = cKDTree(GT)
    def metrics(x):
        dp = TG.query(x)[0]; dg = cKDTree(x).query(GT)[0]
        return dict(N=int(len(x)), cd1=float(.5 * (dp.mean() + dg.mean())), acc=float(dp.mean()), comp=float(dg.mean()), cov005=float(100 * (dg < .05).mean()),
                    cov01=float(100 * (dg < .1).mean()), far03=int((dp > .3).sum()))
    sc = {}
    for k, f in [('SC-GS + prune 0.3', SRCRUN / 'prune0.3/training/checkpoints/final.pt'), ('SC-GS', SRCRUN / 'run/training/checkpoints/final.pt')]:
        ck = torch.load(f, map_location='cpu', weights_only=False); T = ck['arguments'].get('final_support_temperature', 1.)
        x = ck['model']['means'].double().numpy(); q = torch.sigmoid(ck['model']['support_logits'].reshape(-1) / T).double().numpy(); sc[k] = x[q >= .5]
    K = len(sc['SC-GS + prune 0.3']); pts = dict(sc)
    for name, f in [('Efficient-3DGS', R / 'B_Pei_uniform/run/gaussians_final.ply'), ('ISAR-GS', R / 'B_ISARGS/training_stage/gaussians_final.ply')]:
        if not f.exists(): print('NOT_FINISHED', name, flush=True); continue
        v = read_ply(f); p = np.stack([v['x'], v['y'], v['z']], 1).astype(float); a = np.asarray(v['target_support_probability'], float); pts[name] = p[np.argsort(-a)[:K]]
    g = sorted(glob.glob(str(R / 'isarnerf/out/**/density_grid.npy'), recursive=True))
    if g:
        grid = np.load(g[-1]); res = grid.shape[0]; idx = np.array(np.unravel_index(np.argsort(grid.ravel())[::-1][:K], grid.shape)).T
        pts['ISAR-NeRF'] = -6. + idx.astype(float) / (res - 1) * 12.
    else: print('NOT_FINISHED ISAR-NeRF', flush=True)
    out = {k: metrics(v) for k, v in pts.items()}; out['K'] = K
    gs.write(R / 'metrics.json', out); np.savez_compressed(R / 'points_eval.npz', **{k.replace(' ', '_'): v for k, v in pts.items()})
    print('%-20s %6s %7s %7s %7s %6s %6s %6s' % ('method', 'N', 'CD-L1', 'Acc', 'Comp', 'cov.05', 'cov.1', '>0.3m'))
    for k, v in out.items():
        if k != 'K': print('%-20s %6d %7.4f %7.4f %7.4f %6.1f %6.1f %6d' % (k, v['N'], v['cd1'], v['acc'], v['comp'], v['cov005'], v['cov01'], v['far03']), flush=True)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prep': prep()
    elif cmd == 'eval': evaluate()
    else:
        rest = [a for a in sys.argv[2:] if a != '--smoke']
        sys.exit(run(rest[0], int(rest[1]) if len(rest) > 1 else ITERS, smoke='--smoke' in sys.argv) or 0)
