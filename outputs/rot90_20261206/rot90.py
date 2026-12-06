"""Skynet-5D RTN +90 deg rotation study on BEAR (2026-12-06, user: test the new data with the setting found on TUBBS, check top-K).
Data: jul17_24 fitted-SGP4, 295-305 GHz, Kaiser beta 5, all 467 CPIs (days 1-8), three attitudes:
  beta5 = unrotated control, rx90 = RTN->CAD Rx90, ry90 = RTN->CAD Ry90 (GEIST-6/datasets/..._rtnRx90 / _rtnRy90).
Per data set, src_d1d8.py machinery (M_nosurf, initializer from the run's own images) and two variants (prune_run_v4 logic, visibility-aware
mask prune, PRUNE_MISS 0.3 / PRUNE_TOL 0.2, CLI --iters patched from the overrides):
  base    = 751 px, visibility, 6000 it        (TUBBS reference: CD .0894 at q>=0.5 on beta 8)
  s256n15 = 256 px, no visibility, 15000 it    (TUBBS best: q>=0.001 CD .0628, q>=0.5 .0819 on beta 8)
Evaluation (eval): CAD GT, q >= 0.5 / 0.01 / 0.001, top-K (K 11666), GT also tried rotated in case the reconstruction frame is not CAD.
Usage (ISAR-3DGS root): python outputs/rot90_20261206/rot90.py prep K | run K VARIANT | eval      K in beta5 rx90 ry90
New files only; nothing is overwritten or deleted."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, 'outputs/src_d1d8_20261204')
import src_d1d8 as S
gs = S.gs
B = Path('outputs/rot90_20261206'); P, M, D = 'jul17_24', 'skynet5d', 'd1to8'
DS = {'beta5': 'bsat_sgp4_fit_skynet5d_295_305_beta5', 'rx90': 'bsat_sgp4_fit_skynet5d_295_305_beta5_rtnRx90',
      'ry90': 'bsat_sgp4_fit_skynet5d_295_305_beta5_rtnRy90'}
VAR = {'base': {}, 's256n15': dict(image_size=256, disable_visibility=True, iters=15000)}
RX = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]; RY = [[0, 0, 1], [0, 1, 0], [-1, 0, 0]]; K = 11666


def use(k):
    S.data_root = lambda p, m: f'{S.G6}datasets/{DS[k]}/bsat_{p}_fitted_continuous_1min'; S.BASE = B / k
    return S.BASE / f'{P}_{M}_{D}'


def prep(k):
    r = use(k); S.prep(P, M, D); t = r / 'run'; t.mkdir(exist_ok=False); S.point(P, M); data = S.data_root(P, M)
    gs.write(t / 'config.json', S.config(t, P, M, r / 'train_cpis.txt', r / 'init' / 'initializer.npz'))
    cmd = [gs.PY, '-u', str(gs.GEN), '--config', str(t / 'config.json'), '--data_root', data, '--out_dir', str(t / 'training'),
           '--encounter_names_file', str((r / 'train_cpis.txt').resolve()), '--frames_per_encounter', '1', '--images_per_encounter', '1',
           '--iters', str(S.ITERS), '--views_per_batch', '8', '--checkpoint_interval', '500', '--preview_interval', '500', '--seed', '42', '--device', 'cuda']
    gs.write(t / 'started.json', dict(time=time.time(), command=cmd, note='template only: rot90.py run trains the variants, this run is not trained'))
    import numpy as np
    from scipy.spatial import cKDTree
    x = np.load(r / 'init' / 'initializer.npz')['points'][:, :3]; GT = np.load(S.GTS[M])
    for name, R in frame_candidates():
        g = GT @ np.asarray(R, float).T; print('INIT_VS_GT', k, name, 'CD %.4f' % (.5 * (cKDTree(g).query(x)[0].mean() + cKDTree(x).query(g)[0].mean())), flush=True)
    print('PREP_DONE', k, flush=True)


def frame_candidates():
    import numpy as np
    rx, ry = np.asarray(RX, float), np.asarray(RY, float)
    return [('identity', np.eye(3)), ('Rx90', rx), ('Rx90T', rx.T), ('Ry90', ry), ('Ry90T', ry.T)]


def run(k, v):
    r = use(k); src = r / 'run'; t = r / f'vis_{v}'; t.mkdir(); ov = VAR[v]
    c = json.loads((src / 'config.json').read_text())
    for key in ov: assert key in c, key
    c.update(ov); c.update(config=str(t / 'config.json'), out_dir=str(t / 'training')); gs.write(t / 'config.json', c); gs.write(t / 'overrides.json', ov)
    old = json.loads((src / 'started.json').read_text())['command']; W = str(Path('outputs/src_d1d8_20261204/mask_prune_worker_v3.py'))
    cmd = [W if a == str(gs.GEN) else str(t / 'config.json') if a == str(src / 'config.json') else str(t / 'training') if a == str(src / 'training') else a for a in old]
    assert sum(a != b for a, b in zip(cmd, old)) == 3 and len(cmd) == len(old)
    for key in ov:  # CLI flags override the config (TUBBS fix of 2026-12-05)
        if '--' + key in cmd: cmd[cmd.index('--' + key) + 1] = str(ov[key])
    S.point(P, M); env = dict(gs.env_gs(), PRUNE_MISS='0.3', PRUNE_TOL='0.2')
    t0 = time.time(); gs.write(t / 'started.json', dict(time=t0, command=cmd, source_run=str(src), overrides=ov))
    code = gs.run_logged(cmd, env, t / 'train.log'); gs.write(t / 'exit.json', dict(code=code, seconds=time.time() - t0))
    print(time.strftime('%H:%M:%S'), 'RUN_DONE', k, v, 'code', code, '%.0f s' % (time.time() - t0), flush=True)


def evaluate():
    import numpy as np, torch
    from scipy.spatial import cKDTree
    GT0 = np.load(S.GTS[M]); c0 = (GT0.min(0) + GT0.max(0)) / 2; rows, out = [], {}
    rows += ['| data | variant | GT frame | rule | N | CD-L1 | Acc | Comp | Cov@0.1 | body Cov | >0.3 m |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for k in DS:
        for v in VAR:
            f = use(k) / f'vis_{v}' / 'training/checkpoints/final.pt'
            if not f.exists(): rows.append(f'| {k} | {v} | - | missing | | | | | | | |'); continue
            ck = torch.load(f, map_location='cpu', weights_only=False); T = ck['arguments'].get('final_support_temperature', 1.)
            p = ck['model']['means'].double().numpy(); q = torch.sigmoid(ck['model']['support_logits'].reshape(-1) / T).double().numpy()
            best = min(frame_candidates(), key=lambda fr: cKDTree(p[q >= .5]).query(GT0 @ fr[1].T)[0].mean())
            GT = GT0 @ best[1].T; TG = cKDTree(GT); body = np.abs((GT0 - c0)[:, 0]) < 1.1
            for rule, y in [('q>=0.5', p[q >= .5]), ('q>=0.01', p[q >= .01]), ('q>=0.001', p[q >= 1e-3]), ('top-K', p[np.argsort(-q)[:K]])]:
                dp = TG.query(y)[0]; dg = cKDTree(y).query(GT)[0]
                m = dict(N=len(y), cd=.5 * (dp.mean() + dg.mean()), acc=dp.mean(), comp=dg.mean(), cov=100 * (dg < .1).mean(), body=100 * (dg[body] < .1).mean(), far=int((dp > .3).sum()))
                out[f'{k}/{v}/{rule}'] = dict(frame=best[0], **{a: float(b) for a, b in m.items()})
                rows.append(f"| {k} | {v} | {best[0]} | {rule} | {m['N']} | {m['cd']:.4f} | {m['acc']:.4f} | {m['comp']:.4f} | {m['cov']:.1f} | {m['body']:.1f} | {m['far']} |")
    gs.write(B / 'rot90_metrics.json', out); (B / 'rot90_table.md').write_text('\n'.join(rows) + '\n'); print('\n'.join(rows))


if __name__ == '__main__':
    a = sys.argv[1:]
    prep(a[1]) if a[0] == 'prep' else run(a[1], a[2]) if a[0] == 'run' else evaluate()
