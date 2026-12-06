"""Mask-consistency prune (stage C, threshold TH) on a src_d1d8 run: same config, initializer, CPI list, env and seed as
<period>_<model>_<d>/run; only change is mask_prune_worker_v3.py instead of gen_worker.py. Output <period>_<model>_<d>/prune<TH>_vis<TOL>/,
geometry (q>=0.5, as src_eval.py) in geometry.json next to the original's. Usage (ISAR-3DGS root): python prune_run_v3.py P M D TH TOL
(TOL = visibility tolerance in m, vis_miss.py; 2026-12-05). Optional 6th arg SIZE: train at image_size SIZE instead of the source
run's (dir suffix _s<SIZE>, e.g. 256 = downsampled as d6 s8)."""
import json, os, sys, time
from pathlib import Path
sys.path.insert(0, 'outputs/src_d1d8_20261204')
import src_d1d8 as S
gs = S.gs
p, m, d, TH, TOL = sys.argv[1:6]; SIZE = int(sys.argv[6]) if len(sys.argv) > 6 else None
r = S.BASE / f'{p}_{m}_{d}'; src = r / 'run'; t = r / (f'prune{TH}_vis{TOL}' + (f'_s{SIZE}' if SIZE else '')); t.mkdir()
c = json.loads((src / 'config.json').read_text()); c.update(config=str(t / 'config.json'), out_dir=str(t / 'training'))
if SIZE: c['image_size'] = SIZE
gs.write(t / 'config.json', c)
old = json.loads((src / 'started.json').read_text())['command']
W = str(S.BASE / 'mask_prune_worker_v3.py')
cmd = [W if a == str(gs.GEN) else str(t / 'config.json') if a == str(src / 'config.json') else str(t / 'training') if a == str(src / 'training') else a for a in old]
assert sum(a != b for a, b in zip(cmd, old)) == 3 and len(cmd) == len(old), 'command differs'
S.point(p, m); env = dict(gs.env_gs(), PRUNE_MISS=TH, PRUNE_TOL=TOL)
t0 = time.time(); gs.write(t / 'started.json', dict(time=t0, command=cmd, source_run=str(src)))
code = gs.run_logged(cmd, env, t / 'train.log'); gs.write(t / 'exit.json', dict(code=code, seconds=time.time() - t0)); assert code == 0, code
import numpy as np, torch
from scipy.spatial import cKDTree
GT = np.load(S.GTS[m]); TG = cKDTree(GT)
def metrics(x):
    dp = TG.query(x)[0]; dg = cKDTree(x).query(GT)[0]
    return dict(N=int(len(x)), cd1=float(.5 * (dp.mean() + dg.mean())), acc=float(dp.mean()), comp=float(dg.mean()), cov005=float(100 * (dg < .05).mean()),
                cov01=float(100 * (dg < .1).mean()), far03=int((dp > .3).sum()))
out = {}
for k, f in [('original', src / 'training/checkpoints/final.pt'), (t.name, t / 'training/checkpoints/final.pt')]:
    ck = torch.load(f, map_location='cpu', weights_only=False); T = ck['arguments'].get('final_support_temperature', 1.)
    x = ck['model']['means'].double().numpy(); q = torch.sigmoid(ck['model']['support_logits'].reshape(-1) / T).double().numpy()
    out[k] = metrics(x[q >= .5]); np.savez_compressed(t / f'points_{k}.npz', xyz=x, q=q)
gs.write(t / 'geometry.json', out); print('DONE', r.name, json.dumps(out), flush=True)
