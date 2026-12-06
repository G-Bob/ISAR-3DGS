"""prune_run_v3 (visibility-aware mask prune, PRUNE_MISS 0.3, PRUNE_TOL 0.2, 751 px) plus config overrides, for the overnight
low-confidence-geometry study (2026-12-05). Usage (ISAR-3DGS root): python prune_run_v4.py P M D TAG key=value [key=value ...]
-> <period>_<model>_<d>/vis_<TAG>/ with overrides.json, geometry.json (q>=0.5) and points_<TAG>.npz (all means + q)."""
import json, sys, time
sys.path.insert(0, 'outputs/src_d1d8_20261204')
import src_d1d8 as S
gs = S.gs
p, m, d, tag = sys.argv[1:5]
ov = {}
for a in sys.argv[5:]:
    k, v = a.split('=', 1)
    try: ov[k] = json.loads(v)
    except ValueError: ov[k] = v
r = S.BASE / f'{p}_{m}_{d}'; src = r / 'run'; t = r / f'vis_{tag}'; t.mkdir()
c = json.loads((src / 'config.json').read_text())
for k in ov: assert k in c, f'unknown config key {k}'
c.update(ov); c.update(config=str(t / 'config.json'), out_dir=str(t / 'training')); gs.write(t / 'config.json', c); gs.write(t / 'overrides.json', ov)
old = json.loads((src / 'started.json').read_text())['command']
W = str(S.BASE / 'mask_prune_worker_v3.py')
cmd = [W if a == str(gs.GEN) else str(t / 'config.json') if a == str(src / 'config.json') else str(t / 'training') if a == str(src / 'training') else a for a in old]
assert sum(a != b for a, b in zip(cmd, old)) == 3 and len(cmd) == len(old), 'command differs'
S.point(p, m); env = dict(gs.env_gs(), PRUNE_MISS='0.3', PRUNE_TOL='0.2')
t0 = time.time(); gs.write(t / 'started.json', dict(time=t0, command=cmd, source_run=str(src), overrides=ov))
code = gs.run_logged(cmd, env, t / 'train.log'); gs.write(t / 'exit.json', dict(code=code, seconds=time.time() - t0)); assert code == 0, code
import numpy as np, torch
from scipy.spatial import cKDTree
GT = np.load(S.GTS[m]); TG = cKDTree(GT)
ck = torch.load(t / 'training/checkpoints/final.pt', map_location='cpu', weights_only=False); T = ck['arguments'].get('final_support_temperature', 1.)
x = ck['model']['means'].double().numpy(); q = torch.sigmoid(ck['model']['support_logits'].reshape(-1) / T).double().numpy()
np.savez_compressed(t / f'points_{tag}.npz', xyz=x, q=q); y = x[q >= .5]; dp = TG.query(y)[0]; dg = cKDTree(y).query(GT)[0]
gs.write(t / 'geometry.json', dict(N=int(len(y)), cd1=float(.5 * (dp.mean() + dg.mean())), acc=float(dp.mean()), comp=float(dg.mean()), cov01=float(100 * (dg < .1).mean()), far03=int((dp > .3).sum())))
print('DONE', t.name, flush=True)
