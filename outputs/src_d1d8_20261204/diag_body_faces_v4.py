"""Body coverage per box face (Skynet GT points with |dx|<1.1 m assigned to the nearest face of their bounding box), for the
original and prune0.3 final models: coverage@0.1 by all primitives and by q>=0.5, and median q of primitives within 0.05 m of
each face. Also the mean radar LOS in CAD frame from the views (to tell lit / edge-on / shadowed faces).
Usage (ISAR-3DGS root): python outputs/src_d1d8_20261204/diag_body_faces.py outputs/src_d1d8_20261204/jul17_24_skynet5d_d1to8"""
from pathlib import Path
import sys, json, numpy as np, torch
from scipy.spatial import cKDTree
sys.path.insert(0, 'outputs/src_d1d8_20261204'); import src_d1d8 as S
r = Path(sys.argv[1]); GT = np.load(S.GTS['skynet5d']); c0 = (GT.min(0) + GT.max(0)) / 2
B = GT[np.abs(GT[:, 0] - c0[0]) < 1.1]; lo, hi = np.percentile(B, 1, 0), np.percentile(B, 99, 0)
D = np.concatenate([B - lo, hi - B], 1); face = np.abs(D).argmin(1); FN = ['-x', '-y', '-z', '+x', '+y', '+z']
print('body box lo', lo.round(2), 'hi', hi.round(2), 'GT per face', [int((face == k).sum()) for k in range(6)])
out = {}
for run in ['run', 'prune0.3', 'prune0.3_first0.5', 'prune0.3_vis0.2', 'prune0.3_vis0.2_s256']:
    ck = torch.load(r / run / 'training/checkpoints/final.pt', map_location='cpu', weights_only=False); T = ck['arguments'].get('final_support_temperature', 1.)
    x = ck['model']['means'].double().numpy(); q = torch.sigmoid(ck['model']['support_logits'].reshape(-1) / T).double().numpy()
    da = cKDTree(x).query(B)[0] < .1; dq = cKDTree(x[q >= .5]).query(B)[0] < .1
    dn, idx = cKDTree(B).query(x); near = dn < .05
    row = {FN[k]: dict(n=int((face == k).sum()), cov_all=round(100 * da[face == k].mean(), 1), cov_q05=round(100 * dq[face == k].mean(), 1),
                       prims_near=int((near & (face[idx] == k)).sum()), q_med=round(float(np.median(q[near & (face[idx] == k)])), 3) if (near & (face[idx] == k)).any() else None)
           for k in range(6)}
    out[run] = row; print(run, json.dumps(row))
for f in ['run/config.json']:
    c = json.loads((r / f).read_text()); print('config keys with los', {k: v for k, v in c.items() if 'los' in k.lower()})
(r / 'diag_body_faces_v4.json').write_text(json.dumps(out, indent=1))
