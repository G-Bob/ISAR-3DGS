"""Geometry check of the 12 source models (src_d1d8.py v2), 2026-12-04. Run from ISAR-3DGS root (CPU is enough):
  python outputs/src_d1d8_20261204/src_eval.py
SC-GS points with q >= 0.5 (q = sigmoid(support_logit / final T)) of run/training/checkpoints/final.pt against the per-CAD GT
(5000 Blender samples, metrics as d6_eval.py report). Also the last logged training line. Writes src_metrics.json and fig_src_geometry.png;
unfinished runs are listed and skipped. Reads only."""
import json, sys
from pathlib import Path
import numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, 'outputs/src_d1d8_20261204')
import src_d1d8 as S


def metrics(p, TG, GT):
    dp = TG.query(p)[0]; dg = cKDTree(p).query(GT)[0]
    return dict(N=int(len(p)), cd1=float(.5 * (dp.mean() + dg.mean())), hd95=float(max(np.percentile(dp, 95), np.percentile(dg, 95))),
                acc=float(dp.mean()), comp=float(dg.mean()), cov01=float(100 * (dg < .1).mean()), cov005=float(100 * (dg < .05).mean()),
                far03=int((dp > .3).sum()))


def last_iter(log):
    lines = [l for l in log.read_text(errors='ignore').replace('\r', '\n').splitlines() if l.startswith('iter=')] if log.exists() else []
    return lines[-1][:110] if lines else ''


out, sets = {}, {}
for p, m, d in S.runs():
    name = f'{p}_{m}_{d}'; r = S.BASE / name / 'run'; ck = r / 'training/checkpoints/final.pt'
    if not ck.exists(): print('NOT_FINISHED', name, last_iter(r / 'train.log'), flush=True); continue
    GT = np.load(S.GTS[m]); TG = cKDTree(GT)
    c = torch.load(ck, map_location='cpu', weights_only=False); T = c['arguments'].get('final_support_temperature', 1.)
    x = c['model']['means'].double().numpy(); q = torch.sigmoid(c['model']['support_logits'].reshape(-1) / T).double().numpy()
    sel = x[q >= .5]
    out[name] = dict(sel=metrics(sel, TG, GT) if len(sel) else None, all=metrics(x, TG, GT), train_cpis=len((S.BASE / name / 'train_cpis.txt').read_text().split()),
                     iteration=int(c.get('iteration', -1)), last=last_iter(r / 'train.log'))
    sets[name] = (GT, sel, TG)
(S.BASE / 'src_metrics.json').write_text(json.dumps(out, indent=1))

print('%-26s %5s %6s %6s %8s %7s %7s %7s %6s %6s' % ('run', 'cpis', 'N', 'Nq', 'CD-L1', 'HD95', 'acc', 'comp', 'cov.1', '>0.3m'))
for k, v in out.items():
    s = v['sel'] or dict(N=0, cd1=np.nan, hd95=np.nan, acc=np.nan, comp=np.nan, cov01=np.nan, far03=0)
    print('%-26s %5d %6d %6d %8.4f %7.3f %7.4f %7.4f %6.1f %6d' % (k, v['train_cpis'], v['all']['N'], s['N'], s['cd1'], s['hd95'], s['acc'], s['comp'], s['cov01'], s['far03']))

cols = [(m, d) for m in S.MODELS for d in S.DAYS]
fig = plt.figure(figsize=(4 * len(cols), 3.8 * len(S.PERIODS)))
for i, p in enumerate(S.PERIODS):
    for j, (m, d) in enumerate(cols):
        name = f'{p}_{m}_{d}'; ax = fig.add_subplot(len(S.PERIODS), len(cols), i * len(cols) + j + 1, projection='3d')
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        if name not in sets: ax.set_title(f'{name}\nnot finished', fontsize=9); continue
        GT, sel, TG = sets[name]; lo, hi = GT.min(0) - .3, GT.max(0) + .3
        ax.scatter(*GT.T, s=.3, c='0.8', alpha=.4, depthshade=False)
        if len(sel):
            inside = np.all((sel >= lo) & (sel <= hi), axis=1)
            sc = ax.scatter(*sel[inside].T, c=TG.query(sel[inside])[0], cmap='viridis', vmin=0, vmax=.3, s=.6, depthshade=False)
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2]); ax.set_box_aspect(tuple(hi - lo)); ax.view_init(25, -55)
        s = out[name]['sel']
        ax.set_title(f"{name} ({out[name]['train_cpis']} CPIs)\n" + (f"Nq {s['N']}, CD-L1 {s['cd1']:.3f} m, cov@0.1 {s['cov01']:.0f}%" if s else 'no q>=0.5'), fontsize=9)
fig.suptitle('SC-GS source models, q >= 0.5 points coloured by distance to GT (m, 0-0.3); grey = GT', fontsize=12)
fig.savefig(S.BASE / 'fig_src_geometry.png', dpi=130, bbox_inches='tight'); print('saved', flush=True)
