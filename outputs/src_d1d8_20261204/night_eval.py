"""Overnight study table (2026-12-05): base prune0.3_vis0.2 and every vis_<TAG> run of jul17_24_skynet5d_d1to8, final model.
q>=0.5 set: N, CD-L1, Acc, Comp, Cov@0.05/0.1, far>0.3 m, GT Cov@0.1 per region (body |dx|<1.1, inner panel, outer panel);
q>=0.3 set: CD-L1, Cov@0.1; all primitives: count, Cov@0.1. Writes night_metrics.json and night_table.md in src_d1d8_20261204/."""
import json, glob, numpy as np, torch
from pathlib import Path
from scipy.spatial import cKDTree
L = Path('outputs/src_d1d8_20261204'); R = L / 'jul17_24_skynet5d_d1to8'
GT = np.load('outputs/bsat_observation_days_20261004/skynet_gt_blender_5000.npy'); TG = cKDTree(GT); c0 = (GT.min(0) + GT.max(0)) / 2
dx = np.abs(GT[:, 0] - c0[0]); RG = np.where(dx < 1.1, 0, np.where(dx < 3.2, 1, 2))
def met(y):
    dp = TG.query(y)[0]; dg = cKDTree(y).query(GT)[0]
    return dict(N=int(len(y)), cd1=float(.5 * (dp.mean() + dg.mean())), acc=float(dp.mean()), comp=float(dg.mean()), cov005=float(100 * (dg < .05).mean()),
                cov01=float(100 * (dg < .1).mean()), far03=int((dp > .3).sum()), cov01_region=[round(float(100 * (dg[RG == k] < .1).mean()), 1) for k in range(3)])
runs = [('base', R / 'prune0.3_vis0.2')] + [(Path(f).name[4:], Path(f)) for f in sorted(glob.glob(str(R / 'vis_*')))]
out = {}
for name, d in runs:
    f = d / 'training/checkpoints/final.pt'
    if not f.exists(): print('MISSING', name, flush=True); continue
    ck = torch.load(f, map_location='cpu', weights_only=False); T = ck['arguments'].get('final_support_temperature', 1.)
    x = ck['model']['means'].double().numpy(); q = torch.sigmoid(ck['model']['support_logits'].reshape(-1) / T).double().numpy()
    a = met(x[q >= .5]); b = met(x[q >= .3]); c = met(x)
    ov = json.loads((d / 'overrides.json').read_text()) if (d / 'overrides.json').exists() else {}
    out[name] = dict(overrides=ov, q05=a, q03=dict(N=b['N'], cd1=b['cd1'], cov01=b['cov01'], far03=b['far03']), all=dict(N=c['N'], cov01=c['cov01']))
    print(name, json.dumps(out[name]), flush=True)
(L / 'night_metrics.json').write_text(json.dumps(out, indent=1))
rows = ['| run | changes | N | CD-L1 | Acc | Comp | Cov@0.1 | >0.3 m | body/inner/outer Cov@0.1 | q>=0.3: N, CD-L1, Cov@0.1 | all: N, Cov@0.1 |', '|' + '---|' * 11]
for k, v in sorted(out.items(), key=lambda kv: kv[1]['q05']['cd1']):
    a, b, c = v['q05'], v['q03'], v['all']
    rows.append(f"| {k} | {' '.join(f'{x}={y}' for x, y in v['overrides'].items())} | {a['N']} | {a['cd1']:.4f} | {a['acc']:.4f} | {a['comp']:.4f} | {a['cov01']:.1f} | {a['far03']} | "
                f"{'/'.join(str(z) for z in a['cov01_region'])} | {b['N']}, {b['cd1']:.4f}, {b['cov01']:.1f} | {c['N']}, {c['cov01']:.1f} |")
(L / 'night_table.md').write_text('\n'.join(rows) + '\n'); print('\n'.join(rows))
