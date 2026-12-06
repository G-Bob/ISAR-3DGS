"""Where do near-surface SC-GS points go? (src_d1d8 Skynet run, original vs mask prune 0.3), 2026-12-04.
1. Convergence: every checkpoint of run/ and prune0.3/: N, q histogram, GT coverage@0.1 by all points and by q>=0.5, per
   region (body |dx|<1.1 m, inner panel 1.1-3.2, outer panel >3.2; dx from CAD box centre along x = panel span).
2. Lost surface: GT points covered (<0.1 m) by the original q>=0.5 set but not by the prune q>=0.5 set; are they still covered
   by prune points with q<0.5 (support collapsed) or by none (primitive deleted)?
3. Mask rule on the original final model: near points (d<0.05, q>=0.5) with miss>0.3 per region; miss with 5/11/21 px
   dilation (if it falls with dilation, the point is a few pixels off its echo = registration/pose, not background);
   per-UTC-day miss; echo amplitude at the projected pixel relative to the mask threshold.
Usage (ISAR-3DGS root): python outputs/src_d1d8_20261204/diag_surface_loss.py outputs/src_d1d8_20261204/jul17_24_skynet5d_d1to8
Writes RUN_DIR/diag_surface_loss.json."""
from pathlib import Path
import sys, json, glob, numpy as np, torch, torch.nn.functional as F
from scipy.spatial import cKDTree
sys.path.insert(0, 'outputs/sh3_echo_daily_recovery_20261011/source_snapshot'); sys.path.insert(0, 'outputs/src_d1d8_20261204')
from radar_gs.data import load_dataset
from radar_gs.geometry import projection_coordinates
import src_d1d8 as S
r = Path(sys.argv[1]); P, M_ = r.name.split('_')[0] + '_' + r.name.split('_')[1], r.name.split('_')[2]
GT = np.load(S.GTS[M_]); TG = cKDTree(GT); c0 = (GT.min(0) + GT.max(0)) / 2
def region(x): dx = np.abs(x[:, 0] - c0[0]); return np.where(dx < 1.1, 0, np.where(dx < 3.2, 1, 2))
RN = ['body', 'inner_panel', 'outer_panel']; RG = region(GT)
print('GT per region', [int((RG == k).sum()) for k in range(3)], 'x span', GT[:, 0].min() - c0[0], GT[:, 0].max() - c0[0], flush=True)
def load(f):
    ck = torch.load(f, map_location='cpu', weights_only=False); T = ck['arguments'].get('final_support_temperature', 1.)
    return ck['model']['means'].double().numpy(), torch.sigmoid(ck['model']['support_logits'].reshape(-1) / T).double().numpy()
def cov(x):  # per-region GT coverage @0.1
    if len(x) == 0: return [0., 0., 0.]
    dg = cKDTree(x).query(GT)[0] < .1; return [round(100 * float(dg[RG == k].mean()), 1) for k in range(3)]
out = {'regions': RN, 'convergence': {}}
for run in ['run', 'prune0.3']:
    fs = sorted(glob.glob(str(r / run / 'training/checkpoints/iter_*.pt'))) + [str(r / run / 'training/checkpoints/final.pt')]
    rows = []
    for f in fs:
        x, q = load(f); d = TG.query(x)[0]
        row = dict(ck=Path(f).stem, N=len(x), q_lt01=int((q < .1).sum()), q_01_05=int(((q >= .1) & (q < .5)).sum()), q_ge05=int((q >= .5).sum()),
                   near_all=int((d < .05).sum()), near_q05=int(((d < .05) & (q >= .5)).sum()), far_q05=int(((d > .3) & (q >= .5)).sum()),
                   cov_all=cov(x), cov_q05=cov(x[q >= .5]))
        rows.append(row); print(run, json.dumps(row), flush=True)
    out['convergence'][run] = rows
xo, qo = load(r / 'run/training/checkpoints/final.pt'); xp, qp = load(r / 'prune0.3/training/checkpoints/final.pt')
co = cKDTree(xo[qo >= .5]).query(GT)[0] < .1; cp = cKDTree(xp[qp >= .5]).query(GT)[0] < .1; ca = cKDTree(xp).query(GT)[0] < .1
lost = co & ~cp
out['lost_surface'] = dict(lost_per_region=[int((lost & (RG == k)).sum()) for k in range(3)], gained_per_region=[int((~co & cp & (RG == k)).sum()) for k in range(3)],
                           lost_but_covered_by_q_lt05=int((lost & ca).sum()), lost_no_primitive=int((lost & ~ca).sum()))
print('lost', json.dumps(out['lost_surface']), flush=True)
# 3. mask rule
c = json.loads((r / 'run/config.json').read_text()); names = Path(c['encounter_names_file']).read_text().split()
keys = ['image_size', 'native_dr', 'native_dd', 'los_angle_deg', 'frames_per_encounter', 'images_per_encounter', 'frame_start', 'background_threshold',
        'normalization_percentile', 'amplitude_processing_mode', 'psf_beta_range', 'psf_beta_doppler', 'psf_mask_minimum_weight', 'clean_gain',
        'clean_maximum_removed_energy_fraction', 'legacy_background_threshold_for_decode']
views, _ = load_dataset(c['data_root'], encounter_names=names, **{k: c[k] for k in keys if c.get(k) is not None})
day = np.zeros(len(views), int)
if len(views) == len(names):
    K = np.array([int(n.split('_')[1]) for n in names])
    for k, row in enumerate(S.day_index(P)): day[(K >= int(row['global_K_start'])) & (K <= int(row['global_K_end']))] = k + 1
else: print('views != names, per-day split skipped', len(views), len(names), flush=True)
d0 = TG.query(xo)[0]; sel = (d0 < .05) & (qo >= .5); x = torch.tensor(xo[sel], dtype=torch.float32); rgn = region(xo[sel])
DIL = [5, 11, 21]; hit = torch.zeros(len(DIL), len(x)); seen = torch.zeros(len(x)); amp = []; hit_day = np.zeros((9, len(x))); seen_day = np.zeros((9, len(x)))
for vi, v in enumerate(views):
    t = v.image.float(); med = t.median(); mad = (t - med).abs().median(); th = torch.maximum(t.max() * .02, med + 4 * mad); H, W = t.shape
    rr, cc, _ = projection_coordinates(x, v.kr.float(), v.kd.float(), H, W, v.dr, v.dd); rr, cc = rr.round().long(), cc.round().long()
    ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W); seen += ok
    a = torch.full((len(x),), float('nan')); a[ok] = t[rr[ok], cc[ok]] / th; amp.append(a)
    for j, k in enumerate(DIL):
        m = F.max_pool2d((t > th).float()[None, None], k, 1, k // 2)[0, 0] > .5; h = torch.zeros(len(x)); h[ok] = m[rr[ok], cc[ok]].float(); hit[j] += h
        if j == 0: hit_day[day[vi]] += h.numpy(); seen_day[day[vi]] += ok.numpy()
miss = (1 - hit / seen.clamp_min(1)).numpy(); amp = torch.stack(amp).numpy(); flag = miss[0] > .3
res = dict(n_near=int(sel.sum()), flagged_per_region=[int((flag & (rgn == k)).sum()) for k in range(3)], near_per_region=[int((rgn == k).sum()) for k in range(3)])
for j, k in enumerate(DIL): res[f'median_miss_flagged_dil{k}'] = float(np.median(miss[j][flag])) if flag.any() else None; res[f'flagged_dil{k}'] = int((miss[j] > .3).sum())
res['median_miss_kept_dil5'] = float(np.median(miss[0][~flag]))
res['echo_over_threshold_median'] = dict(flagged=float(np.nanmedian(amp[:, flag])) if flag.any() else None, kept=float(np.nanmedian(amp[:, ~flag])))
md = 1 - hit_day / np.maximum(seen_day, 1)
res['miss_per_day'] = {str(dd): dict(views=int((day == dd).sum()), flagged=round(float(md[dd][flag].mean()), 3) if flag.any() else None, kept=round(float(md[dd][~flag].mean()), 3))
                       for dd in range(1, 9) if (day == dd).any()}
out['mask_rule_on_original_near'] = res; print('mask', json.dumps(res), flush=True)
(r / 'diag_surface_loss.json').write_text(json.dumps(out, indent=1)); print('saved', r / 'diag_surface_loss.json')
