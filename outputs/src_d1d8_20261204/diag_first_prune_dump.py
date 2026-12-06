"""What did the first mask-prune step (it 3250, 3181/10000 flagged) remove? Re-scores the original run's iter_003000 checkpoint
(identical to the prune run up to 3250, same seed) with the same rule (R6 reliable mask, 5x5 dilation, miss>0.3) and splits
flagged primitives by distance to CAD, region, body face, q and echo strength. Writes RUN_DIR/diag_first_prune.json.
Usage (ISAR-3DGS root): python outputs/src_d1d8_20261204/diag_first_prune.py outputs/src_d1d8_20261204/jul17_24_skynet5d_d1to8"""
from pathlib import Path
import sys, json, numpy as np, torch, torch.nn.functional as F
from scipy.spatial import cKDTree
sys.path.insert(0, 'outputs/sh3_echo_daily_recovery_20261011/source_snapshot'); sys.path.insert(0, 'outputs/src_d1d8_20261204')
from radar_gs.data import load_dataset
from radar_gs.geometry import projection_coordinates
import src_d1d8 as S
r = Path(sys.argv[1]); GT = np.load(S.GTS['skynet5d']); TG = cKDTree(GT); c0 = (GT.min(0) + GT.max(0)) / 2
B = GT[np.abs(GT[:, 0] - c0[0]) < 1.1]; lo, hi = np.percentile(B, 1, 0), np.percentile(B, 99, 0); FN = ['-x', '-y', '-z', '+x', '+y', '+z']
ck = torch.load(r / 'run/training/checkpoints/iter_003000.pt', map_location='cpu', weights_only=False); m = ck['model']
print('model keys', {k: tuple(v.shape) for k, v in m.items() if hasattr(v, 'shape')}, flush=True)
x = m['means'].double().numpy(); q = torch.sigmoid(m['support_logits'].reshape(-1) / ck['arguments'].get('final_support_temperature', 1.)).double().numpy()
c = json.loads((r / 'run/config.json').read_text()); names = Path(c['encounter_names_file']).read_text().split()
keys = ['image_size', 'native_dr', 'native_dd', 'los_angle_deg', 'frames_per_encounter', 'images_per_encounter', 'frame_start', 'background_threshold',
        'normalization_percentile', 'amplitude_processing_mode', 'psf_beta_range', 'psf_beta_doppler', 'psf_mask_minimum_weight', 'clean_gain',
        'clean_maximum_removed_energy_fraction', 'legacy_background_threshold_for_decode']
views, _ = load_dataset(c['data_root'], encounter_names=names, **{k: c[k] for k in keys if c.get(k) is not None})
X = torch.tensor(x, dtype=torch.float32); hit = torch.zeros(len(X)); seen = torch.zeros(len(X)); amp = torch.zeros(len(X)); los = []
for v in views:
    t = v.image.float(); med = t.median(); mad = (t - med).abs().median(); th = torch.maximum(t.max() * .02, med + 4 * mad); H, W = t.shape
    mk = F.max_pool2d((t > th).float()[None, None], 5, 1, 2)[0, 0] > .5
    rr, cc, _ = projection_coordinates(X, v.kr.float(), v.kd.float(), H, W, v.dr, v.dd); rr, cc = rr.round().long(), cc.round().long()
    ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W); seen += ok; hit[ok] += mk[rr[ok], cc[ok]].float(); amp[ok] += (t[rr[ok], cc[ok]] / th).clamp(max=20)
    los.append(np.asarray(v.kr, float).ravel()[:3])
miss = (1 - hit / seen.clamp_min(1)).numpy(); amp = (amp / seen.clamp_min(1)).numpy(); flag = (miss > .3) & (seen.numpy() > 0)
kr = np.array(los); kr /= np.linalg.norm(kr, axis=1, keepdims=True); print('mean range direction kr (CAD frame)', kr.mean(0).round(3), flush=True)
d = TG.query(x)[0]; bins = [(0, .05), (.05, .1), (.1, .3), (.3, 99)]
out = dict(flagged=int(flag.sum()), N=len(x), mean_kr=kr.mean(0).round(3).tolist())
out['by_distance'] = {f'{a}-{b}': dict(n=int(((d >= a) & (d < b)).sum()), flagged=int((flag & (d >= a) & (d < b)).sum())) for a, b in bins}
near = d < .1; dx = np.abs(x[:, 0] - c0[0]); rg = np.where(dx < 1.1, 0, np.where(dx < 3.2, 1, 2))
out['near_flagged_by_region'] = {n: [int((near & (rg == k)).sum()), int((near & flag & (rg == k)).sum())] for k, n in enumerate(['body', 'inner_panel', 'outer_panel'])}
nb = near & (rg == 0); D = np.concatenate([x - lo, hi - x], 1); fc = np.abs(D).argmin(1)
out['near_body_flagged_by_face'] = {FN[k]: [int((nb & (fc == k)).sum()), int((nb & flag & (fc == k)).sum())] for k in range(6)}
out['near_flagged_echo_over_th_median'] = float(np.median(amp[near & flag])) if (near & flag).any() else None
out['near_kept_echo_over_th_median'] = float(np.median(amp[near & ~flag]))
out['near_flagged_q_median'] = float(np.median(q[near & flag])) if (near & flag).any() else None
out['near_kept_q_median'] = float(np.median(q[near & ~flag]))
out['near_flagged_miss_hist'] = np.histogram(miss[near & flag], [.3, .4, .5, .6, .7, .8, .9, 1.01])[0].tolist()
print(json.dumps(out), flush=True); (r / 'diag_first_prune.json').write_text(json.dumps(out, indent=1))
np.savez_compressed(r / 'diag_first_prune_pts.npz', miss=miss, amp=amp, d=d, q=q, x=x, seen=seen.numpy())
