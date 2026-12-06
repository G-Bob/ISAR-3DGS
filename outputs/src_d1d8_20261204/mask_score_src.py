"""Offline mask-consistency score (no training) for a finished src_d1d8 run, as tubbs d10_prune_test_20261203/mask_score.py:
fraction of training views in which a primitive centre projects onto background of the R6 reliable mask; far (>0.3 m from GT)
vs near (<0.05 m) points, and what a prune at miss>th would remove, at it 3000 and final. Usage: python mask_score_src.py RUN_DIR"""
from pathlib import Path
import sys, json, numpy as np, torch, torch.nn.functional as F
from scipy.spatial import cKDTree
sys.path.insert(0, 'outputs/sh3_echo_daily_recovery_20261011/source_snapshot'); sys.path.insert(0, 'outputs/src_d1d8_20261204')
from radar_gs.data import load_dataset
from radar_gs.geometry import projection_coordinates
import src_d1d8 as S
r = Path(sys.argv[1]); c = json.loads((r / 'run/config.json').read_text()); names = Path(c['encounter_names_file']).read_text().split()
keys = ['image_size', 'native_dr', 'native_dd', 'los_angle_deg', 'frames_per_encounter', 'images_per_encounter', 'frame_start', 'background_threshold',
        'normalization_percentile', 'amplitude_processing_mode', 'psf_beta_range', 'psf_beta_doppler', 'psf_mask_minimum_weight', 'clean_gain',
        'clean_maximum_removed_energy_fraction', 'legacy_background_threshold_for_decode']
views, _ = load_dataset(c['data_root'], encounter_names=names, **{k: c[k] for k in keys if c.get(k) is not None})
def reliable_mask(t):
    med = t.median(); mad = (t - med).abs().median(); th = torch.maximum(t.max() * .02, med + 4 * mad)
    return F.max_pool2d((t > th).float()[None, None], 5, 1, 2)[0, 0] > .5
M = [reliable_mask(v.image.float()) for v in views]; H, W = M[0].shape
print(r.name, 'views', len(views), 'image', (H, W), 'mask fraction %.4f' % float(torch.stack(M).float().mean()), flush=True)
TG = cKDTree(np.load(S.GTS['goesR' if 'goesR' in r.name else 'skynet5d']))
def score(x):
    x = torch.tensor(x, dtype=torch.float32); hit = torch.zeros(len(x)); seen = torch.zeros(len(x))
    for v, m in zip(views, M):
        rr, cc, _ = projection_coordinates(x, v.kr.float(), v.kd.float(), H, W, v.dr, v.dd)
        rr, cc = rr.round().long(), cc.round().long(); ok = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
        seen += ok; hit[ok] += m[rr[ok], cc[ok]].float()
    return (1 - hit / seen.clamp_min(1)).numpy(), seen.numpy()
out = {}
for it in [3000, 6000]:
    ck = torch.load(r / 'run/training/checkpoints' / ('final.pt' if it == 6000 else f'iter_{it:06d}.pt'), map_location='cpu', weights_only=False)
    x = ck['model']['means'].double().numpy(); q = torch.sigmoid(ck['model']['support_logits'].reshape(-1) / ck['arguments'].get('final_support_temperature', 1.)).numpy()
    d = TG.query(x)[0]; miss, seen = score(x); far, near = d > .3, d < .05
    row = dict(N=len(x), far=int(far.sum()), near=int(near.sum()), far_q05=int((far & (q >= .5)).sum()),
               miss_median_far=float(np.median(miss[far])) if far.any() else None, miss_median_near=float(np.median(miss[near])))
    for th in [.3, .5]:
        row[f'prune>{th}'] = dict(far=int((far & (miss > th)).sum()), near=int((near & (miss > th)).sum()))
    out[it] = row; print(it, json.dumps(row), flush=True)
(r / 'mask_score.json').write_text(json.dumps(out, indent=2))
