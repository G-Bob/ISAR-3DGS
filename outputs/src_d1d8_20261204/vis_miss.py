"""Visibility-aware mask miss (2026-12-05). Pass 1: plain miss over all views (mask_prune_worker rule). Occluders = primitives
with plain miss <= TH (mask-consistent). Pass 2: per view, a shadow map along the radar LOS (radar in +kr, larger depth =
closer, radar_gs.geometry.projection_coordinates): lateral cells of CELL m in the (kd, kr x kd) plane hold the max occluder
depth; a primitive counts in a view only if its depth >= cell max - TOL (not behind a consistent surface). miss_vis = background
fraction over counted views; primitives with < MINVIS counted views are not judged (kept).
Offline check: python outputs/src_d1d8_20261204/vis_miss.py RUN_DIR CK  (CK e.g. iter_003000 or final) -> splits flagged by
distance to CAD and body face, plain rule vs visibility-aware, for a few TOL. Also imported by mask_prune_worker_v3.py."""
import torch, torch.nn.functional as F


def reliable_mask(t):
    med = t.median(); mad = (t - med).abs().median(); th = torch.maximum(t.max() * .02, med + 4 * mad)
    return F.max_pool2d((t > th).float()[None, None], 5, 1, 2)[0, 0] > .5


def ortho(kr, kd):
    kr = kr / kr.norm(); kd = kd - (kd @ kr) * kr; kd = kd / kd.norm(); return kr, kd, torch.cross(kr, kd, dim=0)


def vis_miss(x, masks, geo, proj, th, tol=.15, cell=.1, minvis=10):
    """x (N,3) float tensor; masks list of (H,W) bool; geo list of (kr, kd, dr, dd); proj = projection_coordinates.
    Returns plain miss, plain seen, visibility-aware miss, counted views."""
    H, W = masks[0].shape; N = len(x); dev = x.device
    hits, oks = [], []
    hit = torch.zeros(N, device=dev); seen = torch.zeros(N, device=dev)
    for m, (kr, kd, dr, dd) in zip(masks, geo):
        r, c, _ = proj(x, kr, kd, H, W, dr, dd); r, c = r.round().long(), c.round().long()
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W); h = torch.zeros(N, dtype=torch.bool, device=dev); h[ok] = m[r[ok], c[ok]]
        hit += h; seen += ok; hits.append(h); oks.append(ok)
    miss = 1 - hit / seen.clamp_min(1); occ = (miss <= th) & (seen > 0)
    hv = torch.zeros(N, device=dev); sv = torch.zeros(N, device=dev)
    for h, ok, (kr, kd, dr, dd) in zip(hits, oks, geo):
        a, b, n = ortho(kr.float(), kd.float()); dep = x @ a
        iu = torch.floor((x @ b) / cell).long(); iw = torch.floor((x @ n) / cell).long()
        key = (iu - iu.min()) * 100003 + (iw - iw.min())
        uk, inv = torch.unique(key, return_inverse=True)
        cm = torch.full((len(uk),), -1e9, device=dev).scatter_reduce(0, inv[occ], dep[occ], 'amax', include_self=True)
        v = ok & (dep >= cm[inv] - tol); hv += h & v; sv += v
    mv = 1 - hv / sv.clamp_min(1); judged = sv >= minvis
    return miss, seen, torch.where(judged, mv, torch.zeros_like(mv)), sv


def _test():  # two planes facing the radar (+z = kr); only the front one has echo; the back one is hidden, so it is not judged
    def proj(x, kr, kd, H, W, dr, dd): return (H - 1) / 2 - (x @ kr) / dr, (W - 1) / 2 + (x @ kd) / dd, x @ kr
    g = torch.stack(torch.meshgrid(torch.linspace(-.5, .5, 11), torch.linspace(-.5, .5, 11), indexing='ij'), -1).reshape(-1, 2)
    front = torch.cat([g, torch.full((121, 1), .5)], 1); back = torch.cat([g, torch.full((121, 1), -.5)], 1); x = torch.cat([front, back])
    kr, kd = torch.tensor([0., 0., 1.]), torch.tensor([1., 0., 0.]); m = torch.zeros(41, 41, dtype=torch.bool); m[10, :] = True  # row of depth +0.5 at dr .05
    miss, seen, mv, sv = vis_miss(x, [m] * 12, [(kr, kd, .05, .05)] * 12, proj, .3, minvis=10)
    assert (miss[:121] == 0).all() and (miss[121:] == 1).all() and (mv[121:] == 0).all() and (sv[121:] == 0).all() and (sv[:121] == 12).all(), (miss, mv, sv)
    print('vis_miss self-test ok')


if __name__ == '__main__':
    import sys, json, numpy as np
    if sys.argv[1] == 'test': _test(); sys.exit()
    from pathlib import Path
    from scipy.spatial import cKDTree
    sys.path.insert(0, 'outputs/sh3_echo_daily_recovery_20261011/source_snapshot'); sys.path.insert(0, 'outputs/src_d1d8_20261204')
    from radar_gs.data import load_dataset
    from radar_gs.geometry import projection_coordinates
    import src_d1d8 as S
    r = Path(sys.argv[1]); ckn = sys.argv[2]; dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    GT = np.load(S.GTS['skynet5d']); TG = cKDTree(GT); c0 = (GT.min(0) + GT.max(0)) / 2
    B = GT[np.abs(GT[:, 0] - c0[0]) < 1.1]; lo, hi = np.percentile(B, 1, 0), np.percentile(B, 99, 0); FN = ['-x', '-y', '-z', '+x', '+y', '+z']
    ck = torch.load(r / 'run/training/checkpoints' / f'{ckn}.pt', map_location='cpu', weights_only=False)
    xn = ck['model']['means'].double().numpy(); X = torch.tensor(xn, dtype=torch.float32, device=dev)
    c = json.loads((r / 'run/config.json').read_text()); names = Path(c['encounter_names_file']).read_text().split()
    keys = ['image_size', 'native_dr', 'native_dd', 'los_angle_deg', 'frames_per_encounter', 'images_per_encounter', 'frame_start', 'background_threshold',
            'normalization_percentile', 'amplitude_processing_mode', 'psf_beta_range', 'psf_beta_doppler', 'psf_mask_minimum_weight', 'clean_gain',
            'clean_maximum_removed_energy_fraction', 'legacy_background_threshold_for_decode']
    views, _ = load_dataset(c['data_root'], encounter_names=names, **{k: c[k] for k in keys if c.get(k) is not None})
    masks = [reliable_mask(v.image.float().to(dev)) for v in views]; geo = [(v.kr.float().to(dev), v.kd.float().to(dev), v.dr, v.dd) for v in views]
    d = TG.query(xn)[0]; dx = np.abs(xn[:, 0] - c0[0]); nb = (d < .1) & (dx < 1.1); fc = np.abs(np.concatenate([xn - lo, hi - xn], 1)).argmin(1)
    def split(flag):
        return dict(far=int((flag & (d > .3)).sum()), mid=int((flag & (d >= .1) & (d <= .3)).sum()), near=int((flag & (d < .1)).sum()),
                    near_body_faces={FN[k]: int((flag & nb & (fc == k)).sum()) for k in range(6)})
    out = dict(ck=ckn, N=len(xn), n_far=int((d > .3).sum()), n_mid=int(((d >= .1) & (d <= .3)).sum()), n_near=int((d < .1).sum()),
               near_body_faces={FN[k]: int((nb & (fc == k)).sum()) for k in range(6)})
    for tol in [.1, .2, .4]:
        miss, seen, mv, sv = vis_miss(X, masks, geo, projection_coordinates, .3, tol=tol)
        if 'plain' not in out: out['plain'] = split(((miss > .3) & (seen > 0)).cpu().numpy())
        out[f'vis_tol{tol}'] = split((mv > .3).cpu().numpy()); out[f'vis_tol{tol}']['median_counted_views'] = float(sv.median())
        print(tol, json.dumps(out[f'vis_tol{tol}']), flush=True)
    print(json.dumps(out), flush=True); (r / f'vis_miss_{ckn}.json').write_text(json.dumps(out, indent=1))
