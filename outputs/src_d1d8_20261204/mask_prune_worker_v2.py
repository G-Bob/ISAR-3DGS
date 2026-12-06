"""outputs/q_main_20261017/gen_worker.py (no GEN_PERTURB) plus the mask-consistency prune of the tubbs d10_prune_test_20261203 study.
At every adaptive step (stage C, every adaptive_interval), a primitive whose centre projects onto a background pixel of the R6
reliable mask in more than PRUNE_MISS of the training views it falls inside is forced into the native prune branch (support
logit -50, evidence 0, visible 1). Masks kept as bool (751 px x many views). Env: GEN_SRC, GEN_HYBRID, R6_*, PRUNE_MISS.
v2 (2026-12-05): PRUNE_MISS_FIRST is the threshold of the first adaptive step only (default PRUNE_MISS = v1). On d1to8 Skynet
it 3000, 0.5 instead of 0.3 cuts near-surface (<0.1 m) removals 255 -> 41 and keeps 83% of the >0.3 m removals; echo
strength does not separate floaters from surface (diag_first_prune_pts.npz)."""
import os, runpy, sys
from pathlib import Path
import torch, torch.nn.functional as F
SRC = Path(os.environ['GEN_SRC']).resolve(); sys.path.insert(0, str(SRC))
import radar_gs.data as rd, radar_gs.model as model
from radar_gs.geometry import projection_coordinates
from hybrid_worker import install
for mode in [m for m in os.environ.get('GEN_HYBRID', '').split(',') if m]: install(mode)
TH = float(os.environ['PRUNE_MISS']); TH1 = float(os.environ.get('PRUNE_MISS_FIRST', TH)); CAP = {'calls': 0}
_load = rd.load_dataset
def load_dataset(*a, **k):
    views, sel = _load(*a, **k); CAP['views'] = views; print('MASKPRUNE views', len(views), 'threshold', TH, 'first', TH1, flush=True); return views, sel
rd.load_dataset = load_dataset
def reliable_mask(t):  # same rule as round6_fast_worker.reliable_mask
    med = t.median(); mad = (t - med).abs().median(); th = torch.maximum(t.max() * .02, med + 4 * mad)
    return F.max_pool2d((t > th).float()[None, None], 5, 1, 2)[0, 0]
def miss_fraction(x):
    if 'M' not in CAP:
        dev = x.device; CAP['M'] = torch.stack([reliable_mask(v.image.float().to(dev)) > .5 for v in CAP['views']])
        CAP['geo'] = [(v.kr.float().to(dev), v.kd.float().to(dev), v.dr, v.dd) for v in CAP['views']]
    M = CAP['M']; H, W = M.shape[1:]; hit = torch.zeros(len(x), device=x.device); seen = torch.zeros_like(hit)
    for m, (kr, kd, dr, dd) in zip(M, CAP['geo']):
        r, c, _ = projection_coordinates(x, kr, kd, H, W, dr, dd); r, c = r.round().long(), c.round().long()
        ok = (r >= 0) & (r < H) & (c >= 0) & (c < W); seen += ok; hit[ok] += m[r[ok], c[ok]].float()
    return 1 - hit / seen.clamp_min(1), seen
_adaptive = model.RadarGaussianScene.adaptive_control
def adaptive_control(self, evidence, mean_gradient, visible_fraction, support_temperature, *a, **k):
    with torch.no_grad():
        CAP['calls'] += 1; th = TH1 if CAP['calls'] == 1 else TH
        miss, seen = miss_fraction(self.means.detach().float()); bad = (miss > th) & (seen > 0)
        evidence = evidence.clone(); visible_fraction = visible_fraction.clone()
        evidence[bad] = 0.; visible_fraction[bad] = 1.; self.support_logits.data[bad] = -50.
    out = _adaptive(self, evidence, mean_gradient, visible_fraction, support_temperature, *a, **k)
    print('MASKPRUNE step', CAP['calls'], 'th', th, 'flagged', int(bad.sum()), 'of', len(bad), 'native pruned', out.get('pruned'), 'G', out.get('count'), flush=True)
    return out
model.RadarGaussianScene.adaptive_control = adaptive_control
assert reliable_mask(torch.zeros(8, 8)).sum() == 0
runpy.run_path(str(SRC / 'round6_fast_worker.py'), run_name='__main__')
