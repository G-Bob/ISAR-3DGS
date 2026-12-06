"""mask_prune_worker.py (v1) with the visibility-aware miss of vis_miss.py (2026-12-05): at each stage-C adaptive step a primitive
is forced into the native prune branch if, over the views where it is not behind a mask-consistent surface (shadow map along the
LOS, tolerance PRUNE_TOL m, 0.1 m lateral cells), it falls on R6-mask background in more than PRUNE_MISS of them; primitives
counted in < PRUNE_MINVIS views are kept. Offline on d1to8 Skynet it 3000 (tol 0.2): removes 2135/2165 of the >0.3 m primitives
the v1 rule removes but 38 instead of 255 near-surface (<0.1 m) ones. Env: GEN_SRC, GEN_HYBRID, R6_*, PRUNE_MISS, PRUNE_TOL, PRUNE_MINVIS."""
import os, runpy, sys
from pathlib import Path
import torch
SRC = Path(os.environ['GEN_SRC']).resolve(); sys.path.insert(0, str(SRC)); sys.path.insert(1, str(Path(__file__).resolve().parent))
import radar_gs.data as rd, radar_gs.model as model
from radar_gs.geometry import projection_coordinates
from hybrid_worker import install
from vis_miss import reliable_mask, vis_miss
for mode in [m for m in os.environ.get('GEN_HYBRID', '').split(',') if m]: install(mode)
TH = float(os.environ['PRUNE_MISS']); TOL = float(os.environ.get('PRUNE_TOL', '0.2')); MINVIS = int(os.environ.get('PRUNE_MINVIS', '10')); CAP = {'calls': 0}
_load = rd.load_dataset
def load_dataset(*a, **k):
    views, sel = _load(*a, **k); CAP['views'] = views; print('MASKPRUNE views', len(views), 'threshold', TH, 'tol', TOL, 'minvis', MINVIS, flush=True); return views, sel
rd.load_dataset = load_dataset
_adaptive = model.RadarGaussianScene.adaptive_control
def adaptive_control(self, evidence, mean_gradient, visible_fraction, support_temperature, *a, **k):
    with torch.no_grad():
        x = self.means.detach().float()
        if 'M' not in CAP:
            CAP['M'] = torch.stack([reliable_mask(v.image.float().to(x.device)) for v in CAP['views']])
            CAP['geo'] = [(v.kr.float().to(x.device), v.kd.float().to(x.device), v.dr, v.dd) for v in CAP['views']]
        CAP['calls'] += 1; miss, seen, mv, sv = vis_miss(x, CAP['M'], CAP['geo'], projection_coordinates, TH, tol=TOL, minvis=MINVIS)
        bad = mv > TH; plain = int(((miss > TH) & (seen > 0)).sum())
        evidence = evidence.clone(); visible_fraction = visible_fraction.clone()
        evidence[bad] = 0.; visible_fraction[bad] = 1.; self.support_logits.data[bad] = -50.
    out = _adaptive(self, evidence, mean_gradient, visible_fraction, support_temperature, *a, **k)
    print('MASKPRUNE step', CAP['calls'], 'flagged', int(bad.sum()), 'plain_rule', plain, 'of', len(bad), 'native pruned', out.get('pruned'), 'G', out.get('count'), flush=True)
    return out
model.RadarGaussianScene.adaptive_control = adaptive_control
runpy.run_path(str(SRC / 'round6_fast_worker.py'), run_name='__main__')
