"""Skynet-5D jul17_24 days 1-8 (467 ISAR images, 751 px): CAD vs SC-GS, SC-GS + mask prune 0.3, SC-GS + visibility-aware
mask prune (prune0.3_vis0.2, q>=0.5, N not matched), the same at 256 px (prune0.3_vis0.2_s256), Efficient-3DGS, ISAR-GS.
Points from baselines_jul17_24_skynet5d_d1to8/points_eval.npz (SC-GS: q>=0.5; baselines: top-K support probability, K = 11666).
Two views (oblique; along +y = mean LOS), coloured by distance to CAD (clipped 0.3 m); points outside CAD box + 0.3 m not drawn.
Run from ISAR-3DGS root."""
import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
R = 'outputs/src_d1d8_20261204/baselines_jul17_24_skynet5d_d1to8/'
g = np.load('outputs/bsat_observation_days_20261004/skynet_gt_blender_5000.npy'); T = cKDTree(g)
c0 = (g.min(0) + g.max(0)) / 2; hw = (g.max(0) - g.min(0)) / 2 + .3
P = np.load(R + 'points_eval.npz'); M = json.load(open(R + 'metrics.json'))
def metrics(x):
    dp = T.query(x)[0]; dg = cKDTree(x).query(g)[0]
    return dict(N=len(x), cd1=.5 * (dp.mean() + dg.mean()), cov01=100 * (dg < .1).mean(), far03=int((dp > .3).sum()))
def qpts(n):
    V = np.load(f'outputs/src_d1d8_20261204/jul17_24_skynet5d_d1to8/{n}/points_{n}.npz'); return V['xyz'][V['q'] >= .5]
v, v2 = qpts('prune0.3_vis0.2'), qpts('prune0.3_vis0.2_s256')
cols = [(g, 'CAD model', None)] + [(P[k.replace(' ', '_')], k, M[k]) for k in ['SC-GS', 'SC-GS + prune 0.3']] + [(v, 'SC-GS + vis. prune, 751 px', metrics(v)), (v2, 'SC-GS + vis. prune, 256 px', metrics(v2))]     + [(P[k.replace(' ', '_')], k, M[k]) for k in ['Efficient-3DGS', 'ISAR-GS']]
views = [((22, -35), 'oblique'), ((0, -90), 'along radar LOS (+y)')]
n = len(cols); W = 1 / n
fig = plt.figure(figsize=(4 * n, 6.4), dpi=200)
for i, ((el, az), vn) in enumerate(views):
    for j, (x, t, m) in enumerate(cols):
        ax = fig.add_axes([j * W, .5 - i * .47, W, .44], projection='3d', proj_type='ortho')
        if m is None: ax.scatter(*(x - c0).T, c='0.45', s=.3, depthshade=False, linewidths=0); t += '\n\n'
        else:
            e = T.query(x)[0]; inb = np.all(np.abs(x - c0) <= hw, axis=1); y, e2 = x[inb], e[inb]; o = np.argsort(e2)
            sc = ax.scatter(*(y[o] - c0).T, c=e2[o], cmap='viridis', vmin=0, vmax=.3, s=.4, depthshade=False, linewidths=0)
            t += f"\nN = {m['N']:,}, > 0.3 m: {m['far03']:,}\nCD-L1 {m['cd1']:.3f} m, Cov@0.1 {m['cov01']:.1f}%"
        ax.set_xlim(-hw[0], hw[0]); ax.set_ylim(-hw[1], hw[1]); ax.set_zlim(-hw[2], hw[2]); ax.set_box_aspect(tuple(hw), zoom=1.25)
        ax.view_init(el, az); ax.set_axis_off(); ax.set_title(t if i == 0 else vn, fontsize=8, pad=-4)
fig.text(.5, 1.04, 'Skynet-5D, 17-24 Jul (days 1-8, 467 ISAR images, 751 px)', ha='center', fontsize=10)
cb = fig.add_axes([.4, .03, .2, .015]); fig.colorbar(sc, cax=cb, orientation='horizontal', label='distance to CAD (m), clipped at 0.3')
fig.savefig('outputs/src_d1d8_20261204/fig_baselines_vis256_jul17_24_skynet5d_d1to8.png', bbox_inches='tight', pad_inches=.03); print('saved')
