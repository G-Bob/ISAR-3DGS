"""Usage: python fig_prune_skynet.py RUN TITLE  (RUN e.g. jul17_24_skynet5d_d1to8). Skynet-5D, q>=0.5: CAD model, original run, mask-consistency prune 0.3 (stage C).
Two views per model: oblique, and looking along +y (the mean radar LOS of this period). Points coloured by distance to CAD
(clipped at 0.3 m); points outside the CAD box + 0.3 m are not drawn (count given). Run from ISAR-3DGS root."""
import sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
RUN, TITLE = sys.argv[1], sys.argv[2]; R = f'outputs/src_d1d8_20261204/{RUN}/prune0.3/'
g = np.load('outputs/bsat_observation_days_20261004/skynet_gt_blender_5000.npy'); T = cKDTree(g)
c0 = (g.min(0) + g.max(0)) / 2; hw = (g.max(0) - g.min(0)) / 2 + .3
def sel(k):
    d = np.load(R + f'points_{k}.npz'); return d['xyz'][d['q'] >= .5]
cols = [(g, 'CAD model'), (sel('original'), 'Original'), (sel('prune0.3'), 'Mask prune, 0.3')]
views = [((22, -35), 'oblique'), ((0, -90), 'along radar LOS (+y)')]
fig = plt.figure(figsize=(12, 6.4), dpi=220); W = 1 / 3
for i, ((el, az), vn) in enumerate(views):
    for j, (x, t) in enumerate(cols):
        ax = fig.add_axes([j * W, .5 - i * .47, W, .44], projection='3d', proj_type='ortho')
        if j == 0: ax.scatter(*(x - c0).T, c='0.45', s=.3, depthshade=False, linewidths=0); t += '\n'
        else:
            e = T.query(x)[0]; inb = np.all(np.abs(x - c0) <= hw, axis=1); y, e2 = x[inb], e[inb]; o = np.argsort(e2)
            sc = ax.scatter(*(y[o] - c0).T, c=e2[o], cmap='viridis', vmin=0, vmax=.3, s=.4, depthshade=False, linewidths=0)
            dp = e; dg = cKDTree(x).query(g)[0]
            t += f'\nN = {len(x):,}, > 0.3 m: {(e > .3).sum():,} ({(~inb).sum():,} outside box)\nCD-L1 {.5 * (dp.mean() + dg.mean()):.3f} m, Cov@0.1 {100 * (dg < .1).mean():.1f}%'
        ax.set_xlim(-hw[0], hw[0]); ax.set_ylim(-hw[1], hw[1]); ax.set_zlim(-hw[2], hw[2]); ax.set_box_aspect(tuple(hw), zoom=1.25)
        ax.view_init(el, az); ax.set_axis_off(); ax.set_title(t if i == 0 else vn, fontsize=8, pad=-4)
fig.text(.5, 1.04, TITLE, ha='center', fontsize=10)
cb = fig.add_axes([.375, .03, .25, .015]); fig.colorbar(sc, cax=cb, orientation='horizontal', label='distance to CAD (m), clipped at 0.3')
fig.savefig(f'outputs/src_d1d8_20261204/fig_prune_{RUN}.png', bbox_inches='tight', pad_inches=.03); print('saved')
