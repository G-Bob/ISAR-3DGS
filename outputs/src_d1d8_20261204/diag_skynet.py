import numpy as np, glob as G
from scipy.spatial import cKDTree as K
gs = np.load('outputs/bsat_observation_days_20261004/skynet_gt_blender_5000.npy'); gg = np.load('outputs/goes_main_20261025/goes_gt_blender_5000.npy')
for r in ['src_d1d8_20261204/jul17_24_skynet5d_d1', 'src_d1d8_20261204/jul17_24_skynet5d_d1to8', 'src_d1d8_20261204/jul17_24_goesR_d1', 'd6_day7_20261130/s8']:
    f = (G.glob('outputs/' + r + '/init/initializer.npz') + G.glob('outputs/' + r + '/init/ALL/initializer.npz'))[0]
    p = np.load(f)['points'][:, :3]; g = gg if 'goes' in r else gs; d = K(g).query(p)[0]; dg = K(p).query(g)[0]
    print(r, 'INIT far0.3 %.3f' % (d > .3).mean(), 'GT covered0.1 %.3f' % (dg < .1).mean(), 'x98', np.percentile(np.abs(p[:, 0]), 98).round(2), 'z2-98', np.percentile(p[:, 2], [2, 98]).round(2))
for name, ks in [('jul d1', range(1, 63)), ('jul d1-8', range(1, 468))]:
    D = '/rds/projects/g/gashinms-1005113/Yao/programs/GEIST-6/datasets/bsat_sgp4_fit_skynet5d_295_305_beta8/bsat_jul17_24_fitted_continuous_1min/'
    v = np.stack([np.load(D + 'cpi_%06d/physical_incident_cad.npy' % k).reshape(-1, 3).mean(0) for k in ks]); v /= np.linalg.norm(v, axis=1, keepdims=True)
    print(name, 'LOS min', v.min(0).round(2), 'max', v.max(0).round(2))
