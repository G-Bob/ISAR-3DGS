import numpy as np
G6 = '/rds/projects/g/gashinms-1005113/Yao/programs/GEIST-6/datasets/'
sets = {'new jul d1': (G6 + 'bsat_sgp4_fit_skynet5d_295_305_beta8/bsat_jul17_24_fitted_continuous_1min/', open('outputs/src_d1d8_20261204/jul17_24_skynet5d_d1/train_cpis.txt').read().split()),
        'new jul d1-8': (G6 + 'bsat_sgp4_fit_skynet5d_295_305_beta8/bsat_jul17_24_fitted_continuous_1min/', open('outputs/src_d1d8_20261204/jul17_24_skynet5d_d1to8/train_cpis.txt').read().split()),
        'new sep d1-8': (G6 + 'bsat_sgp4_fit_skynet5d_295_305_beta8/bsat_sep13_20_fitted_continuous_1min/', open('outputs/src_d1d8_20261204/sep13_20_skynet5d_d1to8/train_cpis.txt').read().split()),
        'new nov d1-8': (G6 + 'bsat_sgp4_fit_skynet5d_295_305_beta8/bsat_nov10_17_fitted_continuous_1min/', open('outputs/src_d1d8_20261204/nov10_17_skynet5d_d1to8/train_cpis.txt').read().split()),
        'old d6 s8 (good)': ('/rds/homes/g/gey/Yao/programs/GEIST-6/datasets/skynet5d_half_scale_kaiser8_utc12_20261127/', open('outputs/d6_day7_20261130/s8/init/ALL/train_cpis.txt').read().split())}
for k, (D, names) in sets.items():
    n = np.stack([np.load(D + c + '/image_plane_normal.npy').reshape(-1, 3).mean(0) for c in names]); n /= np.linalg.norm(n, axis=1, keepdims=True)
    v = np.stack([np.load(D + c + '/physical_incident_cad.npy').reshape(-1, 3).mean(0) for c in names]); v /= np.linalg.norm(v, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(v @ v.mean(0) / np.linalg.norm(v.mean(0)), -1, 1)))
    print('%-17s n=%4d  |normal| mean x y z %s  frac |n_x|>0.9: %.2f   LOS spread max %.0f deg' % (k, len(names), np.abs(n).mean(0).round(2), (np.abs(n[:, 0]) > .9).mean(), ang.max()))
