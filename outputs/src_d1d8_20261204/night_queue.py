"""Overnight queue, 2026-12-05: 10 single/combined changes to SC-GS + visibility-aware mask prune (vis0.2, 751 px) on
jul17_24 Skynet-5D days 1-8, aimed at low-confidence geometry being suppressed (split needs q >= split_support_threshold 0.5;
native prune at q < 0.075; binary/sparsity terms push q to 0). Runs JOBS at a time on the GPU, skips variants whose dir
exists, then runs night_eval.py. Base for comparison: prune0.3_vis0.2 (CD 0.0894, cov.1 65.4).
Usage (ISAR-3DGS root): nohup python outputs/src_d1d8_20261204/night_queue.py > outputs/src_d1d8_20261204/night_queue.log 2>&1 &"""
import subprocess, sys, time
from pathlib import Path
L = Path('outputs/src_d1d8_20261204'); R = L / 'jul17_24_skynet5d_d1to8'; PY = '/rds/homes/g/gey/miniconda3/bin/python'; JOBS = 3
V = [('splitq02', ['split_support_threshold=0.2']),            # 1 densify from low-confidence primitives
     ('splitq0', ['split_support_threshold=0.0']),             # 2 densify regardless of q
     ('bin03', ['lambda_support_binary=0.3']),                 # 3 weaker push of q to 0/1
     ('bin0', ['lambda_support_binary=0.0']),                  # 4 no binarisation
     ('sparse0', ['lambda_support_sparsity=0.0']),             # 5 no sparsity pressure on q
     ('pruneq002', ['prune_support_threshold=0.02']),          # 6 native prune only very low q
     ('cap40k', ['maximum_gaussians=40000']),                  # 7 budget (original hit 20000 at it 4750)
     ('grad2e5', ['split_gradient_threshold=2e-05']),          # 8 split at lower gradient
     ('bg002', ['lambda_background=0.002']),                   # 9 weaker background penalty on weak echoes
     ('combo', ['split_support_threshold=0.2', 'lambda_support_binary=0.3', 'maximum_gaussians=40000'])]  # 10
todo = [(t, o) for t, o in V if not (R / f'vis_{t}').exists()]
print(time.strftime('%H:%M:%S'), 'queue', [t for t, _ in todo], flush=True)
run = []
while todo or run:
    while todo and len(run) < JOBS:
        t, o = todo.pop(0); f = open(L / f'night_{t}.log', 'w')
        run.append((t, subprocess.Popen([PY, '-u', str(L / 'prune_run_v4.py'), 'jul17_24', 'skynet5d', 'd1to8', t] + o, stdout=f, stderr=subprocess.STDOUT)))
        print(time.strftime('%H:%M:%S'), 'START', t, o, flush=True); time.sleep(60)
    for t, p in list(run):
        if p.poll() is not None: print(time.strftime('%H:%M:%S'), 'END', t, 'code', p.returncode, flush=True); run.remove((t, p))
    time.sleep(30)
print(time.strftime('%H:%M:%S'), 'ALL DONE, eval', flush=True)
sys.exit(subprocess.call([PY, '-u', str(L / 'night_eval.py')]))
