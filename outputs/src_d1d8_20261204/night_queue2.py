"""Overnight queue 2 (2026-12-05, user: 'ten more'): waits until night_queue.py has exited, then runs 10 more changes to
SC-GS + visibility-aware mask prune (vis0.2, 751 px), jul17_24 Skynet-5D days 1-8, JOBS at a time, then night_eval.py over
all vis_* runs. Same runner (prune_run_v4.py). Note: temp07 changes final_support_temperature, which also defines q at eval.
Usage (ISAR-3DGS root): nohup python outputs/src_d1d8_20261204/night_queue2.py > outputs/src_d1d8_20261204/night_queue2.log 2>&1 &"""
import subprocess, sys, time
from pathlib import Path
L = Path('outputs/src_d1d8_20261204'); R = L / 'jul17_24_skynet5d_d1to8'; PY = '/rds/homes/g/gey/miniconda3/bin/python'; JOBS = 4
V = [('temp07', ['final_support_temperature=0.7']),            # 11 softer final support (q less binary)
     ('initq05', ['initial_support_probability=0.5']),         # 12 start every primitive more confident
     ('logamp05', ['lambda_log_amplitude=0.5']),               # 13 more weight on weak echoes (log domain)
     ('graph0', ['lambda_support_graph=0.0']),                 # 14 no support smoothing over the kNN graph
     ('graph002', ['lambda_support_graph=0.02']),              # 15 stronger smoothing: confident neighbours lift weak surface
     ('reloc02', ['relocation_maximum_fraction=0.2']),         # 16 relocate more pruned primitives to supported areas
     ('visfrac06', ['prune_min_visible_fraction=0.6']),        # 17 native prune needs higher visibility (prunes less)
     ('stagec09', ['stage_c_fraction=0.9']),                   # 18 longer adaptive stage (densify until it 5400)
     ('iters9k', ['iters=9000']),                              # 19 1.5x training, more adaptive steps
     ('combo2', ['split_support_threshold=0.2', 'lambda_support_sparsity=0.0', 'maximum_gaussians=40000', 'stage_c_fraction=0.9'])]  # 20
while subprocess.call(['pgrep', '-f', 'night_queue.py'], stdout=subprocess.DEVNULL) == 0: time.sleep(60)
todo = [(t, o) for t, o in V if not (R / f'vis_{t}').exists()]
print(time.strftime('%H:%M:%S'), 'queue2', [t for t, _ in todo], flush=True)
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
