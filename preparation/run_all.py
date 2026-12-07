#!/usr/bin/env python3
"""
run_all.py — run the whole PICTURE AORTA pipeline end-to-end, from the raw
databases to the combined analysis-ready tables.

Usage:
    python3 run_all.py                # run every step then harmonize
    python3 run_all.py pa sicdb       # run only the named cohort steps + harmonize
    python3 run_all.py --no-harmonize # run cohort steps only

Each step reads its raw database in place and writes only into this pipeline
folder (prepared/, funnel_logs/, cache/). Steps are independent and can be run
in any order or individually (python3 steps/s5_sicdb.py).
"""
import os, sys, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = {
    'pa':        'steps/s0_pa.py',
    'mimic':     'steps/s1_mimic.py',
    'eicu':      'steps/s2_eicu.py',
    'amsterdam': 'steps/s4_amsterdam.py',
    'sicdb':     'steps/s5_sicdb.py',
}
ORDER = ['pa', 'mimic', 'eicu', 'amsterdam', 'sicdb']

args = [a for a in sys.argv[1:]]
do_harmonize = '--no-harmonize' not in args
args = [a for a in args if not a.startswith('--')]
selected = args if args else ORDER

print("=" * 70)
print("  PICTURE AORTA pipeline — run_all")
print(f"  cohorts: {', '.join(selected)}   harmonize: {do_harmonize}")
print("=" * 70)

results = {}
for c in selected:
    if c not in STEPS:
        print(f"  [skip] unknown cohort '{c}'")
        continue
    t0 = time.time()
    print(f"\n>>> {c} ({STEPS[c]})")
    r = subprocess.run([sys.executable, os.path.join(HERE, STEPS[c])], cwd=HERE)
    results[c] = ('ok' if r.returncode == 0 else f'FAILED ({r.returncode})',
                  round(time.time() - t0, 1))

if do_harmonize:
    print("\n>>> harmonize (steps/s6_harmonize.py)")
    subprocess.run([sys.executable, os.path.join(HERE, 'steps/s6_harmonize.py')], cwd=HERE)

print("\n" + "=" * 70)
print("  Summary")
for c, (status, secs) in results.items():
    print(f"    {c:10s} {status:14s} {secs:>7}s")
print("=" * 70)
