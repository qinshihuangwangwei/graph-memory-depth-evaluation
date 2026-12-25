"""Run the original experiments on the published seed ranges into a separate folder."""
import os
for var in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[var]='1'
import sys
from pathlib import Path
base=Path(__file__).resolve().parent
root=base.parents[2]
sys.path.insert(0,str(root/'code'))
from ivrc_r9.exp1_dense_bound import run_exp1
from ivrc_r9.exp2_coupling_mechanisms import run_exp2
from ivrc_r9.exp2_decomposition_check import run_decomposition
from ivrc_r9.exp2_smoothed_recv import run_smoothed,run_tau_sensitivity
from ivrc_r9.exp2_unified_stats import run_unified_stats
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--experiment',choices=['1','2','both'],default='both')
    args=parser.parse_args()
    out=base/'synthetic_rerun'
    out.mkdir(exist_ok=True)
    if args.experiment in ('1','both'):
        run_exp1(out)
    if args.experiment in ('2','both'):
        run_exp2(out,root/'code/outputs/confirm_results.json')
        run_decomposition(out)
        run_smoothed(out)
        run_tau_sensitivity(out)
        run_unified_stats(out)
    print('Recomputed in',out)

