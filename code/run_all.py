"""Single entry point that reproduces every number, table and figure of the paper from the public OSF data.

Usage
  python run_all.py --osf OSF_DIR --out RESULTS_DIR [--nproc N] [--quick | --from-stored]

  default        full pipeline: empirical analysis, structural MLE (64 nodes, 999 bootstraps), all simulation
                 studies (about 2.5 core-days in total; the paper used a 192-core server), post-processing,
                 figures and tables.
  --quick        smoke test: every stage with tiny replication counts (minutes on a laptop); numbers are not
                 those of the paper.
  --from-stored  re-run only the empirical analysis, post-processing, figures and tables, re-using the stored
                 replication-level simulation and MLE outputs in RESULTS_DIR (about 30 min on a laptop).

Seeds: every simulated replication is generated with numpy.random.default_rng(seed), and the seed of each replication
is stored in the 'seed' column of the replication-level CSV files (sim_*.csv), so any replication can be regenerated
individually. Bootstrap resample b of the structural MLE uses default_rng(5000 + b) (run_struct.py); bootstrap and
randomization seeds of the empirical analysis are fixed in run_empirical.py and crt.py. Outputs are therefore identical
across runs and machines up to floating-point differences.
"""
import argparse, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
SIM_MODES = ['map', 'grid2d', 'coverage', 'nullsize', 'mlerec', 'policy']


def run(args, cwd):
    t = time.time()
    print('>>', ' '.join(args), flush=True)
    env = dict(os.environ, PYTHONPATH=HERE + os.pathsep + os.environ.get('PYTHONPATH', ''),
               OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    subprocess.run([sys.executable] + args, cwd=cwd, env=env, check=True)
    print(f'   done in {time.time() - t:.0f} s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--osf', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--nproc', type=int, default=os.cpu_count() or 4)
    g = ap.add_mutually_exclusive_group(); g.add_argument('--quick', action='store_true'); g.add_argument('--from-stored', action='store_true')
    a = ap.parse_args()
    out = os.path.abspath(a.out); osf = os.path.abspath(a.osf); os.makedirs(out, exist_ok=True)
    q = ['quick'] if a.quick else []
    run([os.path.join(HERE, 'run_empirical.py'), osf, str(a.nproc)] + q, out)
    if not a.from_stored:
        if not os.path.exists(os.path.join(out, 'osf')):
            os.symlink(osf, os.path.join(out, 'osf')) if hasattr(os, 'symlink') else None
        run([os.path.join(HERE, 'run_struct.py'), str(a.nproc), 'quick' if a.quick else 'full', '64'], out)
        for m in SIM_MODES:
            run([os.path.join(HERE, 'run_sim.py'), m, str(a.nproc)] + q, out)
    run([os.path.join(HERE, 'analyze.py'), out, osf], out)
    run([os.path.join(HERE, 'figs.py'), out, os.path.join(out, 'figures')], out)
    run([os.path.join(HERE, 'build_tables.py'), out, os.path.join(out, 'tables')], out)
    print('All outputs written to', out)


if __name__ == '__main__':
    main()
