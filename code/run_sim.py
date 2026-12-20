"""Simulation studies (replication-level outputs are written to CSV).

Usage: python3 run_sim.py MODE NPROC [quick]
  map      : indirect-inference reference distributions. worlds {pub, refit} x alignment {orig, aligned}
             x design {random, rand_enc} x kappa grid; 2SLS restricted and unrestricted moments, level
             moment, control-function ratio and feasible true effects per replication.
  grid2d   : (kappa, lambda) grid, aligned design, primary design, both worlds (lambda = multiplier on the
             degree slope of last-round defectors).
  coverage : group-bootstrap interval coverage (restricted composition effects and unrestricted gain-C
             effects), aligned published world.
  nullsize : rejection rates of the lag and lead placebo tests under the true null (aligned published world)
             for the cluster-robust Wald test, the joint-redraw CRT, the sequential Fisher CRT and the
             martingale score test.
  mlerec   : random-intercept MLE applied to simulated primary-design data.
  policy   : planner outcomes over kappa (and lambda, and a common degree-slope multiplier) in both worlds.
Alignment 'orig' = published 4-cell uptake rule, every node observed, table propensities;
'aligned' = empirical decider-dependent uptake, human observation (dropout) masks, re-estimated empirical
propensities (the human pipeline)."""
import sys, time, json, pickle, os
import numpy as np, pandas as pd
from multiprocessing import Pool
import sim_pilot as sp
import kappa_pipeline as kp
import kappa_sim as ks
import worlds as wd
import crt

MODE = sys.argv[1]; NPROC = int(sys.argv[2]); QUICK = len(sys.argv) > 3 and sys.argv[3] == 'quick'
DES = {'random': {'random': 13}, 'rand_enc': {'random': 13, 'encouragement': 14}}
MASKS = pickle.load(open('obs_masks.pkl', 'rb'))          # written by run_empirical.py
t0 = time.time()


def setup(world, align):
    wd.use_world(world, 'decider' if align == 'aligned' else 'referent')
    return (MASKS if align == 'aligned' else None), (align == 'aligned')


def moments(panel, groups, with_truth=True):
    res = dict(n=len(panel), coop_s0=float(panel[panel.s == 0].y.mean()), coop_s1=float(panel[panel.s == 1].y.mean()))
    r = kp.run_tsls(panel); b = np.asarray(r['b'])
    res.update(tsls_compD=float(b[1]), tsls_compC=float(b[3]), tsls_degD=float(b[0]), tsls_degC=float(b[2]),
               tsls_seD=float(np.sqrt(r['V'][1, 1])), tsls_seC=float(np.sqrt(r['V'][3, 3])), rankW=r['rankW'])
    u = kp.run_tsls(panel, endog='full'); bu = np.asarray(u['b'])
    for nm, v in zip(u['names'], bu):
        res['u_' + nm.replace('|', '_')] = float(v)
    try:
        res['cf_kappa'] = float(kp.cf_logit(panel)['kappa'])
    except Exception:
        res['cf_kappa'] = np.nan
    if with_truth:
        res.update(ks.truth_feasible(panel, groups))
    return res


def map_task(args):
    world, align, design, kappa, lam, seed = args
    masks, emp = setup(world, align)
    rng = np.random.default_rng(seed)
    groups = ks.simulate_design(DES[design], rng, kappa, lam, masks=masks, emp_prop=emp)
    panel = kp.build_panel(groups)
    out = dict(world=world, align=align, design=design, kappa=kappa, lam=lam, seed=int(seed))
    try:
        out.update(moments(panel, groups))
    except Exception as e:
        out['err'] = str(e)[:100]
    return out


def boot_ci(panel, B, seed):
    rng = np.random.default_rng(seed)
    gids = {}
    for g, c in panel[['group', 'cond']].drop_duplicates().itertuples(index=False):
        gids.setdefault(c, []).append(g)
    parts_by = {g: x for g, x in panel.groupby('group')}
    bs = []; fails = 0
    for _ in range(B):
        parts = []
        for cond, gl in gids.items():
            for kk, g in enumerate(rng.choice(gl, len(gl), replace=True)):
                x = parts_by[g].copy(); x['group'] = f'{cond}_{kk}'; parts.append(x)
        bp = pd.concat(parts, ignore_index=True)
        try:
            r = np.asarray(kp.run_tsls(bp)['b']); u = np.asarray(kp.run_tsls(bp, endog='full')['b'])
            bs.append([r[1], r[3], u[0], u[4]])
        except Exception:
            fails += 1
    return np.array(bs), fails


def coverage_task(args):
    world, align, design, kappa, seed, B = args
    masks, emp = setup(world, align)
    rng = np.random.default_rng(seed)
    groups = ks.simulate_design(DES[design], rng, kappa, 1.0, masks=masks, emp_prop=emp)
    panel = kp.build_panel(groups)
    out = dict(world=world, align=align, design=design, kappa=kappa, seed=int(seed))
    out.update(moments(panel, groups))
    bs, fails = boot_ci(panel, B, seed + 7)
    for k, nm in enumerate(('compD', 'compC', 'gcD', 'gcC')):
        out[f'lo_{nm}'] = float(np.percentile(bs[:, k], 2.5)); out[f'hi_{nm}'] = float(np.percentile(bs[:, k], 97.5))
        out[f'bse_{nm}'] = float(bs[:, k].std())
    out['boot_fail'] = fails
    return out


def nullsize_task(args):
    seed, Bj, Bs = args
    masks, emp = setup('pub', 'aligned')
    rng = np.random.default_rng(seed)
    groups = ks.simulate_design(DES['rand_enc'], rng, 0.5, 1.0, masks=masks, emp_prop=emp)
    df = kp.build_panel(groups)
    out = dict(seed=int(seed))
    from scipy.stats import chi2
    for test in ('lag', 'lead'):
        pp, yv, Wv, fe, cl, s, rows, zsrc = crt._setup(df, groups, test)
        Zo = crt._Zrows(df[['ZtaC', 'ZtaD', 'ZtdC', 'ZtdD']].values, zsrc, len(df))
        st = crt._rf(yv, Zo, s, Wv, fe, cl, rows)
        out[f'{test}_wald_p'] = float(chi2.sf(st[10], 8))
        o, dr = crt.joint_crt(df, groups, test, Bj, seed + 11)
        p, _, _ = crt.pvals(o, dr)
        out[f'{test}_joint_p'] = float(p[10]); out[f'{test}_joint_pmin'] = float(np.min(p[:8]))
        q = crt.sequential(df, groups, test, Bs, seed + 13)
        out[f'{test}_fisher_p'] = q['p_fisher']; out[f'{test}_mart_p'] = q['p_joint']
        out[f'{test}_mart_pmin'] = float(np.min(q['p_coef']))
    return out


def mle_task(args):
    world, kappa, seed = args
    import run_struct as rs
    masks, emp = setup(world, 'aligned')
    rng = np.random.default_rng(seed)
    groups = ks.simulate_design(DES['rand_enc'], rng, kappa, 1.0, masks=masks, emp_prop=emp)
    panel = kp.build_panel(groups)
    f = rs.fit_m1(rs.struct_df(panel))
    r = np.asarray(kp.run_tsls(panel)['b'])
    return dict(world=world, kappa=kappa, seed=int(seed), mle_kappa=f['kappa'], mle_conv=f['converged'],
                mle_b_r=f['b_r'], mle_b_n=f['b_n'], mle_b_s=f['b_s'], tsls_compD=float(r[1]), tsls_compC=float(r[3]))


HUMAN_COND = {'static': 'Static network', 'random': 'Random rec.', 'clustering': 'Coop. clustering',
              'encouragement': 'Encourag. planner', 'neutral': 'Neutral planner', 'maxconn': 'Max connectivity'}


def policy_task(args):
    world, acc, name, kappa, lam, bkm, n, seed = args
    wd.use_world(world, acc)
    if name.startswith('switch_'):
        sp.PLANNERS[name] = sp.make_switch_planner(int(name.split('_')[1]))
    masks = MASKS.get(HUMAN_COND.get(name, ''), None)
    rs_ = sp.run(name, n_games=n, seed=seed, masks=masks, kappa=kappa, lam=lam, bk_mult=bkm)
    out = dict(world=world, acc=acc, planner=name, kappa=kappa, lam=lam, bk_mult=bkm, n=n)
    for key in ('final', 'final_obs', 'mean', 'capital', 'welfare', 'gini', 'isolated', 'cd_ties', 'density'):
        v = np.array([r[key] for r in rs_], float)
        out[key] = float(np.nanmean(v)); out[key + '_se'] = float(np.nanstd(v) / np.sqrt(n))
    out['traj'] = np.array([r['coop'] for r in rs_]).mean(0).round(5).tolist()
    return out


def run_pool(fn, jobs, chunk=1):
    if NPROC == 1:
        return [fn(j) for j in jobs]
    with Pool(NPROC) as pool:
        return pool.map(fn, jobs, chunksize=chunk)


if __name__ == '__main__':
    KG = np.round(np.arange(0, 1.51, 0.1), 2)
    if MODE == 'map':
        RR = {'aligned': 3 if QUICK else 500, 'orig': 2 if QUICK else 300}
        jobs = [(w, al, d, float(k), 1.0, 100_000_000 * (1 + wi) + 10_000_000 * ai + 1_000_000 * di + int(round(k * 100)) * 1000 + r)
                for wi, w in enumerate(('pub', 'refit')) for ai, al in enumerate(('orig', 'aligned'))
                for di, d in enumerate(DES) for k in KG for r in range(RR[al])]
        pd.DataFrame(run_pool(map_task, jobs, 4)).to_csv('sim_map.csv', index=False)
    elif MODE == 'grid2d':
        R = 3 if QUICK else 200
        K2 = np.round(np.arange(0, 1.41, 0.2), 2); L2 = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
        jobs = [(w, 'aligned', 'rand_enc', float(k), float(l), 500_000_000 + 50_000_000 * wi + 1_000_000 * li + int(round(k * 100)) * 1000 + r)
                for wi, w in enumerate(('pub', 'refit')) for li, l in enumerate(L2) for k in K2 for r in range(R)]
        pd.DataFrame(run_pool(map_task, jobs, 4)).to_csv('sim_grid2d.csv', index=False)
    elif MODE == 'coverage':
        R, BB = (2, 10) if QUICK else (200, 299)
        jobs = [('pub', 'aligned', d, k, 900_000_000 + 1_000_000 * di + int(k * 100) * 1000 + r, BB)
                for di, d in enumerate(DES) for k in (0.3, 0.5, 1.0) for r in range(R)]
        pd.DataFrame(run_pool(coverage_task, jobs, 1)).to_csv('sim_coverage.csv', index=False)
    elif MODE == 'nullsize':
        R, Bj, Bs = (2, 20, 10) if QUICK else (200, 300, 150)
        jobs = [(950_000_000 + r, Bj, Bs) for r in range(R)]
        pd.DataFrame(run_pool(nullsize_task, jobs, 1)).to_csv('sim_nullsize.csv', index=False)
    elif MODE == 'mlerec':
        R = 2 if QUICK else 100
        jobs = [(w, k, 980_000_000 + 1_000_000 * wi + int(k * 100) * 1000 + r)
                for wi, w in enumerate(('pub', 'refit')) for k in (0.2, 0.5, 0.86, 1.0) for r in range(R)]
        pd.DataFrame(run_pool(mle_task, jobs, 1)).to_csv('sim_mle_recovery.csv', index=False)
    elif MODE == 'policy':
        n_main, n_grid = (20, 10) if QUICK else (2000, 1000)
        K1 = np.round(np.arange(0, 1.51, 0.05), 2)
        base = ['static', 'random', 'clustering', 'encouragement', 'neutral', 'maxconn', 'exclusion',
                'always_conciliate', 'enc_noDDcut', 'enc_noCDadd', 'enc_allCDcut', 'probation']
        sw = [f'switch_{s}' for s in range(15)]
        jobs = []
        for wi, w in enumerate(('pub', 'refit')):
            for j, nm in enumerate(base + (sw if w == 'pub' else [])):
                for k in K1:
                    jobs.append((w, 'referent', nm, float(k), 1.0, 1.0, n_main, 7_000_000 * (1 + wi) + 10_000 * j + int(round(k * 100))))
            for li, l in enumerate((0.5, 0.75, 1.25, 1.5, 2.0, 2.5)):
                for j, nm in enumerate(base[:11]):
                    for k in np.round(np.arange(0, 1.41, 0.1), 2):
                        jobs.append((w, 'referent', nm, float(k), float(l), 1.0, n_grid, 30_000_000 + 3_000_000 * wi + 100_000 * li + 1000 * j + int(round(k * 100))))
            for mi, m in enumerate((0.8, 0.9, 1.1, 1.2, 1.3, 1.4, 1.6)):
                for j, nm in enumerate(base[:8]):
                    for k in (0.5, 1.0):
                        jobs.append((w, 'referent', nm, k, 1.0, m, n_grid, 60_000_000 + 3_000_000 * wi + 100_000 * mi + 1000 * j + int(round(k * 100))))
        for j, nm in enumerate(base[:11]):           # uptake-rule sensitivity in the refit world
            for k in K1:
                jobs.append(('refit', 'decider', nm, float(k), 1.0, 1.0, n_main, 90_000_000 + 10_000 * j + int(round(k * 100))))
        out = run_pool(policy_task, jobs, 1)
        df = pd.DataFrame(out)
        df.drop(columns='traj').to_csv('sim_policy.csv', index=False)
        json.dump({f"{r['world']}|{r['acc']}|{r['planner']}|{r['kappa']}|{r['lam']}|{r['bk_mult']}": r['traj'] for r in out if r['lam'] == 1.0 and r['bk_mult'] == 1.0},
                  open('sim_policy_traj.json', 'w'))
    print(MODE, 'done', round(time.time() - t0), flush=True)
