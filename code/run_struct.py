"""Random-intercept maximum-likelihood fit of the published behavioural model (Eq. 1) to the audited human
panel. Usage: python3 run_struct.py NPROC [quick|full] [NQ]   (NQ = Gauss-Hermite nodes; paper: 64)
Outputs struct_fits_human.csv (point fits and 999 group-bootstrap refits for the pooled and primary samples at NQ
nodes) and struct_checks.csv (fits at 24/48/64/96/128 nodes and three additional starting values)."""
import sys, time, copy
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import minimize
from scipy.special import expit
import kappa_pipeline as kp

MU0 = -0.304
_GH = {}


def gh(nq):
    if nq not in _GH:
        x, w = np.polynomial.hermite.hermgauss(nq); _GH[nq] = (x, w / np.sqrt(np.pi))
    return _GH[nq]


def struct_df(panel):
    """Decision-level data: round-0 choices plus every transition (decisions in which the capital
    constraint could bind are excluded because cooperation was then impossible)."""
    d = panel
    later = pd.DataFrame(dict(pid=d.group.astype(str) + '_' + d.i.astype(str), grp=d.group, cond=d.cond, r0=False,
                              y=d.y.values, prevD=(d.s.values == 0), deg=d.deg1.values.astype(float),
                              xn=d.nC1.values.astype(float), xr=d.frac1.values, bind=d.cap_bind.values))
    first = d.sort_values('t').drop_duplicates(['group', 'i'])
    r0 = pd.DataFrame(dict(pid=first.group.astype(str) + '_' + first.i.astype(str), grp=first.group, cond=first.cond,
                           r0=True, y=first.a0.values, prevD=False, deg=0.0, xn=0.0, xr=0.0, bind=False))
    out = pd.concat([r0, later], ignore_index=True)
    return out[~out.bind.astype(bool)].reset_index(drop=True)


def negll(x, D, nq=24):
    b00, b01, bi, bs, bn, br, ls, kap = x
    X, Wq = gh(nq)
    th = MU0 + np.sqrt(2) * np.exp(ls) * X
    k = np.where(D['prevD'], kap, 1.0)
    eta = bi + bs * D['deg'] + k * (bn * D['xn'] + br * D['xr'])
    lin = np.where(D['r0'][:, None], b00 + b01 * th[None, :], eta[:, None] + th[None, :])
    p = np.clip(expit(lin), 1e-12, 1 - 1e-12)
    ll = np.where(D['y'][:, None] == 1, np.log(p), np.log1p(-p))
    lp = np.zeros((D['np'], len(th))); np.add.at(lp, D['pidx'], ll)
    mx = lp.max(1, keepdims=True)
    return -np.sum(mx[:, 0] + np.log(np.exp(lp - mx) @ Wq))


X0 = np.array([1.807, 0.818, -0.010, -0.193, 0.370, 1.521, np.log(2.41), 1.0])


def fit_m1(df, nq=24, x0=None):
    codes, uniq = pd.factorize(df.pid)
    D = dict(np=len(uniq), pidx=codes, r0=df.r0.values.astype(bool), y=df.y.values.astype(float),
             prevD=df.prevD.values.astype(bool), deg=df.deg.values, xn=df.xn.values, xr=df.xr.values)
    r = minimize(negll, X0 if x0 is None else x0, args=(D, nq), method='L-BFGS-B')
    names = ['b00', 'b01', 'b_int', 'b_s', 'b_n', 'b_r', 'log_sigma', 'kappa']
    out = dict(zip(names, r.x)); out.update(nll=float(r.fun), n=len(df), converged=bool(r.success))
    return out


def resample(df, rng):
    parts = []
    for cond, dc in df.groupby('cond'):
        gs = dc.grp.unique(); pick = rng.choice(gs, len(gs), replace=True)
        for q, g in enumerate(pick):
            x = dc[dc.grp == g].copy(); x['pid'] = x.pid + f'_b{q}'; x['grp'] = f'{g}_b{q}'; parts.append(x)
    return pd.concat(parts, ignore_index=True)


SUBSETS = {'pooled': None, 'primary': ['Random rec.', 'Encourag. planner'], 'random': ['Random rec.'],
           'encouragement': ['Encourag. planner']}
STRUCT = None


def task(args):
    sub, b, nq, start = args
    df = STRUCT if SUBSETS[sub] is None else STRUCT[STRUCT.cond.isin(SUBSETS[sub])]
    if b >= 0:
        df = resample(df, np.random.default_rng(5000 + b))
    x0 = None if start == 0 else X0 + np.random.default_rng(start).normal(0, 0.5, len(X0)) * np.array([1, 1, 1, .3, 1, 1, .3, 1])
    f = fit_m1(df, nq, x0); f.update(subset=sub, b=b, nq=nq, start=start)
    return f


if __name__ == '__main__':
    NPROC = int(sys.argv[1]); QUICK = len(sys.argv) > 2 and sys.argv[2] == 'quick'
    NQ = int(sys.argv[3]) if len(sys.argv) > 3 else 24
    t0 = time.time()
    E, Nd = kp.load_osf('osf'); groups = kp.build_groups(E, Nd); kp.empirical_propensity(groups)
    STRUCT = struct_df(kp.build_panel(groups))
    B = 4 if QUICK else 999
    jobs = [(s, -1, NQ, 0) for s in SUBSETS] + [(s, b, NQ, 0) for s in ('pooled', 'primary') for b in range(B)]
    checks = [(s, -1, q, 0) for s in ('pooled', 'primary') for q in (24, 48, 96, 128) if q != NQ] + \
             [(s, -1, NQ, st) for s in ('pooled', 'primary') for st in (1, 2, 3)]
    with Pool(NPROC) as pool:
        out = pool.map(task, jobs + checks, chunksize=1)
    df = pd.DataFrame(out)
    df[(df.nq == NQ) & (df.start == 0)].to_csv('struct_fits_human.csv', index=False)
    df[(df.b < 0)].to_csv('struct_checks.csv', index=False)
    print('struct done', round(time.time() - t0), flush=True)
