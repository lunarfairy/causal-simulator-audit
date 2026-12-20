"""Design-based randomization tests for the recommendation instruments.

Three procedures are implemented for the same reduced-form statistics:

  joint   : the original procedure - every recommendation in every round is redrawn from its
            propensity while the whole observed history is held fixed. Because later ties descend
            from earlier recommendations, this reference distribution is only an approximation.
  seqexact: per-round conditional randomization tests. For round t only R_t is redrawn, conditional
            on the history H_t that determined its propensities; the statistic uses only the
            transitions out of round t. Each per-round p-value is valid conditional on H_t, so the
            sequence is sequentially valid and Fisher's combination -2 sum log p_t is conservative
            against chi2(2m) (finite-sample valid).
  martingale: score statistics T_t = Z_t' y~_t (recentred instruments times outcome residualized on
            H_t-measurable controls within round). Under the sharp null E[T_t | H_t] = 0; the
            conditional covariance is obtained from redraws of R_t, and the sum over rounds is
            referred to a normal / chi2 distribution (martingale central limit theorem).

Null hypotheses. itt: recommendations issued after round t have no effect on actions in t+1 (sharp
null). lag: R_t is unrelated to a_{t-1} (true by design). lead: R_{t+1} is unrelated to a_{t+1}
(true by design)."""
import numpy as np
import pandas as pd
from scipy.stats import chi2, norm
import kappa_pipeline as kp

IU = np.triu_indices(16, 1)
LAG_DROP = (7, 8, 16, 17)       # columns of W involving the lagged action and its missing indicator


def prep(df, groups):
    masks = np.zeros((len(df), 4, 16), bool)
    for k, r in enumerate(df[['group', 't', 'i']].itertuples(index=False)):
        G = groups[r.group]; At = G['A'][r.t]; at = G['a'][r.t]
        nb = At[r.i].copy(); nb[r.i] = False; nn = ~At[r.i]; nn[r.i] = False
        c = at == 1; d = at == 0
        masks[k] = [nn & c, nn & d, nb & c, nb & d]
    keys = list(zip(df.group, df.t)); uk = sorted(set(keys)); pos = {k: n for n, k in enumerate(uk)}
    kid = np.array([pos[k] for k in keys])
    Pk = np.stack([groups[g]['P'][t] for g, t in uk])
    kround = np.array([t for g, t in uk])
    idx = {(g, i, t): n for n, (g, i, t) in enumerate(zip(df.group, df.i, df.t))}
    lead = np.array([idx.get((g, i, t + 1), -1) for g, i, t in zip(df.group, df.i, df.t)])
    mu = df[['muaC', 'muaD', 'mudC', 'mudD']].values
    return dict(masks=masks, kid=kid, Pk=Pk, kround=kround, lead=lead, mu=mu, i=df.i.values, t=df.t.values)


def draw_Z(pp, rng, rounds=None):
    """Redraw recommendations (all rounds, or only the listed rounds) and return recentred counts per row.
    Rows whose round is not redrawn get NaN."""
    Pk = pp['Pk']
    sel = np.arange(len(Pk)) if rounds is None else np.flatnonzero(np.isin(pp['kround'], rounds))
    u = (rng.random((len(sel), len(IU[0]))) < Pk[sel][:, IU[0], IU[1]]).astype(float)
    Rm = np.zeros((len(Pk), 16, 16)); Rm[sel[:, None], IU[0], IU[1]] = u; Rm[sel[:, None], IU[1], IU[0]] = u
    rec = Rm[pp['kid'], pp['i']]
    Z = (pp['masks'] * rec[:, None, :]).sum(2) - pp['mu']
    if rounds is not None:
        Z[~np.isin(pp['t'], rounds)] = np.nan
    return Z


def _rf(yv, Zc, s, W, fe, cl, rows, robust='cluster'):
    sC, sD = s[rows], 1 - s[rows]
    Z = np.column_stack([Zc[rows, m] * sd for sd in (sD, sC) for m in range(4)])
    r = kp.ols_fe(yv[rows], np.column_stack([Z, W[rows]]), [f[rows] for f in fe],
                  cl[rows] if robust == 'cluster' else np.arange(len(rows)))
    b, V = r['b'][:8], r['V'][:8, :8]
    keep = np.diag(V) > 1e-12
    wald = float(b[keep] @ np.linalg.pinv(V[np.ix_(keep, keep)]) @ b[keep]) if keep.any() else 0.0
    contr = np.array([b[0] - b[1] + b[3] - b[2], b[4] - b[5] + b[7] - b[6]])
    return np.concatenate([b, contr, [wald]])


def _setup(df, groups, test):
    pp = prep(df, groups)
    y, X, Zobs, W, fe, cl, _ = kp.design_matrices(df)
    cl = pd.factorize(cl)[0]
    s = df.s.values.astype(float)
    if test == 'itt':
        rows = np.arange(len(df)); yv = y; Wv = W; zsrc = None
    elif test == 'lag':
        rows = np.flatnonzero(df.t.values >= 1); yv = np.nan_to_num(df.yprev.values, nan=-1)
        Wv = W[:, [k for k in range(W.shape[1]) if k not in LAG_DROP]]; zsrc = None
    else:   # lead: rows t whose successor row (t+1) exists; instruments of the successor row
        rows = np.flatnonzero(pp['lead'] >= 0); yv = y; Wv = W; zsrc = pp['lead']
    return pp, yv, Wv, fe, cl, s, rows, zsrc


def _Zrows(Zc, zsrc, n):
    if zsrc is None:
        return Zc
    Zl = np.full_like(Zc, np.nan); ok = zsrc >= 0; Zl[ok] = Zc[zsrc[ok]]
    return Zl


def joint_crt(df, groups, test, B, seed):
    pp, yv, Wv, fe, cl, s, rows, zsrc = _setup(df, groups, test)
    Zo = _Zrows(df[['ZtaC', 'ZtaD', 'ZtdC', 'ZtdD']].values, zsrc, len(df))
    obs = _rf(yv, Zo, s, Wv, fe, cl, rows)
    rng = np.random.default_rng(seed)
    dr = np.array([_rf(yv, _Zrows(draw_Z(pp, rng), zsrc, len(df)), s, Wv, fe, cl, rows) for _ in range(B)])
    return obs, dr


def pvals(obs, dr):
    m = np.nanmean(dr, 0)
    p = [(1 + np.sum(np.abs(dr[:, k] - m[k]) >= abs(obs[k] - m[k]))) / (len(dr) + 1) for k in range(10)]
    p.append((1 + np.sum(dr[:, 10] >= obs[10])) / (len(dr) + 1))
    return np.array(p), m, np.nanstd(dr, 0)


def seq_rounds(df, test):
    tt = df.t.values
    if test == 'itt':
        rows = np.arange(len(df)); rr = tt
    elif test == 'lag':
        rows = np.flatnonzero(tt >= 1); rr = tt[rows]
    else:
        idx = {(g, i, t): n for n, (g, i, t) in enumerate(zip(df.group, df.i, df.t))}
        lead = np.array([idx.get((g, i, t + 1), -1) for g, i, t in zip(df.group, df.i, df.t)])
        rows = np.flatnonzero(lead >= 0); rr = tt[rows] + 1
    return [int(r) for r in np.unique(rr) if (rr == r).sum() >= 30]


def seq_round(df, groups, test, r_, B, seed, setup=None):
    """One round of the sequential procedure: observed and redrawn score vectors and HC Wald statistics."""
    pp, yv, Wv, fe, cl, s, rows, zsrc = setup if setup is not None else _setup(df, groups, test)
    tt = df.t.values
    rr = tt[rows] if zsrc is None else tt[rows] + 1
    rw = rows[rr == r_]
    sv = s[rw]
    gcode = pd.factorize(pd.Series(fe[0][rw]).astype(str) + '_' + pd.Series(sv).astype(str))[0]
    ytil = kp._demean_fe(np.column_stack([yv[rw], Wv[rw]]), [gcode])
    yt_, _ = kp.residualize(ytil[:, :1], ytil[:, 1:]); yt_ = yt_[:, 0]

    def score(Z):
        Zr = np.column_stack([Z[rw, m] * sd for sd in (1 - sv, sv) for m in range(4)])
        return Zr.T @ yt_

    hc = np.arange(len(yv))

    def wald(Z):
        return _rf(yv, Z, s, Wv, fe, hc, rw, robust='hc')[10]

    Zo = _Zrows(df[['ZtaC', 'ZtaD', 'ZtdC', 'ZtdD']].values, zsrc, len(df))
    so, wo = score(Zo), wald(Zo)
    rng = np.random.default_rng(seed)
    sd_, wd = [], []
    for _ in range(B):
        Zd = _Zrows(draw_Z(pp, rng, rounds=[r_]), zsrc, len(df))
        sd_.append(score(Zd)); wd.append(wald(Zd))
    return dict(round=r_, n=int(len(rw)), so=so, wo=wo, sd=np.array(sd_), wd=np.array(wd))


def seq_combine(parts):
    """Combine per-round results (possibly several seed-chunks per round)."""
    byr = {}
    for p in parts:
        q = byr.setdefault(p['round'], dict(round=p['round'], n=p['n'], so=p['so'], wo=p['wo'], sd=[], wd=[]))
        q['sd'].append(p['sd']); q['wd'].append(p['wd'])
    per = []; Tsum = np.zeros(8); Vsum = np.zeros((8, 8)); msum = np.zeros(8)
    for r_ in sorted(byr):
        q = byr[r_]; sd_ = np.vstack(q['sd']); wd = np.concatenate(q['wd'])
        per.append(dict(round=int(r_), n=q['n'], p=float((1 + np.sum(wd >= q['wo'])) / (len(wd) + 1)), B=int(len(wd))))
        Tsum += q['so']; msum += sd_.mean(0); Vsum += np.cov(sd_.T)
    fisher = float(-2 * np.sum(np.log([q['p'] for q in per])))
    dev = Tsum - msum
    z = dev / np.sqrt(np.diag(Vsum))
    C = np.array([[1, -1, -1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, -1, -1, 1]], float)
    zc = (C @ dev) / np.sqrt(np.diag(C @ Vsum @ C.T))
    chi_j = float(dev @ np.linalg.pinv(Vsum) @ dev)
    return dict(per_round=per, fisher=fisher, p_fisher=float(chi2.sf(fisher, 2 * len(per))), z=z.tolist(),
                p_coef=(2 * norm.sf(np.abs(z))).tolist(), z_contrast=zc.tolist(),
                p_contrast=(2 * norm.sf(np.abs(zc))).tolist(), chi2_joint=chi_j, p_joint=float(chi2.sf(chi_j, 8)))


def sequential(df, groups, test, B, seed):
    st = _setup(df, groups, test)
    return seq_combine([seq_round(df, groups, test, r_, B, seed + 37 * r_, setup=st) for r_ in seq_rounds(df, test)])


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0
    for r, k in enumerate(o):
        run = max(run, (m - r) * p[k]); adj[k] = min(1.0, run)
    return adj
