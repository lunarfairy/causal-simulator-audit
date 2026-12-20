"""Design-based estimation of kappa (defector responsiveness to cooperative neighbourhoods)
from the McKee et al. (2023) OSF data (osf.io/8ahkg) and from simulated data in the same format.

Data layout used throughout: one dict per group with arrays
  A   [15,16,16] bool   tie status during round t (Prev_Status)
  R   [15,16,16] int8   planner recommendation issued after round t (+1 add, -1 delete, 0 none)
  a   [15,16]    float  action in round t (1 = cooperate), recovered for all nodes
  obs [15,16]    bool   True if a participant record exists (False = dropped-out node)
  dec [15,16,16] int8   1 if row-player was the deciding endpoint for recommendation (i,j), -1 unknown
  cap [15,16]    float  capital at end of round t (nan if unknown)
  P   [15,16,16] float  design propensity that pair (i,j) receives a recommendation after round t (nan = not design-based)
  cond str
"""
import numpy as np
import pandas as pd
from itertools import combinations

N, T = 16, 15
PAIRS = np.array(list(combinations(range(N), 2)))
PI, PJ = PAIRS[:, 0], PAIRS[:, 1]

# published stochastic planner tables (SI Tables 7-10 of McKee et al. 2023), rows = rounds 1..14
ENC_CC = np.array([[1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, 0], [1, .010], [1, .010],
                   [1, .011], [1, .028], [.991, .035], [.954, .073], [1, .108]])
ENC_CD = np.array([[.993, .048], [.973, .029], [.914, .145], [.791, .213], [.644, .318], [.594, .508],
                   [.463, .608], [.429, .745], [.366, .802], [.372, .753], [.361, .741], [.371, .774],
                   [.328, .706], [.408, .722]])
ENC_DD = np.tile([0.0, 1.0], (14, 1))
NEUTRAL = np.array([[.891, .119], [.841, .054], [.656, .084], [.642, .102], [.608, .117], [.549, .204],
                    [.545, .215], [.538, .224], [.520, .239], [.504, .213], [.532, .215], [.518, .237],
                    [.529, .232], [.522, .317]])
P_RANDOM = 0.30
COND_CLEAN = {'Max. connectivity': 'Max connectivity'}


def design_propensity(cond, A_t, a_t, t):
    """Probability that each pair receives a recommendation after round t (0-based), or None."""
    if cond == 'Random rec.':
        return np.full((N, N), P_RANDOM)
    if cond in ('Encourag. planner', 'Neutral planner'):
        if t >= 14:
            return np.zeros((N, N))
        if cond == 'Neutral planner':
            padd, pdel = NEUTRAL[t]
            return np.where(A_t, pdel, padd)
        s = a_t[:, None] + a_t[None, :]
        padd = np.where(s == 2, ENC_CC[t, 0], np.where(s == 1, ENC_CD[t, 0], ENC_DD[t, 0]))
        pdel = np.where(s == 2, ENC_CC[t, 1], np.where(s == 1, ENC_CD[t, 1], ENC_DD[t, 1]))
        return np.where(A_t, pdel, padd)
    return None


def load_osf(d):
    E = pd.concat([pd.read_csv(f"{d}/{k}_graph_struct_data.csv") for k in ('baseline', 'evaluation', 'validation')],
                  ignore_index=True)
    Nd = pd.concat([pd.read_csv(f"{d}/{k}_cooperation_data.csv") for k in ('baseline', 'evaluation', 'validation')],
                   ignore_index=True)
    E['Condition'] = E.Condition.replace(COND_CLEAN)
    Nd['Condition'] = Nd.Condition.replace(COND_CLEAN)
    return E, Nd


def build_groups(E, Nd):
    groups = {}
    for gid, eg in E.groupby('Group'):
        cond = eg.Condition.mode().iloc[0]
        A = np.zeros((T, N, N), bool); R = np.zeros((T, N, N), np.int8); dec = -np.ones((T, N, N), np.int8)
        et = np.full((T, 120), '', object)
        for r in eg.itertuples(index=False):
            i, j = PI[r.Edge], PJ[r.Edge]
            A[r.Round, i, j] = A[r.Round, j, i] = bool(r.Prev_Status)
            R[r.Round, i, j] = R[r.Round, j, i] = r.Recommendation
            et[r.Round, r.Edge] = r.Edge_Type
            dp = getattr(r, 'Deciding_Player', np.nan)
            if r.Recommendation != 0 and not pd.isna(dp):
                dp = int(dp); o = j if dp == i else i
                dec[r.Round, dp, o] = 1; dec[r.Round, o, dp] = 0
        ng = Nd[Nd.Group == gid]
        a = np.full((T, N), np.nan); obs = np.zeros((T, N), bool); cap = np.full((T, N), np.nan)
        a[ng.Round.values, ng.Player.values] = ng.Cooperation.values
        # a participant decision exists only where Cooperation is recorded; rows with a missing
        # Cooperation value (evaluation/validation files) belong to dropped-out, bot-controlled nodes
        obs[ng.Round.values, ng.Player.values] = ng.Cooperation.notna().values
        cap[ng.Round.values, ng.Player.values] = ng.Capital.values
        # recover actions of nodes without participant records from edge types
        incons = 0
        for t in range(T):
            for _ in range(4):
                for e in range(120):
                    i, j, ty = PI[e], PJ[e], et[t, e]
                    if ty == 'C-C':
                        a[t, i] = 1 if np.isnan(a[t, i]) else a[t, i]; a[t, j] = 1 if np.isnan(a[t, j]) else a[t, j]
                    elif ty == 'D-D':
                        a[t, i] = 0 if np.isnan(a[t, i]) else a[t, i]; a[t, j] = 0 if np.isnan(a[t, j]) else a[t, j]
                    elif ty == 'C-D':
                        if np.isnan(a[t, i]) and not np.isnan(a[t, j]): a[t, i] = 1 - a[t, j]
                        if np.isnan(a[t, j]) and not np.isnan(a[t, i]): a[t, j] = 1 - a[t, i]
            for e in range(120):
                i, j = PI[e], PJ[e]
                s = a[t, i] + a[t, j]
                if not np.isnan(s):
                    incons += ({2: 'C-C', 1: 'C-D', 0: 'D-D'}[int(s)] != et[t, e])
        P = np.full((T, N, N), np.nan)
        for t in range(T - 1):
            p = design_propensity(cond, A[t], np.nan_to_num(a[t]), t)
            if p is not None:
                P[t] = p
        groups[gid] = dict(A=A, R=R, a=a, obs=obs, dec=dec, cap=cap, P=P, cond=cond, incons=incons)
    return groups


def build_panel(groups, c_cost=0.05, include_attrit=False):
    """One row per (group, focal player i, round t -> t+1) with both decisions made by a participant."""
    rows = []
    for gid, G in groups.items():
        A, R, a, obs, dec, P, cap = G['A'], G['R'], G['a'], G['obs'], G['dec'], G['P'], G['cap']
        for t in range(T - 1):
            At, At1, at = A[t], A[t + 1], a[t]
            Pt = P[t]
            for i in range(N):
                if not obs[t, i]:
                    continue
                if not obs[t + 1, i] and not include_attrit:
                    continue
                nb = At[i].copy(); nb[i] = False
                nn = ~At[i]; nn[i] = False
                c = at == 1; d = at == 0
                add = (R[t, i] == 1) & nn; dele = (R[t, i] == -1) & nb
                selfdec = dec[t, i] == 1; othdec = dec[t, i] == 0
                row = dict(group=gid, cond=G['cond'], t=t, i=i, y=a[t + 1, i] if obs[t + 1, i] else np.nan, s=at[i],
                           attrit=not obs[t + 1, i],
                           yprev=a[t - 1, i] if t > 0 else np.nan, a0=a[0, i], cap=cap[t, i],
                           deg=nb.sum(), nC=(nb & c).sum(), nD=(nb & d).sum(),
                           eaC=(nn & c).sum(), eaD=(nn & d).sum(),
                           ZaC=(add & c).sum(), ZaD=(add & d).sum(), ZdC=(dele & c).sum(), ZdD=(dele & d).sum(),
                           GC=(nn & c & At1[i]).sum(), GD=(nn & d & At1[i]).sum(),
                           LC=(nb & c & ~At1[i]).sum(), LD=(nb & d & ~At1[i]).sum())
                for nm, msk in (('aC', nn & c), ('aD', nn & d), ('dC', nb & c), ('dD', nb & d)):
                    base = add if nm[0] == 'a' else dele
                    row['Zs' + nm] = (base & msk & selfdec).sum()
                    row['Zo' + nm] = (base & msk & othdec).sum()
                    row['mu' + nm] = np.nan if np.isnan(Pt[0, 0]) else Pt[i][msk].sum()
                row['design'] = not np.isnan(Pt[0, 0])
                row['dec_known'] = bool((dec[t, i] >= 0).any() or (R[t, i] == 0).all())
                rows.append(row)
    df = pd.DataFrame(rows)
    df['ddeg'] = df.GC + df.GD - df.LC - df.LD
    df['dnC'] = df.GC - df.LC
    df['deg1'] = df.deg + df.ddeg
    df['nC1'] = df.nC + df.dnC
    df['frac1'] = np.where(df.deg1 > 0, df.nC1 / df.deg1.clip(lower=1), 0.0)   # convention n/k := 0 at k = 0
    df['cap_bind'] = c_cost * df.deg1 > df.cap
    for nm in ('aC', 'aD', 'dC', 'dD'):
        df['Zt' + nm] = df['Z' + nm] - df['mu' + nm]          # recentred instrument
    return df


def empirical_propensity(groups, conds=('Random rec.', 'Encourag. planner', 'Neutral planner')):
    """Replace table propensities by pooled cell frequencies: cond x pair type x tie status x round
    (random rec.: one cell per round is not needed; a single pooled rate is used)."""
    iu = np.triu_indices(N, 1)
    acc = {}
    for G in groups.values():
        if G['cond'] not in conds: continue
        for t in range(T - 1):
            ty = (G['a'][t][:, None] + G['a'][t][None, :])[iu].astype(int)
            st = G['A'][t][iu].astype(int)
            ch = (G['R'][t][iu] != 0).astype(int)
            for k in range(len(ch)):
                key = (G['cond'], 0 if G['cond'] == 'Random rec.' else ty[k], st[k] if G['cond'] != 'Random rec.' else 0,
                       t if G['cond'] != 'Random rec.' else 0)
                s = acc.setdefault(key, [0, 0]); s[0] += ch[k]; s[1] += 1
    rate = {k: v[0] / v[1] for k, v in acc.items()}
    for G in groups.values():
        if G['cond'] not in conds: continue
        for t in range(T - 1):
            ty = (G['a'][t][:, None] + G['a'][t][None, :]).astype(int)
            P = np.zeros((N, N))
            for x in range(N):
                for y in range(N):
                    if x == y: continue
                    key = (G['cond'], 0 if G['cond'] == 'Random rec.' else ty[x, y], int(G['A'][t][x, y]) if G['cond'] != 'Random rec.' else 0,
                           t if G['cond'] != 'Random rec.' else 0)
                    P[x, y] = rate[key]
            G['P'][t] = P
    return rate


# ---------------------------------------------------------------- estimators
def _demean_fe(M, codes):
    """Within-transform columns of M by (possibly several) categorical code arrays via alternating projections."""
    M = M.astype(float).copy()
    for _ in range(50 if len(codes) > 1 else 1):
        old = M.copy()
        for c in codes:
            sums = np.zeros((c.max() + 1, M.shape[1])); np.add.at(sums, c, M)
            cnt = np.bincount(c, minlength=c.max() + 1)[:, None]
            M -= (sums / np.maximum(cnt, 1))[c]
        if len(codes) == 1 or np.abs(M - old).max() < 1e-10: break
    return M


def residualize(M, W, rtol=None):
    """Residualize the columns of M on the column space of W using a rank-revealing SVD.
    Only singular directions above rtol * s_max are projected out, so redundant or all-zero
    control columns (for example those absorbed by the fixed effects) leave the result unchanged.
    Returns (residuals, numerical rank of W)."""
    if W is None or W.shape[1] == 0:
        return M, 0
    U, sv, _ = np.linalg.svd(W, full_matrices=False)
    if sv.size == 0 or sv[0] == 0:
        return M, 0
    tol = (max(W.shape) * np.finfo(float).eps) if rtol is None else rtol
    r = int(np.sum(sv > tol * sv[0]))
    Q = U[:, :r]
    return M - Q @ (Q.T @ M), r


def _cluster_meat(cl, G, A):
    S = np.zeros((G, A.shape[1])); np.add.at(S, cl, A)
    return S


def tsls(y, X, Z, W, fe_codes, clusters):
    """2SLS of y on endogenous X with instruments Z, exogenous controls W and absorbed fixed effects.
    Returns coefficients, cluster-robust (CR1) covariance, per-regressor first-stage statistics
    (marginal cluster-robust F and Sanderson-Windmeijer conditional F), the two-step efficient-GMM
    Hansen J statistic (cluster-robust; NaN when the number of clusters does not exceed the number
    of instruments) and the numerical rank of the residualized control matrix."""
    Mall = np.column_stack([y, X, Z, W]) if W is not None and W.shape[1] else np.column_stack([y, X, Z])
    Mt = _demean_fe(Mall, fe_codes) if fe_codes else Mall - Mall.mean(0)
    k, l = X.shape[1], Z.shape[1]
    core = Mt[:, :1 + k + l]
    rankW = 0
    if W is not None and W.shape[1]:
        core, rankW = residualize(core, Mt[:, 1 + k + l:])
    yt, Xt, Zt = core[:, 0], core[:, 1:1 + k], core[:, 1 + k:1 + k + l]
    ZZi = np.linalg.pinv(Zt.T @ Zt)
    Xh = Zt @ (ZZi @ (Zt.T @ Xt))
    XhXi = np.linalg.pinv(Xh.T @ Xt)
    b = XhXi @ (Xh.T @ yt)
    u = yt - Xt @ b
    cl = pd.factorize(clusters)[0]; G = cl.max() + 1; n = len(y)
    dof = G / (G - 1) * (n - 1) / max(n - k - rankW, 1)
    S = _cluster_meat(cl, G, Xh * u[:, None])
    V = dof * XhXi @ (S.T @ S) @ XhXi.T
    Fs, Fsw = [], []
    for m in range(k):
        # marginal first stage: X_m on all instruments
        g = ZZi @ (Zt.T @ Xt[:, m]); e = Xt[:, m] - Zt @ g
        Sg = _cluster_meat(cl, G, Zt * e[:, None])
        Vg = ZZi @ (Sg.T @ Sg) @ ZZi * dof
        Fs.append(float(g @ np.linalg.pinv(Vg) @ g / l))
        # Sanderson-Windmeijer conditional first stage: X_m net of the instrumented other regressors
        if k > 1:
            oth = [q for q in range(k) if q != m]
            Xo, Xho = Xt[:, oth], Xh[:, oth]
            d = np.linalg.pinv(Xho.T @ Xo) @ (Xho.T @ Xt[:, m])
            em = Xt[:, m] - Xo @ d
            g2 = ZZi @ (Zt.T @ em); e2 = em - Zt @ g2
            Sg2 = _cluster_meat(cl, G, Zt * e2[:, None])
            Vg2 = ZZi @ (Sg2.T @ Sg2) @ ZZi * dof
            Fsw.append(float(g2 @ np.linalg.pinv(Vg2) @ g2 / (l - k + 1)))
        else:
            Fsw.append(Fs[-1])
    J = np.nan; Jp = np.nan
    if l > k and G > l:
        Su = _cluster_meat(cl, G, Zt * u[:, None]); Om = Su.T @ Su
        Omi = np.linalg.pinv(Om)
        ZX, Zy = Zt.T @ Xt, Zt.T @ yt
        b2 = np.linalg.pinv(ZX.T @ Omi @ ZX) @ (ZX.T @ Omi @ Zy)
        gbar = Zt.T @ (yt - Xt @ b2)
        J = float(gbar @ Omi @ gbar)
        from scipy.stats import chi2
        Jp = float(chi2.sf(J, l - k))
    return dict(b=b, V=V, F=Fs, F_sw=Fsw, J=J, Jp=Jp, rankW=rankW, nW=0 if W is None else W.shape[1])


def ols_fe(y, X, fe_codes, clusters):
    Mt = _demean_fe(np.column_stack([y, X]), fe_codes)
    yt, Xt = Mt[:, 0], Mt[:, 1:]
    XXi = np.linalg.pinv(Xt.T @ Xt); b = XXi @ Xt.T @ yt; u = yt - Xt @ b
    cl = pd.factorize(clusters)[0]; G = cl.max() + 1; n, k = Xt.shape
    S = np.zeros((G, k)); np.add.at(S, cl, Xt * u[:, None])
    V = G / (G - 1) * (n - 1) / max(n - k, 1) * XXi @ (S.T @ S) @ XXi
    return dict(b=b, V=V, resid=u)


def logit_fit(y, X, w=None, iters=100):
    """Unpenalised logit by Newton-Raphson with a tiny ridge for separation safety."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta))
        g = X.T @ (y - p) - 1e-6 * b
        H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g); b += step
        if np.abs(step).max() < 1e-9: break
    return b


def design_matrices(df, instr='pooled', endog='restricted'):
    """Build y, X (endogenous), Z (instruments), W (controls), fixed-effect codes, clusters.
    Everything is interacted with own last-round action s (C = 1, D = 0)."""
    s = df.s.values; sC, sD = s, 1 - s
    y = df.y.values.astype(float)
    if endog == 'restricted':
        en = [df.ddeg.values, df.dnC.values]; en_names = ['ddeg', 'dnC']
    else:
        en = [df.GC.values, df.GD.values, df.LC.values, df.LD.values]; en_names = ['GC', 'GD', 'LC', 'LD']
    X = np.column_stack([v * sd for sd in (sD, sC) for v in en])
    Xn = [f'{n}|{lab}' for lab in ('D', 'C') for n in en_names]
    if instr == 'pooled':
        zc = [df['Zt' + m].values for m in ('aC', 'aD', 'dC', 'dD')]
    elif instr == 'other':
        zc = [df['Zo' + m].values for m in ('aC', 'aD', 'dC', 'dD')]
    elif instr == 'self':
        zc = [df['Zs' + m].values for m in ('aC', 'aD', 'dC', 'dD')]
    elif instr == 'split':
        zc = [df[p + m].values for p in ('Zs', 'Zo') for m in ('aC', 'aD', 'dC', 'dD')]
    Z = np.column_stack([v * sd for sd in (sD, sC) for v in zc])
    yp = np.nan_to_num(df.yprev.values, nan=0.0); ypm = df.yprev.isna().values.astype(float)
    base = [df.deg.values, df.nC.values, df.muaC.values, df.muaD.values, df.mudC.values, df.mudD.values,
            yp, ypm, df.a0.values]
    W = np.column_stack([sC] + [v * sd for sd in (sD, sC) for v in base])
    fe = [pd.factorize(df.group)[0], pd.factorize(df.t.astype(str) + '_' + df.s.astype(str))[0]]
    return y, X, Z, W, fe, df.group.values, Xn


def comp_effect(b, names, lab):
    """Composition effect for last-round action lab: effect of a cooperating rather than a defecting neighbour."""
    if f'dnC|{lab}' in names:
        return b[names.index(f'dnC|{lab}')]
    g = lambda n: b[names.index(f'{n}|{lab}')]
    return 0.5 * ((g('GC') - g('GD')) + (g('LD') - g('LC')))


def kappa_from(b, names):
    bD, bC = comp_effect(b, names, 'D'), comp_effect(b, names, 'C')
    return bD / bC if bC != 0 else np.nan


def cf_logit(df, instr='pooled', endog='restricted'):
    """Control-function logit: first-stage residuals of each endogenous regressor enter the outcome logit."""
    y, X, Z, W, fe, cl, Xn = design_matrices(df, instr, endog)
    # first stage with the same fixed effects via dummies
    D = np.column_stack([np.eye(fe[0].max() + 1)[fe[0]][:, 1:], np.eye(fe[1].max() + 1)[fe[1]]])
    F = np.column_stack([Z, W, D])
    coef, *_ = np.linalg.lstsq(F, X, rcond=None)
    V = X - F @ coef
    Xl = np.column_stack([X, V, W, D])
    b = logit_fit(y, Xl)
    return dict(b=b[:X.shape[1]], names=Xn, kappa=kappa_from(b[:X.shape[1]], Xn))


def naive_logit(df, endog='restricted'):
    y, X, Z, W, fe, cl, Xn = design_matrices(df, 'pooled', endog)
    D = np.column_stack([np.eye(fe[0].max() + 1)[fe[0]][:, 1:], np.eye(fe[1].max() + 1)[fe[1]]])
    b = logit_fit(y, np.column_stack([X, W, D]))
    return dict(b=b[:X.shape[1]], names=Xn, kappa=kappa_from(b[:X.shape[1]], Xn))


def run_tsls(df, instr='pooled', endog='restricted'):
    y, X, Z, W, fe, cl, Xn = design_matrices(df, instr, endog)
    r = tsls(y, X, Z, W, fe, cl)
    r['names'] = Xn; r['kappa'] = kappa_from(r['b'], Xn)
    return r


def run_ols(df, endog='restricted'):
    y, X, Z, W, fe, cl, Xn = design_matrices(df, 'pooled', endog)
    r = ols_fe(y, np.column_stack([X, W]), fe, cl)
    k = X.shape[1]
    return dict(b=r['b'][:k], V=r['V'][:k, :k], names=Xn, kappa=kappa_from(r['b'][:k], Xn))
