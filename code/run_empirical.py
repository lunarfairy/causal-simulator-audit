"""Empirical analyses of the McKee et al. (2023) OSF data.
Usage: python3 run_empirical.py OSF_DIR NPROC [quick]
Writes empirical_results.json, panel.csv, obs_masks.pkl and several audit tables."""
import sys, json, copy, time, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy import stats, optimize
import kappa_pipeline as kp
import crt

OSF = sys.argv[1] if len(sys.argv) > 1 else 'osf'
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 8
QUICK = len(sys.argv) > 3 and sys.argv[3] == 'quick'
B_MAIN, B_SUB, B_CRT, B_SEQ = (8, 8, 20, 10) if QUICK else (1999, 999, 2000, 2000)
OUT = {}
t0 = time.time()
IU = np.triu_indices(16, 1)

E, Nd = kp.load_osf(OSF)
groups = kp.build_groups(E, Nd)
groups_tab = copy.deepcopy(groups)          # published-table propensities
rate = kp.empirical_propensity(groups)      # empirical cell propensities (primary)
panel = kp.build_panel(groups)
panel_tab = kp.build_panel(groups_tab)
OUT['n_edge_type_inconsistencies'] = int(sum(g['incons'] for g in groups.values()))
OUT['n_dropout_node_rounds'] = int(sum((~g['obs']).sum() for g in groups.values()))
masks = {}
for G in groups.values():
    masks.setdefault(G['cond'], []).append(G['obs'].copy())
pickle.dump(masks, open('obs_masks.pkl', 'wb'))

flag = []
for r in panel[['group', 't', 'i']].itertuples(index=False):
    G = groups[r.group]
    nb = G['A'][r.t][r.i] | G['A'][r.t + 1][r.i]
    flag.append(bool((nb & ~G['obs'][r.t]).any() or (nb & ~G['obs'][r.t + 1]).any()))
panel['drop_exposed'] = flag; panel_tab['drop_exposed'] = flag
panel.to_csv('panel.csv', index=False)

# ------------------------------------------------------------------ audit, descriptives, uptake
aud = []
for cond in sorted(set(G['cond'] for G in groups.values())):
    gs = [G for G in groups.values() if G['cond'] == cond]
    pc = panel[panel.cond == cond]
    drop = sum(int((~G['obs']).any(0).sum()) for G in gs)
    aud.append(dict(cond=cond, groups=len(gs), dropouts=drop, dropout_node_rounds=int(sum((~G['obs']).sum() for G in gs)),
                    in_panel=int(pc[['group', 'i']].drop_duplicates().shape[0]), transitions=len(pc),
                    edge_incons=int(sum(G['incons'] for G in gs))))
OUT['audit'] = aud
ids = Nd.groupby('Condition').apply(lambda x: x[['Group', 'Player']].drop_duplicates().shape[0]).to_dict()
OUT['identifiers_by_condition'] = {k: int(v) for k, v in ids.items()}
bg = E[(E.Condition == 'Random rec.') & E.Deciding_Player.notna() & (E.Recommendation != 0)]
acc = bg.groupby(['Recommendation', 'Deciding_Player_Coop', 'Referent_Player_Coop']).Accepted.agg(['mean', 'size']).reset_index()
acc.to_csv('acceptance_random_rec.csv', index=False)
OUT['n_decided_random'] = int(len(bg))
OUT['decider_is_lower_index_share'] = float((bg.Deciding_Player == bg.Edge.map(lambda e: kp.PI[e])).mean())
OUT['random_rec_rate'] = float(rate[('Random rec.', 0, 0, 0)])
fin = Nd[Nd.Round == 14].groupby(['Condition', 'Group']).Cooperation.mean()
hum = []
rng = np.random.default_rng(3)
for cond, x in fin.groupby(level=0):
    v = x.values; bs = [rng.choice(v, len(v)).mean() for _ in range(4000)]
    tq = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    hum.append(dict(cond=cond, mean=float(v.mean()), sd=float(v.std(ddof=1)), n_groups=len(v),
                    boot_lo=float(np.percentile(bs, 2.5)), boot_hi=float(np.percentile(bs, 97.5)),
                    t_lo=float(v.mean() - tq), t_hi=float(v.mean() + tq)))
OUT['human_final'] = hum

# ------------------------------------------------------------------ assignment-law diagnostics
cnt = []; nodec = []; grp = []
for g, G in groups.items():
    if G['cond'] != 'Random rec.': continue
    xg = 0
    for t in range(14):
        R = G['R'][t] != 0
        cnt.append(int(R[IU].sum())); nodec += R.sum(1).tolist(); xg += int(R[IU].sum())
    grp.append(xg)
cnt = np.array(cnt); p = cnt.mean() / 120
disp = float(((cnt - cnt.mean()) ** 2).sum() / (120 * p * (1 - p)))
nodec = np.array(nodec); pn = nodec.mean() / 15
grp = np.array(grp); ct = np.c_[grp, 14 * 120 - grp]
OUT['random_assignment'] = dict(n_group_rounds=len(cnt), mean_count=float(cnt.mean()), var_count=float(cnt.var(ddof=1)),
                                binom_var=float(120 * p * (1 - p)), min=int(cnt.min()), max=int(cnt.max()),
                                dispersion_chi2=disp, dispersion_df=len(cnt) - 1, dispersion_p=float(stats.chi2.sf(disp, len(cnt) - 1)),
                                node_var=float(nodec.var(ddof=1)), node_binom_var=float(15 * pn * (1 - pn)),
                                group_homog_chi2=float(stats.chi2_contingency(ct)[0]), group_homog_p=float(stats.chi2_contingency(ct)[1]))
rows = []
for g, G in groups.items():
    if G['cond'] != 'Encourag. planner': continue
    for t in range(14):
        a = G['a'][t]; s_ = (a[:, None] + a[None, :])[IU]; st = G['A'][t][IU]; r_ = (G['R'][t][IU] != 0)
        for k in range(120):
            rows.append((g, t, s_[k], int(st[k]), int(r_[k])))
dd = pd.DataFrame(rows, columns=['g', 't', 's', 'st', 'r']).dropna(); dd['s'] = dd.s.astype(int)
cells = dd.groupby(['t', 's', 'st']).r.agg(['mean', 'size']).reset_index()
cells['table'] = [({2: kp.ENC_CC, 1: kp.ENC_CD, 0: kp.ENC_DD}[s_][t][1 if st else 0]) for t, s_, st in zip(cells.t, cells.s, cells.st)]
cells.to_csv('encouragement_cells.csv', index=False)
chi = 0; df_ = 0
for key, c in dd.groupby(['t', 's', 'st']):
    tab = pd.crosstab(c.g, c.r)
    if tab.shape[1] < 2 or tab.shape[0] < 2: continue
    ex = tab.sum(1).values[:, None] * tab.sum(0).values[None, :] / tab.values.sum()
    chi += ((tab.values - ex) ** 2 / np.where(ex > 0, ex, 1)).sum(); df_ += tab.shape[0] - 1
agg = cells.assign(nr=cells['mean'] * cells['size'], nt=cells.table * cells['size']).groupby(['s', 'st'])[['nr', 'nt', 'size']].sum()
OUT['encouragement_assignment'] = dict(group_homog_chi2=float(chi), df=int(df_), p=float(stats.chi2.sf(chi, df_)),
                                       by_type=[dict(s=int(s_), st=int(st), observed=float(r.nr), table=float(r.nt), pairs=int(r['size']))
                                                for (s_, st), r in agg.iterrows()],
                                       wmad=float(np.average(np.abs(cells['mean'] - cells.table), weights=cells['size'])))


# ------------------------------------------------------------------ balance tests
def balance(cond, prop_groups, tmin=1, tmax=13):
    rows = []
    for gid, G in prop_groups.items():
        if G['cond'] != cond: continue
        for t in range(max(1, tmin), tmax + 1):
            deg = G['A'][t].sum(1)
            ch = (G['R'][t][IU] != 0).astype(float)
            pr = G['P'][t][IU]
            rows.append(pd.DataFrame(dict(group=gid, t=t, res=ch - pr, degsum=deg[IU[0]] + deg[IU[1]],
                                          degdiff=np.abs(deg[IU[0]] - deg[IU[1]]),
                                          prevC=G['a'][t - 1][IU[0]] + G['a'][t - 1][IU[1]],
                                          capsum=np.nan_to_num(G['cap'][t][IU[0]]) + np.nan_to_num(G['cap'][t][IU[1]]))))
    d = pd.concat(rows, ignore_index=True)
    X = d[['degsum', 'degdiff', 'prevC', 'capsum']].values
    r = kp.ols_fe(d.res.values, X, [pd.factorize(d.group.astype(str) + '_' + d.t.astype(str))[0]], d.group.values)
    W = float(r['b'] @ np.linalg.pinv(r['V']) @ r['b'])
    return dict(n_pairs=len(d), wald=W, p=float(stats.chi2.sf(W, 4)), coef=r['b'].tolist(), se=np.sqrt(np.diag(r['V'])).tolist())


OUT['balance_empirical_prop'] = {c: balance(c, groups) for c in ('Random rec.', 'Encourag. planner', 'Neutral planner')}
OUT['balance_table_prop'] = {c: balance(c, groups_tab) for c in ('Encourag. planner', 'Neutral planner')}
OUT['balance_by_period'] = {c: dict(early=balance(c, groups, 1, 6), late=balance(c, groups, 7, 13))
                            for c in ('Random rec.', 'Encourag. planner', 'Neutral planner')}

SAMPLES = {'random': ['Random rec.'], 'encouragement': ['Encourag. planner'], 'rand_enc': ['Random rec.', 'Encourag. planner'],
           'design3': ['Random rec.', 'Encourag. planner', 'Neutral planner'], 'neutral': ['Neutral planner']}


def sub(df, key):
    return df[df.cond.isin(SAMPLES[key])].reset_index(drop=True)


# ------------------------------------------------------------------ estimation + cluster bootstrap
def resample(df, rng):
    parts = []
    for cond, dg in df.groupby('cond'):
        gids = dg.group.unique()
        for k, g in enumerate(rng.choice(gids, len(gids), replace=True)):
            x = dg[dg.group == g].copy(); x['group'] = f'{cond}_{k}'; parts.append(x)
    return pd.concat(parts, ignore_index=True)


def fit(df, est, instr='pooled', endog='restricted'):
    if est == 'tsls':
        return kp.run_tsls(df, instr, endog)
    if est == 'cf':
        return kp.cf_logit(df, instr, endog)
    if est == 'ols':
        return kp.run_ols(df, endog)
    return kp.naive_logit(df, endog)


def stat_vec(df, est, instr='pooled', endog='restricted'):
    r = fit(df, est, instr, endog)
    b = np.asarray(r['b'])
    cD, cC = kp.comp_effect(b, r['names'], 'D'), kp.comp_effect(b, r['names'], 'C')
    extra = []
    if endog == 'full':
        g = lambda n, l: b[r['names'].index(f'{n}|{l}')]
        extra = [g('GC', 'D') - g('GC', 'C')]
    else:
        extra = [b[r['names'].index('ddeg|D')] - b[r['names'].index('ddeg|C')]]
    return np.concatenate([b, [cD, cC, cD - cC, r['kappa']], extra])


def _boot_worker(args):
    fn, seeds = args
    out = []; fails = 0
    for s in seeds:
        try:
            out.append(fn(np.random.default_rng(s)))
        except Exception:
            fails += 1
    return out, fails


def boot(fn, B, seed):
    seeds = np.arange(B) + 100000 * seed
    chunks = [(fn, seeds[k::NPROC]) for k in range(NPROC)]
    if NPROC == 1:
        res = [_boot_worker(c) for c in chunks]
    else:
        with Pool(NPROC) as pool:
            res = pool.map(_boot_worker, chunks)
    return np.array([v for r, f in res for v in r]), int(sum(f for r, f in res))


class BootFn:
    def __init__(self, df, est, instr, endog):
        self.df, self.est, self.instr, self.endog = df, est, instr, endog

    def __call__(self, rng):
        return stat_vec(resample(self.df, rng), self.est, self.instr, self.endog)


def summarize(df, est, B, instr='pooled', endog='restricted', seed=0, label=''):
    point = stat_vec(df, est, instr, endog)
    bs, fails = boot(BootFn(df, est, instr, endog), B, seed)
    r = fit(df, est, instr, endog)
    names = r['names'] + ['comp|D', 'comp|C', 'comp_diff', 'kappa_ratio', 'gcD_minus_gcC' if endog == 'full' else 'degD_minus_degC']
    extra = {}
    if est == 'tsls':
        extra = dict(F=r['F'], F_sw=r['F_sw'], J=r['J'], Jp=r['Jp'], rankW=r['rankW'], nW=r['nW'],
                     cr1_se=np.sqrt(np.diag(r['V'])).tolist())
    return dict(label=label, est=est, instr=instr, endog=endog, n=len(df), n_groups=int(df.group.nunique()),
                n_participants=int(df[['group', 'i']].drop_duplicates().shape[0]),
                B_planned=B, B=len(bs), boot_failures=fails, names=names, point=point.tolist(),
                boot_se=np.nanstd(bs, 0).tolist(),
                ci_lo=np.nanpercentile(bs, 2.5, 0).tolist(), ci_hi=np.nanpercentile(bs, 97.5, 0).tolist(),
                p_compD_le0=float(np.mean(bs[:, -5] <= 0)), p_diff_ge0=float(np.mean(bs[:, -3] >= 0)),
                p_diff_two=float(2 * min(np.mean(bs[:, -3] >= 0), np.mean(bs[:, -3] <= 0))), **extra)


def subset_ar(df, target='GC|D', grid=np.linspace(-0.30, 0.30, 601), endog='full', instr='pooled'):
    """Centered cluster-robust subset Anderson-Rubin (CUE-AR) confidence set for one coefficient
    of the just-identified unrestricted model: for each b0 the centered CR1 cluster-robust AR
    quadratic form is minimized over the remaining k - 1 endogenous coefficients using BFGS with
    exact analytic gradients (initialized from two-step GMM, 2SLS, homoskedastic LIML and
    unrestricted 2SLS) and compared with chi2(l - k + 1). Robust to weak identification and
    group clustering (Guggenberger et al. 2012, 2019; Andrews, Stock & Sun 2019)."""
    y, X, Z, W, fe, cl, Xn = kp.design_matrices(df, instr, endog)
    j = Xn.index(target); oth = [q for q in range(X.shape[1]) if q != j]
    Mt = kp._demean_fe(np.column_stack([y, X, Z, W]), fe)
    k, l = X.shape[1], Z.shape[1]
    core, _ = kp.residualize(Mt[:, :1 + k + l], Mt[:, 1 + k + l:])
    yt, Xt, Zt = core[:, 0], core[:, 1:1 + k], core[:, 1 + k:]
    clc = pd.factorize(cl)[0]; G = clc.max() + 1; scale = G / (G - 1)
    ZZi = np.linalg.pinv(Zt.T @ Zt)
    b_full = np.asarray(kp.tsls(y, X, Z, W, fe, cl)['b'])
    Zg_y = np.zeros((G, l)); Zg_X = np.zeros((G, l, k))
    for g_id in range(G):
        idx = (clc == g_id); Zg = Zt[idx]
        Zg_y[g_id] = Zg.T @ yt[idx]; Zg_X[g_id] = Zg.T @ Xt[idx]
    Zg_Xo = Zg_X[:, :, oth]; Z_Xo = Zg_Xo.sum(0)
    Z_Xo_c = Zg_Xo - Z_Xo[None, :, :] / G
    Y_all = np.column_stack([yt, Xt]); PZ_Y = Zt @ (ZZi @ (Zt.T @ Y_all))
    A_all = Y_all.T @ PZ_Y; B_all = Y_all.T @ (Y_all - PZ_Y)
    T_sel = np.zeros((1 + k, k)); T_sel[0, 0] = 1.0
    for q_idx, q in enumerate(oth):
        T_sel[1 + q, 1 + q_idx] = 1.0
    Z_Xo_ZZi = Z_Xo.T @ ZZi; Z_Xo_ZZi_Xo = Z_Xo_ZZi @ Z_Xo
    crit = stats.chi2.ppf(0.95, l - k + 1)
    acc = []
    for b0 in grid:
        Sg_e = Zg_y - Zg_X[:, :, j] * b0; Z_e = Sg_e.sum(0)
        g_tsls = np.linalg.pinv(Z_Xo_ZZi_Xo) @ (Z_Xo_ZZi @ Z_e)
        Sg_u0 = Sg_e - np.einsum('glq,q->gl', Zg_Xo, g_tsls)
        Sg_c0 = Sg_u0 - Sg_u0.mean(0, keepdims=True)
        Omi0 = np.linalg.pinv((Sg_c0.T @ Sg_c0) * scale)
        g_2step = np.linalg.pinv(Z_Xo.T @ Omi0 @ Z_Xo) @ (Z_Xo.T @ Omi0 @ Z_e)
        T_sel[1 + j, 0] = -b0
        L = np.linalg.cholesky(T_sel.T @ B_all @ T_sel); Li = np.linalg.inv(L)
        _, evecs = np.linalg.eigh(Li @ (T_sel.T @ A_all @ T_sel) @ Li.T)
        v0 = Li.T @ evecs[:, 0]
        g_liml = -v0[1:] / v0[0] if abs(v0[0]) > 1e-12 else b_full[oth]

        def cue_obj_grad(g):
            Sg = Sg_e - np.einsum('glq,q->gl', Zg_Xo, g)
            gsum = Sg.sum(0); Sg_c = Sg - gsum / G
            Om = (Sg_c.T @ Sg_c) * scale
            try:
                r = np.linalg.solve(Om, gsum)
            except np.linalg.LinAlgError:
                r = np.linalg.pinv(Om) @ gsum
            val = float(gsum @ r)
            Sr = Sg_c @ r
            dSr = np.einsum('glq,l->gq', Z_Xo_c, r)
            return val, -2.0 * (Z_Xo.T @ r) + 2.0 * scale * (Sr @ dSr)

        best_val = np.inf; best_g = g_2step
        for g0 in (g_2step, g_tsls, g_liml, b_full[oth]):
            v0_, _ = cue_obj_grad(g0)
            if v0_ < best_val:
                best_val = v0_; best_g = g0
        res = optimize.minimize(cue_obj_grad, best_g, jac=True, method='BFGS',
                                options={'gtol': 1e-8, 'maxiter': 100})
        stat = float(min(best_val, res.fun))
        acc.append(stat <= crit)
    acc = np.array(acc)
    return dict(target=target, method='centered_cue_ar',
                lo=float(grid[acc].min()) if acc.any() else np.nan,
                hi=float(grid[acc].max()) if acc.any() else np.nan,
                connected=bool(acc.any() and np.all(acc[np.argmax(acc):len(acc) - np.argmax(acc[::-1])])),
                grid_lo=float(grid[0]), grid_hi=float(grid[-1]))


MAIN = []
for key in ('random', 'rand_enc', 'design3', 'neutral', 'encouragement'):
    df = sub(panel, key)
    for est in ('ols', 'tsls', 'nlogit', 'cf'):
        B = B_MAIN if key in ('random', 'rand_enc') else B_SUB
        MAIN.append(summarize(df, est, B, label=key))
    MAIN.append(summarize(df, 'tsls', B_MAIN if key in ('random', 'rand_enc') else B_SUB, endog='full', label=key))
    print(key, 'done', round(time.time() - t0), flush=True)
dfr = sub(panel, 'random')
for instr in ('other', 'self', 'split'):
    MAIN.append(summarize(dfr, 'tsls', B_SUB, instr=instr, label='random'))
    MAIN.append(summarize(dfr, 'cf', B_SUB, instr=instr, label='random'))
OUT['main'] = MAIN

# subset-AR intervals for every unrestricted coefficient (primary and random-only)
OUT['subset_ar'] = {key: [subset_ar(sub(panel, key), t) for t in ('GC|D', 'GD|D', 'LC|D', 'LD|D', 'GC|C', 'GD|C', 'LC|C', 'LD|C')]
                    for key in ('rand_enc', 'random')}


# instruments without the add-C counts (aD, dC, dD only)
def tsls_noaC(df):
    y, X, Z, W, fe, cl, Xn = kp.design_matrices(df)
    keep = [1, 2, 3, 5, 6, 7]
    return kp.tsls(y, X, Z[:, keep], W, fe, cl), Xn


r_, Xn_ = tsls_noaC(sub(panel, 'rand_enc'))


class NoACFn:
    def __init__(self, df): self.df = df

    def __call__(self, rng):
        r, _ = tsls_noaC(resample(self.df, rng)); return np.asarray(r['b'])


bs, fl = boot(NoACFn(sub(panel, 'rand_enc')), B_SUB, 77)
OUT['no_aC_instruments'] = dict(names=Xn_, point=np.asarray(r_['b']).tolist(), ci_lo=np.percentile(bs, 2.5, 0).tolist(),
                                ci_hi=np.percentile(bs, 97.5, 0).tolist(), F=r_['F'], F_sw=r_['F_sw'], Jp=r_['Jp'], B=len(bs))


# endpoint split: self- versus partner-decided composition effects on the same resamples (precision of the diagnostic)
class SplitFn:
    def __init__(self, df): self.df = df

    def __call__(self, rng):
        x = resample(self.df, rng)
        a = np.asarray(kp.run_tsls(x, 'self')['b']); b = np.asarray(kp.run_tsls(x, 'other')['b'])
        return np.array([a[1] - b[1], a[3] - b[3]])


bs, fl = boot(SplitFn(dfr), B_SUB, 78)
pa = np.asarray(kp.run_tsls(dfr, 'self')['b']); pb = np.asarray(kp.run_tsls(dfr, 'other')['b'])
OUT['endpoint_difference'] = dict(point=[float(pa[1] - pb[1]), float(pa[3] - pb[3])], se=bs.std(0).tolist(),
                                  ci_lo=np.percentile(bs, 2.5, 0).tolist(), ci_hi=np.percentile(bs, 97.5, 0).tolist(),
                                  mde80=(2.8 * bs.std(0)).tolist(), B=len(bs))
print('main done', round(time.time() - t0), flush=True)

# ------------------------------------------------------------------ robustness and heterogeneity
ROB = []
d3 = sub(panel, 'rand_enc')
ROB.append(summarize(d3[~d3.cap_bind].reset_index(drop=True), 'tsls', B_SUB, label='drop_capital_binding'))
ROB.append(summarize(d3[~d3.drop_exposed].reset_index(drop=True), 'tsls', B_SUB, label='drop_dropout_exposed'))
ROB.append(summarize(sub(panel_tab, 'rand_enc'), 'tsls', B_SUB, label='table_propensities'))
ROB.append(summarize(sub(panel, 'design3'), 'tsls', B_SUB, label='add_neutral_planner'))
ROB.append(summarize(d3[d3.t >= 1].reset_index(drop=True), 'tsls', B_SUB, label='drop_first_transition'))
OUT['robustness'] = ROB
HET = []
for lab, m in (('early_t0_6', d3.t <= 6), ('late_t7_13', d3.t >= 7), ('a0_coop', d3.a0 == 1), ('a0_defect', d3.a0 == 0),
               ('deg_le_median', d3.deg <= d3.deg.median()), ('deg_gt_median', d3.deg > d3.deg.median())):
    HET.append(summarize(d3[m].reset_index(drop=True), 'tsls', B_SUB, label=lab))
x3 = d3[d3.t >= 1].copy()
for lab, m in (('D_streak', (x3.s == 1) | (x3.yprev == 0)), ('D_fresh', (x3.s == 1) | (x3.yprev == 1))):
    HET.append(summarize(x3[m].reset_index(drop=True), 'tsls', B_SUB, label=lab))
OUT['heterogeneity'] = HET
nD = {lab: int(((x3.s == 0) & (x3.yprev == v)).sum()) for lab, v in (('D_streak', 0), ('D_fresh', 1))}
OUT['heterogeneity_counts'] = dict(last_D_transitions=nD, last_C_transitions=int((x3.s == 1).sum()),
                                   participants_D_streak=int(x3[(x3.s == 0) & (x3.yprev == 0)][['group', 'i']].drop_duplicates().shape[0]),
                                   participants_D_fresh=int(x3[(x3.s == 0) & (x3.yprev == 1)][['group', 'i']].drop_duplicates().shape[0]))


class StreakFn:
    """Direct repeat-versus-fresh contrast of the defector composition effect on the same group resample."""
    def __init__(self, df): self.df = df

    def __call__(self, rng):
        x = resample(self.df, rng)
        a = np.asarray(kp.run_tsls(x[(x.s == 1) | (x.yprev == 0)].reset_index(drop=True))['b'])
        b = np.asarray(kp.run_tsls(x[(x.s == 1) | (x.yprev == 1)].reset_index(drop=True))['b'])
        return np.array([a[1] - b[1], a[0] - b[0]])


bs, fl = boot(StreakFn(x3), B_SUB, 79)
OUT['streak_difference'] = dict(names=['comp_streak_minus_fresh', 'deg_streak_minus_fresh'], ci_lo=np.percentile(bs, 2.5, 0).tolist(),
                                ci_hi=np.percentile(bs, 97.5, 0).tolist(), p_two=[float(2 * min((bs[:, k] >= 0).mean(), (bs[:, k] <= 0).mean())) for k in range(2)], B=len(bs))
print('rob/het done', round(time.time() - t0), flush=True)

# ------------------------------------------------------------------ attrition: do recommendations predict leaving?
ar = []; amask = []; akey = []
for gid, G in groups.items():
    if G['cond'] not in ('Random rec.', 'Encourag. planner'): continue
    for t in range(13):
        for i in range(16):
            if not G['obs'][t, i]: continue
            At = G['A'][t]; nb = At[i].copy(); nb[i] = False; nn = ~At[i]; nn[i] = False
            c = G['a'][t] == 1; dd_ = G['a'][t] == 0; R = G['R'][t, i]; Pt = G['P'][t][i]
            mk = [nn & c, nn & dd_, nb & c, nb & dd_]
            z = [((R == 1) & mk[0]).sum() - Pt[mk[0]].sum(), ((R == 1) & mk[1]).sum() - Pt[mk[1]].sum(),
                 ((R == -1) & mk[2]).sum() - Pt[mk[2]].sum(), ((R == -1) & mk[3]).sum() - Pt[mk[3]].sum()]
            ar.append([gid, t, i, G['a'][t, i], int(G['obs'][t + 1, i]), nb.sum(), (nb & c).sum()] + z + [Pt[m_].sum() for m_ in mk])
            amask.append(mk); akey.append((gid, t))
ar = pd.DataFrame(ar, columns=['group', 't', 'i', 's', 'stay', 'deg', 'nC', 'zaC', 'zaD', 'zdC', 'zdD', 'm1', 'm2', 'm3', 'm4'])
amask = np.array(amask)
uk = sorted(set(akey)); posk = {k: n for n, k in enumerate(uk)}; akid = np.array([posk[k] for k in akey])
aP = np.stack([groups[g]['P'][t] for g, t in uk])
afe = [pd.factorize(ar.group)[0], pd.factorize(ar.t)[0]]


def att_stat(Zc):
    Xa = np.column_stack([Zc[:, m] * sd for sd in (1 - ar.s.values, ar.s.values) for m in range(4)] + [ar.deg.values, ar.nC.values, ar.s.values])
    r = kp.ols_fe(ar.stay.values.astype(float), Xa, afe, ar.group.values)
    b, V = r['b'][:8], r['V'][:8, :8]
    keep = np.diag(V) > 1e-14
    return float(b[keep] @ np.linalg.pinv(V[np.ix_(keep, keep)]) @ b[keep]), r


Wd, ra = att_stat(ar[['zaC', 'zaD', 'zdC', 'zdD']].values)
rng = np.random.default_rng(91); mu_a = ar[['m1', 'm2', 'm3', 'm4']].values; draws = []
for _ in range(B_CRT // 4):
    u = (rng.random((len(aP), len(IU[0]))) < aP[:, IU[0], IU[1]]).astype(float)
    Rm = np.zeros((len(aP), 16, 16)); Rm[:, IU[0], IU[1]] = u; Rm[:, IU[1], IU[0]] = u
    rec = Rm[akid, ar.i.values]
    draws.append(att_stat((amask * rec[:, None, :]).sum(2) - mu_a)[0])
draws = np.array(draws)
OUT['attrition'] = dict(n=len(ar), leave_rate=float(1 - ar.stay.mean()), n_leave=int((1 - ar.stay).sum()), coef=ra['b'][:8].tolist(),
                        se=np.sqrt(np.diag(ra['V'][:8, :8])).tolist(), wald=Wd, p_cluster_wald=float(stats.chi2.sf(Wd, 8)),
                        p_randomization=float((1 + np.sum(draws >= Wd)) / (len(draws) + 1)), B=len(draws))


def compute_attrition_bounds(pa_):
    """Worst-case Manski bounds over all 2^m individual binary imputations of missing next-round
    outcomes (holding the design fixed, exploiting exact 2SLS linearity in y and verified by direct
    endpoint refits), alongside the four uniform groupwise scenarios by own last-round action."""
    m_ = pa_.attrit.values; idx_att = np.flatnonzero(m_)
    bnd = []
    for yD in (0, 1):
        for yC in (0, 1):
            x = pa_.copy()
            x.loc[m_ & (x.s == 0), 'y'] = yD; x.loc[m_ & (x.s == 1), 'y'] = yC
            b_ = np.asarray(kp.run_tsls(x)['b'])
            bnd.append(dict(yD=yD, yC=yC, compD=float(b_[1]), compC=float(b_[3]), degD=float(b_[0]), degC=float(b_[2])))
    x0 = pa_.copy(); x0.loc[m_, 'y'] = 0.0
    b0 = np.asarray(kp.run_tsls(x0)['b'])
    W_att = np.zeros((4, len(idx_att)))
    for j, row_idx in enumerate(idx_att):
        xj = x0.copy(); xj.loc[row_idx, 'y'] = 1.0
        W_att[:, j] = np.asarray(kp.run_tsls(xj)['b']) - b0
    per_obs = {}
    targets = [('degD', W_att[0], lambda b: b[0], b0[0]),
               ('compD', W_att[1], lambda b: b[1], b0[1]),
               ('degC', W_att[2], lambda b: b[2], b0[2]),
               ('compC', W_att[3], lambda b: b[3], b0[3]),
               ('comp_diff', W_att[1] - W_att[3], lambda b: b[1] - b[3], b0[1] - b0[3])]
    for nm, w, fn, base_val in targets:
        v_min = (w < 0).astype(float); v_max = (w > 0).astype(float)
        xmin = x0.copy(); xmin.loc[idx_att, 'y'] = v_min
        xmax = x0.copy(); xmax.loc[idx_att, 'y'] = v_max
        lo_exact = float(fn(np.asarray(kp.run_tsls(xmin)['b'])))
        hi_exact = float(fn(np.asarray(kp.run_tsls(xmax)['b'])))
        lo_lin = float(base_val + w @ v_min); hi_lin = float(base_val + w @ v_max)
        per_obs[nm] = dict(lo=lo_exact, hi=hi_exact, n_pos=int((w > 0).sum()), n_neg=int((w < 0).sum()),
                           lin_check_err=float(max(abs(lo_exact - lo_lin), abs(hi_exact - hi_lin))))
    return dict(n_attrit=int(m_.sum()), n_attrit_D=int((m_ & (pa_.s == 0)).sum()),
                n_attrit_C=int((m_ & (pa_.s == 1)).sum()), cap_bind_attrit=int(pa_.loc[m_, 'cap_bind'].sum()),
                fits=bnd, per_obs_bounds=per_obs)


# worst-case bounds: individual-level Manski extrema + four uniform groupwise scenarios
pa_ = kp.build_panel(groups, include_attrit=True)
pa_ = pa_[pa_.cond.isin(['Random rec.', 'Encourag. planner'])].reset_index(drop=True)
OUT['attrition_bounds'] = compute_attrition_bounds(pa_)

# ------------------------------------------------------------------ placebo cluster-robust Wald
def reduced_form(df, yname, W_drop_yprev=False):
    s = df.s.values; sC, sD = s, 1 - s
    Z = np.column_stack([df[c].values * sd for sd in (sD, sC) for c in ('ZtaC', 'ZtaD', 'ZtdC', 'ZtdD')])
    y, X, _, W, fe, cl, _ = kp.design_matrices(df)
    if W_drop_yprev:
        W = W[:, [k for k in range(W.shape[1]) if k not in crt.LAG_DROP]]
    r = kp.ols_fe(df[yname].values.astype(float), np.column_stack([Z, W]), fe, cl)
    b, V = r['b'][:8], r['V'][:8, :8]
    Wd = float(b @ np.linalg.pinv(V) @ b)
    return dict(coef=b.tolist(), se=np.sqrt(np.diag(V)).tolist(), wald=Wd, p=float(stats.chi2.sf(Wd, 8)))


PLA = {}
for key in ('random', 'rand_enc', 'design3'):
    dk = sub(panel, key)
    PLA[key] = dict(itt=reduced_form(dk, 'y'), lag=reduced_form(dk[dk.t >= 1].reset_index(drop=True), 'yprev', W_drop_yprev=True))
OUT['placebo_cr1_wald'] = PLA

# ------------------------------------------------------------------ randomization tests
CRT_KEYS = ['random', 'rand_enc', 'design3']
TESTS = ['itt', 'lag', 'lead']
NCH = 10


def _joint_job(a):
    key, test, B, seed = a
    return key, test, crt.joint_crt(sub(panel, key), groups, test, B, seed)


def _seq_job(a):
    key, test, r_, B, seed = a
    q = crt.seq_round(sub(panel, key), groups, test, r_, B, seed)
    return key, test, q


jj = [(k, t, max(B_CRT // NCH, 2), 1000 + 17 * j + 101 * TESTS.index(t)) for k in CRT_KEYS for t in TESTS for j in range(NCH)]
sj = [(k, t, r_, max(B_SEQ // 4, 2), 3000 + 37 * r_ + 7 * c + 1013 * TESTS.index(t)) for k in CRT_KEYS for t in TESTS
      for r_ in crt.seq_rounds(sub(panel, k), t) for c in range(4)]
if NPROC > 1:
    with Pool(NPROC) as pool:
        jo = pool.map(_joint_job, jj, chunksize=1); so = pool.map(_seq_job, sj, chunksize=1)
else:
    jo = [_joint_job(a) for a in jj]; so = [_seq_job(a) for a in sj]
names11 = [f'{z}|{lab}' for lab in ('D', 'C') for z in ('aC', 'aD', 'dC', 'dD')] + ['contrast|D', 'contrast|C', 'wald']
CRT = {}
for key in CRT_KEYS:
    CRT[key] = {}
    for test in TESTS:
        obs = [o for k, t, (o, d) in jo if k == key and t == test][0]
        dr = np.vstack([d for k, t, (o, d) in jo if k == key and t == test])
        pv, m, sdv = crt.pvals(obs, dr)
        seq = crt.seq_combine([q for k, t, q in so if k == key and t == test])
        CRT[key][test] = dict(names=names11, obs=obs.tolist(), p_joint_redraw=pv.tolist(), holm8=crt.holm(pv[:8]).tolist(),
                              null_mean=m.tolist(), null_sd=sdv.tolist(), B=len(dr), sequential=seq,
                              seq_holm8=crt.holm(seq['p_coef']).tolist())
OUT['crt'] = CRT
print('crt done', round(time.time() - t0), flush=True)


# ------------------------------------------------------------------ observational logit (all conditions)
def obs_logit(df):
    s = df.s.values; sC, sD = s, 1 - s
    X = np.column_stack([v * sd for sd in (sD, sC) for v in (df.deg1.values, df.nC1.values, df.frac1.values)])
    yp = np.nan_to_num(df.yprev.values); ypm = df.yprev.isna().values.astype(float)
    W = np.column_stack([sC, yp * sD, yp * sC, ypm * sD, ypm * sC, df.a0.values * sD, df.a0.values * sC])
    fe = pd.factorize(df.group)[0]; ft = pd.factorize(df.t.astype(str) + df.s.astype(str))[0]
    D = np.column_stack([np.eye(fe.max() + 1)[fe][:, 1:], np.eye(ft.max() + 1)[ft]])
    b = kp.logit_fit(df.y.values.astype(float), np.column_stack([X, W, D]))
    return b[:6]


OUT['observational_logit_all_conditions'] = dict(names=['deg|D', 'nC|D', 'frac|D', 'deg|C', 'nC|C', 'frac|C'], b=obs_logit(panel).tolist())
json.dump(OUT, open('empirical_results.json', 'w'), indent=1, default=float)
print('ALL DONE', round(time.time() - t0), flush=True)
