"""Post-processing of the empirical and simulation outputs into the quantities reported in the paper.
Usage: python3 analyze.py RESULTS_DIR OSF_DIR   -> RESULTS_DIR/results.json and tables/*.csv"""
import sys, json, os
import numpy as np, pandas as pd

RD = sys.argv[1] if len(sys.argv) > 1 else '.'
OSF = sys.argv[2] if len(sys.argv) > 2 else 'osf'
os.makedirs(f'{RD}/tables', exist_ok=True)
EMP = json.load(open(f'{RD}/empirical_results.json'))
OUT = {}


def get_main(label, est='tsls', instr='pooled', endog='restricted', sec='main'):
    for r in EMP[sec]:
        if r['label'] == label and r['est'] == est and r['instr'] == instr and r['endog'] == endog:
            return r
    raise KeyError((label, est, instr, endog))


def val(r, name):
    k = r['names'].index(name)
    return r['point'][k], r['ci_lo'][k], r['ci_hi'][k]


prim = get_main('rand_enc'); rnd = get_main('random')
H = dict(compD=val(prim, 'dnC|D')[0], compC=val(prim, 'dnC|C')[0], degD=val(prim, 'ddeg|D')[0], degC=val(prim, 'ddeg|C')[0])
H['diff'] = H['compD'] - H['compC']
HR = dict(compD=val(rnd, 'dnC|D')[0], compC=val(rnd, 'dnC|C')[0], degD=val(rnd, 'ddeg|D')[0], degC=val(rnd, 'ddeg|C')[0])
panel = pd.read_csv(f'{RD}/panel.csv')
pr = panel[(panel.cond == 'Random rec.') & (panel.s == 0)]
lev = pr.y.mean()
rng = np.random.default_rng(1)
gs = pr.group.unique(); byg = {g: x.y.values for g, x in pr.groupby('group')}
levb = [np.concatenate([byg[g] for g in rng.choice(gs, len(gs))]).mean() for _ in range(4000)]
H['level'] = lev
OUT['human_moments'] = dict(primary=H, random=HR, level=lev, level_ci=[float(np.percentile(levb, 2.5)), float(np.percentile(levb, 97.5))])

# ------------------------------------------------------------------ single-moment inversion and joint tests
S = pd.read_csv(f'{RD}/sim_map.csv')
S['diff'] = S.tsls_compD - S.tsls_compC


def invert(df, col, h, fine=np.linspace(0, 1.5, 1501)):
    g = df.groupby('kappa')[col]; ks = np.array(sorted(df.kappa.unique()))
    med, lo, hi = g.median().values, g.quantile(.025).values, g.quantile(.975).values
    mi = np.interp(fine, ks, med)
    cross = np.flatnonzero(np.diff(np.sign(mi - h)) != 0)
    khat = float(fine[cross[0]]) if len(cross) else float(fine[np.argmin(np.abs(mi - h))])
    acc = fine[(h >= np.interp(fine, ks, lo)) & (h <= np.interp(fine, ks, hi))]
    x1 = df[np.isclose(df.kappa, 1.0)][col].dropna()
    p_low = float((x1 <= h).mean()); p_two = float(min(1.0, 2 * min((x1 <= h).mean(), (x1 >= h).mean())))
    return dict(khat=khat, lo=float(acc.min()) if len(acc) else np.nan, hi=float(acc.max()) if len(acc) else np.nan,
                p1_lower=p_low, p1_two=p_two, mc_se_p1=float(np.sqrt(p_low * (1 - p_low) / max(len(x1), 1))),
                monotone=bool(np.all(np.diff(med) >= -1e-3)) if col != 'tsls_degD' else None, reps=int(len(x1)))


def joint(df, cols, h):
    out = []
    for k, g in df.groupby('kappa'):
        X = g[cols].dropna().values; mu = X.mean(0); Si = np.linalg.pinv(np.cov(X.T))
        dh = (h - mu) @ Si @ (h - mu); ds = np.einsum('ij,jk,ik->i', X - mu, Si, X - mu)
        out.append(dict(kappa=float(k), D=float(dh), p=float((1 + (ds >= dh).sum()) / (len(ds) + 1)), reps=len(ds)))
    return out


INV = {}; JNT = {}
for (w, al), d0 in S.groupby(['world', 'align']):
    dp = d0[d0.design == 'rand_enc']; dr = d0[d0.design == 'random']
    key = f'{w}|{al}'
    INV[key] = dict(compD=invert(dp, 'tsls_compD', H['compD']), degD=invert(dp, 'tsls_degD', H['degD']),
                    diff=invert(dp, 'diff', H['diff']), compD_random=invert(dr, 'tsls_compD', HR['compD']),
                    level=invert(dr, 'coop_s0', lev), cf_kappa_median_at1=float(dp[np.isclose(dp.kappa, 1)].cf_kappa.median()))
    med = dp.groupby('kappa')[['tsls_compD', 'tsls_compC']].median()
    ratio = (med.tsls_compD / med.tsls_compC).values; ks = med.index.values
    hr = H['compD'] / H['compC']
    cr = np.flatnonzero(np.diff(np.sign(ratio - hr)) != 0)
    INV[key]['ratio_of_medians_khat'] = float(np.interp(hr, ratio[cr[0]:cr[0] + 2], ks[cr[0]:cr[0] + 2])) if len(cr) else None
    INV[key]['sim_compC_median_range'] = [float(med.tsls_compC.min()), float(med.tsls_compC.max())]
    JNT[key] = dict(two=joint(dp, ['tsls_compD', 'tsls_degD'], np.array([H['compD'], H['degD']])),
                    four=joint(dp, ['tsls_compD', 'tsls_compC', 'tsls_degD', 'tsls_degC'], np.array([H['compD'], H['compC'], H['degD'], H['degC']])))
OUT['inversion'] = INV; OUT['joint'] = JNT

# recovery table (2SLS mean vs feasible true AME)
rec = S[(S.design == 'rand_enc') & S.kappa.isin([0.2, 0.5, 1.0])].groupby(['world', 'align', 'kappa']).agg(
    est_D=('tsls_compD', 'mean'), sd_D=('tsls_compD', 'std'), true_D=('true_compD', 'mean'), est_C=('tsls_compC', 'mean'),
    true_C=('true_compC', 'mean'), est_gcD=('u_GC_D', 'mean'), true_gcD=('true_gcD', 'mean'), reps=('tsls_compD', 'size'),
    n_trans=('n', 'mean')).reset_index()
rec.to_csv(f'{RD}/tables/recovery.csv', index=False)
OUT['recovery'] = rec.to_dict('records')

# ------------------------------------------------------------------ 2-D (kappa, lambda)
G2 = pd.read_csv(f'{RD}/sim_grid2d.csv')
TWO = {}
for w, d0 in G2.groupby('world'):
    cells = []
    for (k, l), g in d0.groupby(['kappa', 'lam']):
        row = dict(kappa=float(k), lam=float(l), reps=len(g), med_compD=float(g.tsls_compD.median()), med_degD=float(g.tsls_degD.median()),
                   med_compC=float(g.tsls_compC.median()), med_degC=float(g.tsls_degC.median()))
        for nm, cols, h in (('p2', ['tsls_compD', 'tsls_degD'], [H['compD'], H['degD']]),
                            ('p4', ['tsls_compD', 'tsls_compC', 'tsls_degD', 'tsls_degC'], [H['compD'], H['compC'], H['degD'], H['degC']])):
            X = g[cols].dropna().values; mu = X.mean(0); Si = np.linalg.pinv(np.cov(X.T)); h = np.array(h)
            dh = (h - mu) @ Si @ (h - mu); ds = np.einsum('ij,jk,ik->i', X - mu, Si, X - mu)
            row[nm] = float((1 + (ds >= dh).sum()) / (len(ds) + 1)); row[nm.replace('p', 'D')] = float(dh)
        cells.append(row)
    c = pd.DataFrame(cells)
    TWO[w] = dict(cells=cells, accepted2=c[c.p2 >= 0.05][['kappa', 'lam']].values.tolist(),
                  best2=c.loc[c.p2.idxmax(), ['kappa', 'lam', 'p2']].tolist(), accepted4=c[c.p4 >= 0.05][['kappa', 'lam']].values.tolist(),
                  best4=c.loc[c.p4.idxmax(), ['kappa', 'lam', 'p4']].tolist(),
                  kappa1_lam1=c[(c.kappa == 1.0) & (c.lam == 1.0)][['p2', 'p4']].to_dict('records'))
    c.to_csv(f'{RD}/tables/grid2d_{w}.csv', index=False)
OUT['grid2d'] = TWO

# ------------------------------------------------------------------ coverage and null size
C = pd.read_csv(f'{RD}/sim_coverage.csv')
cv = []
for (d, k), g in C.groupby(['design', 'kappa']):
    row = dict(design=d, kappa=k, reps=len(g))
    for nm, est, tr in (('compD', 'tsls_compD', 'true_compD'), ('compC', 'tsls_compC', 'true_compC'), ('gcD', 'u_GC_D', 'true_gcD'), ('gcC', 'u_GC_C', 'true_gcC')):
        m = g[est].mean()
        row[f'cov_mean_{nm}'] = float(((g[f'lo_{nm}'] <= m) & (m <= g[f'hi_{nm}'])).mean())
        row[f'cov_true_{nm}'] = float(((g[f'lo_{nm}'] <= g[tr]) & (g[tr] <= g[f'hi_{nm}'])).mean())
        row[f'se_ratio_{nm}'] = float(g[f'bse_{nm}'].mean() / g[est].std())
        row[f'bias_{nm}'] = float((g[est] - g[tr]).mean())
    row['boot_fail'] = int(g.boot_fail.sum())
    cv.append(row)
cv = pd.DataFrame(cv); cv.to_csv(f'{RD}/tables/coverage.csv', index=False)
OUT['coverage'] = cv.to_dict('records')
NS = pd.read_csv(f'{RD}/sim_nullsize.csv')
ns = {}
for t in ('lag', 'lead'):
    ns[t] = dict(reps=len(NS), wald=float((NS[f'{t}_wald_p'] < .05).mean()), joint_crt=float((NS[f'{t}_joint_p'] < .05).mean()),
                 joint_crt_any_coef_bonf=float((NS[f'{t}_joint_pmin'] < .05 / 8).mean()),
                 seq_fisher=float((NS[f'{t}_fisher_p'] < .05).mean()), martingale=float((NS[f'{t}_mart_p'] < .05).mean()),
                 martingale_any_coef_bonf=float((NS[f'{t}_mart_pmin'] < .05 / 8).mean()))
OUT['null_size'] = ns

# ------------------------------------------------------------------ structural MLE
HF = pd.read_csv(f'{RD}/struct_fits_human.csv'); CK = pd.read_csv(f'{RD}/struct_checks.csv')
st = {}
for sub_, g in HF.groupby('subset'):
    p0 = g[g.b < 0].iloc[0].to_dict(); bs = g[g.b >= 0]
    st[sub_] = dict(point=p0, ci=[float(bs.kappa.quantile(.025)), float(bs.kappa.quantile(.975))] if len(bs) else None,
                    B=int(len(bs)), n_conv=int(bs.converged.sum()) if len(bs) else None)
OUT['struct_human'] = st
OUT['struct_checks'] = CK.to_dict('records')
ML = pd.read_csv(f'{RD}/sim_mle_recovery.csv')
OUT['mle_recovery'] = ML.groupby(['world', 'kappa']).agg(med=('mle_kappa', 'median'), lo=('mle_kappa', lambda s: s.quantile(.025)),
                                                          hi=('mle_kappa', lambda s: s.quantile(.975)), conv=('mle_conv', 'mean'),
                                                          reps=('mle_kappa', 'size')).reset_index().to_dict('records')

# ------------------------------------------------------------------ aggregate fit and planners
P = pd.read_csv(f'{RD}/sim_policy.csv')
Nd = pd.concat([pd.read_csv(f'{OSF}/{k}_cooperation_data.csv') for k in ('baseline', 'evaluation', 'validation')])
Nd['Condition'] = Nd.Condition.replace({'Max. connectivity': 'Max connectivity'})
COND = {'static': 'Static network', 'random': 'Random rec.', 'clustering': 'Coop. clustering', 'encouragement': 'Encourag. planner',
        'neutral': 'Neutral planner', 'maxconn': 'Max connectivity'}
gfin = Nd[Nd.Round == 14].groupby(['Condition', 'Group']).Cooperation.mean()
hum = {k: gfin.loc[v].values for k, v in COND.items()}
hmean = {k: float(v.mean()) for k, v in hum.items()}
SIX = list(COND); FOUR = ['static', 'clustering', 'neutral', 'maxconn']


def mae_table(df, conds, target='final_obs', hm=hmean):
    piv = df[df.planner.isin(conds)].pivot_table(index=['world', 'acc', 'kappa', 'lam', 'bk_mult'], columns='planner', values=target)
    err = piv[conds].sub(pd.Series({c: hm[c] for c in conds}), axis=1).abs()
    return err.mean(1).rename('mae').reset_index(), err.reset_index()


m6, e6 = mae_table(P, SIX); m4, _ = mae_table(P, FOUR)
m6.to_csv(f'{RD}/tables/mae6.csv', index=False); e6.to_csv(f'{RD}/tables/mae6_by_condition.csv', index=False)
AGG = {}
for (w, acc), g in m6.groupby(['world', 'acc']):
    base = g[(g.lam == 1) & (g.bk_mult == 1)].sort_values('kappa')
    k1 = float(base[np.isclose(base.kappa, 1)].mae.iloc[0]); kb = base.loc[base.mae.idxmin()]
    g4 = m4[(m4.world == w) & (m4.acc == acc) & (m4.lam == 1) & (m4.bk_mult == 1)].sort_values('kappa')
    full = g.loc[g.mae.idxmin()]
    bk1 = g[np.isclose(g.kappa, 1.0) & (g.lam == 1)]
    bkb = bk1.loc[bk1.mae.idxmin()] if len(bk1) else None
    AGG[f'{w}|{acc}'] = dict(mae_k1=k1, best_kappa=float(kb.kappa), best_mae=float(kb.mae),
                             mae4_k1=float(g4[np.isclose(g4.kappa, 1)].mae.iloc[0]), best4_kappa=float(g4.loc[g4.mae.idxmin()].kappa),
                             best4_mae=float(g4.mae.min()),
                             best_overall=dict(kappa=float(full.kappa), lam=float(full.lam), bk_mult=float(full.bk_mult), mae=float(full.mae)),
                             kappa1_bk_best=None if bkb is None else dict(bk_mult=float(bkb.bk_mult), mae=float(bkb.mae)))


# bootstrap over human groups for the error-minimising kappa (lambda = 1)
def boot_kappa(w, acc, conds, B=2000, seed=5):
    piv = P[(P.world == w) & (P.acc == acc) & (P.lam == 1) & (P.bk_mult == 1) & P.planner.isin(conds)].pivot_table(index='kappa', columns='planner', values='final_obs')
    r = np.random.default_rng(seed); ks = piv.index.values; out = []
    for _ in range(B):
        hb = {c: r.choice(hum[c], len(hum[c])).mean() for c in conds}
        out.append(ks[np.argmin((piv[conds] - pd.Series(hb)).abs().mean(1).values)])
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


for key in AGG:
    w, acc = key.split('|')
    AGG[key]['best_kappa_ci'] = boot_kappa(w, acc, SIX); AGG[key]['best4_kappa_ci'] = boot_kappa(w, acc, FOUR)


# leave-one-condition-out validation: tune on five conditions, predict the sixth
def loco(w, acc, family):
    g = P[(P.world == w) & (P.acc == acc)]
    if family == 'kappa':
        g = g[(g.lam == 1) & (g.bk_mult == 1)]; idx = ['kappa']
    elif family == 'kappa_lambda':
        g = g[g.bk_mult == 1]; idx = ['kappa', 'lam']
    elif family == 'bk_at_kappa1':
        g = g[np.isclose(g.kappa, 1.0) & (g.lam == 1)]; idx = ['bk_mult']
    piv = g[g.planner.isin(SIX)].pivot_table(index=idx, columns='planner', values='final_obs').dropna()
    errs = []
    for hold in SIX:
        tr = [c for c in SIX if c != hold]
        e = (piv[tr] - pd.Series({c: hmean[c] for c in tr})).abs().mean(1)
        best = e.idxmin()
        errs.append(dict(held_out=hold, chosen=best if isinstance(best, tuple) else (best,), err=float(abs(piv.loc[best, hold] - hmean[hold]))))
    return dict(cv_mae=float(np.mean([x['err'] for x in errs])), folds=errs)


LOCO = {}
for key in AGG:
    w, acc = key.split('|')
    LOCO[key] = {f: loco(w, acc, f) for f in ('kappa', 'kappa_lambda', 'bk_at_kappa1')}
    base = P[(P.world == w) & (P.acc == acc) & np.isclose(P.kappa, 1.0) & (P.lam == 1) & (P.bk_mult == 1) & P.planner.isin(SIX)].set_index('planner').final_obs
    LOCO[key]['untuned_kappa1'] = float(np.mean([abs(base[c] - hmean[c]) for c in SIX]))
OUT['aggregate'] = AGG; OUT['loco'] = LOCO


# frozen prediction at the kappa implied by the causal composition moment (no tuning on outcomes)
def pred_at(w, acc, kap, conds):
    g = P[(P.world == w) & (P.acc == acc) & (P.lam == 1) & (P.bk_mult == 1) & P.planner.isin(conds)]
    piv = g.pivot_table(index='kappa', columns='planner', values='final_obs')
    ks = piv.index.values
    pred = {c: float(np.interp(kap, ks, piv[c].values)) for c in conds}
    return dict(kappa=kap, mae=float(np.mean([abs(pred[c] - hmean[c]) for c in conds])), pred=pred)


FROZ = {}
for w in ('pub', 'refit'):
    kap = INV[f'{w}|aligned']['compD']['khat']
    FROZ[w] = dict(six=pred_at(w, 'referent', kap, SIX), four=pred_at(w, 'referent', kap, FOUR),
                   six_k1=pred_at(w, 'referent', 1.0, SIX), four_k1=pred_at(w, 'referent', 1.0, FOUR))
OUT['frozen_prediction'] = FROZ
OUT['human_final'] = {k: dict(mean=hmean[k], n=len(hum[k])) for k in SIX}


# planners: contrasts by kappa and over the admissible (kappa, lambda) set
def contrast(w, acc, a, b, metric, lam=1.0):
    g = P[(P.world == w) & (P.acc == acc) & (P.lam == lam) & (P.bk_mult == 1)]
    pa = g[g.planner == a].set_index('kappa')[metric]; pb = g[g.planner == b].set_index('kappa')[metric]
    return (pa - pb).dropna()


POL = {}
for w in ('pub', 'refit'):
    POL[w] = {}
    for b in ('exclusion', 'enc_noCDadd', 'enc_allCDcut', 'enc_noDDcut', 'always_conciliate'):
        for metric in ('final', 'capital', 'welfare', 'mean'):
            s_ = contrast(w, 'referent', 'encouragement', b, metric)
            POL[w][f'enc_minus_{b}|{metric}'] = {f'{k:.2f}': float(v) for k, v in s_.items()}
    acc2 = [tuple(x) for x in TWO[w]['accepted2']] if w in TWO else []
    gl = P[(P.world == w) & (P.acc == 'referent') & (P.bk_mult == 1)]
    vals = []
    for k, l in acc2:
        e = gl[np.isclose(gl.kappa, k) & np.isclose(gl.lam, l)].set_index('planner')
        if {'encouragement', 'exclusion'} <= set(e.index):
            vals.append(dict(kappa=k, lam=l, d_final=float(e.loc['encouragement', 'final'] - e.loc['exclusion', 'final']),
                             d_capital=float(e.loc['encouragement', 'capital'] - e.loc['exclusion', 'capital']),
                             d_final_noCDadd=float(e.loc['encouragement', 'final'] - e.loc['enc_noCDadd', 'final']) if 'enc_noCDadd' in e.index else None))
    POL[w]['admissible_set'] = vals
    POL[w]['admissible_summary'] = dict(n=len(vals), share_enc_better_final=float(np.mean([v['d_final'] > 0 for v in vals])) if vals else None,
                                        range_final=[min(v['d_final'] for v in vals), max(v['d_final'] for v in vals)] if vals else None,
                                        range_capital=[min(v['d_capital'] for v in vals), max(v['d_capital'] for v in vals)] if vals else None)
OUT['policy'] = POL
pp_ = P[(P.lam == 1) & (P.bk_mult == 1) & (P.acc == 'referent')]
pp_.to_csv(f'{RD}/tables/planners_lambda1.csv', index=False)
json.dump(OUT, open(f'{RD}/results.json', 'w'), indent=1, default=float)
print('analysis written')
