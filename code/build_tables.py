"""Supplementary tables (LaTeX) and the machine-readable estimates table.
Standalone: reads RESULTS_DIR/empirical_results.json, results.json and the simulation CSVs.
Usage: python build_tables.py RESULTS_DIR OUT_DIR  ->  OUT_DIR/si_tables.tex, OUT_DIR/estimates_table.csv"""
import sys, os, json
import numpy as np, pandas as pd

RD = sys.argv[1] if len(sys.argv) > 1 else 'res'
OD = sys.argv[2] if len(sys.argv) > 2 else 'tables'
os.makedirs(OD, exist_ok=True)
EMP = json.load(open(f'{RD}/empirical_results.json')); RES = json.load(open(f'{RD}/results.json'))
T = []


def pv(p, B=None):
    if p is None or (isinstance(p, float) and np.isnan(p)): return '--'
    if B is not None and p <= 1.0 / (B + 1) + 1e-12: return '$<' + f'{1 / (B + 1):.4f}'.rstrip('0') + '$'
    if p < 0.001: return '$<0.001$'
    return f'{p:.3f}'


def ci(r, n, s=100, d=1):
    k = r['names'].index(n)
    f = f'{{:.{d}f}}'
    a, lo, hi = (s * r[x][k] for x in ('point', 'ci_lo', 'ci_hi'))
    m = lambda v: f.format(v).replace('-', '$-$')
    return f'{m(a)} [{m(lo)}, {m(hi)}]'


def table(cap, label, cols, head, rows, size='\\scriptsize', note=None, fullwidth=False, resize=False):
    s = [f'\\begin{{table}}[H]\\centering{size}', f'\\caption{{{cap}}}\\label{{{label}}}',
         '\\setlength{\\tabcolsep}{3pt}']
    if resize:
        s.append('\\resizebox{\\textwidth}{!}{%')
    if fullwidth:
        s.append(f'\\begin{{tabular*}}{{\\textwidth}}{{@{{\\extracolsep{{\\fill}}}}{cols}@{{}}}}\\toprule')
    else:
        s.append(f'\\begin{{tabular}}{{@{{}}{cols}@{{}}}}\\toprule')
    s.append(head + ' \\\\\\midrule')
    s += [' & '.join(map(str, r)) + ' \\\\' for r in rows]
    end_env = '\\bottomrule\\end{tabular*}' if fullwidth else '\\bottomrule\\end{tabular}'
    s.append(end_env + ('}' if resize else ''))
    if note: s.append(f'\\par\\vspace{{2pt}}\\begin{{minipage}}{{0.97\\textwidth}}\\scriptsize {note}\\end{{minipage}}')
    s.append('\\end{table}')
    T.append('\n'.join(s))


def ltable(cap, label, cols, head, rows, size='\\scriptsize'):
    ncol = len(cols)
    s = ['{' + size, '\\setlength{\\tabcolsep}{3pt}', f'\\begin{{longtable}}{{@{{}}{cols}@{{}}}}',
         f'\\caption{{{cap}}}\\label{{{label}}}\\\\', '\\toprule', head + ' \\\\\\midrule', '\\endfirsthead',
         f'\\multicolumn{{{ncol}}}{{@{{}}l}}{{\\emph{{Supplementary Table \\thetable, continued}}}} \\\\\\toprule', head + ' \\\\\\midrule', '\\endhead',
         '\\bottomrule', '\\endlastfoot']
    s += [r if isinstance(r, str) else (' & '.join(map(str, r)) + ' \\\\') for r in rows]
    s += ['\\end{longtable}}']
    T.append('\n'.join(s))


def main_row(label, est='tsls', instr='pooled', endog='restricted'):
    for r in EMP['main']:
        if r['label'] == label and r['est'] == est and r['instr'] == instr and r['endog'] == endog: return r
    raise KeyError(label)


# S1 audit
CN = {'Static network': 'Static network', 'Random rec.': 'Random recommendations', 'Coop. clustering': 'Cooperative clustering',
      'GraphNet planner': 'GraphNet planner', 'Encourag. planner': 'Encouragement planner', 'Neutral planner': 'Neutral planner',
      'Max connectivity': 'Maximum connectivity'}
HF = {h['cond']: h for h in EMP['human_final']}
rows = []
for a in sorted(EMP['audit'], key=lambda x: list(CN).index(x['cond'])):
    h = HF[a['cond']]
    rows.append([CN[a['cond']], a['groups'], EMP['identifiers_by_condition'][a['cond']], a['in_panel'], a['dropouts'],
                 a['dropout_node_rounds'], f"{a['transitions']:,}", a['edge_incons'],
                 f"{h['mean']:.3f} [{h['boot_lo']:.3f}, {h['boot_hi']:.3f}]"])
table("\\textbf{Data audit by condition.} Identifiers are distinct participant identifiers in the node files; ``in panel'' counts participants contributing at least one transition. "
      'Dropout node-rounds are rounds in which a bot played on behalf of a participant who had left. Edge records are pair-round records whose stored pair action profile disagreed with the node-file actions. '
      'Final cooperation is the mean over groups of the share of human-controlled nodes cooperating in round 15, with a group bootstrap 95\\% CI (4,000 resamples). '
      'Group counts reflect the public OSF dataset (13 neutral-planner and 12 maximum-connectivity groups).', 'tab:audit',
      'lrrrrrrrr', 'Condition & Groups & Identifiers & In panel & Dropouts & Dropout node-rounds & Transitions & Inconsistent edge records & Final cooperation', rows)

# S2 assignment law
ra = EMP['random_assignment']; ea = EMP['encouragement_assignment']
TYP = {0: 'D--D', 1: 'C--D', 2: 'C--C'}
rows = [['Random rec.', 'recommendations per group-round', f"{ra['mean_count']:.2f}", f"{ra['var_count']:.2f} (binomial {ra['binom_var']:.2f})",
         f"range {ra['min']}--{ra['max']}", f"dispersion $\\chi^2_{{{ra['dispersion_df']}}} = {ra['dispersion_chi2']:.1f}$, $P = {ra['dispersion_p']:.2f}$"],
        ['Random rec.', 'recommendations per node-round', '', f"{ra['node_var']:.2f} (binomial {ra['node_binom_var']:.2f})", '',
         f"group homogeneity $P = {ra['group_homog_p']:.3f}$"],
        ['Encouragement', 'within-cell homogeneity across groups', '', '', '', f"$\\chi^2_{{{ea['df']}}} = {ea['group_homog_chi2']:.1f}$, $P = {ea['p']:.2f}$"]]
for b in ea['by_type']:
    if b['pairs'] == 0: continue
    rows.append(['Encouragement', f"{TYP[b['s']]} pairs, {'tie present (deletion)' if b['st'] else 'no tie (addition)'}",
                 f"{b['observed']:,.0f}", f"table {b['table']:,.0f}", f"{b['pairs']:,} pair-rounds", ''])
table('\\textbf{Assignment law.} Random recommendations are consistent with independent Bernoulli draws at a common rate (estimated 0.307 per pair-round) rather than a fixed number per round. '
      'Encouragement recommendations deviate from the documented encouragement table mainly in mixed C--D cells, but are homogeneous across groups within cells, which supports using empirical cell propensities.',
      'tab:assign', 'llrlll', 'Condition & Quantity & Observed & Variance / reference & Support & Test', rows)

# S3 balance
rows = []
for cond, nm in (('Random rec.', 'Random rec.'), ('Encourag. planner', 'Encouragement'), ('Neutral planner', 'Neutral')):
    be = EMP['balance_empirical_prop'][cond]; bp = EMP['balance_by_period'][cond]
    bt = EMP['balance_table_prop'].get(cond)
    rows.append([nm, f"{be['n_pairs']:,}", f"{be['wald']:.2f}", pv(be['p']), f"{bp['early']['p']:.3f}", f"{bp['late']['p']:.3f}",
                 f"{bt['wald']:.2f}" if bt else '--', pv(bt['p']) if bt else '--'])
table('\\textbf{Balance of recommendation residuals.} Cluster-robust Wald tests (4 df) that recommendation residuals are unrelated to the two endpoints\' degrees, lagged cooperation and capital, '
      "with residuals formed from empirical group-pooled round-by-cell propensities (``empirical'') or from the tabulated encouragement recommendation rates (``table''). Early = rounds 2--7, late = rounds 8--14.",
      'tab:balance', 'lrrrrrrr', 'Condition & Pair-rounds & Wald (empirical) & $P$ & $P$ early & $P$ late & Wald (table) & $P$ (table)', rows, fullwidth=True)

# S4 estimators
rows = []
DES = [('random', 'Random rec.'), ('rand_enc', 'Primary'), ('design3', 'Primary + neutral'),
       ('neutral', 'Neutral only'), ('encouragement', 'Encouragement only')]
for lab, nm in DES:
    for est, en in (('ols', 'OLS'), ('tsls', '2SLS'), ('nlogit', 'logit (naive)'), ('cf', 'logit (control fn.)')):
        r = main_row(lab, est); s = 100
        ff = f"{min(r['F']):.0f}--{max(r['F']):.0f}" if r.get('F') else '--'
        fs = f"{min(r['F_sw']):.0f}--{max(r['F_sw']):.0f}" if r.get('F_sw') else '--'
        rows.append([nm if est == 'ols' else '', en, f"{r['n_groups']}; {r['n']:,}", ci(r, 'dnC|D'), ci(r, 'dnC|C'), ci(r, 'ddeg|D'), ci(r, 'ddeg|C'),
                     ci(r, 'comp_diff'), fs, pv(r['Jp']) if r.get('Jp') is not None else '--'])
table('\\textbf{Composition and degree effects by design and estimator.} Linear ordinary least squares (OLS) and 2SLS estimates in percentage points (pp); logit rows report index coefficients $\\times 100$. Brackets: 95\\% group-bootstrap percentile intervals '
      '(1,999 resamples for the random and primary designs, 999 otherwise; no failed resamples). SW $F$: range of Sanderson--Windmeijer conditional $F$ statistics (marginal $F$ statistics and composition ratios are in Source Data, \\texttt{estimates\\_table}); $J$: two-step GMM overidentification test (cluster-robust). '
      'The encouragement-only design is weakly identified (SW $F \\le 6$) and is reported alongside for reference.',
      'tab:estimators', 'llrlllllll', 'Design & Estimator & Groups; trans. & Comp., last D & Comp., last C & Degree, last D & Degree, last C & D $-$ C & SW $F$ & $J$ $P$', rows, size='\\tiny')

# S5 unrestricted
rows = []
for lab, nm in (('rand_enc', 'Primary'), ('random', 'Random rec.'), ('design3', 'Primary + neutral')):
    r = main_row(lab, endog='full'); ar = {a['target']: a for a in EMP['subset_ar'].get(lab, [])}
    for n in ['GC|D', 'GD|D', 'LC|D', 'LD|D', 'GC|C', 'GD|C', 'LC|C', 'LD|C']:
        k = r['names'].index(n); a = ar.get(n)
        rows.append([nm if n == 'GC|D' else '', n.replace('G', 'gain ').replace('L', 'lose ').replace('|', ', last '), ci(r, n),
                     f"{r['F'][k]:.0f}", f"{r['F_sw'][k]:.0f}",
                     (f"[{100 * a['lo']:.1f}, {100 * a['hi']:.1f}]".replace('-', '$-$') if a else '--')])
    rows.append(['', 'gain C: last D $-$ last C', ci(r, 'gcD_minus_gcC'), '', '', ''])
    rows.append(['', 'average composition, last D', ci(r, 'comp|D'), '', '', ''])
    rows.append(['', 'average composition, last C', ci(r, 'comp|C'), '', '', ''])
table('\\textbf{Unrestricted model with separate gains and losses of C and D partners.} The model is just identified (eight endogenous variables, eight instruments), so no overidentification test is available. '
      "Subset Anderson--Rubin (AR) 95\\% sets invert the centred cluster-robust AR quadratic form minimized over the remaining seven endogenous coefficients against $\\chi^2_1$, over the grid $[-0.30, 0.30]$ (step 0.001). Only ``lose C, last C'' is weakly identified.",
      'tab:unrestricted', 'lllrrl', 'Design & Coefficient & 2SLS (pp) [bootstrap 95\\% CI] & $F$ & SW $F$ & Subset AR 95\\% set (pp)', rows, fullwidth=True)

# S6 robustness and heterogeneity
rows = []
LBL = {'drop_capital_binding': 'drop capital-constrained decisions', 'drop_dropout_exposed': 'drop transitions exposed to a dropout',
       'table_propensities': 'tabulated encouragement propensities', 'add_neutral_planner': 'add neutral planner',
       'drop_first_transition': 'drop first transition', 'early_t0_6': 'rounds 1--7', 'late_t7_13': 'rounds 8--14',
       'a0_coop': 'cooperated in round 1', 'a0_defect': 'defected in round 1', 'deg_le_median': 'degree $\\le$ median',
       'deg_gt_median': 'degree $>$ median', 'D_streak': 'repeat defectors (D in $t-1$ and $t$)', 'D_fresh': 'fresh defectors (C in $t-1$, D in $t$)'}
for r in EMP['robustness'] + EMP['heterogeneity']:
    rows.append([LBL.get(r['label'], r['label']), f"{r['n']:,}", r['n_participants'], ci(r, 'dnC|D'), ci(r, 'dnC|C'), ci(r, 'ddeg|D'), ci(r, 'ddeg|C'),
                 f"{min(r['F_sw']):.0f}"])
sd = EMP['streak_difference']; hc = EMP['heterogeneity_counts']
fmt1 = lambda v: f'{100 * v:.1f}'.replace('-', '$-$')
table('\\textbf{Robustness and exploratory heterogeneity (primary design, 2SLS, pp).} The two history splits (repeat and fresh defectors, rounds 2--14) split only the last-defector transitions and keep all '
      f"{hc['last_C_transitions']:,} last-cooperator transitions, so their transition counts sum to more than 5,531 (repeat: {hc['last_D_transitions']['D_streak']:,} D transitions from {hc['participants_D_streak']} participants; "
      f"fresh: {hc['last_D_transitions']['D_fresh']:,} from {hc['participants_D_fresh']}). Direct repeat-minus-fresh contrasts: composition 95\\% CI [{fmt1(sd['ci_lo'][0])}, {fmt1(sd['ci_hi'][0])}], two-sided $P = {sd['p_two'][0]:.3f}$; "
      f"degree [{fmt1(sd['ci_lo'][1])}, {fmt1(sd['ci_hi'][1])}], $P = {sd['p_two'][1]:.3f}$ (999 resamples; not adjusted for the eight exploratory splits).",
      'tab:robust', 'lrrlllll', 'Specification & Transitions & Participants & Comp., last D & Comp., last C & Degree, last D & Degree, last C & min SW $F$', rows)

# S7 CRT
rows = []
for lab, nm in (('rand_enc', 'Primary'), ('random', 'Random rec.'), ('design3', 'Primary + neutral')):
    for kind in ('itt', 'lag', 'lead'):
        c = EMP['crt'][lab][kind]; sq = c['sequential']
        if lab == 'rand_enc' and kind == 'lag':
            rows.append('\\pagebreak')
        for i, n in enumerate(c['names'][:8]):
            rows.append([nm if (kind == 'itt' and i == 0) else '', {'itt': 'ITT', 'lag': 'lag placebo', 'lead': 'lead placebo'}[kind] if i == 0 else '',
                         ({'a': 'add ', 'd': 'cut '}[n[0]] + n[1:]).replace('|', ', last '), f"{100 * c['obs'][i]:.2f}".replace('-', '$-$'),
                         f"{100 * c['null_sd'][i]:.2f}", pv(c['p_joint_redraw'][i]), pv(c['holm8'][i]), pv(sq['p_coef'][i]), pv(c['seq_holm8'][i])])
        rows.append(['', '', '\\emph{joint (8 coefficients)}', '', '', pv(c['p_joint_redraw'][-1]), '',
                     f"score {pv(sq['p_joint'])}; Fisher {pv(sq['p_fisher'])}", ''])
ltable('\\textbf{Randomization tests of reduced-form effects and timing placebos.} Columns give the observed intention-to-treat (ITT) or placebo coefficient (pp per recommendation), the SD of its randomization distribution, '
      'the joint-redraw CRT $P$ (2,000 redraws of all recommendations from their design propensities, the main test), its Holm adjustment over the eight coefficients, the sequential per-round score (martingale) $P$ and its Holm adjustment. '
      'Lag placebos regress prior-round cooperation ($a_{t-1}$) on round-$t$ recommendations ($R_t$); lead placebos regress next-round cooperation ($a_{t+1}$) on round-$(t+1)$ recommendations ($R_{t+1}$).',
      'tab:crt', 'lllrrrrlr', 'Design & Outcome & Coefficient & Obs. & Null SD & Joint CRT $P$ & Holm & Sequential score $P$ & Holm', rows)

# S8 null size
NS = RES['null_size']
rows = [[k, NS[k]['reps'], f"{NS[k]['wald']:.3f}", f"{NS[k]['joint_crt']:.3f}", f"{NS[k]['joint_crt_any_coef_bonf']:.3f}",
         f"{NS[k]['seq_fisher']:.3f}", f"{NS[k]['martingale']:.3f}", f"{NS[k]['martingale_any_coef_bonf']:.3f}"] for k in ('lag', 'lead')]
table('\\textbf{Size of placebo procedures under simulated nulls.} Rejection rates at nominal 5\\% in 200 simulated replications of the primary design (baseline calibration, labelled ``pub\'\' in Supplementary Tables~9, 11, 13 and 14 and ``published\'\' in Supplementary Figs.~1--3; aligned simulator; $\\kappa = 0.5$), in which placebo effects are zero by construction. '
      'Monte Carlo SE of a 5\\% rate is 0.015.', 'tab:nullsize', 'lrrrrrrr',
      'Placebo & Replications & Cluster Wald & Joint CRT & Joint CRT, any coef. (Bonferroni) & Sequential Fisher & Sequential score & Score, any coef. (Bonferroni)', rows)

# S9-S10 recovery and coverage
rows = []
for r in RES['recovery']:
    rows.append([r['world'], r['align'], r['kappa'], f"{100 * r['est_D']:.2f}", f"{100 * r['true_D']:.2f}", f"{100 * r['sd_D']:.2f}",
                 f"{100 * r['est_C']:.2f}", f"{100 * r['true_C']:.2f}", f"{100 * r['est_gcD']:.2f}".replace('-', '$-$'), f"{100 * r['true_gcD']:.2f}".replace('-', '$-$'), r['reps']])
table('\\textbf{Recovery of feasible average marginal effects (AMEs) by 2SLS in simulated data (pp).} The feasible AME averages model-implied counterfactual changes over decisions for which the counterfactual is attainable '
      "(a D neighbour exists to be replaced; degree below 15) and re-applies the capital constraint. ``aligned'': decider-dependent uptake, human dropout masks and re-estimated empirical propensities; ``orig'': the unaligned training simulator.",
      'tab:recovery', 'llrrrrrrrrr', 'Calibration & Simulator & $\\kappa$ & 2SLS, D & AME, D & SD, D & 2SLS, C & AME, C & 2SLS gain C$|$D & AME gain C$|$D & Reps', rows, fullwidth=True)
rows = []
for r in RES['coverage']:
    rows.append([r['design'].replace('rand_enc', 'primary'), r['kappa'], f"{r['cov_true_compD']:.3f}", f"{r['se_ratio_compD']:.2f}", f"{r['cov_true_compC']:.3f}",
                 f"{100 * r['bias_compC']:.2f}", f"{r['cov_true_gcD']:.3f}", f"{r['cov_true_gcC']:.3f}", r['reps']])
table('\\textbf{Coverage of 95\\% group-bootstrap intervals for the feasible AME.} 200 replications $\\times$ 299 resamples, zero failed resamples, baseline calibration, aligned simulator. SE ratio: mean bootstrap SE over the Monte Carlo SD. '
      'The cooperator composition estimator is biased upward by 1.0--1.6 pp relative to the feasible AME, which lowers coverage for that target.',
      'tab:coverage', 'lrrrrrrrr', 'Design & $\\kappa$ & Cov. comp. D & SE ratio D & Cov. comp. C & Bias C (pp) & Cov. gain C$|$D & Cov. gain C$|$C & Reps', rows, fullwidth=True)

# S11 kappa by moment
rows = []
for key in ('pub|aligned', 'refit|aligned', 'pub|orig', 'refit|orig'):
    I = RES['inversion'][key]; w, al = key.split('|')
    for m, nm in (('compD', 'composition, last D (primary)'), ('compD_random', 'composition, last D (random only)'), ('diff', 'D $-$ C difference'),
                  ('degD', 'degree, last D'), ('level', 'cooperation after defecting')):
        v = I[m]
        rows.append([w if m == 'compD' else '', al if m == 'compD' else '', nm, f"{v['khat']:.2f}", f"[{v['lo']:.2f}, {v['hi']:.2f}]",
                     pv(v['p1_lower'], v['reps']), pv(v['p1_two'], v['reps']), v['reps']])
    rows.append(['', '', 'ratio of medians (comp. D / comp. C)', f"{I['ratio_of_medians_khat']:.2f}" if I['ratio_of_medians_khat'] else '--', '', '', '', ''])
    for m in ('two', 'four'):
        J = pd.DataFrame(RES['joint'][key][m]); acc = J[J.p >= 0.05].kappa.values; b = J.loc[J.p.idxmax()]
        rows.append(['', '', f"joint, {'2 moments (comp. D, degree D)' if m == 'two' else '4 moments'}", f"{b.kappa:.1f} ($P = {b.p:.3f}$)",
                     '\\{' + ', '.join(f'{a:.1f}' for a in acc) + '\\}' if len(acc) else 'none', '', pv(float(J[np.isclose(J.kappa, 1)].p.iloc[0])), int(J.reps.iloc[0])])
table('\\textbf{Values of $\\kappa$ implied by each moment ($\\lambda = 1$).} $\\hat\\kappa$ is the value at which the median of the simulated statistic equals the human value; the 95\\% set collects $\\kappa$ values at which the human value lies inside the central 95\\% of the simulated distribution '
      '(simulations on a grid 0--1.5 in steps of 0.1, quantiles interpolated linearly; a set ending at 0 or 1.5 is truncated by the grid). $P(\\kappa=1)$ is reported one-sided (lower tail) and two-sided. Joint tests use the Mahalanobis distance with the simulated mean and covariance at each $\\kappa$; '
      "for them the ``95\\% set'' column lists the grid values with $P \\ge 0.05$ and the two-sided column gives $P$ at $\\kappa = 1$. The level moment is not a causal effect and depends on the intercept calibration.",
      'tab:kappa', 'llllllll', 'Calibration & Simulator & Moment & $\\hat\\kappa$ & 95\\% set & $P(\\kappa=1)$, lower & $P(\\kappa=1)$, two-sided & Reps', rows, resize=True)

# S12 structural MLE
CK = pd.read_csv(f'{RD}/struct_checks.csv'); SH = RES['struct_human']
m3 = lambda v: f'{v:.3f}'.replace('-', '$-$')
rows = []
for _, r in CK.sort_values(['subset', 'nq', 'start']).iterrows():
    rows.append([r.subset, int(r.nq), int(r.start), m3(r.kappa), m3(r.b_int), m3(r.b_s), m3(r.b_n), m3(r.b_r), m3(np.exp(r.log_sigma)), f"{r.nll:.2f}"])
table('\\textbf{Random-intercept maximum-likelihood fits of the behavioural model to human play.} Start 0 is the baseline parameter vector; starts 1--3 are random perturbations. '
      f"Pooled 64-node estimate $\\hat\\kappa = {SH['pooled']['point']['kappa']:.3f}$, group-bootstrap 95\\% CI [{SH['pooled']['ci'][0]:.3f}, {SH['pooled']['ci'][1]:.3f}] ({SH['pooled']['n_conv']} of {SH['pooled']['B']} resamples converged); "
      f"primary design [{SH['primary']['ci'][0]:.3f}, {SH['primary']['ci'][1]:.3f}] (two of 999 primary resamples gave boundary fits with $\\kappa > 1.5$ and near-zero neighbourhood coefficients; they are retained). The primary-design likelihood has two local optima; starts 1 and 3 reach the lower negative log-likelihood.",
      'tab:mle', 'lrrrrrrrrr', 'Sample & Nodes & Start & $\\kappa$ & $\\beta_0$ & $\\beta_k$ & $\\beta_n$ & $\\beta_r$ & $\\sigma_\\theta$ & $-\\log L$', rows, fullwidth=True)

# S13 aggregate
rows = []
for w in ('pub|referent', 'refit|referent', 'refit|decider'):
    A = RES['aggregate'][w]; L = RES['loco'][w]; Fz = RES['frozen_prediction'][w.split('|')[0]]
    is_dec = (w == 'refit|decider')
    rows.append([w.replace('|', ', '), f"{A['mae_k1']:.3f}", f"{A['best_kappa']:.2f} [{A['best_kappa_ci'][0]:.2f}, {A['best_kappa_ci'][1]:.2f}]", f"{A['best_mae']:.3f}",
                 f"{A['best4_kappa']:.2f}", f"{A['best4_mae']:.3f}",
                 '--' if is_dec else f"{A['kappa1_bk_best']['bk_mult']:.1f} / {A['kappa1_bk_best']['mae']:.3f}",
                 f"{L['kappa']['cv_mae']:.3f}",
                 '--' if is_dec else f"{L['bk_at_kappa1']['cv_mae']:.3f}",
                 '--' if is_dec else f"{L['kappa_lambda']['cv_mae']:.3f}",
                 '--' if is_dec else f"{Fz['six']['kappa']:.2f} / {Fz['six']['mae']:.3f}"])
table("\\textbf{Aggregate final-round cooperation: in-sample fit, leave-one-condition-out (LOCO) prediction and frozen causal $\\kappa$.} MAE over six conditions (static, random, clustering, encouragement, neutral, maximum connectivity) unless marked ``4'' (conditions not used for causal estimation). "
      'Simulated final cooperation is computed over the nodes that were human-controlled in the matched human game. The $\\kappa$ CI is a group-bootstrap interval for the MAE-minimizing $\\kappa$. '
      "``Degree'' tunes a common multiplier on $\\beta_k$ at $\\kappa = 1$. Frozen: $\\kappa$ fixed at the causal composition estimate. For refit, decider, only $\\lambda = 1$ and unit degree multiplier were simulated.",
      'tab:aggregate', 'lllrlrlrrrl', 'Calibration, uptake & MAE ($\\kappa = 1$) & best $\\kappa$ [CI] & MAE & best $\\kappa$ (4) & MAE (4) & degree mult. / MAE & LOCO $\\kappa$ & LOCO degree & LOCO $\\kappa,\\lambda$ & frozen $\\kappa$ / MAE', rows)

# S14-S15 planners
P = pd.read_csv(f'{RD}/sim_policy.csv'); g = P[(P.acc == 'referent') & (P.lam == 1) & (P.bk_mult == 1)]
PL = [('static', 'static'), ('random', 'random rec.'), ('clustering', 'clustering'), ('neutral', 'neutral'), ('maxconn', 'max. connectivity'),
      ('encouragement', 'encouragement'), ('exclusion', 'exclusion'), ('always_conciliate', 'always conciliate'), ('enc_noDDcut', 'enc., no D--D cutting'),
      ('enc_noCDadd', 'enc., no C--D additions'), ('enc_allCDcut', 'enc., always cut C--D'), ('probation', 'probation')]
rows = []
for w in ('pub', 'refit'):
    for k in (0.3, 0.55, 0.75, 1.0):
        gk = g[(g.world == w) & np.isclose(g.kappa, k)].set_index('planner')
        for p_, nm in PL:
            r = gk.loc[p_]
            rows.append([w if (k == 0.3 and p_ == 'static') else '', f'{k:.2f}' if p_ == 'static' else '', nm, f"{r.final:.3f} ({r.final_se:.3f})", f"{r['mean']:.3f}",
                         f"{r.capital:.2f} ({r.capital_se:.2f})", f"{r.welfare:.1f}", f"{r.isolated:.3f}", f"{r.cd_ties:.1f}"])
maxse = g[g.planner.isin([p for p, _ in PL])].final_se.max()
ltable('\\textbf{Simulated planner outcomes (2,000 games per cell; Monte Carlo SE in parentheses).} Final: final-round cooperation over all 16 nodes; mean: cooperation averaged over rounds; capital: mean final capital; '
      'welfare: total payoff $\\sum_t (b - c)\\sum_i a_{i,t} k_{i,t}$ summed over players; isolated: share of nodes with no ties in the final round; C--D ties: final number of mixed ties. '
      f"Monte Carlo SEs of final cooperation are at most {maxse:.4f} across all simulated $\\kappa$ values (largest for maximum connectivity and the neutral planner).",
      'tab:planners', 'lllrrrrrr', 'Calibration & $\\kappa$ & Planner & Final (SE) & Mean & Capital (SE) & Welfare & Isolated & C--D ties', rows)
rows = []
gp = g[(g.world == 'pub')]
for k in (0.55, 1.0):
    gk = gp[np.isclose(gp.kappa, k)].set_index('planner')
    for s in ['exclusion', 'probation'] + [f'switch_{i}' for i in range(15)]:
        r = gk.loc[s]
        rows.append([f'{k:.2f}' if s == 'exclusion' else '', s.replace('_', ' '), f"{r.final:.3f}", f"{r.capital:.2f}", f"{r.isolated:.3f}", f"{r.cd_ties:.1f}"])
table('\\textbf{Exploratory planners (baseline calibration).} Probation conciliates C--D ties for defectors with at most one cumulative defection; switch-$s$ conciliates all C--D pairs up to round $s$ and applies the exclusion rule afterwards. '
      'These exploratory planners are reported for sensitivity comparison; differences among switch rounds 1--8 are within about two Monte Carlo SEs.',
      'tab:switch', 'llrrrr', '$\\kappa$ & Planner & Final & Capital & Isolated & C--D ties', rows, size='\\footnotesize', fullwidth=True)

open(f'{OD}/si_tables.tex', 'w', encoding='utf8').write('\n\n'.join(T))

# machine-readable estimates
recs = []
for r in EMP['main'] + EMP['robustness'] + EMP['heterogeneity']:
    for i, n in enumerate(r['names']):
        recs.append(dict(design=r['label'], estimator=r['est'], instruments=r['instr'], model=r['endog'], coefficient=n, point=r['point'][i],
                         ci_lo=r['ci_lo'][i], ci_hi=r['ci_hi'][i], boot_se=r['boot_se'][i] if 'boot_se' in r else np.nan,
                         n_transitions=r['n'], n_groups=r['n_groups'], n_participants=r['n_participants'], B=r.get('B')))
pd.DataFrame(recs).to_csv(f'{OD}/estimates_table.csv', index=False)
print('tables', len(T))
