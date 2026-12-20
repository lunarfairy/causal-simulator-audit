"""Main and supplementary figures.
Standalone: reads only files written by run_empirical.py, run_sim.py, run_struct.py and analyze.py.
Usage: python figs.py RESULTS_DIR OUT_DIR"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch

RD = sys.argv[1] if len(sys.argv) > 1 else 'res'
OD = sys.argv[2] if len(sys.argv) > 2 else 'figures'
os.makedirs(OD, exist_ok=True); os.makedirs(f'{OD}/source_data', exist_ok=True)
EMP = json.load(open(f'{RD}/empirical_results.json'))
RES = json.load(open(f'{RD}/results.json'))

# ---------------------------------------------------------------- style
S1, S2, S3 = 8, 7, 6
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
                     'font.size': S1, 'axes.titlesize': S1, 'axes.labelsize': S1, 'xtick.labelsize': S3,
                     'ytick.labelsize': S3, 'legend.fontsize': S2, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.linewidth': 0.6, 'xtick.major.width': 0.6,
                     'ytick.major.width': 0.6, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
                     'lines.linewidth': 1.1, 'savefig.dpi': 300, 'pdf.fonttype': 42, 'axes.titlelocation': 'left',
                     'legend.frameon': False, 'figure.facecolor': 'white', 'axes.facecolor': 'white',
                     'savefig.facecolor': 'white'})
CD, CC = '#D55E00', '#0072B2'          # last-round defector / cooperator
CPUB, CREF = '#4D4D4D', '#009E73'      # published / refit calibration
CH = 'black'                           # human data
GREY = '#9A9A9A'
W2 = 7.09                              # double-column width (inches)


def letter(ax, s, dx=-0.16, dy=1.06):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left')


def src(name, df):
    df.to_csv(f'{OD}/source_data/{name}.csv', index=False)


def main_row(label, est='tsls', instr='pooled', endog='restricted', sec='main'):
    for r in EMP[sec]:
        if r['label'] == label and r['est'] == est and r['instr'] == instr and r['endog'] == endog:
            return r
    raise KeyError(label)


def pick(r, name):
    k = r['names'].index(name)
    return 100 * r['point'][k], 100 * r['ci_lo'][k], 100 * r['ci_hi'][k]


# ================================================================ Figure 1: design and identification
def fig1():
    fig = plt.figure(figsize=(W2, 4.6))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.42, left=0.08, right=0.985, top=0.93, bottom=0.10)
    # (a) uptake by referent and decider action
    ax = fig.add_subplot(gs[0, 0])
    A = pd.read_csv(f'{RD}/acceptance_random_rec.csv')
    rows = []
    for j, (rec, ref) in enumerate([(1, 1), (1, 0), (-1, 0), (-1, 1)]):
        for dec, col, off in ((0, CD, -0.17), (1, CC, 0.17)):
            r = A[(A.Recommendation == rec) & (A.Referent_Player_Coop == ref) & (A.Deciding_Player_Coop == dec)].iloc[0]
            p, n = r['mean'], r['size']; se = np.sqrt(p * (1 - p) / n)
            ax.bar(j + off, p, 0.32, color=col, alpha=0.85, lw=0)
            ax.errorbar(j + off, p, 1.96 * se, color='black', lw=0.7, capsize=0)
            rows.append(dict(recommendation='add' if rec == 1 else 'delete', referent_last=('C' if ref else 'D'),
                             decider_last=('C' if dec else 'D'), acceptance=p, n=int(n), se=se))
    ax.set_xticks(range(4)); ax.set_xticklabels(['add tie\nto C', 'add tie\nto D', 'cut tie\nto D', 'cut tie\nto C'])
    ax.set_ylabel('Acceptance probability'); ax.set_ylim(0, 1.22); ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.legend(handles=[Patch(color=CD, alpha=0.85, label='decider last defected'), Patch(color=CC, alpha=0.85, label='decider last cooperated')],
              loc='upper right', bbox_to_anchor=(1.0, 1.01), handlelength=1, fontsize=S3)
    ax.set_title('Uptake depends on both endpoints (random rec.)')
    letter(ax, 'a'); src('Fig1a_acceptance', pd.DataFrame(rows))
    # (b) balance of recommendation residuals
    ax = fig.add_subplot(gs[0, 1])
    lab, pv, cols = [], [], []
    BE, BT, BP = EMP['balance_empirical_prop'], EMP['balance_table_prop'], EMP['balance_by_period']
    def gp(d):
        for k in ('p', 'p_wald', 'pval'):
            if k in d: return d[k]
        raise KeyError(d.keys())
    items = [('Random rec.\n(design rate)', gp(BE['Random rec.']), CC), ('Encouragement\n(empirical cells)', gp(BE['Encourag. planner']), CC),
             ('Encouragement\n(published table)', gp(BT['Encourag. planner']), GREY), ('Neutral\n(empirical cells)', gp(BE['Neutral planner']), GREY)]
    for i, (l, p, c) in enumerate(items):
        ax.barh(i, -np.log10(max(p, 1e-4)), color=c, height=0.6, lw=0)
        ax.text(-np.log10(max(p, 1e-4)) + 0.08, i, f'P = {p:.3f}' if p >= 0.001 else 'P < 0.001', va='center', fontsize=S2)
    ax.axvline(-np.log10(0.05), color='black', lw=0.6, ls='--'); ax.text(-np.log10(0.05) + 0.05, -0.55, 'P = 0.05', fontsize=S3)
    ax.set_yticks(range(4)); ax.set_yticklabels([i[0] for i in items])
    ax.set_xlabel(r'$-\log_{10}P$, joint balance test'); ax.set_xlim(0, 5.3); ax.set_ylim(3.5, -0.8)
    ax.set_title('Balance holds only for design-based propensities')
    letter(ax, 'b', dx=-0.34); src('Fig1b_balance', pd.DataFrame([dict(test=i[0].replace('\n', ' '), p=i[1]) for i in items]))
    # (c) reduced-form ITT coefficients vs randomization distribution (primary design)
    ax = fig.add_subplot(gs[1, 0])
    C = EMP['crt']['rand_enc']['itt']; names = C['names'][:8]
    obs = 100 * np.array(C['obs'][:8]); nsd = 100 * np.array(C['null_sd'][:8]); pj = C['p_joint_redraw'][:8]
    lbl = ['add C', 'add D', 'cut C', 'cut D'] * 2
    x = np.r_[np.arange(4), np.arange(4) + 4.6]
    for i in range(8):
        col = CD if i < 4 else CC
        ax.errorbar(x[i], 0, 1.96 * nsd[i], color=GREY, lw=3.2, alpha=0.45, capsize=0)
        ax.plot(x[i], obs[i], 'o', color=col, ms=4.2)
        ax.text(x[i], max(obs[i], 1.96 * nsd[i]) + 0.35, f'{pj[i]:.2f}', ha='center', fontsize=S3)
    ax.axhline(0, color='black', lw=0.5)
    ax.set_xticks(x); ax.set_xticklabels(lbl, rotation=0)
    ax.text(1.5, -5.4, 'last defected', color=CD, ha='center', fontsize=S2)
    ax.text(6.1, -5.4, 'last cooperated', color=CC, ha='center', fontsize=S2)
    ax.set_ylim(-6.2, 5.2); ax.set_ylabel('Effect of one recommendation\non cooperation (pp)')
    ax.set_title('Intention-to-treat effects (joint-redraw P above)')
    letter(ax, 'c'); src('Fig1c_itt_crt', pd.DataFrame(dict(coef=names, obs_pp=obs, null_sd_pp=nsd, p_joint_redraw=pj)))
    # (d) null size of placebo procedures
    ax = fig.add_subplot(gs[1, 1])
    NS = RES['null_size']
    procs = [('wald', 'Cluster-robust Wald'), ('joint_crt', 'Joint-redraw CRT'), ('seq_fisher', 'Sequential CRT, Fisher'), ('martingale', 'Sequential CRT, score')]
    yy = np.arange(len(procs))
    for off, kind, col in ((-0.18, 'lag', CPUB), (0.18, 'lead', CREF)):
        v = [NS[kind][p] for p, _ in procs]; n = NS[kind]['reps']
        ax.barh(yy + off, v, 0.34, color=col, lw=0, label=f'{kind} placebo')
        ax.errorbar(v, yy + off, xerr=[1.96 * np.sqrt(max(q, 0.01) * (1 - q) / n) for q in v], fmt='none', color='black', lw=0.6)
    ax.axvline(0.05, color='black', lw=0.6, ls='--')
    ax.set_yticks(yy); ax.set_yticklabels([p[1] for p in procs]); ax.invert_yaxis()
    ax.set_xlabel('Rejection rate at nominal 5% (simulated nulls)'); ax.set_xlim(0, 0.55)
    ax.legend(loc='lower right'); ax.set_title('Only randomization tests hold their size')
    letter(ax, 'd', dx=-0.34)
    src('Fig1d_null_size', pd.DataFrame([dict(placebo=k, procedure=p, rate=NS[k][p], reps=NS[k]['reps']) for k in ('lag', 'lead') for p, _ in procs]))
    fig.savefig(f'{OD}/Fig1.pdf'); fig.savefig(f'{OD}/Fig1.png'); plt.close(fig)


# ================================================================ Figure 2: causal effects
def fig2():
    fig = plt.figure(figsize=(W2, 4.9))
    gs = fig.add_gridspec(2, 3, hspace=0.6, wspace=0.5, left=0.215, right=0.985, top=0.93, bottom=0.09,
                          width_ratios=[1.1, 1, 1])
    # (a) composition and degree effects by design
    designs = [('random', 'tsls', 'Random rec. (13 groups)'), ('rand_enc', 'tsls', 'Primary: random + encour. (27)'),
               ('design3', 'tsls', '+ neutral planner (40)'), ('rand_enc', 'ols', 'Primary, OLS (not causal)')]
    rows = []
    for col_i, (eff, title) in enumerate((('dnC', 'Composition: a D partner becomes C'), ('ddeg', 'Degree: one additional D partner'))):
        ax = fig.add_subplot(gs[0, col_i] if col_i == 0 else gs[0, 1:])
        for j, (lab, est, nm) in enumerate(designs):
            r = main_row(lab, est)
            for k, (who, col, off) in enumerate((('D', CD, -0.16), ('C', CC, 0.16))):
                p, lo, hi = pick(r, f'{eff}|{who}')
                mk = 'o' if est == 'tsls' else 's'
                ax.errorbar(p, j + off, xerr=[[p - lo], [hi - p]], fmt=mk, color=col, ms=3.8, lw=0.9, capsize=0,
                            mfc=col if est == 'tsls' else 'white')
                rows.append(dict(effect=eff, design=nm, estimator=est, last_action=who, point_pp=p, lo=lo, hi=hi))
        ax.axvline(0, color='black', lw=0.5)
        ax.set_yticks(range(len(designs)))
        ax.set_yticklabels([d[2] for d in designs] if col_i == 0 else [])
        ax.invert_yaxis(); ax.set_xlabel('Change in next-round cooperation (pp)'); ax.set_title(title)
        if col_i == 1:
            ax.plot([], [], 'o', color=CD, ms=3.8, label='last defected'); ax.plot([], [], 'o', color=CC, ms=3.8, label='last cooperated')
            ax.legend(loc='lower right')
        letter(ax, 'a' if col_i == 0 else 'b', dx=-0.9 if col_i == 0 else -0.1, dy=1.1)
    src('Fig2ab_effects', pd.DataFrame(rows))
    # (c) unrestricted gains and losses (primary)
    ax = fig.add_subplot(gs[1, 0])
    r = main_row('rand_enc', endog='full'); nm = ['GC', 'GD', 'LC', 'LD']; rows = []
    for j, n in enumerate(nm):
        for who, col, off in (('D', CD, -0.16), ('C', CC, 0.16)):
            p, lo, hi = pick(r, f'{n}|{who}')
            ax.errorbar(p, j + off, xerr=[[p - lo], [hi - p]], fmt='o', color=col, ms=3.6, lw=0.9)
            rows.append(dict(coef=f'{n}|{who}', point_pp=p, lo=lo, hi=hi, F_sw=r['F_sw'][r['names'].index(f'{n}|{who}')]))
    ax.axvline(0, color='black', lw=0.5); ax.set_yticks(range(4))
    ax.set_yticklabels(['gain C partner', 'gain D partner', 'lose C partner', 'lose D partner']); ax.invert_yaxis()
    ax.set_xlabel('Change in next-round cooperation (pp)'); ax.set_title('Unrestricted gains and losses')
    letter(ax, 'c', dx=-0.9, dy=1.1); src('Fig2c_unrestricted', pd.DataFrame(rows))
    # (d) repeat vs fresh defectors
    ax = fig.add_subplot(gs[1, 1]); rows = []
    het = {h['label']: h for h in EMP['heterogeneity']}
    for j, (lab, nmx) in enumerate((('D_streak', 'repeat defectors'), ('D_fresh', 'fresh defectors'))):
        key = [k for k in het if k.lower().startswith(lab.lower())]
        h = het[key[0]]
        for eff, col, off in (('dnC|D', CD, -0.16), ('ddeg|D', GREY, 0.16)):
            p, lo, hi = pick(h, eff)
            ax.errorbar(p, j + off, xerr=[[p - lo], [hi - p]], fmt='o', color=col, ms=3.6, lw=0.9)
            rows.append(dict(group=nmx, effect=eff, point_pp=p, lo=lo, hi=hi))
    ax.axvline(0, color='black', lw=0.5); ax.set_yticks([0, 1]); ax.set_yticklabels(['repeat\ndefectors', 'fresh\ndefectors'])
    ax.invert_yaxis(); ax.set_xlabel('Change in cooperation (pp)'); ax.set_ylim(1.5, -0.85)
    ax.plot([], [], 'o', color=CD, ms=3.6, label='composition'); ax.plot([], [], 'o', color=GREY, ms=3.6, label='degree')
    ax.legend(loc='upper right', bbox_to_anchor=(1.03, 1.02), fontsize=5.5, handletextpad=0.3, labelspacing=0.25); ax.set_title('Exploratory: history')
    letter(ax, 'd', dx=-0.5, dy=1.1); src('Fig2d_history', pd.DataFrame(rows))
    # (e) endpoint split
    ax = fig.add_subplot(gs[1, 2]); rows = []
    for j, (ins, nmx) in enumerate((('other', 'partner decided'), ('self', 'self decided'))):
        r = main_row('random', instr=ins)
        for who, col, off in (('D', CD, -0.16), ('C', CC, 0.16)):
            p, lo, hi = pick(r, f'dnC|{who}')
            ax.errorbar(p, j + off, xerr=[[p - lo], [hi - p]], fmt='o', color=col, ms=3.6, lw=0.9)
            rows.append(dict(instruments=nmx, last_action=who, point_pp=p, lo=lo, hi=hi))
    ax.axvline(0, color='black', lw=0.5); ax.set_yticks([0, 1]); ax.set_yticklabels(['partner\ndecided', 'self\ndecided'])
    ax.set_ylim(1.5, -0.5); ax.set_xlabel('Composition effect (pp)'); ax.set_title('Random rec.: who decided')
    letter(ax, 'e', dx=-0.5, dy=1.1); src('Fig2e_endpoint', pd.DataFrame(rows))
    fig.savefig(f'{OD}/Fig2.pdf'); fig.savefig(f'{OD}/Fig2.png'); plt.close(fig)


# ================================================================ Figure 3: mapping onto the simulator
def band(d, col):
    g = d.groupby('kappa')[col]
    return g.median().index.values, g.median().values, g.quantile(0.05).values, g.quantile(0.95).values


def fig3():
    SM = pd.read_csv(f'{RD}/sim_map.csv'); H = RES['human_moments']
    al = SM[SM['align'] == 'aligned']
    fig = plt.figure(figsize=(W2, 5.0))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.42, left=0.075, right=0.975, top=0.93, bottom=0.09)
    gsb = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.95, left=0.075, right=0.975, top=0.93, bottom=0.09, width_ratios=[1, 1, 0.8])
    rows = []
    specs = [('rand_enc', 'tsls_compD', 100 * H['primary']['compD'], 'Composition effect, last D (pp)', 'a',
              'Defector composition effect'),
             ('rand_enc', 'tsls_degD', 100 * H['primary']['degD'], 'Degree effect, last D (pp)', 'b', 'Defector degree effect'),
             ('random', 'coop_s0', H['level'], 'Cooperation after defecting', 'c', 'Level: cooperation after defecting')]
    for i, (des, col, hv, yl, L, title) in enumerate(specs):
        ax = fig.add_subplot(gs[0, i]); scale = 100 if col.startswith('tsls') else 1
        for w, c, nm in (('pub', CPUB, 'published'), ('refit', CREF, 'refit')):
            k, med, lo, hi = band(al[(al.world == w) & (al.design == des)], col)
            ax.fill_between(k, scale * lo, scale * hi, color=c, alpha=0.16, lw=0)
            ax.plot(k, scale * med, color=c, label=f'{nm} calibration')
            rows += [dict(moment=col, design=des, calibration=w, kappa=a, median=scale * b, q05=scale * c_, q95=scale * d)
                     for a, b, c_, d in zip(k, med, lo, hi)]
        ax.axhline(hv, color=CH, lw=1.0)
        if col == 'coop_s0':
            ax.axhspan(H['level_ci'][0], H['level_ci'][1], color='black', alpha=0.08, lw=0)
        ax.axvline(1, color='black', lw=0.5, ls=':')
        ax.text(0.03, hv + (0.004 if col == 'coop_s0' else 0.25), 'human', fontsize=S3, va='bottom')
        ax.set_xlabel(r'Defector responsiveness $\kappa$'); ax.set_ylabel(yl); ax.set_title(title); ax.set_xlim(0, 1.5)
        if i == 0: ax.legend(loc='upper left', fontsize=S3)
        letter(ax, L)
    src('Fig3abc_simulated_moments', pd.DataFrame(rows))
    # (d) joint tests over kappa (lambda = 1)
    ax = fig.add_subplot(gsb[1, 0]); rows = []
    for w, c in (('pub', CPUB), ('refit', CREF)):
        for m, ls in (('two', '-'), ('four', '--')):
            J = pd.DataFrame(RES['joint'][f'{w}|aligned'][m])
            ax.plot(J.kappa, J.p, ls, color=c, marker='o', ms=2.2, label=f'{"published" if w == "pub" else "refit"}, {"2" if m == "two" else "4"} moments')
            rows += [dict(calibration=w, moments=m, kappa=a, p=b) for a, b in zip(J.kappa, J.p)]
    ax.axhline(0.05, color='black', lw=0.6, ls=':'); ax.set_yscale('log'); ax.set_ylim(0.0015, 6.5)
    ax.set_yticks([0.002, 0.01, 0.05, 0.2, 1]); ax.set_yticklabels(['0.002', '0.01', '0.05', '0.2', '1']); ax.minorticks_off()
    ax.set_xlabel(r'$\kappa$ ($\lambda$ = 1)'); ax.set_ylabel('Joint test P'); ax.set_title('Joint causal-moment tests')
    ax.legend(loc='upper left', bbox_to_anchor=(0.01, 1.0), fontsize=5.3, handlelength=1.4, ncol=2, columnspacing=0.6, handletextpad=0.35)
    letter(ax, 'd'); src('Fig3d_joint_tests', pd.DataFrame(rows))
    # (e) two-parameter grid (published calibration)
    ax = fig.add_subplot(gsb[1, 1]); G = pd.DataFrame(RES['grid2d']['pub']['cells'])
    ks = np.sort(G.kappa.unique()); ls_ = np.sort(G.lam.unique())
    M = G.pivot(index='lam', columns='kappa', values='p2').loc[ls_, ks].values
    cmap = LinearSegmentedColormap.from_list('g', ['#F2F2F2', CPUB])
    im = ax.imshow(np.log10(np.clip(M, 0.004, 1)), origin='lower', aspect='auto', cmap=cmap, vmin=np.log10(0.004), vmax=0,
                   extent=[-0.5, len(ks) - 0.5, -0.5, len(ls_) - 0.5])
    for a in range(len(ls_)):
        for b in range(len(ks)):
            if M[a, b] >= 0.05:
                ax.add_patch(plt.Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False, ec=CD, lw=1.2))
    ax.set_xticks(range(len(ks))); ax.set_xticklabels([f'{v:.1f}' for v in ks], rotation=90)
    ax.set_yticks(range(len(ls_))); ax.set_yticklabels([f'{v:g}' for v in ls_])
    ax.set_xlabel(r'$\kappa$'); ax.set_ylabel(r'Defector degree multiplier $\lambda$')
    ax.set_title(r'$\kappa$ trades off against $\lambda$')
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03); cb.set_ticks(np.log10([0.005, 0.05, 0.5]))
    cb.set_ticklabels(['0.005', '0.05', '0.5']); cb.ax.tick_params(labelsize=S3)
    letter(ax, 'e'); src('Fig3e_grid2d_published', G)
    src('Fig3e_grid2d_refit', pd.DataFrame(RES['grid2d']['refit']['cells']))
    # (f) summary of kappa sets
    ax = fig.add_subplot(gsb[1, 2]); rows = []
    INV = RES['inversion']; y = 0; lab = []
    entries = [('compD', 'composition, last D'), ('compD_random', 'composition, random only'), ('diff', 'D minus C difference'),
               ('level', 'cooperation level'), ('two', 'joint, 2 moments'), ('four', 'joint, 4 moments')]
    for key, nm in entries:
        for w, c, off in (('pub', CPUB, -0.17), ('refit', CREF, 0.17)):
            if key in ('two', 'four'):
                J = pd.DataFrame(RES['joint'][f'{w}|aligned'][key]); acc = np.sort(J[J.p >= 0.05].kappa.values)
                if len(acc):
                    # split into contiguous grid segments (step 0.1) so non-contiguous points are not bridged
                    breaks = np.where(np.diff(acc) > 0.15)[0] + 1
                    segs = np.split(acc, breaks)
                    for seg in segs:
                        if len(seg) >= 2:
                            ax.plot([seg[0], seg[-1]], [y + off] * 2, color=c, lw=2.2, solid_capstyle='butt')
                        else:
                            ax.plot(seg[0], y + off, 'o', color=c, ms=2.8, mfc='white', mew=1.1)
                    best = J.loc[J.p.idxmax(), 'kappa']; ax.plot(best, y + off, 'o', color=c, ms=3.6)
                    rows.append(dict(moment=key, calibration=w, lo=acc.min(), hi=acc.max(), point=best,
                                     admissible_grid=';'.join(f'{v:.1f}' for v in acc)))
                else:
                    ax.text(0.46, y + off, 'no admissible κ', color=c, fontsize=S3, va='center', ha='center',
                            bbox=dict(facecolor='white', edgecolor='none', pad=0.4))
                    rows.append(dict(moment=key, calibration=w, lo=np.nan, hi=np.nan, point=np.nan, admissible_grid=''))
            else:
                v = INV[f'{w}|aligned'][key]
                ax.plot([v['lo'], v['hi']], [y + off] * 2, color=c, lw=2.2, solid_capstyle='butt')
                ax.plot(v['khat'], y + off, 'o', color=c, ms=3.6)
                rows.append(dict(moment=key, calibration=w, lo=v['lo'], hi=v['hi'], point=v['khat'], admissible_grid=''))
        lab.append(nm); y += 1
    ax.axvline(1, color='black', lw=0.5, ls=':'); ax.set_yticks(range(len(lab))); ax.set_yticklabels(lab)
    ax.invert_yaxis(); ax.set_xlim(-0.03, 1.53); ax.set_xlabel(r'$\kappa$ (95% set, $\lambda$ = 1)')
    ax.set_title('κ depends on moment', fontsize=S1)
    letter(ax, 'f', dx=-1.05); src('Fig3f_kappa_sets', pd.DataFrame(rows))
    fig.savefig(f'{OD}/Fig3.pdf'); fig.savefig(f'{OD}/Fig3.png'); plt.close(fig)


# ================================================================ Figure 4: aggregate outcomes and planners
COND = [('static', 'Static network'), ('random', 'Random rec.'), ('clustering', 'Coop. clustering'),
        ('encouragement', 'Encourag. planner'), ('neutral', 'Neutral planner'), ('maxconn', 'Max connectivity')]


def fig4():
    P = pd.read_csv(f'{RD}/sim_policy.csv'); HF = {h['cond']: h for h in EMP['human_final']}
    fig = plt.figure(figsize=(W2, 5.0))
    gs = fig.add_gridspec(2, 3, hspace=0.62, wspace=0.95, left=0.085, right=0.98, top=0.93, bottom=0.09)
    # (a) MAE profile
    ax = fig.add_subplot(gs[0, 0]); rows = []
    for w, c in (('pub', CPUB), ('refit', CREF)):
        g = P[(P.world == w) & (P.acc == 'referent') & (P.lam == 1) & (P.bk_mult == 1)]
        ks = np.sort(g.kappa.unique()); mae = []
        for k in ks:
            gk = g[np.isclose(g.kappa, k)].set_index('planner')
            mae.append(np.mean([abs(gk.loc[s, 'final_obs'] - HF[l]['mean']) for s, l in COND]))
        ax.plot(ks, mae, color=c, label='published' if w == 'pub' else 'refit')
        rows += [dict(calibration=w, kappa=a, mae6=b) for a, b in zip(ks, mae)]
        fz = RES['frozen_prediction'][w]['six']; ax.plot(fz['kappa'], fz['mae'], 'D', color=c, ms=4, mfc='white')
    ax.plot([], [], 'D', color=GREY, ms=4, mfc='white', label='κ frozen at causal\ncomposition estimate')
    ax.set_xlabel(r'$\kappa$'); ax.set_ylabel('Mean absolute error,\nfinal cooperation (6 conditions)')
    ax.set_ylim(0.03, 0.36)
    ax.set_title('Aggregate fit (in-sample)'); ax.legend(loc='upper left', bbox_to_anchor=(0.0, 1.01), fontsize=5.6, handlelength=1.4)
    letter(ax, 'a'); src('Fig4a_mae_profile', pd.DataFrame(rows))
    # (b) LOCO
    ax = fig.add_subplot(gs[0, 1]); rows = []
    fams = [('untuned', r'$\kappa$ = 1, untuned'), ('kappa', r'tune $\kappa$'), ('bk_at_kappa1', r'tune degree, $\kappa$ = 1'),
            ('kappa_lambda', r'tune $\kappa$ and $\lambda$')]
    for j, (f, nm) in enumerate(fams):
        for w, c, off in (('pub|referent', CPUB, -0.17), ('refit|referent', CREF, 0.17)):
            L = RES['loco'][w]; v = L['untuned_kappa1'] if f == 'untuned' else L[f]['cv_mae']
            ax.barh(j + off, v, 0.32, color=c, lw=0)
            rows.append(dict(calibration=w, family=f, loco_mae=v))
    ax.set_yticks(range(len(fams))); ax.set_yticklabels([f[1] for f in fams]); ax.invert_yaxis()
    ax.set_xlabel('Leave-one-condition-out MAE'); ax.set_title('Out-of-condition prediction')
    letter(ax, 'b', dx=-0.75); src('Fig4b_loco', pd.DataFrame(rows))
    # (c) human vs simulated final cooperation
    ax = fig.add_subplot(gs[0, 2]); rows = []
    for j, (s, l) in enumerate(COND):
        h = HF[l]
        ax.errorbar(h['mean'], j, xerr=[[h['mean'] - h['boot_lo']], [h['boot_hi'] - h['mean']]], fmt='o', color=CH, ms=3.6, lw=0.9)
        g = P[(P.world == 'pub') & (P.acc == 'referent') & (P.lam == 1) & (P.bk_mult == 1) & (P.planner == s)]
        k1 = g[np.isclose(g.kappa, 1.0)].final_obs.iloc[0]; fz = RES['frozen_prediction']['pub']['six']['pred'][s]
        ax.plot(k1, j - 0.22, 's', color=CPUB, ms=3.4, mfc='white'); ax.plot(fz, j + 0.22, 's', color=CPUB, ms=3.4)
        rows.append(dict(condition=l, human=h['mean'], boot_lo=h['boot_lo'], boot_hi=h['boot_hi'], n_groups=h['n_groups'],
                         sim_pub_kappa1=k1, sim_pub_frozen=fz))
    ax.set_yticks(range(6)); ax.set_yticklabels([c[1] for c in COND]); ax.set_ylim(5.55, -2.35)
    ax.set_xlabel('Final-round cooperation'); ax.set_xlim(-0.02, 1.05); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.set_title('Group outcomes (published)')
    ax.plot([], [], 'o', color=CH, ms=3.6, label='human (bootstrap 95% CI)'); ax.plot([], [], 's', color=CPUB, ms=3.4, mfc='white', label=r'simulator, $\kappa$ = 1')
    ax.plot([], [], 's', color=CPUB, ms=3.4, label=r'simulator, frozen $\kappa$')
    ax.legend(loc='upper left', bbox_to_anchor=(-0.02, 1.02), fontsize=5.5, handlelength=1.1, labelspacing=0.25)
    letter(ax, 'c', dx=-0.75); src('Fig4c_group_outcomes', pd.DataFrame(rows))
    # (d,e) encouragement minus exclusion: final cooperation and capital
    rows = []
    for i, (met, yl, L) in enumerate((('final', 'Δ final cooperation (pp),\nencouragement − exclusion', 'd'),
                                      ('capital', 'Δ mean final capital,\nencouragement − exclusion', 'e'))):
        ax = fig.add_subplot(gs[1, i])
        for w, c in (('pub', CPUB), ('refit', CREF)):
            g = P[(P.world == w) & (P.acc == 'referent') & (P.lam == 1) & (P.bk_mult == 1)]
            a = g[g.planner == 'encouragement'].set_index('kappa'); b = g[g.planner == 'exclusion'].set_index('kappa')
            d = (a[met] - b[met]); se = np.sqrt(a[f'{met}_se'] ** 2 + b[f'{met}_se'] ** 2)
            sc = 100 if met == 'final' else 1
            ax.fill_between(d.index, sc * (d - 1.96 * se), sc * (d + 1.96 * se), color=c, alpha=0.18, lw=0)
            ax.plot(d.index, sc * d, color=c, label='published' if w == 'pub' else 'refit')
            rows += [dict(metric=met, calibration=w, kappa=k, diff=sc * v, mc_se=sc * s_) for k, v, s_ in zip(d.index, d.values, se.values)]
            acc = [x[0] for x in RES['grid2d'][w]['accepted2'] if abs(x[1] - 1) < 1e-9]
        ax.axhline(0, color='black', lw=0.5)
        J = pd.DataFrame(RES['joint']['refit|aligned']['two']); acc = J[J.p >= 0.05].kappa.values
        ax.axvspan(acc.min(), acc.max(), color=CREF, alpha=0.08, lw=0)
        ax.set_xlabel(r'$\kappa$ ($\lambda$ = 1)'); ax.set_ylabel(yl)
        ax.set_title('Cooperation ranking depends on κ' if met == 'final' else 'Capital ranking depends on κ')
        if i == 0: ax.legend(loc='upper left', fontsize=S3)
        letter(ax, L)
    src('Fig4de_enc_minus_exclusion', pd.DataFrame(rows))
    # (f) over the admissible (kappa, lambda) set
    ax = fig.add_subplot(gs[1, 2]); rows = []
    for w, c, mk in (('pub', CPUB, 'o'), ('refit', CREF, 's')):
        A = pd.DataFrame(RES['policy'][w]['admissible_set'])
        ax.plot(A.d_capital, 100 * A.d_final, mk, color=c, ms=3.6, mfc='white' if w == 'pub' else c,
                label=f'{"published" if w == "pub" else "refit"} ({len(A)} cells)')
        A['calibration'] = w; rows.append(A)
    ax.axhline(0, color='black', lw=0.5); ax.axvline(0, color='black', lw=0.5)
    ax.set_xlabel('Δ mean final capital'); ax.set_ylabel('Δ final cooperation (pp)')
    ax.set_title(r'Admissible ($\kappa$, $\lambda$) worlds'); ax.legend(loc='upper left', fontsize=S3)
    ax.margins(0.12)
    letter(ax, 'f'); src('Fig4f_admissible_set', pd.concat(rows))
    fig.savefig(f'{OD}/Fig4.pdf'); fig.savefig(f'{OD}/Fig4.png'); plt.close(fig)


# ================================================================ Supplementary figures
def sfig1():
    """Estimator recovery and bootstrap coverage in simulated data."""
    SM = pd.read_csv(f'{RD}/sim_map.csv'); CV = pd.read_csv(f'{RD}/sim_coverage.csv')
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4)); plt.subplots_adjust(left=0.08, right=0.98, bottom=0.2, top=0.86, wspace=0.42)
    d = SM[(SM['align'] == 'aligned') & (SM.design == 'rand_enc') & (SM.world == 'pub')]
    rows = []
    for col, tcol, c, nm in (('tsls_compD', 'true_compD', CD, 'last D'), ('tsls_compC', 'true_compC', CC, 'last C')):
        g = d.groupby('kappa'); ax = axs[0]
        ax.plot(g[col].mean().index, 100 * g[col].mean(), color=c, label=f'2SLS mean, {nm}')
        ax.plot(g[tcol].mean().index, 100 * g[tcol].mean(), '--', color=c, label=f'feasible AME, {nm}')
        rows += [dict(series=nm, kappa=k, tsls_mean=100 * a, feasible_ame=100 * b) for k, a, b in zip(g[col].mean().index, g[col].mean(), g[tcol].mean())]
    axs[0].set_xlabel(r'$\kappa$'); axs[0].set_ylabel('Composition effect (pp)'); axs[0].set_ylim(-0.3, 12.6)
    axs[0].legend(fontsize=5.4, loc='upper left', labelspacing=0.22, handlelength=1.5)
    axs[0].set_title('Recovery (published, aligned)'); letter(axs[0], 'a')
    ax = axs[1]
    d = SM[(SM['align'] == 'aligned') & (SM.design == 'rand_enc')]
    for w, c in (('pub', CPUB), ('refit', CREF)):
        g = d[d.world == w].groupby('kappa').cf_kappa.median(); ax.plot(g.index, g.values, color=c, label='published' if w == 'pub' else 'refit')
    ax.plot([0, 1.5], [0, 1.5], ':', color='black', lw=0.6); ax.set_xlabel(r'True $\kappa$'); ax.set_ylabel('Control-function logit ratio (median)')
    ax.set_title('Logit ratio tracks κ'); ax.legend(fontsize=S3); letter(ax, 'b')
    ax = axs[2]; rows2 = []
    for des, mk in (('rand_enc', 'o'), ('random', 's')):
        for tgt, c in (('compD', CD), ('compC', CC), ('gcD', GREY)):
            g = CV[(CV.design == des)]
            cov = g.groupby('kappa').apply(lambda x: np.mean((x[f'lo_{tgt}'] <= x[f'true_{tgt}']) & (x[f'true_{tgt}'] <= x[f'hi_{tgt}'])))
            ax.plot(cov.index + (0.015 if des == 'random' else -0.015), cov.values, mk, color=c, ms=3.4, mfc='white' if des == 'random' else c)
            rows2 += [dict(design=des, target=tgt, kappa=k, coverage_feasible=v, reps=int((g.kappa == k).sum())) for k, v in cov.items()]
    ax.axhline(0.95, color='black', lw=0.6, ls=':'); ax.set_ylim(0.70, 1.005); ax.set_xlim(0.22, 1.08); ax.set_xlabel(r'$\kappa$')
    ax.set_ylabel('Coverage of feasible AME'); ax.set_title('95% bootstrap CI coverage')
    for nm, c in (('composition D', CD), ('composition C', CC), ('gain C | D', GREY)): ax.plot([], [], 'o', color=c, ms=3.4, label=nm)
    ax.plot([], [], 'o', color='black', ms=3.4, label='primary design'); ax.plot([], [], 's', color='black', ms=3.4, mfc='white', label='random rec. only')
    ax.legend(fontsize=5.3, loc='lower center', bbox_to_anchor=(0.52, 0.0), ncol=2, columnspacing=0.6, handletextpad=0.35, labelspacing=0.25); letter(ax, 'c')
    src('SuppFig1ab_recovery', pd.DataFrame(rows)); src('SuppFig1c_coverage', pd.DataFrame(rows2))
    fig.savefig(f'{OD}/SuppFig1.pdf'); fig.savefig(f'{OD}/SuppFig1.png'); plt.close(fig)


def sfig2():
    """Structural maximum likelihood: recovery, bootstrap distribution, quadrature."""
    MR = pd.read_csv(f'{RD}/sim_mle_recovery.csv'); SF = pd.read_csv(f'{RD}/struct_fits_human.csv')
    CK = pd.read_csv(f'{RD}/struct_checks.csv')
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4)); plt.subplots_adjust(left=0.08, right=0.98, bottom=0.2, top=0.86, wspace=0.42)
    ax = axs[0]
    for w, c, off in (('pub', CPUB, -0.012), ('refit', CREF, 0.012)):
        g = MR[MR.world == w].groupby('kappa').mle_kappa
        ax.errorbar(g.median().index + off, g.median(), yerr=[g.median() - g.quantile(0.05), g.quantile(0.95) - g.median()], fmt='o',
                    color=c, ms=3.4, lw=0.8, label='published' if w == 'pub' else 'refit')
    ax.plot([0, 1.1], [0, 1.1], ':', color='black', lw=0.6); ax.set_xlabel(r'True $\kappa$'); ax.set_ylabel(r'MLE $\hat\kappa$ (median, 90% range)')
    ax.legend(fontsize=S3); ax.set_title('MLE recovers κ when model is true'); letter(ax, 'a')
    ax = axs[1]
    for sub, c in (('pooled', CH), ('primary', CD)):
        b = SF[(SF.subset == sub) & (SF.b >= 0)].kappa; out = int((b > 1.3).sum())
        ax.hist(b[b <= 1.3], bins=np.linspace(0.55, 1.3, 46), color=c, alpha=0.5,
                label=f'{sub} (B = {len(b)}' + (f'; {out} > 1.3 not shown)' if out else ')'))
    ax.set_xlabel(r'Bootstrap $\hat\kappa$'); ax.set_ylabel('Count'); ax.set_ylim(0, 375)
    ax.legend(loc='upper left', fontsize=5.6); ax.set_title('Observational MLE on human data')
    letter(ax, 'b')
    ax = axs[2]
    for sub, c in (('pooled', CH), ('primary', CD)):
        g = CK[(CK.subset == sub) & (CK.start == 0) & (CK.b < 0)].sort_values('nq')
        ax.plot(g.nq, g.kappa, 'o-', color=c, ms=3.4, label=sub)
    ax.set_xscale('log', base=2); ax.set_xticks([24, 48, 64, 96, 128]); ax.set_xticklabels(['24', '48', '64', '96', '128'])
    ax.set_xlabel('Gauss–Hermite nodes'); ax.set_ylabel(r'$\hat\kappa$'); ax.legend(fontsize=S3); ax.set_title('Quadrature sensitivity')
    letter(ax, 'c')
    src('SuppFig2a_mle_recovery', MR); src('SuppFig2c_quadrature', CK)
    fig.savefig(f'{OD}/SuppFig2.pdf'); fig.savefig(f'{OD}/SuppFig2.png'); plt.close(fig)


def sfig3():
    """Round-by-round cooperation: human groups versus the simulator."""
    T = json.load(open(f'{RD}/sim_policy_traj.json')); panel = pd.read_csv(f'{RD}/panel.csv')
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.9), sharex=True, sharey=True)
    plt.subplots_adjust(left=0.08, right=0.98, bottom=0.11, top=0.9, wspace=0.08, hspace=0.35)
    rows = []
    kz = RES['frozen_prediction']['pub']['six']['kappa']
    kz_grid = round(round(kz / 0.05) * 0.05, 2)
    for ax, (s, l) in zip(axs.flat, COND):
        d = panel[panel.cond == l]
        hum = d.groupby(['group', 't']).s.mean().groupby('t').mean()
        last = d[d.t == d.t.max()].groupby('group').y.mean().mean(); hum.loc[d.t.max() + 1] = last
        ax.plot(hum.index + 1, hum.values, 'o-', color=CH, ms=2.4, lw=0.9, label='human')
        for k, ls in ((1.0, '--'), (kz_grid, '-')):
            key = f'pub|referent|{s}|{k}|1.0|1.0'
            if key in T:
                ax.plot(range(1, len(T[key]) + 1), T[key], ls, color=CPUB, lw=0.9, label=fr'simulator $\kappa$ = {k:g}')
                rows += [dict(condition=l, source=f'sim_kappa_{k:g}', round=i + 1, coop=v) for i, v in enumerate(T[key])]
        rows += [dict(condition=l, source='human', round=int(i) + 1, coop=v) for i, v in hum.items()]
        ax.set_title(l)
    for ax in axs[1]:
        ax.set_xlabel('Round'); ax.set_xticks([1, 3, 5, 7, 9, 11, 13, 15])
    for ax in axs[:, 0]: ax.set_ylabel('Cooperation')
    axs[0, 0].legend(fontsize=S3, loc='lower left')
    src('SuppFig3_trajectories', pd.DataFrame(rows))
    fig.savefig(f'{OD}/SuppFig3.pdf'); fig.savefig(f'{OD}/SuppFig3.png'); plt.close(fig)


if __name__ == '__main__':
    for f in (fig1, fig2, fig3, fig4, sfig1, sfig2, sfig3):
        f(); print('ok', f.__name__, flush=True)
