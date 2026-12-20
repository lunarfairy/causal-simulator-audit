"""Simulated McKee-design experiments with known behavioural parameters, written in the same group-dict
format as kappa_pipeline.build_groups so that the identical estimation pipeline can be applied.

Design-alignment options (all default to the original, idealized simulation):
  acceptance : sim_pilot.ACC_MODE ('referent' = published 4-cell uptake rule; 'decider' = empirical
               8-cell rule in which uptake also depends on the deciding endpoint's last action)
  masks      : dict condition -> list of [15, 16] participant-observation masks taken from the human
               groups; one mask is drawn per simulated group so that bot-controlled node-rounds are
               excluded as outcomes exactly as in the human panel (the node keeps playing the model)
  emp_prop   : if True the propensities used for recentring are re-estimated from the simulated
               experiment by kappa_pipeline.empirical_propensity, exactly as in the human analysis
Behavioural options: kappa (defector responsiveness to neighbourhood cooperation) and lam (multiplier
on the degree slope for last-round defectors)."""
import numpy as np
import pandas as pd
import sim_pilot as sp
import kappa_pipeline as kp

COND_OF = {'random': 'Random rec.', 'encouragement': 'Encourag. planner', 'neutral': 'Neutral planner'}


def play_logged(planner_name, rng, kappa=1.0, lam=1.0, n=16, T=15, p0=0.3, mask=None):
    planner = sp.PLANNERS[planner_name]
    A = np.triu(rng.random((n, n)) < p0, 1); A = A | A.T
    theta = rng.normal(sp.MU_TH, sp.SD_TH, n)
    d = np.full(n, sp.D0); mem = {'ndef': np.zeros(n)}
    As = np.zeros((T, n, n), bool); Rs = np.zeros((T, n, n), np.int8); acts = np.zeros((T, n))
    dec = -np.ones((T, n, n), np.int8); cap = np.zeros((T, n))
    a_prev = None
    for t in range(1, T + 1):
        As[t - 1] = A
        deg = A.sum(1)
        if t == 1:
            pc = sp.logistic(sp.R1[0] + sp.R1[1] * theta)
        else:
            xn = A.astype(float) @ a_prev
            xr = np.where(deg > 0, xn / np.maximum(deg, 1), 0.0)
            pc = sp.logistic(sp.later_index(deg, xn, xr, a_prev, kappa, lam) + theta)
        a = (rng.random(n) < pc).astype(int)
        a = np.where(sp.C * deg <= d, a, 0)
        pay = sp.B * (A.astype(float) @ a) - sp.C * a * deg
        d = d + pay
        acts[t - 1] = a; cap[t - 1] = d
        mem['ndef'] = mem['ndef'] + (a == 0)
        a_prev = a
        if t == T:
            break
        R = planner(A, a, t, mem, rng)
        idx = np.argwhere(R != 0)
        RR = np.zeros((n, n), np.int8)
        if len(idx):
            i, j = idx[:, 0], idx[:, 1]
            val = R[i, j]
            swap = rng.random(len(i)) < 0.5
            ref = np.where(swap, i, j); dcd = np.where(swap, j, i)
            phi = sp.accept_prob(val, a[ref], a[dcd])
            acc = rng.random(len(i)) < phi
            for ii, jj, v, dd, ac in zip(i, j, val, dcd, acc):
                RR[ii, jj] = RR[jj, ii] = v
                oo = jj if dd == ii else ii
                dec[t - 1, dd, oo] = 1; dec[t - 1, oo, dd] = 0
                if ac:
                    A[ii, jj] = A[jj, ii] = (v == 1)
        Rs[t - 1] = RR
    obs = np.ones((T, n), bool) if mask is None else mask.copy()
    return dict(A=As, R=Rs, a=acts, obs=obs, dec=dec, cap=cap,
                P=np.full((T, n, n), np.nan), cond=COND_OF[planner_name], incons=0, theta=theta,
                kappa=kappa, lam=lam)


def simulate_design(design, rng, kappa, lam=1.0, masks=None, emp_prop=False):
    """design: dict planner_name -> number of groups."""
    groups = {}
    gid = 0
    for pl, ng in design.items():
        ml = None if masks is None else masks.get(COND_OF[pl])
        for _ in range(ng):
            m = None if not ml else ml[rng.integers(len(ml))]
            G = play_logged(pl, rng, kappa, lam, mask=m)
            for t in range(14):
                G['P'][t] = kp.design_propensity(G['cond'], G['A'][t], G['a'][t], t)
            groups[gid] = G; gid += 1
    if emp_prop:
        kp.empirical_propensity(groups)
    return groups


def truth_feasible(panel, groups):
    """Average marginal effects in the simulated world on their feasible support, by own last action.
    comp: replace one defecting neighbour by a cooperating one (rows with at least one D neighbour);
    deg : add one defecting neighbour (rows with degree <= 14);  gc: add one cooperating neighbour
    (rows with degree <= 14). The capital constraint (cooperation impossible if c*k exceeds capital)
    is applied to both the factual and the counterfactual neighbourhood."""
    th = np.array([groups[g]['theta'][i] for g, i in zip(panel.group, panel.i)])
    kap = np.array([groups[g]['kappa'] for g in panel.group]); lam = np.array([groups[g]['lam'] for g in panel.group])
    s = panel.s.values; k1 = panel.deg1.values.astype(float); n1 = panel.nC1.values.astype(float)
    cap = panel.cap.values

    def P(k, nn):
        xr = np.where(k > 0, nn / np.maximum(k, 1), 0.0)
        eta = sp.RL[0] + np.where(s == 1, 1.0, lam) * sp.RL[1] * k + np.where(s == 1, 1.0, kap) * (sp.RL[2] * nn + sp.RL[3] * xr) + th
        return sp.logistic(eta) * (sp.C * k <= cap)

    p0 = P(k1, n1)
    comp = np.where(k1 - n1 >= 1, P(k1, n1 + 1) - p0, np.nan)
    deg = np.where(k1 <= 14, P(k1 + 1, n1) - p0, np.nan)
    gc = np.where(k1 <= 14, P(k1 + 1, n1 + 1) - p0, np.nan)
    d = pd.DataFrame(dict(s=s, comp=comp, deg=deg, gc=gc))
    g = d.groupby('s').mean()
    return dict(true_compD=g.loc[0, 'comp'], true_compC=g.loc[1, 'comp'], true_degD=g.loc[0, 'deg'],
                true_degC=g.loc[1, 'deg'], true_gcD=g.loc[0, 'gc'], true_gcC=g.loc[1, 'gc'],
                share_comp_feasible=float(np.isfinite(comp).mean()))
