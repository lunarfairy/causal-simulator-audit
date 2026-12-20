"""Behavioural calibrations ("worlds") used in the simulations.

pub   : the published training simulator of McKee et al. (2023, SI Tables 1 and 3).
refit : random-intercept maximum-likelihood fit of the same model to all seven conditions of the audited
        human panel (run_struct.py, pooled fit; kappa is then varied on the grid), with uptake
        probabilities estimated from the 6,696 decided recommendations of the random-recommendation
        condition.
PHI8  : empirical uptake by (valence, referent last action, decider last action), random-recommendation
        condition; used by the 'decider' acceptance mode in both worlds.
"""
import numpy as np
import sim_pilot as sp

MU0 = -0.304
PHI8 = {(-1, 0, 0): 0.667897, (-1, 0, 1): 0.832138,
        (-1, 1, 0): 0.122655, (-1, 1, 1): 0.061244,
        (1, 0, 0): 0.365449, (1, 0, 1): 0.184713,
        (1, 1, 0): 0.938679, (1, 1, 1): 0.884901}
WORLDS = {
    'pub': dict(R1=(1.807, 0.818), RL=(-0.010, -0.193, 0.370, 1.521), SD=2.410,
                PHI={(-1, 0): 0.774, (-1, 1): 0.085, (1, 0): 0.287, (1, 1): 0.909}),
    'refit': dict(R1=(1.586545, 0.706113), RL=(-0.161615, -0.229740, 0.186393, 4.087796),
                  SD=3.173218,
                  PHI={(-1, 0): 0.760291, (-1, 1): 0.076536, (1, 0): 0.273171, (1, 1): 0.908587}),
}


def use_world(name, acc='referent'):
    w = WORLDS[name]
    sp.R1, sp.RL, sp.SD_TH, sp.PHI, sp.MU_TH = w['R1'], w['RL'], w['SD'], w['PHI'], MU0
    sp.PHI8 = PHI8
    sp.ACC_MODE = acc
