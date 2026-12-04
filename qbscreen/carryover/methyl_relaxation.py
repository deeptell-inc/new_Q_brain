#!/usr/bin/env python3
"""Relaxation between cycles of the spin orders of a rotating methyl group of the flavin.

The three protons of a methyl group sit on the three hydrogen positions of the structure. The group jumps among
its three orientations about its axis (a jump permutes cyclically which proton is on which position), so that the
part of every dipolar coupling that changes with the orientation of the group has the correlation function
exp(-t / tau_rot), and the protein tumbles isotropically with correlation time tau_c >> tau_rot. At 50 microtesla
all spectral densities equal their correlation time, and second-order relaxation theory gives for an order O

    rate(O) = tau_c <-Tr([Hbar, O]^2)> / Tr O^2  +  tau_f (1/3) sum_c <-Tr([H_c - Hbar, O]^2)> / Tr O^2 ,

with H_c the dipolar Hamiltonian in orientation c of the group, Hbar its mean over the three orientations,
1 / tau_f = 1 / tau_rot + 1 / tau_c, and < > the average over the orientations of the molecule (60 rotations of
the icosahedral group). H contains the couplings within the group and to every other hydrogen of
flavin_cluster.json; the other hydrogens are rigid and unpolarised, so that their contributions add.

Orders: the polarisation of all three protons alike and of one proton, the totally symmetric scalar order
-sum_{i<j} I_i.I_j (the population difference between total spin 1/2 and 3/2) and the scalar order of one pair.
tau_rot is a parameter. Not included: spin-rotation relaxation, couplings to 14N and 13C, hindered or non-ideal
rotation, internal motion of the neighbours (the other methyl group is rigid here), and the scalar couplings.

    python3 qbscreen/carryover/methyl_relaxation.py [job ...]
"""
import json
import pathlib
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)      # spurious floating-point flags of the BLAS matmul

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import between_cycles as bc                                     # noqa: E402  (tau_c, coupling constant, spin operators, rotations)

OUT = HERE / "methyl_relaxation.json"
CLUSTER = json.loads((HERE / "flavin_cluster.json").read_text())
XYZ = {p["label"]: np.array(p["xyz"]) for p in CLUSTER["protons"]}
GROUPS = {"C8 methyl": ("FAD:H81", "FAD:H82", "FAD:H83"), "C7 methyl": ("FAD:H71", "FAD:H72", "FAD:H73")}
TAU_C, K = bc.TAU_C, bc.K_HH
TAU_ROT_PS = (5.0, 20.0, 100.0)
ORDERS = ("P_all", "P_one", "X_sym", "X_pair")
INTRA = ((0, 1), (0, 2), (1, 2)); EXT = ((0, 3), (1, 3), (2, 3))


def save(key, value):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = value
    OUT.write_text(json.dumps(res, indent=1))


def orders(S):
    dot = lambda i, j: sum(S[i][m] @ S[j][m] for m in range(3))
    return dict(P_all=2 * (S[0][2] + S[1][2] + S[2][2]), P_one=2 * S[0][2], X_sym=-(dot(0, 1) + dot(0, 2) + dot(1, 2)), X_pair=-dot(0, 1))


def quadratic(S, pairs, O):
    """Q with -Tr([H, O]^2) / Tr O^2 = d.Q.d for H = sum_p sum_ab D_p[a, b] I_i^a I_j^b and d the tensors D_p flattened."""
    C = [bc.comm(S[i][a] @ S[j][b], O) for i, j in pairs for a in range(3) for b in range(3)]
    return -np.array([[np.trace(x @ y).real for y in C] for x in C]) / np.trace(O @ O).real


S3, S4 = bc.space((2, 2, 2)), bc.space((2, 2, 2, 2))
Q_INTRA = {k: quadratic(S3, INTRA, O) for k, O in orders(S3).items()}
Q_EXT = {k: quadratic(S4, EXT, O) for k, O in orders(S4).items()}


def tensor(r):
    d = np.linalg.norm(r); u = r / d
    return (K / d ** 3) * (np.eye(3) - 3 * np.outer(u, u))


def mean_form(Q, D):
    """Average over the orientations of the molecule of d.Q.d, for the tensors D (n_pairs, 3, 3)."""
    d = np.einsum("rab,pbc,rdc->rpad", bc.ROT, D, bc.ROT).reshape(len(bc.ROT), -1)
    return float(np.einsum("ri,ij,rj->", d, Q, d) / len(bc.ROT))


def parts(sites, x=None):
    """Tensors of the three orientations of the group: couplings within it (x None) or to a hydrogen at x."""
    if x is None:
        return np.array([[tensor(sites[(j + c) % 3] - sites[(i + c) % 3]) for i, j in INTRA] for c in range(3)])
    return np.array([[tensor(x - sites[(i + c) % 3]) for i in range(3)] for c in range(3)])


def forms(Q, D):
    """Per unit correlation time: the orientation-averaged couplings (slow), their fluctuation (fast), and the rigid group."""
    Dbar = D.mean(0)
    return dict(slow=mean_form(Q, Dbar), fast=float(np.mean([mean_form(Q, Dc - Dbar) for Dc in D])), rigid=mean_form(Q, D[0]))


def group(name, cutoff=16.0):
    labs = GROUPS[name]; sites = [XYZ[k] for k in labs]; centre = np.mean(sites, axis=0)
    ext = [(lab, x) for lab, x in XYZ.items() if lab not in labs and np.linalg.norm(x - centre) <= cutoff]
    intra = {o: forms(Q_INTRA[o], parts(sites)) for o in ORDERS}
    outer = {o: dict(slow=0.0, fast=0.0, rigid=0.0) for o in ORDERS}; single = []
    for lab, x in ext:
        D = parts(sites, x); f = {o: forms(Q_EXT[o], D) for o in ORDERS}
        for o in ORDERS:
            for k in f[o]:
                outer[o][k] += f[o][k]
        single.append(dict(label=lab, distance=float(np.linalg.norm(x - centre)), X_sym_fast=f["X_sym"]["fast"], P_all_slow=f["P_all"]["slow"]))
    return labs, sites, centre, ext, intra, outer, single


def rates(intra, outer, tau_rot):
    """Rates (s^-1) of each order, split into the contributions of the couplings within the group and to the other hydrogens."""
    tf = 1.0 / (1.0 / tau_rot + 1.0 / TAU_C); out = {}
    for o in ORDERS:
        c = dict(intra_tau_c=TAU_C * intra[o]["slow"], intra_tau_rot=tf * intra[o]["fast"], external_tau_c=TAU_C * outer[o]["slow"], external_tau_rot=tf * outer[o]["fast"])
        tot = sum(c.values()); out[o] = dict(rate=tot, time_s=1.0 / tot, contributions=c)
    return out


# ---------------------------------------------------------------------------------------------------------
def validate():
    """Two rigid protons against b^2 tau_c and against the rate matrix of between_cycles.py; the averaged group; linearity."""
    r = np.array([0.3, -0.9, 1.5]); b2t = (K / np.linalg.norm(r) ** 3) ** 2 * TAU_C; S2 = bc.space((2, 2))
    dot = sum(S2[0][m] @ S2[1][m] for m in range(3)); D = np.array([tensor(r)])
    two = {k: TAU_C * mean_form(quadratic(S2, ((0, 1),), O), D) / b2t for k, O in dict(P_one=2 * S2[0][2], P_both=2 * (S2[0][2] + S2[1][2]), X=-dot).items()}
    M = bc.rate_matrix((2, 2), [(0, 1, r, K)])
    sites = [XYZ[k] for k in GROUPS["C8 methyl"]]; intra = {o: forms(Q_INTRA[o], parts(sites)) for o in ORDERS}
    x = sites[0] + np.array([2.0, 1.0, -1.5]); outer = {o: forms(Q_EXT[o], parts(sites, x)) for o in ORDERS}
    tf = lambda t: 1.0 / (1.0 / t + 1.0 / TAU_C); a, b = rates(intra, outer, 5e-12), rates(intra, outer, 100e-12)
    out = dict(two_protons=dict(single_over_b2tau=float(two["P_one"]), both_over_b2tau=float(two["P_both"]), scalar_order_over_b2tau=float(two["X"]),
                                single_against_rate_matrix=float(TAU_C * mean_form(quadratic(S2, ((0, 1),), 2 * S2[0][2]), D) / M[0, 0] - 1)),
               averaged_group=dict(X_sym_slow_over_b2=intra["X_sym"]["slow"] / (K / 1.78 ** 3) ** 2, X_pair_slow_over_b2=intra["X_pair"]["slow"] / (K / 1.78 ** 3) ** 2,
                                   P_all_slow_over_b2=intra["P_all"]["slow"] / (K / 1.78 ** 3) ** 2),
               external_averaged_X_sym=float(forms(Q_EXT["X_sym"], parts(sites, x))["slow"] / forms(Q_EXT["P_all"], parts(sites, x))["slow"]),
               linearity=dict(tau_f_over_tau_rot_at_100ps=float(tf(100e-12) / 100e-12),
                              X_sym_rate_ratio_100ps_to_5ps_over_tau_f_ratio=float(b["X_sym"]["rate"] / a["X_sym"]["rate"] / (tf(100e-12) / tf(5e-12))),
                              P_all_change_5ps_to_100ps=float(b["P_all"]["rate"] / a["P_all"]["rate"] - 1)))
    assert abs(two["P_one"] - 1) < 1e-10 and abs(two["P_both"] - 1.5) < 1e-10 and abs(two["X"]) < 1e-10 and abs(out["two_protons"]["single_against_rate_matrix"]) < 1e-10, out
    assert abs(out["averaged_group"]["X_sym_slow_over_b2"]) < 1e-10 and abs(out["external_averaged_X_sym"]) < 1e-10, out
    assert abs(out["linearity"]["X_sym_rate_ratio_100ps_to_5ps_over_tau_f_ratio"] - 1) < 1e-10, out
    print("  ", out)
    return out


def methyl():
    """Decay rates of the orders of each methyl group for the three values of tau_rot and for a rigid group."""
    out = dict(tau_c_s=TAU_C, tau_rot_ps=list(TAU_ROT_PS))
    for name in GROUPS:
        labs, sites, centre, ext, intra, outer, single = group(name)
        row = dict(protons=list(labs), distances_within_group=[float(np.linalg.norm(sites[j] - sites[i])) for i, j in INTRA], n_external=len(ext),
                   per_unit_correlation_time=dict(intra=intra, external=outer),
                   rotating={f"{t:g} ps": rates(intra, outer, t * 1e-12) for t in TAU_ROT_PS},
                   rigid={o: dict(rate=TAU_C * (intra[o]["rigid"] + outer[o]["rigid"]), time_s=1.0 / (TAU_C * (intra[o]["rigid"] + outer[o]["rigid"])),
                                  contributions=dict(intra=TAU_C * intra[o]["rigid"], external=TAU_C * outer[o]["rigid"])) for o in ORDERS},
                   cutoff={f"{c:g}": {o: rates(*group(name, c)[4:6], 20e-12)[o]["rate"] for o in ORDERS} for c in (4.0, 6.0, 8.0, 10.0, 12.0)},
                   largest_for_symmetric_order=sorted(single, key=lambda s: -s["X_sym_fast"])[:6], largest_for_polarisation=sorted(single, key=lambda s: -s["P_all_slow"])[:6],
                   distance_of_cluster_centres=dict(H6=float(np.linalg.norm(centre - XYZ["FAD:H6"])),
                                                    nearest_beta_proton=float(min(np.linalg.norm(centre - XYZ[k]) for k in ("TRP342:HB2", "TRP342:HB3")))))
        out[name] = row
        print(f"  {name} ({', '.join(labs)}), {len(ext)} other hydrogens")
        for lab, r in list(row["rotating"].items()) + [("rigid", row["rigid"])]:
            print(f"    {lab:>7}: " + "  ".join(f"{o} {r[o]['rate']:.3g} /s ({r[o]['time_s'] * 1e3:.3g} ms)" for o in ORDERS))
        r = row["rotating"]["20 ps"]
        print("    20 ps, contributions (/s): " + "  ".join(f"{o} " + "/".join(f"{v:.3g}" for v in r[o]["contributions"].values()) for o in ORDERS)
              + "   [intra tau_c / intra tau_rot / external tau_c / external tau_rot]")
        print("    cut-off (A) at 20 ps: " + "  ".join(f"{c}: X_sym {v['X_sym']:.3g}, P_all {v['P_all']:.4g}" for c, v in row["cutoff"].items()))
    return out


JOBS = {"validate": validate, "methyl": methyl}

if __name__ == "__main__":
    for job in (sys.argv[1:] or list(JOBS)):
        print(job, flush=True)
        save(job, JOBS[job]())
