#!/usr/bin/env python3
"""Two spin-1/2 nuclei carried through repeated cycles of a radical pair in which every pair recombines.

The model is that of Rishabh, Zadeh-Haghighi and Simon, arXiv:2611.17497: a singlet-born pair of radicals A and B,
one spin-1/2 nucleus on each with an isotropic hyperfine coupling, electron Zeeman interaction, singlet and triplet
recombination (Haberkorn, k_S and k_T), isotropic relaxation of each electron spin at rate r, no nuclear relaxation.
Both products return to the ground state with their nuclear spin state, which is the input of the next cycle.

Here the cycle is written as in spin_orders.py: a linear map on the nuclear state per pair formed, resolved into
the orders generated (g), the retention matrix (R) and the sensitivity of the singlet yield (e). The jobs are

    reproduce   the four examples of Fig. S4 of that paper (singlet yield, purity and logarithmic negativity
                over ten cycles), the steady state, and checks
    orders      g, R, e, the reciprocity relation and the contributions to the yield change for each example
    controls    what the size of the effect depends on: which radical carries the nuclei, which product keeps
                its nuclear spin order, the kinetics, and a loss between cycles
    pair_models the closed cycle with the kinetics of the reference model for a sequence of spin systems
    selection   the molecules that recombine in every cycle, followed exactly for two nuclei on one radical

    python3 qbscreen/carryover/two_channel_cycle.py [job ...]
"""
import json
import pathlib
import sys
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1])); sys.path.insert(0, str(HERE))
import polarisation_map as pm                                   # noqa: E402
from qbscreen.general_spin import spin_matrices, embed          # noqa: E402
from qbscreen.axial_tensor_model import MT                      # noqa: E402

OUT = HERE / "two_channel_cycle.json"
DIMS = (2, 2, 2, 2)                                              # electron A, electron B, nucleus a, nucleus b
EXAMPLES = {"I": (0.1, 100.0), "II": (10.0, 40.0), "III": (60.0, 30.0), "IV": (20.0, 400.0)}     # (k_S, k_T) per microsecond
# Values read from Fig. S4 of arXiv:2611.17497 (singlet yield in cycles 1-4; purity and logarithmic negativity after
# cycle 1), with the accuracy to which the printed figure can be read.
READ = {"I": dict(yields=[0.00158, 0.00207, 0.00161, 0.00204], tol=4e-5, purity=0.57, negativity=0.56),
        "II": dict(yields=[0.237, 0.286, 0.267, 0.275], tol=2e-3, purity=0.47, negativity=0.40),
        "III": dict(yields=[0.6915, 0.702, 0.7065, 0.7083], tol=1e-3, purity=0.286, negativity=0.0),
        "IV": dict(yields=[0.222, 0.197, 0.211, 0.203], tol=2e-3, purity=0.415, negativity=0.265)}
S = [[embed(spin_matrices(0.5)[m], e, DIMS) for m in range(3)] for e in (0, 1)]
I2 = [[np.kron(o, np.eye(2)) for o in spin_matrices(0.5)], [np.kron(np.eye(2), o) for o in spin_matrices(0.5)]]
PS = 0.25 * np.eye(16) - sum(S[0][m] @ S[1][m] for m in range(3)); PT = np.eye(16) - PS
PS4 = 0.25 * np.eye(4) - sum(np.kron(o, o) for o in spin_matrices(0.5))
_dot = sum(I2[0][m] @ I2[1][m] for m in range(3))
ORDERS = dict(Pa=2 * I2[0][2], Pb=2 * I2[1][2], X=-_dot, Z=3 * I2[0][2] @ I2[1][2] - _dot,
              A=2 * (I2[0][0] @ I2[1][1] - I2[0][1] @ I2[1][0]))
NORM = {k: np.trace(o @ o).real for k, o in ORDERS.items()}
PARITY = dict(Pa=-1, Pb=-1, X=+1, Z=+1, A=+1)                    # under time reversal


def save(key, value):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = value
    OUT.write_text(json.dumps(res, indent=1))


def channels(kS, kT, B=50e-6, a=(1.0, 1.0), radical=(0, 1), r=1.0, kf=0.0):
    """Linear maps on the 4x4 nuclear state per pair formed: into the singlet product, the triplet product and the
    forward product (16 x 16 matrices on column-stacked nuclear operators). a in mT, rates per microsecond."""
    nu_e = pm.G_E * pm.MU_B * B / (pm.HBAR * 2 * np.pi * 1e6)
    Inuc = [[embed(spin_matrices(0.5)[m], 2 + i, DIMS) for m in range(3)] for i in (0, 1)]
    H = nu_e * (S[0][2] + S[1][2]) + sum(MT * a[i] * S[radical[i]][m] @ Inuc[i][m] for i in (0, 1) for m in range(3))
    L = pm.liouvillian(H, PS, PT, kS, kT, [(r, S[e][m]) for e in (0, 1) for m in range(3)] if r else [])
    lu = spla.splu((L - kf * sp.identity(256, format="csc")).tocsc())
    N = {c: np.zeros((16, 16), complex) for c in "STF"}
    for j in range(16):
        X = np.zeros(16, complex); X[j] = 1.0; X = X.reshape(4, 4, order="F")
        W = lu.solve(-np.kron(PS4, X).reshape(-1, order="F")).reshape(16, 16, order="F")
        N["S"][:, j] = (kS * pm._trace_e(PS @ W @ PS, 4)).reshape(-1, order="F")
        N["T"][:, j] = (kT * pm._trace_e(PT @ W @ PT, 4)).reshape(-1, order="F")
        N["F"][:, j] = (kf * pm._trace_e(W, 4)).reshape(-1, order="F")
    return N


_vec = lambda X: np.asarray(X, complex).reshape(-1, order="F")
_mat = lambda v: v.reshape(4, 4, order="F")
MIXED = _vec(np.eye(4) / 4)
TRACE = _vec(np.eye(4)).conj()                                   # TRACE @ vec(X) = Tr X


def cycle(N, keep="ST", lam=1.0):
    """One cycle per pair formed as a 16 x 16 matrix. Products in `keep` return with their nuclear state, the others
    return unpolarised. A fraction lam of every order then survives until the next pair is formed."""
    E = sum(N[c] for c in keep) + sum(np.outer(MIXED, TRACE @ N[c]) for c in "STF" if c not in keep)
    return lam * E + (1.0 - lam) * np.outer(MIXED, TRACE @ E)


def negativity(rho):
    pt = rho.reshape(2, 2, 2, 2).transpose(0, 3, 2, 1).reshape(4, 4)
    return float(np.log2(np.abs(np.linalg.eigvalsh((pt + pt.conj().T) / 2)).sum()))


def follow(N, E, n=10):
    """Singlet yield in cycles 1..n and the nuclear state after each, starting from unpolarised nuclei."""
    v = MIXED.copy(); ys, pur, neg = [], [], []
    for _ in range(n):
        ys.append(float((TRACE @ N["S"] @ v).real)); v = E @ v; rho = _mat(v)
        pur.append(float(np.trace(rho @ rho).real)); neg.append(negativity(rho))
    return ys, pur, neg


def steady_state(N, E):
    """Fixed point of the cycle (trace one) and the singlet yield of a pair formed on it."""
    A = np.vstack([E - np.eye(16), TRACE[None, :]]); b = np.zeros(17, complex); b[16] = 1.0
    v = np.linalg.lstsq(A, b, rcond=None)[0]
    return v, float((TRACE @ N["S"] @ v).real), float(np.abs(A @ v - b).max())


def resolve(N, E, B=None, rebuild=None):
    """The cycle in the five orders: generated orders, retention matrix, sensitivities, yield change at the steady state."""
    Phi0 = float((TRACE @ N["S"] @ MIXED).real)
    proj = lambda k, v: float(np.trace(ORDERS[k] @ _mat(v)).real)
    unit = {k: _vec(ORDERS[k] / NORM[k]) for k in ORDERS}
    g = {k: proj(k, E @ MIXED) for k in ORDERS}
    gS = {k: proj(k, N["S"] @ MIXED) / Phi0 for k in ORDERS}
    e = {k: float((TRACE @ N["S"] @ unit[k]).real) for k in ORDERS}
    R = np.array([[proj(i, E @ unit[j]) for j in ORDERS] for i in ORDERS])
    leak = max(abs(E @ unit[j] - sum(R[i, jj] * unit[k] for i, k in enumerate(ORDERS))).max() for jj, j in enumerate(ORDERS))
    vbar = np.linalg.solve(np.eye(5) - R, np.array(list(g.values())))
    contrib = {k: float(e[k] * vbar[i]) for i, k in enumerate(ORDERS)}
    ev = np.linalg.eigvals(R)
    return dict(Phi0=Phi0, g=g, g_singlet_product=gS, e=e, R=R.tolist(), outside_five_orders=float(leak),
                eigenvalues=[[float(x.real), float(x.imag)] for x in sorted(ev, key=lambda x: -abs(x))],
                largest_modulus=float(np.abs(ev).max()), vbar={k: float(vbar[i]) for i, k in enumerate(ORDERS)},
                contributions=contrib, dPhi=float(sum(contrib.values())))


def reciprocity(kS, kT, **kw):
    """Largest deviation from e_j(B) = parity_j (4 / Tr O_j^2) Phi g_j(-B), g_j the order in the singlet product (fixed axis)."""
    B = kw.pop("B", 50e-6); Np, Nm = channels(kS, kT, B=B, **kw), channels(kS, kT, B=-B, **kw)
    a, b = resolve(Np, cycle(Np)), resolve(Nm, cycle(Nm))
    return float(max(abs(a["e"][k] - PARITY[k] * 4 / NORM[k] * b["Phi0"] * b["g_singlet_product"][k]) for k in ORDERS))


def reproduce():
    out = {}
    for name, (kS, kT) in EXAMPLES.items():
        N = channels(kS, kT); E = cycle(N); ys, pur, neg = follow(N, E)
        v, y_inf, resid = steady_state(N, E); m = resolve(N, E)
        five = [m["Phi0"]]; w = np.zeros(5); Rm = np.array(m["R"]); gv = np.array(list(m["g"].values())); ev = np.array(list(m["e"].values()))
        for _ in range(9):
            w = gv + Rm @ w; five.append(float(m["Phi0"] + ev @ w))
        rd = READ[name]
        out[name] = dict(kS_per_us=kS, kT_per_us=kT, singlet_yield=ys, purity=pur, negativity=neg,
                         steady_yield=y_inf, steady_residual=resid, steady_minus_first=y_inf - ys[0],
                         relative_change=(y_inf - ys[0]) / ys[0], largest_cycle_to_cycle_change=float(np.abs(np.diff(ys)).max() / ys[0]),
                         trace_defect=float(np.abs(TRACE @ E - TRACE).max()), five_order_recursion_error=float(np.abs(np.array(five) - ys).max()),
                         dPhi_from_orders=m["dPhi"], read_from_figure=rd,
                         difference_from_figure=dict(yields=float(np.abs(np.array(ys[:4]) - rd["yields"]).max()),
                                                     purity=abs(pur[0] - rd["purity"]), negativity=abs(neg[0] - rd["negativity"])),
                         reciprocity_error=reciprocity(kS, kT))
        print(f"  {name}: yields {[round(y, 5) for y in ys[:5]]} steady {y_inf:.5f}  figure diff {out[name]['difference_from_figure']}", flush=True)
    return out


def orders():
    out = {}
    for name, (kS, kT) in EXAMPLES.items():
        N = channels(kS, kT); out[name] = resolve(N, cycle(N))
        out[name]["zero_field"] = {k: resolve(channels(kS, kT, B=0.0), cycle(channels(kS, kT, B=0.0)))[k] for k in ("g", "dPhi", "Phi0")}
    return out


def controls():
    """Relative change of the singlet yield between the first cycle and the steady state, (Phi_inf - Phi_1) / Phi_1."""
    def rel(N, **kw):
        E = cycle(N, **kw); _, y, _ = steady_state(N, E); y1 = float((TRACE @ N["S"] @ MIXED).real)
        return dict(first=y1, steady=y, change=y - y1, relative=(y - y1) / y1)
    out = {}
    for name, (kS, kT) in EXAMPLES.items():
        row = {}
        for place, radical in (("one nucleus on each radical", (0, 1)), ("both nuclei on one radical", (0, 0))):
            N = channels(kS, kT, radical=radical)
            row[place] = {"both products keep their order": rel(N), "only the singlet product keeps its order": rel(N, keep="S"),
                          "loss between cycles": {f"{lam:g}": rel(N, lam=lam) for lam in (0.5, 0.1, 0.01)}}
        out[name] = row
    # the kinetics of the reference model of polarisation_map.py: singlet recombination and a spin-independent forward reaction
    ref = {}
    for place, radical in (("one nucleus on each radical", (0, 1)), ("both nuclei on one radical", (0, 0))):
        N = channels(pm.REF["kS"], 0.0, radical=radical, r=1.0 / (pm.REF["T2e_ns"] * 1e-3), kf=pm.REF["kf"])
        ref[place] = {"closed cycle, forward product returns without order": rel(N, keep="S"),
                      "forward product keeps its order": rel(N, keep="SF"),
                      "orders": {k: resolve(N, cycle(N, keep="S"))[k] for k in ("g", "g_singlet_product", "e", "largest_modulus", "dPhi", "contributions")}}
        for a in (0.1, 0.3):
            Na = channels(pm.REF["kS"], 0.0, a=(a, a), radical=radical, r=1.0 / (pm.REF["T2e_ns"] * 1e-3), kf=pm.REF["kf"])
            ref[place][f"a = {a:g} mT, closed cycle"] = rel(Na, keep="S")
    out["reference kinetics"] = ref
    return out


def pair_models():
    """Closed cycle with the kinetics of the reference model (singlet recombination, spin-independent forward reaction
    whose product returns without spin order): which features of the spin system set the size of the yield change.
    Rows without nitrogens use the exact map of this script; rows with the flavin nitrogens use spin_orders.pair_map."""
    import spin_orders as so
    aH1 = float(np.trace(so.TENSOR_mT["Hb1"]) / 3); aH2 = float(np.trace(so.TENSOR_mT["Hb2"]) / 3)
    ref = dict(r=1.0 / (pm.REF["T2e_ns"] * 1e-3), kf=pm.REF["kf"])

    def bare(a, radical):
        N = channels(pm.REF["kS"], 0.0, a=a, radical=radical, **ref); m = resolve(N, cycle(N, keep="S"))
        return dict(Phi=m["Phi0"], x0=m["g_singlet_product"]["X"], e_X=m["e"]["X"], dPhi_closed=m["dPhi"], largest_modulus_closed=m["largest_modulus"])

    def full(nuclei, a, b, **kw):
        m = so.pair_map(nuclei, a, b, **kw); c = so.steady(m, closed=True); r = so.steady(m)
        top = max(r["eigenvalues"])                                    # no steady state of the linear map if this reaches 1
        return dict(Phi=m["Phi"], x0=m["g"]["X"], e_X=m["e"]["X"], dPhi_closed=c["dPhi"], largest_modulus_closed=max(abs(x) for x in c["eigenvalues"]),
                    dPhi_recombined=r["dPhi"] if top < 0.99 else None, largest_eigenvalue_recombined=top)

    out = {"a_Hb1_mT": aH1, "a_Hb2_mT": aH2, "no_nitrogens": {}, "with_nitrogens": {}}
    # the same code path as spin_orders.py for the two beta protons without nitrogens
    chk = so.steady(so.pair_map(("Hb1", "Hb2"), "Hb1", "Hb2"), closed=True)["dPhi"]
    out["no_nitrogens"]["beta protons as published"] = bare((aH1, aH2), (1, 1))
    out["agreement_with_spin_orders"] = abs(chk - out["no_nitrogens"]["beta protons as published"]["dPhi_closed"])
    out["no_nitrogens"]["two protons on one radical, both 1 mT"] = bare((1.0, 1.0), (0, 0))
    out["no_nitrogens"]["one proton on each radical, both 1 mT"] = bare((1.0, 1.0), (0, 1))
    out["ratio_scan_no_nitrogens"] = [dict(ratio=x, **bare((aH1, aH1 * x), (1, 1))) for x in (aH2 / aH1, 0.1, 0.3, 0.5, 0.8, 1.0)]
    eq = {"Hb2": aH1 / aH2}; four = ("N5", "N10", "Hb1", "Hb2")
    w = out["with_nitrogens"]
    w["beta protons as published"] = full(four, "Hb1", "Hb2")
    w["beta protons as published, nitrogens not relaxing"] = full(four, "Hb1", "Hb2", kin=dict(n_relax=None))
    w["beta protons with equal couplings"] = full(four, "Hb1", "Hb2", scale=eq)
    w["beta protons with equal couplings, nitrogens not relaxing"] = full(four, "Hb1", "Hb2", scale=eq, kin=dict(n_relax=None))
    # a proton on the flavin with an assumed isotropic coupling (not a published tensor), paired with H-beta-1 of the tryptophan
    for af in (0.4, 1.0):
        so.TENSOR_mT["Hf"] = np.eye(3) * af; so.ELECTRON["Hf"] = 0
        w[f"flavin proton of {af:g} mT with H-beta-1"] = full(("N5", "N10", "Hf", "Hb1"), "Hf", "Hb1")
    so.TENSOR_mT["Hf"] = np.eye(3) * 0.4; so.TENSOR_mT["Hg"] = np.eye(3) * 0.4; so.ELECTRON["Hf"] = 0; so.ELECTRON["Hg"] = 0
    w["two flavin protons of 0.4 mT each (H-beta-1 present)"] = full(("N5", "N10", "Hf", "Hg", "Hb1"), "Hf", "Hg")
    return out


def selection(n=40):
    """Molecules that recombine in every cycle, followed exactly: two nuclei of 1 mT on one radical, reference kinetics.
    The nuclear state after each cycle is N_S(rho) / Tr N_S(rho); x is the scalar order (3/4 for the nuclear singlet state)."""
    out = {}
    for label, a in (("equal couplings", (1.0, 1.0)), ("couplings in the ratio 1 : 0.5", (1.0, 0.5))):
        N = channels(pm.REF["kS"], 0.0, a=a, radical=(0, 0), r=1.0 / (pm.REF["T2e_ns"] * 1e-3), kf=pm.REF["kf"])
        v = MIXED.copy(); xs, ys, frac = [], [], 1.0; fr = []
        for _ in range(n):
            w = N["S"] @ v; y = float((TRACE @ w).real); v = w / y; frac *= y
            xs.append(float(np.trace(ORDERS["X"] @ _mat(v)).real)); ys.append(y); fr.append(frac)
        out[label] = dict(scalar_order=xs, singlet_yield=ys, surviving_fraction=fr)
    return out


JOBS = {"reproduce": reproduce, "orders": orders, "controls": controls, "pair_models": pair_models, "selection": selection}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(JOBS)):
        t0 = time.time(); print(name, flush=True)
        save(name, JOBS[name]())
        print(f"  done in {time.time() - t0:.0f} s", flush=True)
