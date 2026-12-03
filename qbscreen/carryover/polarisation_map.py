#!/usr/bin/env python3
"""One radical-pair cycle as a map on the proton polarisation.

A cycle starts from an electron pair of singlet fraction s and a proton of
polarisation p along the field (the two flavin 14N start unpolarised: they
relax faster than the pair lives). The initial state is linear in s and affine
in p, so everything the cycle delivers is too:

    yield of branch X          y_X(s, p) = y_X(s) + e_X(s) p
    proton I-flux into X       m_X(s, p) = c_X(s) + R_X(s) p

for the three branches X = S (singlet product), T (triplet product) and U
(pairs still unreacted at tau). The polarisation the singlet product carries
away is m_S / y_S, and with a pause in which the proton keeps a fraction lam of
its polarisation the multi-cycle dynamics is the exact recursion

    p_k = m_S(s_k, lam p_{k-1}) / y_S(s_k, lam p_{k-1}).

The time integrals are exact: int_0^tau exp(Lt) v dt = L^{-1} (exp(L tau) - 1) v,
evaluated with a sparse Liouvillian so that spin-1 nitrogens (Liouville
dimension 5184) cost seconds. The right-endpoint rule on 96 steps used by the
cycle-by-cycle simulator (panel_response.run_routes_v2) is available as
quadrature="rect" so the recursion can be checked against it cycle by cycle.

Run from the repository root:

    python3 qbscreen/carryover/polarisation_map.py
"""
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from qbscreen.general_spin import spin_matrices, embed, G_E, MU_B, HBAR   # noqa: E402
from qbscreen.readout_routes import CRY                                    # noqa: E402
from qbscreen.published_tensors import T as PUBLISHED, DIRS6               # noqa: E402
from qbscreen.axial_tensor_model import MT, unit                           # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)   # spurious BLAS flags, see test_blas_flag_artifact
warnings.filterwarnings("ignore", category=sp.SparseEfficiencyWarning)

TWO_PI = 2.0 * np.pi
HALF = (2, 2, 2, 2, 2)          # e1, e2, N5, N10, H-beta with spin-1/2 nitrogens (the simulator's model)
ONE = (2, 2, 3, 3, 2)           # the same with spin-1 nitrogens
OUT = pathlib.Path(__file__).resolve().parent / "polarisation_map.json"
KS, KT, TAU, T2E_NS = 1.0, 0.2, 1.0, 1000.0     # the cycle-by-cycle simulator's kinetics: 1/us, 1/us, us, ns
B0 = CRY["B_tesla"]
REL = json.loads((ROOT / "simulation_results/panel/open5_relaxation_estimate.json").read_text())["prediction"]
_i50 = REL["fields_T"].index(5e-05)
T1N_US = (1e6 * REL["nitrogen14"]["14N N5"][_i50], 1e6 * REL["nitrogen14"]["14N N10"][_i50])
# Kinetics of the paper: singlet recombination k_b, spin-independent forward reaction k_f (the pair is
# followed to completion), isotropic electron relaxation, 14N relaxation within the pair.
REF = dict(kS=1.0, kT=0.0, kf=1.0, tau=None, T2e_ns=1000.0, e_isotropic=True, n_relax=T1N_US)


def _ops(dims):
    return [spin_matrices((d - 1) / 2.0) for d in dims]


def simulator_couplings(point=CRY):
    """The isotropic couplings of the cycle-by-cycle simulator (MHz)."""
    return [(0, 2, np.eye(3) * point["A_e1_a"]), (0, 3, np.eye(3) * point["A_e1_b"]),
            (1, 4, np.eye(3) * point["A_e2_a"])]


def isotropic_couplings():
    """Isotropic parts of the published tensors (MHz): the limit of fast tumbling."""
    return [(e, k, np.eye(3) * np.trace(A) / 3.0) for e, k, A in published_couplings()]


def published_couplings():
    """Full tensors of Hiscock et al. 2016 (SI Tables S1, S2), in MHz."""
    return [(0, 2, MT * np.array(PUBLISHED["N5"])), (0, 3, MT * np.array(PUBLISHED["N10"])),
            (1, 4, MT * np.array(PUBLISHED["Hb1"]))]


def hamiltonian(couplings, B_tesla, direction=(0.0, 0.0, 1.0), dims=HALF, J=0.0, D=0.0):
    """Zeeman + hyperfine (+ exchange J and axial dipolar D along the field), in MHz."""
    ops = _ops(dims); n = direction
    Dm = int(np.prod(dims)); H = np.zeros((Dm, Dm), dtype=complex)
    omega_e = G_E * MU_B * B_tesla / (HBAR * TWO_PI * 1e6)
    S = [[embed(ops[e][m], e, dims) for m in range(3)] for e in (0, 1)]
    for e in (0, 1):
        H += omega_e * sum(n[m] * S[e][m] for m in range(3))
    for e, k, A in couplings:
        Ik = [embed(ops[k][m], k, dims) for m in range(3)]
        for mu in range(3):
            for nu in range(3):
                if A[mu, nu]:
                    H += A[mu, nu] * S[e][mu] @ Ik[nu]
    if J or D:
        dot = sum(S[0][m] @ S[1][m] for m in range(3))
        S1n = sum(n[m] * S[0][m] for m in range(3)); S2n = sum(n[m] * S[1][m] for m in range(3))
        H += J * dot + 2 * D * S1n @ S2n - (2 * D / 3) * dot
    return H


def _singlet_projector(dims):
    ops = _ops(dims); Dm = int(np.prod(dims))
    dot = sum(embed(ops[0][m], 0, dims) @ embed(ops[1][m], 1, dims) for m in range(3))
    return 0.25 * np.eye(Dm) - dot


def liouvillian(H, P_S, P_T, kS, kT, deph):
    """Sparse superoperator on column-stacked density matrices (rad/us)."""
    d = H.shape[0]; I = sp.identity(d, format="csr")
    Hs = sp.csr_matrix(TWO_PI * H); K = sp.csr_matrix(kS * P_S + kT * P_T)
    L = -1j * (sp.kron(I, Hs) - sp.kron(Hs.T, I)) - 0.5 * (sp.kron(I, K) + sp.kron(K.T, I))
    for rate, A in deph:
        A = sp.csr_matrix(A); AdA = (A.conj().T @ A)
        L = L + rate * (sp.kron(A.conj(), A) - 0.5 * (sp.kron(I, AdA) + sp.kron(AdA.T, I)))
    return L.tocsc()


def _trace_e(A, dn):
    return np.trace(A.reshape(4, dn, 4, dn), axis1=0, axis2=2)


def cycle_map(H, dims=HALF, direction=(0.0, 0.0, 1.0), quadrature="exact", n_t=96,
              kS=KS, kT=KT, tau=TAU, T2e_ns=T2E_NS, kf=0.0, n_relax=None, e_isotropic=False):
    """The affine one-cycle map along the field direction.

    Returns y[X][b, a] (branch yield) and m[X][b, a] (flux of proton polarisation
    along the field into branch X) for electron basis b in (singlet-born,
    triplet-born) and proton basis a in (unpolarised, unit polarisation along the
    field); mN[b, a, j] is the same flux for nitrogen j into the singlet product
    (in units of its maximal projection), and mperp the proton flux into the
    singlet product perpendicular to the field per unit incoming perpendicular
    polarisation.
    """
    ops = _ops(dims); Dm = int(np.prod(dims)); dn = Dm // 4
    n = np.array(direction, float)
    P_S = _singlet_projector(dims); P_T = np.eye(Dm) - P_S
    s_n = [sum(n[m] * ops[e][m] for m in range(3)) for e in (0, 1)]
    Te = T2e_ns if isinstance(T2e_ns, (tuple, list)) else (T2e_ns, T2e_ns)      # flavin, tryptophan
    if T2e_ns is None:
        deph = []
    elif e_isotropic:    # isotropic random-field relaxation of each electron, T1e = T2e
        deph = [(1.0 / (Te[i] * 1e-3), embed(ops[i][m], i, dims)) for i in (0, 1) for m in range(3)]
    else:                # pure dephasing along the field
        deph = [(2.0 / (Te[i] * 1e-3), embed(s_n[i], i, dims)) for i in (0, 1)]
    if n_relax:          # relaxation of each nitrogen within the pair: rank-1 order decays at 1/T1
        deph += [(1.0 / T1us, embed(ops[k][m], k, dims)) for k, T1us in zip((2, 3), n_relax) for m in range(3)]
    L = liouvillian(H, P_S, P_T, kS, kT, deph)
    if kf:               # spin-independent first-order loss of the pair (leaves the cycle)
        L = (L - kf * sp.identity(L.shape[0], format="csc")).tocsc()

    # a unit vector perpendicular to the field, for the transverse check
    t = np.cross(n, [1.0, 0.0, 0.0]); t = np.cross(n, [0.0, 1.0, 0.0]) if np.linalg.norm(t) < 1e-6 else t
    t = t / np.linalg.norm(t)
    sx, sy, sz = ops[4]
    sig_n = 2 * sum(n[m] * (sx, sy, sz)[m] for m in range(3))
    sig_t = 2 * sum(t[m] * (sx, sy, sz)[m] for m in range(3))
    mixN = np.kron(np.eye(dims[2]) / dims[2], np.eye(dims[3]) / dims[3])
    PS4 = 0.25 * np.eye(4) - sum(np.kron(o, o) for o in spin_matrices(0.5)); PT4 = np.eye(4) - PS4
    nuc = [np.kron(mixN, np.eye(2) / 2), np.kron(mixN, sig_n / 2), np.kron(mixN, sig_t / 2)]
    V0 = np.stack([np.kron(e, x).reshape(-1, order="F") for e in (PS4, PT4 / 3.0) for x in nuc], axis=1)

    if tau is None:                         # followed to completion: needs kf > 0 or both rates > 0
        VE = np.zeros_like(V0); VW = spla.splu(L).solve(-V0)
    elif quadrature == "exact":
        VE = spla.expm_multiply(L * tau, V0)
        VW = spla.splu(L).solve(VE - V0)
    else:                                   # the simulator's right-endpoint rule
        dt = tau / n_t; VE = V0.copy(); VW = np.zeros_like(V0)
        for _ in range(n_t):
            VE = spla.expm_multiply(L * dt, VE)
            VW += VE * dt

    In = np.eye(dims[2] * dims[3])
    Sn = np.kron(In, sig_n); St = np.kron(In, sig_t)
    jN = [np.kron(np.kron(sum(n[m] * ops[2][m] for m in range(3)) / ((dims[2] - 1) / 2.0), np.eye(dims[3])), np.eye(2)),
          np.kron(np.kron(np.eye(dims[2]), sum(n[m] * ops[3][m] for m in range(3)) / ((dims[3] - 1) / 2.0)), np.eye(2))]
    y = {X: np.zeros((2, 2)) for X in "STU"}; m = {X: np.zeros((2, 2)) for X in "STU"}
    mN = np.zeros((2, 2, 2)); mperp = np.zeros(2)
    for col in range(6):
        b, a = divmod(col, 3)
        R = VW[:, col].reshape(Dm, Dm, order="F"); U = VE[:, col].reshape(Dm, Dm, order="F")
        M = {"S": kS * _trace_e(P_S @ R @ P_S, dn), "T": kT * _trace_e(P_T @ R @ P_T, dn),
             "U": _trace_e(U, dn) + kf * _trace_e(R, dn)}
        if a == 2:
            mperp[b] = np.trace(St @ M["S"]).real
            continue
        for X in "STU":
            y[X][b, a] = np.trace(M[X]).real
            m[X][b, a] = np.trace(Sn @ M[X]).real
        mN[b, a] = [np.trace(o @ M["S"]).real for o in jN]
    return dict(y=y, m=m, mN=mN, mperp=mperp)


def coefficients(cm, s):
    """Scalar coefficients at singlet fraction s, per exit.

    y0, e : yield y = y0 + e p        (p the inherited polarisation along the field)
    c, R  : polarisation flux m = c + R p
    gen   : polarisation generated from an unpolarised proton, c / y0
    ret   : retention, d(m / y)/dp at p = 0
    """
    w = np.array([s, 1.0 - s]); out = {}
    for X in "STU":
        y0 = float(w @ cm["y"][X][:, 0]); e = float(w @ cm["y"][X][:, 1])
        c = float(w @ cm["m"][X][:, 0]); R = float(w @ cm["m"][X][:, 1])
        out[X] = dict(y0=y0, e=e, c=c, R=R, gen=(c / y0 if y0 > 1e-12 else 0.0),
                      ret=((R - c * e / y0) / y0 if y0 > 1e-12 else 0.0))
    return out


def recursion(cm, inputs, lam=1.0, p0=0.0):
    """Exact multi-cycle dynamics: polarisation of the singlet product and singlet yield, per cycle."""
    y0, y1 = cm["y"]["S"][:, 0], cm["y"]["S"][:, 1]; c, R = cm["m"]["S"][:, 0], cm["m"]["S"][:, 1]
    p = p0; P = []; Y = []
    for s in inputs:
        w = np.array([s, 1.0 - s]); pin = lam * p
        yy = float(w @ y0 + (w @ y1) * pin)
        p = float((w @ c + (w @ R) * pin) / yy)
        P.append(p); Y.append(yy)
    return np.array(P), np.array(Y)


def case(cm, s):
    """Everything quoted for one model and one precursor multiplicity (s = 1 singlet, 0 triplet)."""
    k = coefficients(cm, s)["S"]
    P, _ = recursion(cm, [s] * 400)                 # steady train, no relaxation between cycles
    pss = float(P[-1])
    d = abs(k["e"] * pss)                           # yield of a pair on a cycled molecule minus that on a fresh one
    return dict(Phi=k["y0"], p0=k["gen"], r=k["ret"], eps=k["e"], c=k["c"], R=k["R"], p_ss=pss,
                gain=(pss / k["gen"] if k["gen"] else 0.0), dPhi=d, dPhi_rel=d / k["y0"],
                N=(k["y0"] * (1 - k["y0"]) / d ** 2 if d > 0 else float("inf")),
                cycles_e_fold=float(-1.0 / np.log(k["ret"])) if 0 < k["ret"] < 1 else 0.0)


def both(cm):
    out = {"s1": case(cm, 1.0), "s0": case(cm, 0.0)}
    out["exits"] = {f"s{int(s)}": {X: coefficients(cm, s)[X] for X in "STU"} for s in (1.0, 0.0)}
    out["nitrogen_generated"] = {f"s{int(s)}": [float(np.array([s, 1 - s]) @ cm["mN"][:, 0, j] / coefficients(cm, s)["S"]["y0"])
                                               for j in (0, 1)] for s in (1.0, 0.0)}
    return out


def iso(B=B0, dims=ONE, J=0.0, D=0.0, scale_N=1.0, a_H=None, **kin):
    kw = {**REF, **kin}
    cpl = isotropic_couplings()
    cpl = [(e, k, A * (scale_N if k in (2, 3) else 1.0)) for e, k, A in cpl]
    if a_H is not None:
        cpl = [(e, k, (np.eye(3) * a_H if k == 4 else A)) for e, k, A in cpl]
    return cycle_map(hamiltonian(cpl, B, dims=dims, J=J, D=D), dims, **kw)


def static(n, B=B0, dims=ONE, **kin):
    kw = {**REF, **kin}
    return cycle_map(hamiltonian(published_couplings(), B, direction=n, dims=dims), dims, direction=n, **kw)


def checks():
    out = {}
    cm = iso()
    out["exit_sum_minus_one_max"] = float(np.abs(sum(cm["y"][X][:, 0] for X in "STU") - 1.0).max())
    out["exit_sum_p_term_max"] = float(np.abs(sum(cm["y"][X][:, 1] for X in "STU")).max())
    rec = lambda m: dict(c=float(m["m"]["S"][0, 0]), eps=float(m["y"]["S"][0, 1]),
                         difference=float(m["m"]["S"][0, 0] - m["y"]["S"][0, 1]))
    out["reciprocity"] = {"isotropic": rec(cm), "isotropic, J=1.26": rec(iso(J=1.26)),
                          "isotropic, D=-11.4 along the field": rec(iso(D=-11.4)),
                          "isotropic, D=-11.4 and J=1.26": rec(iso(D=-11.4, J=1.26)),
                          "static tensors, field along z": rec(static((0.0, 0.0, 1.0))),
                          "static tensors, field along (1,1,1)": rec(static(tuple(np.ones(3) / np.sqrt(3))))}
    z = both(iso(B=0.0)); out["zero_field"] = {k: dict(p0=z[k]["p0"], eps=z[k]["eps"]) for k in ("s1", "s0")}
    a, b = both(iso()), both(iso(B=-B0))
    out["field_reversal"] = {k: dict(p0_sum=a[k]["p0"] + b[k]["p0"], eps_sum=a[k]["eps"] + b[k]["eps"],
                                     r_diff=a[k]["r"] - b[k]["r"], Phi_diff=a[k]["Phi"] - b[k]["Phi"]) for k in ("s1", "s0")}
    return out


def simulator_check(n=300, seed=0):
    """Book-keeping check: the recursion against the package's cycle-by-cycle propagation of the density matrix.

    That simulator has spin-1/2 nitrogens, follows the pair for a fixed time and integrates with a
    right-endpoint rule; the map is built here for the same model with the same rule.
    """
    from qbscreen.reservoir import build_reservoir_H
    from qbscreen.nuclide_register import run_selective
    Hsim = build_reservoir_H(**CRY); Hmap = hamiltonian(simulator_couplings(), B0)
    out = {"hamiltonian_difference_MHz": float(np.abs(Hsim - Hmap).max())}
    s = np.random.default_rng(seed).uniform(0, 1, n)
    cr = cycle_map(Hmap, quadrature="rect", n_t=96)
    for qH in (0.0, 0.5):
        Rsim = run_selective(s, Hsim, q_per_nucleus=(1.0, 1.0, qH), carrier="singlet", washout=0)
        P, Y = recursion(cr, s, lam=1.0 - qH)
        out[f"qH={qH:g}"] = dict(polarisation_max_abs_diff=float(np.abs(Rsim["cidnp"][:, 7] - P).max()),
                                 yield_max_abs_diff=float(np.abs(Rsim["YS_end"][:, 0] - Y).max()), n_cycles=n)
    return out


FIELDS_UT = (0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 90, 100, 125, 150, 200, 300, 500, 1000, 2000, 5000)


def field_scan():
    rows = []
    for B in FIELDS_UT:
        b = both(iso(B=B * 1e-6)); rows.append(dict(B_uT=float(B), s1=b["s1"], s0=b["s0"]))
    geo = [r for r in rows if 25 <= r["B_uT"] <= 75]
    band = {}
    for k in ("s1", "s0"):
        band[k] = dict(abs_p0=[min(abs(r[k]["p0"]) for r in geo), max(abs(r[k]["p0"]) for r in geo)],
                       r=[min(r[k]["r"] for r in geo), max(r[k]["r"] for r in geo)],
                       dPhi=[min(r[k]["dPhi"] for r in geo), max(r[k]["dPhi"] for r in geo)],
                       dPhi_rel=[min(r[k]["dPhi_rel"] for r in geo), max(r[k]["dPhi_rel"] for r in geo)],
                       N=[min(r[k]["N"] for r in geo), max(r[k]["N"] for r in geo)],
                       dPhi_median=float(np.median([r[k]["dPhi"] for r in geo])),
                       N_median=float(np.median([r[k]["N"] for r in geo])))
    return dict(rows=rows, band_uT=[25, 75], band=band)


def directions13():
    v = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
         (1, 1, 1), (1, 1, -1), (1, -1, 1), (-1, 1, 1)]
    return [tuple(np.array(x, float) / np.linalg.norm(x)) for x in v]


def static_scan():
    rows = []
    for n in directions13() + [tuple(-np.array(x)) for x in directions13()]:
        b = both(static(n)); rows.append(dict(direction=[float(x) for x in n], s1=b["s1"], s0=b["s0"]))
    out = dict(rows=rows)
    # zero field and field reversal in the static limit, field along (1,1,1)
    n = directions13()[9]
    z = both(static(n, B=0.0)); a = both(static(n)); b = both(static(n, B=-B0))
    out["zero_field"] = {k: dict(p0=z[k]["p0"], eps=z[k]["eps"]) for k in ("s1", "s0")}
    out["field_reversal"] = {k: dict(p0_plus=a[k]["p0"], p0_minus=b[k]["p0"]) for k in ("s1", "s0")}
    for k in ("s1", "s0"):
        f = lambda q, g=(lambda x: x): [float(min(g(r[k][q]) for r in rows)), float(max(g(r[k][q]) for r in rows))]
        out[k] = dict(abs_p0=f("p0", abs), r=f("r"), dPhi=f("dPhi"), dPhi_rel=f("dPhi_rel"), N=f("N"), Phi=f("Phi"),
                      p0_mean=float(np.mean([r[k]["p0"] for r in rows])), dPhi_mean=float(np.mean([r[k]["dPhi"] for r in rows])),
                      r_mean=float(np.mean([r[k]["r"] for r in rows])),
                      abs_p0_median=float(np.median([abs(r[k]["p0"]) for r in rows])),
                      r_median=float(np.median([r[k]["r"] for r in rows])),
                      dPhi_median=float(np.median([r[k]["dPhi"] for r in rows])),
                      N_median=float(np.median([r[k]["N"] for r in rows])))
    return out


def kinetics():
    """The pair kinetics changed one element at a time (isotropic limit, 50 uT)."""
    cases = {"reference": {},
             "kf = 0.3 /us": dict(kf=0.3), "kf = 3 /us": dict(kf=3.0),
             "kb = 0.3 /us": dict(kS=0.3), "kb = 3 /us": dict(kS=3.0),
             "electron relaxation time 0.03 us": dict(T2e_ns=30.0), "electron relaxation time 0.1 us": dict(T2e_ns=100.0),
             "flavin electron relaxation time 0.03 us": dict(T2e_ns=(30.0, 1000.0)),
             "electron relaxation time 0.3 us": dict(T2e_ns=300.0), "electron relaxation time 3 us": dict(T2e_ns=3000.0),
             "dephasing along the field instead of isotropic relaxation": dict(e_isotropic=False),
             "no 14N relaxation within the pair": dict(n_relax=None),
             "triplet reaction kT = 0.2 /us added": dict(kT=0.2),
             "spin-1/2 nitrogens": dict(dims=HALF)}
    out = {}
    for lab, kw in cases.items():
        dims = kw.pop("dims", ONE)
        out[lab] = both(iso(dims=dims, **kw))
    return out


def exchange():
    out = {"J = 1.26": both(iso(J=1.26)), "D = -11.4 along the field": both(iso(D=-11.4)),
           "D = -11.4 along the field, J = 1.26": both(iso(D=-11.4, J=1.26))}
    out["J_scan"] = [dict(J_MHz=J, **{k: v for k, v in both(iso(J=J)).items() if k in ("s1", "s0")})
                     for J in (0.0, 0.3, 0.7, 1.0, 1.26, 1.4, 1.6, 2.0, 5.0, 12.6, 126.0)]
    return out


def where_it_goes():
    """What limits the retention: couplings and relaxation removed in turn (isotropic limit, 50 uT, singlet-born)."""
    cases = {"reference": {},
             "no relaxation of electrons or nitrogens": dict(T2e_ns=None, n_relax=None),
             "nitrogen couplings removed": dict(scale_N=0.0),
             "nitrogen couplings removed, no relaxation": dict(scale_N=0.0, T2e_ns=None, n_relax=None),
             "proton coupling 10 MHz": dict(a_H=10.0), "proton coupling 3 MHz": dict(a_H=3.0)}
    out = {}
    for lab, kw in cases.items():
        cm = iso(**kw); b = both(cm); e = b["exits"]["s1"]
        out[lab] = dict(s1=b["s1"], s0=b["s0"], returned=e["S"]["R"], forward=e["U"]["R"],
                        lost=1.0 - e["S"]["R"] - e["U"]["R"], net_generated=e["S"]["c"] + e["U"]["c"],
                        generated_returning=e["S"]["c"], generated_forward=e["U"]["c"])
    return out


if __name__ == "__main__":
    t0 = time.time(); res = {}
    P = published_couplings()
    res["parameters"] = dict(B_uT=B0 * 1e6, A_iso_MHz=[float(np.trace(A) / 3) for _, _, A in P],
                             A_iso_mT=[float(np.trace(A) / 3 / MT) for _, _, A in P],
                             A_principal_MHz=[[float(x) for x in np.linalg.eigvalsh(A)] for _, _, A in P],
                             kb_per_us=REF["kS"], kf_per_us=REF["kf"], Te_us=REF["T2e_ns"] * 1e-3, T1N_us=list(T1N_US))
    res["reference"] = both(iso()); print(f"  reference {time.time() - t0:.0f} s", flush=True)
    res["reference_by_s"] = {f"{s:g}": coefficients(iso(), s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)}
    res["checks"] = checks(); print(f"  checks {time.time() - t0:.0f} s", flush=True)
    res["simulator_check"] = simulator_check(); print(f"  simulator check {time.time() - t0:.0f} s", flush=True)
    res["field_scan"] = field_scan(); print(f"  field scan {time.time() - t0:.0f} s", flush=True)
    res["kinetics"] = kinetics(); print(f"  kinetics {time.time() - t0:.0f} s", flush=True)
    res["exchange"] = exchange(); print(f"  exchange {time.time() - t0:.0f} s", flush=True)
    res["where_it_goes"] = where_it_goes(); print(f"  budget {time.time() - t0:.0f} s", flush=True)
    res["static"] = static_scan(); print(f"  static tensors {time.time() - t0:.0f} s", flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT}  ({time.time() - t0:.0f} s)")
