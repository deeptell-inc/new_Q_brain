#!/usr/bin/env python3
"""One radical-pair cycle as a map on the spin orders of a pair of protons.

For two protons a and b of the tryptophan radical the nuclear state entering a cycle is described by the
expectation values v_j = <O_j> of five operators that are invariant under rotation about the field n:

    Pa = 2 Ia.n            polarisation of a                     (odd under time reversal)
    Pb = 2 Ib.n            polarisation of b                     (odd)
    X  = P_S(ab) - 1/4     scalar (singlet) order of the pair    (even)
    Z  = 3 (Ia.n)(Ib.n) - Ia.Ib   rank-2 order along the field    (even)
    A  = 2 (Ia x Ib).n     antisymmetric order                   (even)

For singlet-born pairs with the other nuclei unpolarised the cycle delivers, to first order,

    singlet yield                 Phi  = Phi0 + sum_j e_j v_j
    orders of returning molecules v'_i = g_i + sum_j r_ij v_j

The script computes Phi0, g, r and e, checks the reciprocity relations
e_j(B) = eta_j * (4 / Tr[O_j^2]) * Phi0 * g_j(-B) on a fixed axis (eta_j the time-reversal parity),
and scans field, couplings and orientation.

    python3 qbscreen/carryover/spin_orders.py [job ...]
"""
import json
import pathlib
import sys
import time
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import polarisation_map as pm                                   # noqa: E402
from qbscreen.general_spin import spin_matrices, embed          # noqa: E402
from qbscreen.published_tensors import T as PUBLISHED           # noqa: E402
from qbscreen.axial_tensor_model import MT                      # noqa: E402

OUT = HERE / "spin_orders.json"
B0 = pm.B0
# Hyperfine tensors in mT (Hiscock et al. 2016, SI Tables S1 and S2). Hb2 is read from the printed table
# (signs from the page image); the others are the entries already used in the package.
TENSOR_mT = {k: np.array(PUBLISHED[k]) for k in ("N5", "N10", "Hb1", "H1")}
TENSOR_mT["Hb2"] = np.array([[0.1634, -0.0230, -0.0064], [-0.0230, -0.0082, 0.0158], [-0.0064, 0.0158, -0.0182]])
# Protons of the flavin radical (same table S1): H6, the methyl protons H8 (three) and H7 (three) and the two beta protons,
# the last three given there as isotropic couplings. Two labels each where two equivalent protons are carried.
TENSOR_mT["H6"] = np.array(PUBLISHED["H6"])
for _k, _a in (("H8a", 0.4399), ("H8b", 0.4399), ("HbFa", 0.4070), ("HbFb", 0.4070), ("H7", -0.1416)):
    TENSOR_mT[_k] = np.eye(3) * _a
ELECTRON = {"N5": 0, "N10": 0, "Hb1": 1, "Hb2": 1, "H1": 1, "H6": 0, "H8a": 0, "H8b": 0, "HbFa": 0, "HbFb": 0, "H7": 0}
ORDERS = ("Pa", "Pb", "X", "Z", "A")
PARITY = dict(Pa=-1, Pb=-1, X=+1, Z=+1, A=+1)


def save(key, value):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = value
    OUT.write_text(json.dumps(res, indent=1))


def order_basis(spins):
    """Every traceless operator of the given spins-1/2 that is invariant under rotation about z (orthogonal set).

    Products of 1, 2Iz, I+ and I- with as many I+ as I-, in the Hermitian combinations T + T^+ and i(T - T^+)."""
    from functools import reduce
    from itertools import product
    one = np.eye(spins[0][0].shape[0])
    per = [dict(E=one, Z=2 * I[2], P=I[0] + 1j * I[1], M=I[0] - 1j * I[1]) for I in spins]
    swap = str.maketrans("PM", "MP"); basis = {}
    for combo in map("".join, product("EZPM", repeat=len(spins))):
        if combo.count("P") != combo.count("M") or set(combo) == {"E"}:
            continue
        T = reduce(np.matmul, [per[i][c] for i, c in enumerate(combo)])
        if "P" not in combo:
            basis[combo] = T
        elif combo < combo.translate(swap):
            basis[combo + "+"] = T + T.conj().T; basis[combo + "-"] = 1j * (T - T.conj().T)
    return basis


def pair_map(nuclei, a, b, B=B0, n=(0.0, 0.0, 1.0), isotropic=True, dN=3, scale=None, kin=None, complete=None):
    """Map of the five spin orders of protons a and b for the model containing `nuclei`.

    With complete=(protons), every rotation-invariant order of those protons is carried instead (field along z)."""
    kin = {**pm.REF, **(kin or {})}; scale = scale or {}
    n = np.array(n, float); n = n / np.linalg.norm(n)
    dims = (2, 2) + tuple(dN if k.startswith("N") else 2 for k in nuclei)
    ops = [spin_matrices((d - 1) / 2.0) for d in dims]
    Dm = int(np.prod(dims)); dn = Dm // 4
    S = [[embed(ops[e][m], e, dims) for m in range(3)] for e in (0, 1)]
    I = {k: [embed(ops[2 + i][m], 2 + i, dims) for m in range(3)] for i, k in enumerate(nuclei)}
    nu_e = pm.G_E * pm.MU_B * B / (pm.HBAR * 2 * np.pi * 1e6)
    H = nu_e * sum(n[m] * (S[0][m] + S[1][m]) for m in range(3))
    for k in nuclei:
        A = MT * TENSOR_mT[k] * scale.get(k, 1.0)
        if isotropic:
            A = np.eye(3) * np.trace(A) / 3.0
        for mu in range(3):
            for nv in range(3):
                if A[mu, nv]:
                    H = H + A[mu, nv] * S[ELECTRON[k]][mu] @ I[k][nv]
    PS = 0.25 * np.eye(Dm) - sum(S[0][m] @ S[1][m] for m in range(3))
    deph = [(1.0 / (kin["T2e_ns"] * 1e-3), S[e][m]) for e in (0, 1) for m in range(3)]
    if kin["n_relax"]:
        deph += [(1.0 / T, I[k][m]) for k, T in zip(("N5", "N10"), kin["n_relax"]) if k in I for m in range(3)]
    if kin.get("jones_hore"):                                       # Jones-Hore recombination: Haberkorn plus singlet-triplet dephasing with the jump operator P_S at rate k_b
        deph += [(kin["kS"], PS)]
    L = pm.liouvillian(H, PS, np.eye(Dm) - PS, kin["kS"], 0.0, deph)
    L = (L - kin["kf"] * sp.identity(L.shape[0], format="csc")).tocsc()
    keep = None
    if isotropic and abs(n[2]) == 1.0:
        # the total spin projection along the field is conserved and relaxation is isotropic, so elements
        # <i|rho|j> with m_i = m_j evolve among themselves; all operators used below lie in that block
        mz = np.rint(2 * np.real(np.diag(S[0][2] + S[1][2] + sum(I[k][2] for k in nuclei)))).astype(int)
        keep = np.flatnonzero((mz[:, None] == mz[None, :]).reshape(-1, order="F"))
        L = L[keep][:, keep].tocsc()
    lu = spla.splu(L)

    def solve(v):
        if keep is None:
            return lu.solve(v)
        out = np.zeros(Dm * Dm, complex); out[keep] = lu.solve(v[keep])
        return out

    # operators on the nuclear space
    nd = dims[2:]; nops = [spin_matrices((d - 1) / 2.0) for d in nd]
    def nuc(k):
        i = nuclei.index(k)
        return [embed(nops[i][m], i, nd) for m in range(3)]
    Ia, Ib = nuc(a), nuc(b)
    dot = sum(Ia[m] @ Ib[m] for m in range(3))
    Ian = sum(n[m] * Ia[m] for m in range(3)); Ibn = sum(n[m] * Ib[m] for m in range(3))
    cross = [Ia[1] @ Ib[2] - Ia[2] @ Ib[1], Ia[2] @ Ib[0] - Ia[0] @ Ib[2], Ia[0] @ Ib[1] - Ia[1] @ Ib[0]]
    O = dict(Pa=2 * Ian, Pb=2 * Ibn, X=-dot, Z=3 * Ian @ Ibn - dot, A=2 * sum(n[m] * cross[m] for m in range(3)))
    if complete:
        O = order_basis([nuc(k) for k in complete])
    ORDERS = tuple(O)
    norm = {k: np.trace(O[k] @ O[k]).real for k in ORDERS}             # over the whole nuclear space
    PS4 = 0.25 * np.eye(4) - sum(np.kron(o, o) for o in spin_matrices(0.5))

    def run(nuclear_op):
        v = np.kron(PS4, nuclear_op).reshape(-1, order="F")
        Xs = solve(-v).reshape(Dm, Dm, order="F")
        M = kin["kS"] * pm._trace_e(PS @ Xs @ PS, dn)
        return np.trace(M).real, {k: np.trace(O[k] @ M).real for k in ORDERS}

    Phi, c = run(np.eye(dn) / dn)
    e, C = {}, {}
    for j in ORDERS:
        ej, Cj = run(O[j] / norm[j])                                      # unit <O_j>, pure linear response
        e[j] = ej; C[j] = Cj
    g = {i: c[i] / Phi for i in ORDERS}
    r = {i: {j: (C[j][i] - c[i] * e[j] / Phi) / Phi for j in ORDERS} for i in ORDERS}
    factor = {j: dn / norm[j] for j in ORDERS}                           # = 4 / Tr_4[O_j^2]
    return dict(nuclei=list(nuclei), pair=[a, b], B_uT=B * 1e6, direction=[float(x) for x in n], isotropic=isotropic,
                Phi=Phi, g=g, r=r, e=e, reciprocity_factor=factor)


def steady(m, keep=None, lam=None, closed=False):
    """Steady orders under cycling and the resulting change of the singlet yield, for the orders in `keep`.

    lam maps each order to the fraction that survives the pause (default 1). By default the molecules are those
    that recombined in every cycle. With closed=True every molecule returns to the ground state and those that
    reacted forward return without spin order: the mean order after a cycle is then Phi g + (Phi R + g e^T) v."""
    lam = lam or {}; keep = keep or tuple(m["g"])
    R = np.array([[m["r"][i][j] * lam.get(j, 1.0) for j in keep] for i in keep])
    gv = np.array([m["g"][i] for i in keep])
    if closed:
        R = m["Phi"] * R + np.outer(gv, [m["e"][j] * lam.get(j, 1.0) for j in keep]); gv = m["Phi"] * gv
    vbar = np.linalg.solve(np.eye(len(keep)) - R, gv)
    d = sum(m["e"][j] * lam.get(j, 1.0) * vbar[k] for k, j in enumerate(keep))
    # Build-up in the Hilbert-Schmidt norm of the nuclear state: with Tr O_j^2 = n_j the orthonormal coordinates are v_j / sqrt(n_j).
    # The retention matrix is not normal, so the build-up is not 1 / (1 - largest eigenvalue): gain_actual is the ratio for the
    # generated orders g, gain_bound the largest ratio for any g (the norm of (1 - R)^-1).
    w = np.sqrt(np.array([m["reciprocity_factor"][j] for j in keep]))            # proportional to 1 / sqrt(n_j)
    Ru = (w[:, None] * R) / w[None, :]
    gain = dict(gain_actual=float(np.linalg.norm(w * vbar) / np.linalg.norm(w * gv)) if np.linalg.norm(gv) else None,
                gain_bound=float(np.linalg.norm(np.linalg.inv(np.eye(len(keep)) - Ru), 2)))
    return dict(vbar={j: float(vbar[k]) for k, j in enumerate(keep)}, dPhi=float(d), **gain,
                contributions={j: float(m["e"][j] * lam.get(j, 1.0) * vbar[k]) for k, j in enumerate(keep)},
                eigenvalues=sorted(float(x) for x in np.linalg.eigvals(R).real))


def summarise(m):
    out = dict(m)
    out["steady_all"] = steady(m)
    out["steady_polarisation_only"] = steady(m, keep=("Pa", "Pb"))
    out["steady_scalar_only"] = steady(m, keep=("X",))
    d = abs(out["steady_all"]["dPhi"])
    out["N"] = m["Phi"] * (1 - m["Phi"]) / d ** 2 if d else None
    out["closed"] = steady(m, closed=True); dc = abs(out["closed"]["dPhi"])
    out["N_closed"] = m["Phi"] * (1 - m["Phi"]) / dc ** 2 if dc else None
    return out


MODELS = {"geminal": (("N5", "N10", "Hb1", "Hb2"), "Hb1", "Hb2"), "Hb1-H1": (("N5", "N10", "Hb1", "H1"), "Hb1", "H1")}


def isotropic():
    out = {}
    for lab, (nuc, a, b) in MODELS.items():
        t0 = time.time()
        m = summarise(pair_map(nuc, a, b))
        mr = pair_map(nuc, a, b, B=-B0)                                  # field reversed, same fixed axis
        m["reciprocity"] = {j: dict(e=m["e"][j], predicted=PARITY[j] * m["reciprocity_factor"][j] * mr["Phi"] * mr["g"][j],
                                    difference=m["e"][j] - PARITY[j] * m["reciprocity_factor"][j] * mr["Phi"] * mr["g"][j])
                            for j in ORDERS}
        m["zero_field"] = summarise(pair_map(nuc, a, b, B=0.0))
        out[lab] = m
        s = m["steady_all"]
        print(f"  {lab}: Phi={m['Phi']:.4f}  g=" + " ".join(f"{k}:{m['g'][k]:+.2e}" for k in ORDERS)
              + f"\n      r_XX={m['r']['X']['X']:.3f} r_PaPa={m['r']['Pa']['Pa']:.3f} r_PbPb={m['r']['Pb']['Pb']:.3f} r_ZZ={m['r']['Z']['Z']:.3f}"
              + f"  e_X={m['e']['X']:+.2e}\n      dPhi all={s['dPhi']:+.2e} contributions={ {k: float('%.2e' % v) for k, v in s['contributions'].items()} }"
              + f"\n      max reciprocity difference={max(abs(v['difference']) for v in m['reciprocity'].values()):.1e}   ({time.time() - t0:.0f} s)", flush=True)
    return out


def scans():
    """Field and coupling dependence of the scalar-order channel (isotropic limit)."""
    out = {"field": {}, "Hb2_coupling": {}, "H1_coupling": {}}
    for lab, (nuc, a, b) in MODELS.items():
        rows = []
        for B in (0.0, 25e-6, 37.5e-6, 50e-6, 62.5e-6, 75e-6, 100e-6):
            m = summarise(pair_map(nuc, a, b, B=B))
            rows.append(dict(B_uT=B * 1e6, Phi=m["Phi"], x0=m["g"]["X"], r_x=m["r"]["X"]["X"], e_x=m["e"]["X"],
                             dPhi_scalar=m["steady_scalar_only"]["dPhi"], dPhi_all=m["steady_all"]["dPhi"],
                             dPhi_polarisation=m["steady_polarisation_only"]["dPhi"]))
        out["field"][lab] = rows
        print(f"  {lab} field: " + "  ".join(f"{r['B_uT']:.0f}uT:{r['dPhi_scalar']:+.2e}" for r in rows), flush=True)
    for key, lab, name in (("Hb2_coupling", "geminal", "Hb2"), ("H1_coupling", "Hb1-H1", "H1")):
        nuc, a, b = MODELS[lab]; rows = []
        for sc in (0.5, 0.75, 1.0, 1.25, 1.5, 3.0, 10.0):
            m = summarise(pair_map(nuc, a, b, scale={name: sc}))
            rows.append(dict(scale=sc, a_MHz=float(sc * np.trace(MT * TENSOR_mT[name]) / 3), Phi=m["Phi"], x0=m["g"]["X"], r_x=m["r"]["X"]["X"],
                             e_x=m["e"]["X"], dPhi_scalar=m["steady_scalar_only"]["dPhi"], dPhi_all=m["steady_all"]["dPhi"]))
        out[key] = rows
        print(f"  {name} coupling: " + "  ".join(f"x{r['scale']:g}:{r['dPhi_scalar']:+.2e}" for r in rows), flush=True)
    return out


def static(order=7, dN=2):
    """Static limit: scalar order and polarisations for Lebedev directions, both pairs.

    Nitrogens as spin 1/2 (a direction takes minutes with spin 1; static_one gives one such direction)."""
    from scipy.integrate import lebedev_rule
    x, w = lebedev_rule(order); w = w / w.sum()
    out = {}
    for lab, (nuc, a, b) in MODELS.items():
        rows = []; acc = dict(x0=0.0, r_x=0.0, dPhi_scalar=0.0, abs_dPhi_scalar=0.0, dPhi_all=0.0, abs_dPhi_all=0.0, Phi=0.0)
        for i in range(x.shape[1]):
            m = summarise(pair_map(nuc, a, b, n=tuple(x[:, i]), isotropic=False, dN=dN))
            row = dict(direction=[float(v) for v in x[:, i]], Phi=m["Phi"], x0=m["g"]["X"], r_x=m["r"]["X"]["X"], e_x=m["e"]["X"],
                       dPhi_scalar=m["steady_scalar_only"]["dPhi"], dPhi_all=m["steady_all"]["dPhi"],
                       g_Pa=m["g"]["Pa"], g_Pb=m["g"]["Pb"])
            rows.append(row)
            for k in ("x0", "r_x", "dPhi_scalar", "dPhi_all", "Phi"):
                acc[k] += w[i] * row[k]
            acc["abs_dPhi_scalar"] += w[i] * abs(row["dPhi_scalar"]); acc["abs_dPhi_all"] += w[i] * abs(row["dPhi_all"])
        out[lab] = dict(order=order, nitrogen_dimension=dN, n_points=int(x.shape[1]), average=acc, rows=rows,
                        range_x0=[min(r["x0"] for r in rows), max(r["x0"] for r in rows)],
                        range_r_x=[min(r["r_x"] for r in rows), max(r["r_x"] for r in rows)],
                        range_dPhi_scalar=[min(r["dPhi_scalar"] for r in rows), max(r["dPhi_scalar"] for r in rows)])
        print(f"  static {lab}: " + "  ".join(f"{k}={v:+.3e}" for k, v in acc.items()), flush=True)
    return out


def three_protons():
    """Both pairs in one model (N5, N10, Hb1, Hb2, H1): the five orders of each pair, third proton unpolarised."""
    nuc = ("N5", "N10", "Hb1", "Hb2", "H1"); out = {}
    for lab, a, b in (("geminal", "Hb1", "Hb2"), ("Hb1-H1", "Hb1", "H1")):
        t0 = time.time()
        out[lab] = summarise(pair_map(nuc, a, b))
        m = out[lab]
        print(f"  {lab}: Phi={m['Phi']:.4f} g=" + " ".join(f"{k}:{m['g'][k]:+.2e}" for k in ORDERS) + f" r_XX={m['r']['X']['X']:.3f} e_X={m['e']['X']:+.2e}"
              + f" dPhi all={m['steady_all']['dPhi']:+.2e} scalar only={m['steady_scalar_only']['dPhi']:+.2e}  ({time.time() - t0:.0f} s)", flush=True)
    return out


def qutip_check():
    """The geminal model (N5, N10, Hb1, Hb2; isotropic limit) rebuilt from QuTiP operators only."""
    import qutip as qt
    names = ("N5", "N10", "Hb1", "Hb2"); dims = [2, 2, 3, 3, 2, 2]
    def spin(i):
        return [qt.tensor([qt.jmat((d - 1) / 2, a) if j == i else qt.qeye(d) for j, d in enumerate(dims)]) for a in "xyz"]
    S = [spin(0), spin(1)]; I = {k: spin(2 + i) for i, k in enumerate(names)}
    nu_e = 2.0023193043 * 9.2740100783e-24 * B0 / 6.62607015e-34 / 1e6
    kb, kf, Te, TN = pm.REF["kS"], pm.REF["kf"], pm.REF["T2e_ns"] * 1e-3, pm.REF["n_relax"]
    PS = 0.25 - sum(a * b for a, b in zip(S[0], S[1]))
    H = nu_e * (S[0][2] + S[1][2])
    for k in names:
        H = H + (MT * np.trace(TENSOR_mT[k]) / 3.0) * sum(a * b for a, b in zip(S[ELECTRON[k]], I[k]))
    Heff = 2 * np.pi * H - 1j * (0.5 * kb * PS + 0.5 * kf)
    L = -1j * (qt.spre(Heff) - qt.spost(Heff.dag()))
    for a in S[0] + S[1]:
        L = L + (1.0 / Te) * qt.lindblad_dissipator(a)
    for k, T in zip(("N5", "N10"), TN):
        for a in I[k]:
            L = L + (1.0 / T) * qt.lindblad_dissipator(a)
    lu = spla.splu(L.to("CSR").data.as_scipy().tocsc())
    a, b = I["Hb1"], I["Hb2"]; dot = sum(x * y for x, y in zip(a, b))
    O = dict(Pa=2 * a[2], Pb=2 * b[2], X=-dot, Z=3 * a[2] * b[2] - dot, A=2 * (a[0] * b[1] - a[1] * b[0]))
    D = int(np.prod(dims)); one = qt.tensor([qt.qeye(d) for d in dims])

    def run(nuclear):                       # nuclear operator with unit trace over the nuclei; electrons in the singlet
        v = qt.operator_to_vector(PS * nuclear).full().ravel()
        X = qt.vector_to_operator(qt.Qobj(lu.solve(-v).reshape(-1, 1), dims=[[dims, dims], [1]]))
        return kb * (PS * X).tr().real, {k: kb * (O[k] * PS * X).tr().real for k in ORDERS}

    dn = D // 4; Phi, c = run(one / dn); q = dict(Phi=Phi, g={k: c[k] / Phi for k in ORDERS}, e={}, r_diag={})
    for j in ORDERS:
        ej, Cj = run(O[j] / ((O[j] * O[j]).tr().real / 4))
        q["e"][j] = ej; q["r_diag"][j] = (Cj[j] - c[j] * ej / Phi) / Phi
    m = pair_map(names, "Hb1", "Hb2")
    diff = max([abs(q["Phi"] - m["Phi"])] + [abs(q["g"][k] - m["g"][k]) for k in ORDERS] + [abs(q["e"][k] - m["e"][k]) for k in ORDERS]
               + [abs(q["r_diag"][k] - m["r"][k][k]) for k in ORDERS])
    print(f"  qutip Phi={q['Phi']:.6f} g_X={q['g']['X']:+.4e} e_X={q['e']['X']:+.4e} r_XX={q['r_diag']['X']:.4f}   max |difference| = {diff:.1e}")
    assert diff < 1e-9, diff
    return dict(qutip=q, max_abs_difference=diff)


def complete():
    """Yield change with every order of the protons carried over (no loss between cycles), for one, two and three protons."""
    out = {}
    cases = {"Hb1": (("N5", "N10", "Hb1"), ("Hb1",)), "Hb1,Hb2": (MODELS["geminal"][0], ("Hb1", "Hb2")), "Hb1,H1": (MODELS["Hb1-H1"][0], ("Hb1", "H1")),
             "Hb1,Hb2,H1": (("N5", "N10", "Hb1", "Hb2", "H1"), ("Hb1", "Hb2", "H1")),
             "Hb1 carried, Hb2 and H1 present": (("N5", "N10", "Hb1", "Hb2", "H1"), ("Hb1",))}
    for lab, (nuc, protons) in cases.items():
        rows = {}
        for B in (B0, 0.0):
            m = pair_map(nuc, protons[0], protons[-1], B=B, complete=protons); s = steady(m)
            pol = [k for k in m["g"] if k.count("Z") == 1 and set(k) <= {"E", "Z"}]          # single-proton polarisations
            sc = steady(m, closed=True)
            rows[f"{B * 1e6:g}"] = dict(Phi=m["Phi"], n_orders=len(m["g"]), dPhi=s["dPhi"], N=m["Phi"] * (1 - m["Phi"]) / s["dPhi"] ** 2,
                                        dPhi_closed=sc["dPhi"], N_closed=m["Phi"] * (1 - m["Phi"]) / sc["dPhi"] ** 2 if sc["dPhi"] else None,
                                        gain_actual=s["gain_actual"], gain_bound=s["gain_bound"],
                                        largest_eigenvalue=max(s["eigenvalues"]), polarisation={k: m["g"][k] for k in pol},
                                        steady_polarisation={k: s["vbar"][k] for k in pol}, dPhi_polarisation_only=steady(m, keep=tuple(pol))["dPhi"])
        out[lab] = rows; r = rows["50"]
        print(f"  {lab}: {r['n_orders']} orders  Phi={r['Phi']:.4f}  dPhi={r['dPhi']:+.3e} (polarisations only {r['dPhi_polarisation_only']:+.3e})  N={r['N']:.1e}"
              f"  largest eigenvalue {r['largest_eigenvalue']:.3f}  p0={ {k: float('%.2e' % v) for k, v in r['polarisation'].items()} }   B=0: dPhi={rows['0']['dPhi']:+.3e}", flush=True)
    return out


def static_one(n=(0.3, 0.5, 0.81)):
    """One static-limit direction of the geminal pair with spin-1 nitrogens, beside the spin-1/2 value."""
    out = {}
    for dN in (2, 3):
        m = summarise(pair_map(*MODELS["geminal"], n=n, isotropic=False, dN=dN))
        out[str(dN)] = dict(direction=list(n), Phi=m["Phi"], g=m["g"], r_x=m["r"]["X"]["X"], e_x=m["e"]["X"],
                            dPhi_scalar=m["steady_scalar_only"]["dPhi"], dPhi_all=m["steady_all"]["dPhi"])
        print(f"  dN={dN}: x0={m['g']['X']:+.3e} r_x={m['r']['X']['X']:.3f} dPhi scalar={out[str(dN)]['dPhi_scalar']:+.2e}", flush=True)
    return out


def complete_field(fields=(25e-6, 37.5e-6, 50e-6, 62.5e-6, 75e-6)):
    """Field dependence of the complete yield change for one, two and three protons (guards against a zero crossing at 50 uT)."""
    cases = {"Hb1": (("N5", "N10", "Hb1"), ("Hb1",)), "Hb1,Hb2": (MODELS["geminal"][0], ("Hb1", "Hb2")), "Hb1,H1": (MODELS["Hb1-H1"][0], ("Hb1", "H1")),
             "Hb1,Hb2,H1": (("N5", "N10", "Hb1", "Hb2", "H1"), ("Hb1", "Hb2", "H1"))}
    out = {}
    for lab, (nuc, protons) in cases.items():
        rows = []
        for B in fields:
            m = pair_map(nuc, protons[0], protons[-1], B=B, complete=protons); s = steady(m)
            pol = [k for k in m["g"] if k.count("Z") == 1 and set(k) <= {"E", "Z"}]
            rows.append(dict(B_uT=B * 1e6, Phi=m["Phi"], dPhi=s["dPhi"], dPhi_closed=steady(m, closed=True)["dPhi"], largest_eigenvalue=max(s["eigenvalues"]),
                             gain_actual=s["gain_actual"], gain_bound=s["gain_bound"],
                             polarisation={k: m["g"][k] for k in pol}, dPhi_polarisation_only=steady(m, keep=tuple(pol))["dPhi"]))
        out[lab] = rows
        print(f"  {lab}: " + "  ".join(f"{r['B_uT']:g}uT dPhi {r['dPhi']:+.2e} pol {r['dPhi_polarisation_only']:+.2e} eig {r['largest_eigenvalue']:.2f} p0 {[float('%.1e' % v) for v in r['polarisation'].values()]}" for r in rows), flush=True)
    return out


def flavin(fields=(0.0, 25e-6, 37.5e-6, 50e-6, 62.5e-6, 75e-6), three=(0.0, 25e-6, 50e-6, 75e-6)):
    """A proton of the flavin radical carried together with H-beta-1 of the tryptophan, and two equivalent flavin protons
    with H-beta-1: every order of the protons carried, no loss between cycles, for molecules that recombined in every
    cycle and for the closed cycle. No steady value is given for the former where the retention matrix has an eigenvalue near 1."""
    cases = {"H6,Hb1": ("H6", "Hb1"), "H8,Hb1": ("H8a", "Hb1"), "HbF,Hb1": ("HbFa", "Hb1"), "H7,Hb1": ("H7", "Hb1"),
             "H8,H8,Hb1": ("H8a", "H8b", "Hb1"), "HbF,HbF,Hb1": ("HbFa", "HbFb", "Hb1")}
    out = {}
    for lab, protons in cases.items():
        nuc = ("N5", "N10") + protons; rows = []
        for B in (fields if len(protons) == 2 else three):
            m = pair_map(nuc, protons[0], protons[-1], B=B, complete=protons); s = steady(m); sc = steady(m, closed=True); top = max(s["eigenvalues"])
            row = dict(B_uT=B * 1e6, Phi=m["Phi"], n_orders=len(m["g"]), dPhi=s["dPhi"] if top < 0.99 else None, largest_eigenvalue=top,
                       dPhi_closed=sc["dPhi"], largest_modulus_closed=max(abs(x) for x in sc["eigenvalues"]),
                       N_closed=m["Phi"] * (1 - m["Phi"]) / sc["dPhi"] ** 2 if sc["dPhi"] else None)
            if len(protons) == 2:
                row["x0"] = pair_map(nuc, protons[0], protons[1], B=B)["g"]["X"]
            else:
                row["x0_equivalent_pair"] = pair_map(nuc, protons[0], protons[1], B=B)["g"]["X"]
            rows.append(row)
            print(f"  {lab} {B * 1e6:g} uT: closed {sc['dPhi']:+.2e}  recombined {s['dPhi']:+.2e} (eig {top:.3f})", flush=True)
        out[lab] = rows
    return out


def flavin_checks():
    """Checks of the models with a proton on each radical, and the couplings they use."""
    import two_channel_cycle as tc
    out = {"couplings_mT": {k: float(np.trace(TENSOR_mT[k]) / 3) for k in ("H6", "H8a", "HbFa", "H7", "Hb1")}}
    # the same pair without nitrogens, built in two_channel_cycle.py from the spin operators of four spins
    aF, aT = out["couplings_mT"]["H8a"], out["couplings_mT"]["Hb1"]
    N = tc.channels(pm.REF["kS"], 0.0, a=(aF, aT), radical=(0, 1), r=1.0 / (pm.REF["T2e_ns"] * 1e-3), kf=pm.REF["kf"])
    ref = tc.resolve(N, tc.cycle(N, keep="S")); m = pair_map(("H8a", "Hb1"), "H8a", "Hb1"); st = steady(m, closed=True)
    out["without_nitrogens"] = dict(dPhi_closed=st["dPhi"], dPhi_closed_other_code=ref["dPhi"], difference=abs(st["dPhi"] - ref["dPhi"]),
                                    x0=m["g"]["X"], x0_other_code=ref["g_singlet_product"]["X"], Phi_difference=abs(m["Phi"] - ref["Phi0"]))
    # reciprocity on a fixed axis with the nitrogens present: e_j(B) = parity_j (4 / Tr O_j^2) Phi(-B) g_j(-B)
    rec = {}
    for lab, protons in (("H6,Hb1", ("H6", "Hb1")), ("H8,Hb1", ("H8a", "Hb1"))):
        nuc = ("N5", "N10") + protons; a, b = pair_map(nuc, *protons, B=B0), pair_map(nuc, *protons, B=-B0)
        rec[lab] = float(max(abs(a["e"][k] - PARITY[k] * a["reciprocity_factor"][k] * b["Phi"] * b["g"][k]) for k in ORDERS))
    out["reciprocity_error"] = rec
    return out


def jones_hore():
    """The reference model with the recombination term of Jones and Hore in place of that of Haberkorn."""
    out = {}
    for lab, kin in (("Haberkorn", {}), ("Jones-Hore", {"jones_hore": True})):
        nuc = ("N5", "N10", "Hb1"); m = pair_map(nuc, "Hb1", "Hb1", complete=("Hb1",), kin=kin); k = next(iter(m["g"]))
        mm = pair_map(nuc, "Hb1", "Hb1", B=-B0, complete=("Hb1",), kin=kin)
        out[lab] = dict(Phi=m["Phi"], p0=m["g"][k], r=m["r"][k][k], eps=m["e"][k], dPhi_closed=steady(m, closed=True)["dPhi"],
                        reciprocity_error=abs(m["e"][k] + m["reciprocity_factor"][k] * mm["Phi"] * mm["g"][k]))     # fixed axis: e(B) = -Phi(-B) p0(-B)
        print(f"  {lab}: Phi={m['Phi']:.4f} p0={m['g'][k]:+.3e} r={m['r'][k][k]:.4f} eps={m['e'][k]:+.4e} reciprocity {out[lab]['reciprocity_error']:.1e}", flush=True)
    return out


def parameters():
    """Isotropic couplings and principal values (MHz) of the two protons added to the reference model."""
    out = {}
    for k in ("Hb2", "H1"):
        A = MT * TENSOR_mT[k]; pr = np.linalg.eigvalsh(0.5 * (A + A.T))
        out[k] = dict(a_MHz=float(np.trace(A) / 3), principal_MHz=[float(x) for x in pr])
    return out


def fast_relaxation():
    """The two beta protons with fast electron relaxation (T_e = 0.03 us on both radicals), beside the reference 1 us."""
    out = {}
    for lab, kin in (("1 us", None), ("0.03 us", dict(T2e_ns=30.0))):
        m = summarise(pair_map(*MODELS["geminal"], kin=kin))
        out[lab] = dict(Phi=m["Phi"], x0=m["g"]["X"], p0=[m["g"]["Pa"], m["g"]["Pb"]], largest_eigenvalue=max(m["steady_all"]["eigenvalues"]), dPhi=m["steady_all"]["dPhi"],
                        dPhi_closed=m["closed"]["dPhi"])
        print(f"  T_e = {lab}: {out[lab]}")
    return out


JOBS = {"jones_hore": jones_hore, "flavin_checks": flavin_checks, "flavin": flavin, "fast_relaxation": fast_relaxation, "parameters": parameters, "complete_field": complete_field, "static_one": static_one, "isotropic": isotropic, "scans": scans, "three": three_protons, "static": static, "qutip": qutip_check, "complete": complete}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(JOBS)):
        t0 = time.time(); print(name, flush=True)
        save(name, JOBS[name]())
        print(f"  done in {time.time() - t0:.0f} s", flush=True)
