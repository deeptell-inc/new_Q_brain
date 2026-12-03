#!/usr/bin/env python3
"""Checks and extensions of the one-cycle map.

  symmetry    zero-field tests in the static limit (where symmetry forbids polarisation, and where it does not)
  qutip       the reference model rebuilt from QuTiP operators, solved algebraically and by time integration
  lebedev     orientation averages in the static limit with Lebedev quadrature of increasing order

    python3 qbscreen/carryover/extra_checks.py [name ...]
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

OUT = HERE / "extra_checks.json"
B0 = pm.B0


def save(key, value):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = value
    OUT.write_text(json.dumps(res, indent=1))


# ---------------------------------------------------------------------------------------------
def symmetry():
    """Zero field, static tensors, singlet-born pairs, polarisation along (1,1,1)."""
    n = tuple(np.ones(3) / np.sqrt(3))
    full = pm.published_couplings()
    iso = pm.isotropic_couplings()
    cases = {
        "full tensors": full,
        # symmetry-forbidden cases: a rotation by pi about a principal axis of the proton tensor,
        # applied to all spins, leaves the model unchanged and reverses the other two components
        "nitrogen tensors isotropic, proton tensor full": [iso[0], iso[1], full[2]],
        "nitrogen couplings removed, proton tensor full": [(0, 2, 0 * full[0][2]), (0, 3, 0 * full[1][2]), full[2]],
        "all tensors diagonal in one frame": [(e, k, np.diag(np.linalg.eigvalsh(A))) for e, k, A in full],
    }
    out = {}
    for lab, cpl in cases.items():
        row = {}
        for Bf, tag in ((0.0, "B=0"), (B0, "B=50uT")):
            cm = pm.cycle_map(pm.hamiltonian(cpl, Bf, direction=n, dims=pm.ONE), pm.ONE, direction=n, **pm.REF)
            k = pm.coefficients(cm, 1.0)["S"]
            row[tag] = dict(Phi=k["y0"], p0=k["gen"], eps=k["e"], r=k["ret"], eps_plus_Phi_p0=k["e"] + k["c"])
        out[lab] = row
        print(f"  {lab:50s} B=0: p0={row['B=0']['p0']:+.3e} eps={row['B=0']['eps']:+.3e} eps+Phi*p0={row['B=0']['eps_plus_Phi_p0']:+.1e}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------
def qutip_check():
    """The reference model built with QuTiP's operators and superoperators only."""
    import qutip as qt
    dims = [2, 2, 3, 3, 2]
    def op(o, i):
        return qt.tensor([o if j == i else qt.qeye(d) for j, d in enumerate(dims)])
    def spin(i):
        j = (dims[i] - 1) / 2
        return [op(qt.jmat(j, a), i) for a in "xyz"]
    S1, S2, N5, N10, Hb = (spin(i) for i in range(5))
    nu_e = 2.0023193043 * 9.2740100783e-24 * B0 / 6.62607015e-34 / 1e6     # MHz
    P = pm.published_couplings()
    kb, kf, Te = pm.REF["kS"], pm.REF["kf"], pm.REF["T2e_ns"] * 1e-3
    TN = pm.REF["n_relax"]
    PS = 0.25 - sum(a * b for a, b in zip(S1, S2))

    def build(tensors, n):
        H = nu_e * sum(n[m] * (S1[m] + S2[m]) for m in range(3))
        for el, nuc, A in ((S1, N5, tensors[0]), (S1, N10, tensors[1]), (S2, Hb, tensors[2])):
            for m in range(3):
                for v in range(3):
                    if A[m, v]:
                        H = H + A[m, v] * el[m] * nuc[v]
        Heff = 2 * np.pi * H - 1j * (0.5 * kb * PS + 0.5 * kf)
        L = -1j * (qt.spre(Heff) - qt.spost(Heff.dag()))
        for a in S1 + S2:
            L = L + (1.0 / Te) * qt.lindblad_dissipator(a)
        for nuc, T in ((N5, TN[0]), (N10, TN[1])):
            for a in nuc:
                L = L + (1.0 / T) * qt.lindblad_dissipator(a)
        return L

    def rho0(s, p, n):
        s1, s2 = [qt.jmat(0.5, a) for a in "xyz"], [qt.jmat(0.5, a) for a in "xyz"]
        ps = 0.25 * qt.tensor(qt.qeye(2), qt.qeye(2)) - sum(qt.tensor(a, b) for a, b in zip(s1, s2))
        pt = qt.tensor(qt.qeye(2), qt.qeye(2)) - ps
        In = sum(n[m] * qt.jmat(0.5, a) for m, a in enumerate("xyz"))
        return qt.tensor(s * ps + (1 - s) * pt / 3.0, qt.qeye(3) / 3.0, qt.qeye(3) / 3.0, 0.5 * qt.qeye(2) + p * In)

    def algebraic(L, n, s):
        Ls = sp.csc_matrix(L.full()) if L.shape[0] <= 1100 else L.to("CSR").data.as_scipy().tocsc()
        lu = spla.splu(Ls)
        In = sum(n[m] * Hb[m] for m in range(3))
        vals = []
        for p in (0.0, 1.0):
            v = qt.operator_to_vector(rho0(s, p, n)).full().ravel()
            X = qt.vector_to_operator(qt.Qobj(lu.solve(-v).reshape(-1, 1), dims=[[dims, dims], [1]]))
            Phi = kb * (PS * X).tr().real; m = 2 * kb * (In * PS * X).tr().real
            vals.append((Phi, m))
        (Phi0, c0), (Phi1, c1) = vals
        eps = Phi1 - Phi0; R = c1 - c0
        return dict(Phi=Phi0, p0=c0 / Phi0, eps=eps, r=(R - c0 * eps / Phi0) / Phi0)

    out = {}
    cases = {"isotropic limit": ([np.eye(3) * np.trace(A) / 3 for _, _, A in P], (0.0, 0.0, 1.0)),
             "static limit, field along (1,1,1)": ([A for _, _, A in P], tuple(np.ones(3) / np.sqrt(3)))}
    for lab, (tensors, n) in cases.items():
        L = build(tensors, n)
        mine = pm.coefficients(pm.cycle_map(pm.hamiltonian(
            [(0, 2, tensors[0]), (0, 3, tensors[1]), (1, 4, tensors[2])], B0, direction=n, dims=pm.ONE), pm.ONE, direction=n, **pm.REF), 1.0)["S"]
        q = algebraic(L, n, 1.0)
        out[lab] = dict(qutip=q, map=dict(Phi=mine["y0"], p0=mine["gen"], eps=mine["e"], r=mine["ret"]),
                        max_abs_difference=max(abs(q["Phi"] - mine["y0"]), abs(q["p0"] - mine["gen"]),
                                               abs(q["eps"] - mine["e"]), abs(q["r"] - mine["ret"])))
        print(f"  {lab}: qutip {q}\n      max |difference| = {out[lab]['max_abs_difference']:.2e}", flush=True)
    # time integration of the isotropic reference, singlet-born
    n = (0.0, 0.0, 1.0); L = build(cases["isotropic limit"][0], n)
    In = Hb[2]; tl = np.linspace(0.0, 30.0, 30001)                 # us, 1 ns steps
    vals = []
    for p in (0.0, 1.0):
        sol = qt.mesolve(L, rho0(1.0, p, n), tl, e_ops=[PS, 2 * In * PS],
                         options=dict(atol=1e-13, rtol=1e-11, nsteps=10 ** 7, method="adams", normalize_output=False))
        from scipy.integrate import simpson
        vals.append((kb * simpson(np.real(sol.expect[0]), x=tl), kb * simpson(np.real(sol.expect[1]), x=tl)))
    (Phi0, c0), (Phi1, c1) = vals
    eps = Phi1 - Phi0; R = c1 - c0
    ti = dict(Phi=Phi0, p0=c0 / Phi0, eps=eps, r=(R - c0 * eps / Phi0) / Phi0)
    a = out["isotropic limit"]["map"]
    out["isotropic limit, integrated in time"] = dict(qutip=ti, max_abs_difference=max(abs(ti[k] - a[k]) for k in a))
    print(f"  time integration: {ti}\n      max |difference| = {out['isotropic limit, integrated in time']['max_abs_difference']:.2e}", flush=True)
    return out


# ---------------------------------------------------------------------------------------------
def lebedev(orders=(7, 11, 15)):
    """Orientation averages in the static limit, singlet-born pairs at 50 uT."""
    from scipy.integrate import lebedev_rule
    out = {}
    for order in orders:
        x, w = lebedev_rule(order); w = w / w.sum()
        acc = dict(p0=0.0, abs_p0=0.0, r=0.0, signed_dPhi=0.0, abs_dPhi=0.0, Phi=0.0)
        ext = dict(max_abs_p0=0.0, max_dPhi=0.0, min_r=1.0, max_r=0.0)
        for i in range(x.shape[1]):
            n = tuple(x[:, i])
            c = pm.both(pm.static(n))["s1"]
            sgn = c["eps"] * c["p_ss"]
            for k, v in (("p0", c["p0"]), ("abs_p0", abs(c["p0"])), ("r", c["r"]), ("signed_dPhi", sgn),
                         ("abs_dPhi", abs(sgn)), ("Phi", c["Phi"])):
                acc[k] += w[i] * v
            ext["max_abs_p0"] = max(ext["max_abs_p0"], abs(c["p0"])); ext["max_dPhi"] = max(ext["max_dPhi"], abs(sgn))
            ext["min_r"] = min(ext["min_r"], c["r"]); ext["max_r"] = max(ext["max_r"], c["r"])
        out[str(order)] = dict(n_points=int(x.shape[1]), **acc, **ext)
        print(f"  order {order:2d} ({x.shape[1]:3d} points): " + "  ".join(f"{k}={v:+.3e}" for k, v in acc.items()), flush=True)
        save("lebedev", out)
    return out


# ---------------------------------------------------------------------------------------------
JOBS = {"symmetry": symmetry, "qutip": qutip_check, "lebedev": lebedev}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(JOBS)):
        t0 = time.time(); print(name, flush=True)
        save(name, JOBS[name]())
        print(f"  done in {time.time() - t0:.0f} s", flush=True)
