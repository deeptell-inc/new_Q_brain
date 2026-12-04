#!/usr/bin/env python3
"""One cycle of the reference pair on a tumbling molecule (random reorientation with correlation time tau_c).

The molecule keeps an orientation for an exponentially distributed time of mean tau_c and then takes a new,
random one (strong-collision model). The correlation function of every anisotropic coupling is then
exp(-t / tau_c), as for rotational diffusion with rank-2 correlation time tau_c in the fast-motion regime, and
the model remains defined when the anisotropy is not small against 1 / tau_c. With L(Omega) the Liouvillian of
the pair for orientation Omega, the time integral X of the density operator, averaged over the ensemble, obeys

    X = Gbar [rho(0) + X / tau_c],        Gbar = < (1 / tau_c - L(Omega))^-1 >_Omega ,

which is solved without sampling. tau_c -> 0 is the isotropic limit and tau_c -> infinity the static limit.
The spin state is continuous in the laboratory frame when the molecule jumps; each L(Omega) is built in the
molecular frame (tensors fixed, field along n) and carried to the laboratory frame by a rotation of all spins.

    python3 qbscreen/carryover/tumbling.py [job ...]
"""
import json
import os
import pathlib
import sys
import time
import warnings

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.integrate import lebedev_rule
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")

import polarisation_map as pm                                   # noqa: E402
from qbscreen.general_spin import embed                         # noqa: E402

OUT = HERE / os.environ.get("TUMBLING_OUT", "tumbling.json")       # a second process can write to its own file
DIMS = pm.ONE; D = int(np.prod(DIMS)); DN = D // 4; B0 = pm.B0
TAU_C_US = 1e6 * json.loads((ROOT / "simulation_results/panel/open5_relaxation_estimate.json").read_text())["prediction"]["tau_c_s"]
# Headline kinetics: no phenomenological electron relaxation (the tumbling supplies it); 14N quadrupolar term kept.
HEAD = {**pm.REF, "T2e_ns": None}
WITH_TE = dict(pm.REF)

OPS = pm._ops(DIMS)
SPIN = [[embed(OPS[k][m], k, DIMS) for m in range(3)] for k in range(len(DIMS))]
JTOT = [sum(s[m] for s in SPIN) for m in range(3)]
P_S = pm._singlet_projector(DIMS)
MZ = np.rint(2 * np.real(np.diag(JTOT[2]))).astype(int)
KEEP = np.flatnonzero((MZ[:, None] == MZ[None, :]).reshape(-1, order="F"))      # elements between states of equal projection
SIGZ = np.kron(np.eye(DN // 2), np.diag([1.0, -1.0]))                            # 2 I_z of the proton, nuclear space
PS4 = np.asarray(pm._singlet_projector((2, 2)))


def save(key, value):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = value
    OUT.write_text(json.dumps(res, indent=1))


def liouvillian(H, kin):
    deph = []
    if kin["T2e_ns"]:
        deph += [(1.0 / (kin["T2e_ns"] * 1e-3), SPIN[i][m]) for i in (0, 1) for m in range(3)]
    if kin["n_relax"]:
        deph += [(1.0 / T, SPIN[k][m]) for k, T in zip((2, 3), kin["n_relax"]) for m in range(3)]
    L = pm.liouvillian(H, P_S, np.eye(D) - P_S, kin["kS"], 0.0, deph)
    return (L - kin["kf"] * sp.identity(D * D, format="csc")).tocsc()


def spin_rotation(n):
    """U with U J_z U^+ = J.n for the total spin of the pair and its nuclei."""
    theta = np.arccos(np.clip(n[2], -1, 1)); phi = np.arctan2(n[1], n[0])
    U = la.expm(-1j * phi * JTOT[2]) @ la.expm(-1j * theta * JTOT[1])
    assert np.abs(U @ JTOT[2] @ U.conj().T - sum(n[m] * JTOT[m] for m in range(3))).max() < 1e-10
    return U


def initial_states():
    """Singlet-born pair, nitrogens unpolarised: proton unpolarised, and unit polarisation along the field (linear part)."""
    mixN = np.eye(DN // 2) / (DN // 2)
    return [np.kron(PS4, np.kron(mixN, np.eye(2) / 2)), np.kron(PS4, np.kron(mixN, np.diag([0.5, -0.5])))]


def exits(X, kin):
    """Yield and proton-polarisation flux into the singlet product (S) and the forward product (U)."""
    MS = kin["kS"] * pm._trace_e(P_S @ X @ P_S, DN); MU = kin["kf"] * pm._trace_e(X, DN)
    return {k: (np.trace(M).real, np.trace(SIGZ @ M).real) for k, M in (("S", MS), ("U", MU))}


def summary(X0, X1, kin):
    """Coefficients of the one-cycle map from the two solutions (unpolarised, unit polarisation)."""
    a, b = exits(X0, kin), exits(X1, kin); out = {}
    for k in "SU":
        y0, c = a[k]; e, R = b[k]
        out[k] = dict(y0=y0, e=e, c=c, R=R, gen=c / y0, ret=(R - c * e / y0) / y0)
    S, U = out["S"], out["U"]
    res = dict(Phi=S["y0"], p0=S["gen"], r=S["ret"], eps=S["e"], reciprocity=S["e"] - S["c"], exits=out, total_yield=S["y0"] + U["y0"])
    res["returned_every_time"] = dict(p=S["gen"] / (1 - S["ret"]), dPhi=S["e"] * S["gen"] / (1 - S["ret"]))
    res["forward_returns_relaxed"] = dict(p=S["c"] / (1 - S["R"]), dPhi=S["e"] * S["c"] / (1 - S["R"]))
    res["forward_returns_polarised"] = dict(p=(S["c"] + U["c"]) / (1 - S["R"] - U["R"]), dPhi=S["e"] * (S["c"] + U["c"]) / (1 - S["R"] - U["R"]))
    for k in ("returned_every_time", "forward_returns_relaxed", "forward_returns_polarised"):
        res[k]["N"] = S["y0"] * (1 - S["y0"]) / res[k]["dPhi"] ** 2
    return res


def tumbling(tau_us, B=B0, order=15, kin=HEAD, verbose=False):
    """Solve the cycle for jump time tau_us (microseconds); None is the static limit (orientation average)."""
    x, w = lebedev_rule(order); w = w / w.sum(); shift = 0.0 if tau_us is None else 1.0 / tau_us
    couplings = pm.published_couplings(); eye = sp.identity(D * D, format="csc"); fac = []
    for i in range(x.shape[1]):
        n = x[:, i]; L = liouvillian(pm.hamiltonian(couplings, B, direction=n, dims=DIMS), kin)
        fac.append((L, spla.splu((shift * eye - L).tocsc()), spin_rotation(n)))

    def apply(V, with_L):
        """Gbar[V] (with_L False) or -< L G >[V] = (1 - Gbar / tau)[V] (with_L True), laboratory frame, equal-projection block."""
        acc = np.zeros((D, D), complex)
        for wi, (L, lu, U) in zip(w, fac):
            y = lu.solve((U @ V @ U.conj().T).reshape(-1, order="F"))
            if with_L:
                y = -(L @ y)
            acc += wi * (U.conj().T @ y.reshape(D, D, order="F") @ U)
        out = np.zeros(D * D, complex); flat = acc.reshape(-1, order="F"); out[KEEP] = flat[KEEP]
        return out.reshape(D, D, order="F")

    # Preconditioner for fast tumbling: the inverse of the same operator in the isotropic limit, 1 - L_iso^-1 / tau.
    pre = None
    if tau_us is not None and tau_us < 2e-3:
        iso = [(e, k, np.eye(3) * np.trace(A) / 3.0) for e, k, A in couplings]
        lu_iso = spla.splu(liouvillian(pm.hamiltonian(iso, B, dims=DIMS), kin))
        def pre_mv(v):
            V = np.zeros(D * D, complex); V[KEEP] = v
            return v - shift * lu_iso.solve(V)[KEEP]
        pre = spla.LinearOperator((KEEP.size, KEEP.size), matvec=pre_mv, dtype=complex)

    sols = []; its = []
    for rho0 in initial_states():
        rhs = apply(rho0.astype(complex), False)
        if tau_us is None:
            sols.append(rhs); its.append(0); continue
        count = [0]
        def mv(v):
            V = np.zeros(D * D, complex); V[KEEP] = v; count[0] += 1
            return apply(V.reshape(D, D, order="F"), True).reshape(-1, order="F")[KEEP]
        A = spla.LinearOperator((KEEP.size, KEEP.size), matvec=mv, dtype=complex)
        v, info = spla.gmres(A, rhs.reshape(-1, order="F")[KEEP], M=pre, rtol=1e-11, atol=0.0, restart=300, maxiter=20)
        assert info == 0, info
        X = np.zeros(D * D, complex); X[KEEP] = v; sols.append(X.reshape(D, D, order="F")); its.append(count[0])
    res = summary(sols[0], sols[1], kin)
    res.update(tau_us=tau_us, B_uT=B * 1e6, n_directions=int(x.shape[1]), gmres_matvecs=its)
    if verbose:
        print(f"    tau={tau_us} us, {x.shape[1]} directions: Phi={res['Phi']:.5f} p0={res['p0']:+.4e} r={res['r']:.4f} eps={res['eps']:+.4e} "
              f"eps-Phi*p0={res['reciprocity']:+.1e} yields sum to {res['total_yield']:.10f} matvecs {its}", flush=True)
    return res


def reference(kin):
    """Isotropic limit from the existing code, same kinetics."""
    c = pm.coefficients(pm.iso(**kin), 1.0)["S"]
    return dict(Phi=c["y0"], p0=c["gen"], r=c["ret"], eps=c["e"])


# ---------------------------------------------------------------------------------------------------------
def timing():
    t0 = time.time(); r = tumbling(TAU_C_US, order=5, verbose=True)
    print(f"  14 directions, tau_c = {TAU_C_US * 1e3:.1f} ns: {time.time() - t0:.0f} s")
    return dict(seconds=time.time() - t0, result=r)


def limits():
    """tau -> 0 against the isotropic limit and tau -> infinity against the static orientation average."""
    out = {}
    for lab, kin in (("with T_e = 1 us", WITH_TE), ("headline kinetics", HEAD)):
        fast = tumbling(1e-7, order=7, kin=kin, verbose=True); iso = reference(kin)
        out[lab] = dict(fast=fast, isotropic=iso, max_difference=max(abs(fast[k] - iso[k]) for k in iso))
        print(f"  {lab}: isotropic {iso}\n      max |difference| at tau = 0.1 ps: {out[lab]['max_difference']:.1e}", flush=True)
    x, w = lebedev_rule(7); w = w / w.sum(); acc = np.zeros(4)
    for i in range(x.shape[1]):
        cm = pm.static(tuple(x[:, i]), **WITH_TE)
        acc += w[i] * np.array([cm["y"]["S"][0, 0], cm["m"]["S"][0, 0], cm["y"]["S"][0, 1], cm["m"]["S"][0, 1]])
    slow = tumbling(None, order=7, kin=WITH_TE, verbose=True); S = slow["exits"]["S"]
    out["static"] = dict(tumbling=[S["y0"], S["c"], S["e"], S["R"]], direct=acc.tolist(),
                         max_difference=float(np.abs(np.array([S["y0"], S["c"], S["e"], S["R"]]) - acc).max()))
    print(f"  static limit, 26 directions: max |difference| = {out['static']['max_difference']:.1e}", flush=True)
    return out


def redfield(tau_us=1e-4, kin=HEAD):
    """Second-order relaxation theory at short tau: isotropic Liouvillian plus tau <[H_aniso, [H_aniso, .]]>."""
    couplings = pm.published_couplings()
    iso = [(e, k, np.eye(3) * np.trace(A) / 3.0) for e, k, A in couplings]
    L0 = liouvillian(pm.hamiltonian(iso, B0, dims=DIMS), kin); eye = sp.identity(D, format="csr")
    rots = Rotation.create_group("I").as_matrix(); Dd = sp.csr_matrix((D * D, D * D), dtype=complex)
    for Rm in rots:
        H1 = sp.csr_matrix(sum((Rm @ (A - np.eye(3) * np.trace(A) / 3.0) @ Rm.T)[a, b] * SPIN[e][a] @ SPIN[k][b]
                               for e, k, A in couplings for a in range(3) for b in range(3)))
        C = 2 * np.pi * (sp.kron(eye, H1) - sp.kron(H1.T, eye))             # commutator, column-stacked vectors
        Dd = Dd + C @ C
    L = (L0 - (tau_us / len(rots)) * Dd).tocsc(); lu = spla.splu(L)
    X = [lu.solve(-r.reshape(-1, order="F").astype(complex)).reshape(D, D, order="F") for r in initial_states()]
    red = summary(X[0], X[1], kin); jump = tumbling(tau_us, order=7, kin=kin, verbose=True)
    out = dict(tau_us=tau_us, redfield={k: red[k] for k in ("Phi", "p0", "r", "eps")}, jump={k: jump[k] for k in ("Phi", "p0", "r", "eps")},
               isotropic=reference(kin), max_difference=max(abs(red[k] - jump[k]) for k in ("Phi", "p0", "r", "eps")))
    print(f"  tau = {tau_us * 1e3:g} ns: Redfield {out['redfield']}\n      jump model {out['jump']}\n      isotropic {out['isotropic']}\n      max |difference| = {out['max_difference']:.1e}", flush=True)
    return out


def convergence(orders=(7, 9, 11, 15, 17)):
    out = {}
    for o in orders:
        t0 = time.time(); r = tumbling(TAU_C_US, order=o, verbose=True); r["seconds"] = time.time() - t0; out[str(o)] = r
    return out


def scan(taus_ns=(0.01, 0.1, 0.3, 1.0, 3.0, 7.6, 15.2, 30.4, 100.0, 300.0, 1000.0, 10000.0), order=15):
    """Dependence on the correlation time, headline kinetics; the last entry is the static limit."""
    rows = []
    for t in taus_ns:
        rows.append(tumbling(t * 1e-3, order=order, verbose=True)); save("scan", rows)
    rows.append(tumbling(None, order=order, verbose=True))
    return rows


def scan_fine(taus_ns=(5.0, 10.0, 12.0, 20.0, 25.0, 40.0, 60.0, 200.0), order=11):
    """Further correlation times around the change of sign of the generated polarisation."""
    return [tumbling(t * 1e-3, order=order, verbose=True) for t in taus_ns]


def _trajectories(args):
    """Sampled jump trajectories: time integrals of U^+ O U for O = P_S and O = P_S (2 I_z), without Lindblad terms."""
    seed, n_traj, tau_us, t_max = args
    rng = np.random.default_rng(seed); couplings = pm.published_couplings(); kS, kf = HEAD["kS"], HEAD["kf"]
    zee = pm.hamiltonian([], B0, dims=DIMS); O = [P_S, P_S @ np.kron(np.eye(4), SIGZ)]
    rho = initial_states(); out = np.zeros((n_traj, 4))
    for it in range(n_traj):
        W = np.eye(D, dtype=complex); acc = [np.zeros((D, D), complex) for _ in O]; t = 0.0
        while t < t_max:
            dt = min(rng.exponential(tau_us), t_max - t); Rm = Rotation.random(random_state=rng).as_matrix()
            H = zee + sum((Rm @ A @ Rm.T)[a, b] * SPIN[e][a] @ SPIN[k][b] for e, k, A in couplings for a in range(3) for b in range(3))
            lam, V = np.linalg.eig(2 * np.pi * H - 0.5j * kS * P_S - 0.5j * kf * np.eye(D)); VW = np.linalg.solve(V, W)
            x = 1j * (np.conj(lam)[:, None] - lam[None, :])                 # exponents of U^+ O U in the eigenbasis (real part < 0)
            f = (np.exp(x * dt) - 1.0) / x
            for q, o in enumerate(O):
                acc[q] += VW.conj().T @ ((V.conj().T @ o @ V) * f) @ VW
            W = (V * np.exp(-1j * lam * dt)) @ VW; t += dt
        out[it] = [kS * np.trace(rho[a] @ acc[q]).real for q in (0, 1) for a in (0, 1)]      # Phi0, e, c, R
    return out


def trajectory_check(n_traj=4000, n_proc=8, t_max=14.0):
    """Independent check at tau_c = 15 ns by sampling: singlet yield and retention, model without the 14N term."""
    import multiprocessing as mp
    with mp.Pool(n_proc) as pool:
        res = np.concatenate(pool.map(_trajectories, [(1000 + i, n_traj // n_proc, TAU_C_US, t_max) for i in range(n_proc)]))
    m = res.mean(0); se = res.std(0, ddof=1) / np.sqrt(len(res)); Phi, e, c, R = m
    r = (R - c * e / Phi) / Phi; ref = json.loads((HERE / "tumbling.json").read_text())["variants"]["no 14N quadrupolar term"]
    out = dict(n_trajectories=int(len(res)), Phi=float(Phi), Phi_se=float(se[0]), r=float(r), r_se=float(se[3] / Phi), p0=float(c / Phi), p0_se=float(se[2] / Phi),
               eps=float(e), eps_se=float(se[1]), closed_solution={k: ref[k] for k in ("Phi", "r", "p0", "eps")})
    print(f"  {len(res)} trajectories: Phi = {Phi:.4f} +- {se[0]:.4f} ({ref['Phi']:.4f})   r = {r:.4f} +- {se[3] / Phi:.4f} ({ref['r']:.4f})   "
          f"p0 = {c / Phi:+.1e} +- {se[2] / Phi:.1e} ({ref['p0']:+.1e})   eps = {e:+.1e} +- {se[1]:.1e} ({ref['eps']:+.1e})", flush=True)
    return out


def trajectory_scan(taus_ns=(30.4, 60.0, 100.0), n_traj=8000, n_proc=16, t_max=14.0):
    """Sampled trajectories at correlation times at which the generated polarisation is large enough to resolve.

    Model without the 14N term, as in trajectory_check. Fixed before the run: 8000 trajectories at each time, seeds
    2000 + 100 j + i; the sample is taken to agree with the closed solution if Phi, r, p0 and eps each lie within three
    standard errors of it, and to show the sign of p0 if p0 exceeds three standard errors. The values of every trajectory
    are written to tumbling_sampling_values.csv."""
    import multiprocessing as mp
    kin = {**HEAD, "n_relax": None}; out = {}; rows = []
    for j, t in enumerate(taus_ns):
        seeds = [2000 + 100 * j + i for i in range(n_proc)]
        with mp.Pool(n_proc) as pool:
            parts = pool.map(_trajectories, [(s, n_traj // n_proc, t * 1e-3, t_max) for s in seeds])
        res = np.concatenate(parts); m = res.mean(0); se = res.std(0, ddof=1) / np.sqrt(len(res)); Phi, e, c, R = m
        rows += [(t, s, *v) for s, part in zip(seeds, parts) for v in part]
        ref = tumbling(t * 1e-3, order=11, kin=kin, verbose=True)
        smp = dict(Phi=float(Phi), r=float((R - c * e / Phi) / Phi), p0=float(c / Phi), eps=float(e))
        err = dict(Phi=float(se[0]), r=float(se[3] / Phi), p0=float(se[2] / Phi), eps=float(se[1]))
        out[f"{t:g} ns"] = dict(n_trajectories=int(len(res)), seeds=seeds, sample=smp, standard_error=err, closed_solution={k: ref[k] for k in smp},
                                deviation_in_standard_errors={k: (smp[k] - ref[k]) / err[k] for k in smp},
                                agrees=bool(all(abs(smp[k] - ref[k]) <= 3 * err[k] for k in smp)), p0_sign_resolved=bool(abs(smp["p0"]) > 3 * err["p0"]),
                                p0_from_eps=float(e / Phi), p0_from_eps_se=float(se[1] / Phi))
        print(f"  {t:g} ns, {len(res)} trajectories: " + "  ".join(f"{k} = {smp[k]:+.4e} +- {err[k]:.1e} ({ref[k]:+.4e})" for k in smp), flush=True)
        save("trajectory_scan", out)
        np.savetxt(HERE / "tumbling_sampling_values.csv", np.array(rows), delimiter=",", header="tau_ns,seed,Phi0,e,c,R", comments="",
                   fmt=["%g", "%d", "%.8e", "%.8e", "%.8e", "%.8e"])
    return out


def convergence_long():
    """Convergence in the number of field directions at longer correlation times, where the resolvent varies more with direction."""
    out = {}
    for lab, tau, orders in (("60 ns", 0.06, (11, 15, 17)), ("1000 ns", 1.0, (15, 17, 19)), ("static", None, (15, 17, 19))):
        out[lab] = {str(o): tumbling(tau, order=o, verbose=True) for o in orders}
    return out


def variants(order=15):
    out = {"T_e = 1 us added": tumbling(TAU_C_US, order=order, kin=WITH_TE, verbose=True),
           "no 14N quadrupolar term": tumbling(TAU_C_US, order=order, kin={**HEAD, "n_relax": None}, verbose=True)}
    for B in (25e-6, 37.5e-6, 62.5e-6, 75e-6, 0.0):
        out[f"{B * 1e6:g} uT"] = tumbling(TAU_C_US, B=B, order=order, verbose=True)
    return out


JOBS = {"timing": timing, "limits": limits, "redfield": redfield, "convergence": convergence, "scan": scan, "scan_fine": scan_fine, "variants": variants, "trajectory_check": trajectory_check, "trajectory_scan": trajectory_scan, "convergence_long": convergence_long}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(JOBS)):
        t0 = time.time(); print(name, flush=True)
        save(name, JOBS[name]())
        print(f"  done in {time.time() - t0:.0f} s", flush=True)
