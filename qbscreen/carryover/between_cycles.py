#!/usr/bin/env python3
"""Evolution of the spin orders of a proton pair between two radical-pair cycles.

Between cycles the molecule is closed-shell and the protons evolve under their mutual dipolar couplings.

Tumbling protein.  The couplings are averaged by rotation with correlation time tau_c and act as relaxation,
    d rho / dt = -tau_c < [H_DD(Omega), [H_DD(Omega), rho]] >      (all spectral densities equal: 2.1 kHz * tau_c << 1),
the average running over the orientations Omega of the rigid molecule (60 rotations of the icosahedral group,
exact for the rank-4 angular functions that occur). The five orders of spin_orders.py then obey dv/dt = G v, with
G the sum of (i) the pair's own coupling, (ii) every other proton of the structure, (iii) the scalar coupling J.

Immobilised protein.  The couplings are static and the evolution is coherent; it is followed exactly for the pair
and its nearest neighbours.

    python3 qbscreen/carryover/between_cycles.py [job ...]
"""
import json
import pathlib
import sys

import numpy as np
import scipy.linalg as la
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply
from scipy.spatial.transform import Rotation

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from qbscreen.general_spin import spin_matrices, embed          # noqa: E402

OUT = HERE / "between_cycles.json"
CLUSTER = json.loads((HERE / "proton_cluster.json").read_text())
MAPS = HERE / "spin_orders.json"

ROOT = HERE.parents[1]
TAU_C = json.loads((ROOT / "simulation_results/panel/open5_relaxation_estimate.json").read_text())["prediction"]["tau_c_s"]   # 15.2 ns
SUN_S = [r for r in json.loads((ROOT / "simulation_results/panel/open5_turnover_estimate.json").read_text())["light_driven"]
         if r["condition"].startswith("full sunlight")][0]["T_turnover_s"]                                              # mean interval in sunlight
GAMMA_H, GAMMA_N14, HBAR = 2.6752218744e8, 1.9337792e7, 1.054571817e-34
K_HH = 1e-7 * GAMMA_H ** 2 * HBAR * 1e30          # rad s^-1 angstrom^3  (2 pi * 120.1 kHz)
K_HN = K_HH * GAMMA_N14 / GAMMA_H
OMEGA_H = GAMMA_H * 50e-6                         # rad s^-1 at 50 uT
J_GEMINAL_HZ = -14.0                              # two-bond H-C-H coupling of typical size
ROT = Rotation.create_group("I").as_matrix()      # 60 proper rotations
ORDERS = ("Pa", "Pb", "X", "Z", "A")
PAIRS = {"geminal": ("TRP342:HB2", "TRP342:HB3", J_GEMINAL_HZ), "Hb1-H1": ("TRP342:HB2", "TRP342:HE1", 0.0)}
BONDED_N = {"TRP342:HE1": "NE1", "TRP342:H": "N"}    # 14N directly bonded to a proton of the residue

XYZ = {p["label"]: np.array(p["xyz"]) for p in CLUSTER["protons"]}
WATER = {p["label"]: p["water"] for p in CLUSTER["protons"]}
TRP = {k: np.array(v) for k, v in CLUSTER["trp_atoms"].items()}


def save(key, value):
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    res[key] = value
    OUT.write_text(json.dumps(res, indent=1))


def space(dims):
    return [[embed(spin_matrices((d - 1) / 2.0)[m], i, dims) for m in range(3)] for i, d in enumerate(dims)]


def dipolar(I, J, r, k=K_HH):
    d = np.linalg.norm(r); u = r / d
    return (k / d ** 3) * (sum(I[m] @ J[m] for m in range(3)) - 3 * sum(u[m] * I[m] for m in range(3)) @ sum(u[m] * J[m] for m in range(3)))


def orders(Ia, Ib, n=(0.0, 0.0, 1.0)):
    dot = sum(Ia[m] @ Ib[m] for m in range(3))
    an = sum(n[m] * Ia[m] for m in range(3)); bn = sum(n[m] * Ib[m] for m in range(3))
    cr = [Ia[1] @ Ib[2] - Ia[2] @ Ib[1], Ia[2] @ Ib[0] - Ia[0] @ Ib[2], Ia[0] @ Ib[1] - Ia[1] @ Ib[0]]
    return dict(Pa=2 * an, Pb=2 * bn, X=-dot, Z=3 * an @ bn - dot, A=2 * sum(n[m] * cr[m] for m in range(3)))


def comm(A, B):
    return A @ B - B @ A


def rate_matrix(dims, couplings):
    """M with d<O_i>/dt = -sum_j M_ij <O_j> for the orders of spins 0 and 1, from tau_c <[H,[H,.]]>."""
    S = space(dims); O = orders(S[0], S[1]); M = np.zeros((5, 5))
    for R in ROT:
        H = sum(dipolar(S[i], S[j], R @ r, k) for i, j, r, k in couplings)
        C = [comm(H, O[x]) for x in ORDERS]
        M -= np.array([[np.trace(C[i] @ C[j]).real for j in range(5)] for i in range(5)])
    return TAU_C / len(ROT) * M / np.array([np.trace(O[x] @ O[x]).real for x in ORDERS])[None, :]


def coherent_matrix(J_hz):
    """C with d<O_i>/dt = sum_j C_ij <O_j> under the scalar coupling 2 pi J Ia.Ib."""
    S = space((2, 2)); O = orders(S[0], S[1]); H = 2 * np.pi * J_hz * sum(S[0][m] @ S[1][m] for m in range(3))
    return np.array([[np.trace(O[i] @ (-1j * comm(H, O[j]))).real / np.trace(O[j] @ O[j]).real for j in ORDERS] for i in ORDERS])


def neighbours(a, b, cutoff, water=True):
    """Other spins within `cutoff` of either proton: (label, position, coupling constant, dimension)."""
    out = []
    for lab, x in XYZ.items():
        if lab in (a, b) or (WATER[lab] and not water):
            continue
        if min(np.linalg.norm(x - XYZ[a]), np.linalg.norm(x - XYZ[b])) <= cutoff:
            out.append((lab, x, K_HH, 2))
    for h, nname in BONDED_N.items():
        if h in (a, b):
            out.append((f"TRP342:{nname}", TRP[nname], K_HN, 3))
    return out


def generator(pair, cutoff=16.0, water=True, J=True, only=None):
    """G (s^-1) with dv/dt = G v for the five orders of the pair."""
    a, b, J_hz = PAIRS[pair]; rab = XYZ[b] - XYZ[a]
    M = rate_matrix((2, 2), [(0, 1, rab, K_HH)])
    nb = neighbours(a, b, cutoff, water)
    if only is not None:
        nb = [x for x in nb if x[0] in only]
    for lab, x, k, d in nb:
        M += rate_matrix((2, 2, d), [(0, 2, x - XYZ[a], k), (1, 2, x - XYZ[b], k)])
    return -M + (coherent_matrix(J_hz) if J else 0.0), len(nb)


# ---------------------------------------------------------------------------------------------------------
def validate():
    """Two spins: rho = b^2 tau_c, sigma = b^2 tau_c / 2, no decay of scalar order; rotational invariance."""
    r = np.array([0.0, 0.0, 1.794]); b2t = (K_HH / 1.794 ** 3) ** 2 * TAU_C
    M = rate_matrix((2, 2), [(0, 1, r, K_HH)])
    Q = Rotation.from_euler("zyx", [0.3, 1.1, 2.0]).as_matrix()
    c = [(0, 2, np.array([2.0, 0.5, 1.0]), K_HH), (1, 2, np.array([-0.5, 2.2, 0.3]), K_HH)]
    M3 = rate_matrix((2, 2, 2), c); M3r = rate_matrix((2, 2, 2), [(i, j, Q @ v, k) for i, j, v, k in c])
    # third spin of spin 1 against the textbook factor (4/3) S (S + 1) for the self-relaxation of a proton
    one = rate_matrix((2, 2, 3), [(0, 2, r, K_HN)])[0, 0] / ((K_HN / 1.794 ** 3) ** 2 * TAU_C)
    out = dict(rho_over_b2tau=M[0, 0] / b2t, sigma_over_b2tau=M[1, 0] / b2t, scalar_order_rate=M[2, 2] / b2t,
               rank2_rate_over_b2tau=M[3, 3] / b2t, antisymmetric_rate_over_b2tau=M[4, 4] / b2t,
               off_block_max=float(max(abs(M[i, j]) for i in range(5) for j in range(5) if i != j and {i, j} != {0, 1}) / b2t),
               rotation_invariance=float(np.abs(M3 - M3r).max() / np.abs(M3).max()), spin1_factor=one)
    assert abs(out["rho_over_b2tau"] - 1) < 1e-10 and abs(out["sigma_over_b2tau"] - 0.5) < 1e-10, out
    assert abs(out["scalar_order_rate"]) < 1e-10 and out["rotation_invariance"] < 1e-10 and abs(one - 8 / 3) < 1e-10, out
    print("  ", out)
    return out


def rates():
    """Generators, their convergence with the cut-off, and the largest single contributions."""
    out = {}
    for pair, (a, b, J_hz) in PAIRS.items():
        G, n = generator(pair)
        row = dict(G=G.tolist(), n_neighbours=n, distance=float(np.linalg.norm(XYZ[a] - XYZ[b])),
                   b_over_2pi_kHz=float(K_HH / np.linalg.norm(XYZ[a] - XYZ[b]) ** 3 / 2e3 / np.pi),
                   decay_rate={o: float(-G[i, i]) for i, o in enumerate(ORDERS)},
                   lifetime_ms={o: float(-1e3 / G[i, i]) for i, o in enumerate(ORDERS)},
                   cutoff={str(c): {o: float(-generator(pair, c)[0][i, i]) for i, o in enumerate(ORDERS)} for c in (4.0, 6.0, 8.0, 10.0, 12.0, 16.0)},
                   protein_only={o: float(-generator(pair, water=False)[0][i, i]) for i, o in enumerate(ORDERS)})
        own = rate_matrix((2, 2), [(0, 1, XYZ[b] - XYZ[a], K_HH)])
        row["own_coupling"] = {o: float(own[i, i]) for i, o in enumerate(ORDERS)}
        single = []
        for lab, x, k, d in neighbours(a, b, 6.0):
            M = rate_matrix((2, 2, d), [(0, 2, x - XYZ[a], k), (1, 2, x - XYZ[b], k)])
            single.append(dict(label=lab, d_a=float(np.linalg.norm(x - XYZ[a])), d_b=float(np.linalg.norm(x - XYZ[b])),
                               X=float(M[2, 2]), Pa=float(M[0, 0]), Pb=float(M[1, 1])))
        row["largest_for_scalar_order"] = sorted(single, key=lambda s: -s["X"])[:8]
        out[pair] = row
        print(f"  {pair}: r={row['distance']:.3f} A  lifetimes (ms) " + " ".join(f"{o}:{v:.2f}" for o, v in row["lifetime_ms"].items())
              + f"\n     own coupling {row['own_coupling']}\n     scalar-order rate vs cut-off " + " ".join(f"{c}:{v['X']:.1f}" for c, v in row["cutoff"].items())
              + f"   protein only {row['protein_only']['X']:.1f}\n     " + "; ".join(f"{s['label']} {s['d_a']:.2f}/{s['d_b']:.2f} A {s['X']:.1f}" for s in row["largest_for_scalar_order"][:5]))
    return out


def solomon_modes():
    """Rate matrix of the single-proton polarisations of every proton of the cluster, diagonalised."""
    labs = list(XYZ); P = np.array([XYZ[k] for k in labs]); n = len(labs)
    d = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2) + np.eye(n)
    rho = (K_HH / d ** 3) ** 2 * TAU_C; np.fill_diagonal(rho, 0.0)
    W = np.diag(rho.sum(1)) + rho / 2
    for h, nname in BONDED_N.items():
        W[labs.index(h), labs.index(h)] += (8 / 3) * (K_HN / np.linalg.norm(XYZ[h] - TRP[nname]) ** 3) ** 2 * TAU_C
    w, V = np.linalg.eigh(W)
    return labs, W, w, V


def solomon(times_ms=(1.0, 3.0, 10.0, 30.0)):
    """Polarisation of single protons in the whole cluster: survival after a fixed pause and its mean over
    exponentially distributed pauses, against the two-proton block of the five-order generator."""
    labs, W, w, V = solomon_modes(); out = dict(n_protons=len(labs), sunlight_interval_s=SUN_S, protons={}, pairs={})
    for lab in ("TRP342:HB2", "TRP342:HB3", "TRP342:HE1"):
        i = labs.index(lab); c = V[i] ** 2
        out["protons"][lab] = dict(initial_rate=float(W[i, i]), fixed={str(t): float(c @ np.exp(-w * t * 1e-3)) for t in times_ms},
                                   spread={str(t): float(c @ (1 / (1 + w * t * 1e-3))) for t in times_ms},
                                   spread_sunlight=float(c @ (1 / (1 + w * SUN_S))))
        print(f"  {lab}: 1/rate {1e3 / W[i, i]:.2f} ms  fixed {out['protons'][lab]['fixed']}  spread {out['protons'][lab]['spread']}")
    for pair, (a, b, _) in PAIRS.items():
        ia, ib = labs.index(a), labs.index(b); G = generator(pair, J=False)[0]; rows = []
        for t in times_ms:
            E = (V * np.exp(-w * t * 1e-3)) @ V.T; L = la.expm(G[:2, :2] * t * 1e-3)
            rows.append(dict(t_ms=t, full=[[float(E[ia, ia]), float(E[ia, ib])], [float(E[ib, ia]), float(E[ib, ib])]], pair_only=L.tolist()))
        out["pairs"][pair] = rows
    out["max_difference_up_to_3ms"] = float(max(np.abs(np.array(r["full"]) - np.array(r["pair_only"])).max()
                                                for rows in out["pairs"].values() for r in rows if r["t_ms"] <= 3.0))
    return out


def exact(m=3, times_ms=(1.0, 3.0, 10.0)):
    """Pair plus its m nearest protons: full relaxation superoperator against the five-order generator."""
    out = {}
    for pair, (a, b, J_hz) in PAIRS.items():
        near = sorted((x for x in neighbours(a, b, 6.0) if x[3] == 2), key=lambda s: min(np.linalg.norm(s[1] - XYZ[a]), np.linalg.norm(s[1] - XYZ[b])))[:m]
        pos = [XYZ[a], XYZ[b]] + [x[1] for x in near]; dims = (2,) * len(pos); S = space(dims); D = int(np.prod(dims))
        Gam = sp.csr_matrix((D * D, D * D), dtype=complex); E = sp.identity(D, format="csr")
        for R in ROT:
            H = sp.csr_matrix(sum(dipolar(S[i], S[j], R @ (pos[j] - pos[i])) for i in range(len(pos)) for j in range(i + 1, len(pos))))
            L = sp.kron(H, E) - sp.kron(E, H.T); Gam = Gam + L @ L
        Hj = sp.csr_matrix(2 * np.pi * J_hz * sum(S[0][k] @ S[1][k] for k in range(3)))
        Lsup = -(TAU_C / len(ROT)) * Gam - 1j * (sp.kron(Hj, E) - sp.kron(E, Hj.T))
        O = orders(S[0], S[1]); norm = {o: np.trace(O[o] @ O[o]).real for o in ORDERS}
        # five-order generator for the same spins (all dipolar pairs present, as in the full superoperator)
        M = rate_matrix((2, 2), [(0, 1, pos[1] - pos[0], K_HH)])
        for x in near:
            M += rate_matrix((2, 2, 2), [(0, 2, x[1] - XYZ[a], K_HH), (1, 2, x[1] - XYZ[b], K_HH)])
        G = -M + coherent_matrix(J_hz); rows = []
        for t in times_ms:
            full = np.zeros((5, 5))
            for j, oj in enumerate(ORDERS):
                v = expm_multiply(Lsup * t * 1e-3, O[oj].reshape(-1).astype(complex)).reshape(D, D)
                full[:, j] = [np.trace(O[oi] @ v).real / norm[oj] for oi in ORDERS]
            rows.append(dict(t_ms=t, full_diag=np.diag(full).tolist(), closed_diag=np.diag(la.expm(G * t * 1e-3)).tolist(),
                             max_difference=float(np.abs(full - la.expm(G * t * 1e-3)).max())))
        out[pair] = dict(spins=[a, b] + [x[0] for x in near], rows=rows)
        print(f"  {pair} + {[x[0] for x in near]}:\n" + "\n".join(
            f"     {r['t_ms']:g} ms  full {np.round(r['full_diag'], 3)}  five-order {np.round(r['closed_diag'], 3)}  max diff {r['max_difference']:.3f}" for r in rows), flush=True)
    return out


def immobilised(m=6, times_us=(1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000, 3000)):
    """Static couplings: survival of each order of the pair, averaged over field directions."""
    from scipy.integrate import lebedev_rule
    x, w = lebedev_rule(7); w = w / w.sum(); out = {}
    for pair, (a, b, J_hz) in PAIRS.items():
        res = {}
        for mm in sorted({2, 4, m}):
            near = sorted((s for s in neighbours(a, b, 6.0) if s[3] == 2), key=lambda s: min(np.linalg.norm(s[1] - XYZ[a]), np.linalg.norm(s[1] - XYZ[b])))[:mm]
            pos = [XYZ[a], XYZ[b]] + [s[1] for s in near]; dims = (2,) * len(pos); S = space(dims)
            Hd = sum(dipolar(S[i], S[j], pos[j] - pos[i]) for i in range(len(pos)) for j in range(i + 1, len(pos)))
            Hd = Hd + 2 * np.pi * J_hz * sum(S[0][k] @ S[1][k] for k in range(3))
            surv = {o: np.zeros(len(times_us)) for o in ORDERS}
            for i in range(x.shape[1]):
                n = x[:, i]; H = Hd + OMEGA_H * sum(n[k] * sum(s[k] for s in S) for k in range(3))
                ev, V = np.linalg.eigh(H); O = orders(S[0], S[1], n)
                for o in ORDERS:
                    Oe = V.conj().T @ O[o] @ V; nrm = np.trace(O[o] @ O[o]).real
                    for k, t in enumerate(times_us):
                        ph = np.exp(-1j * ev * t * 1e-6)
                        surv[o][k] += w[i] * np.sum((Oe * ph[:, None] * ph.conj()[None, :]) * Oe.T).real / nrm
            res[str(mm)] = {o: surv[o].tolist() for o in ORDERS}
            print(f"  {pair}, {mm} neighbours, t (us) {list(times_us)}:\n" + "\n".join(f"     {o}: {np.round(surv[o], 3)}" for o in ("Pa", "Pb", "X")), flush=True)
        out[pair] = dict(times_us=list(times_us), survival=res)
    return out


def immobilised_large(ms=(8, 10), times_us=(3, 10, 20, 30, 50, 100, 300, 1000)):
    """The two beta protons with more neighbours (sparse operators): survival of both polarisations and of the scalar
    order, and the total polarisation of the cluster that remains of a polarisation started on H-beta-1."""
    from scipy.integrate import lebedev_rule
    a, b, J_hz = PAIRS["geminal"]; out = dict(times_us=list(times_us), survival={})
    half = [sp.csr_matrix(m) for m in spin_matrices(0.5)]
    for mm in ms:
        x, w = lebedev_rule(7 if mm <= 8 else 5); w = w / w.sum()
        near = sorted((s for s in neighbours(a, b, 8.0) if s[3] == 2), key=lambda s: min(np.linalg.norm(s[1] - XYZ[a]), np.linalg.norm(s[1] - XYZ[b])))[:mm]
        pos = [XYZ[a], XYZ[b]] + [s[1] for s in near]; n_s = len(pos)
        S = [[sp.kron(sp.kron(sp.identity(2 ** i), half[k]), sp.identity(2 ** (n_s - i - 1)), format="csr") for k in range(3)] for i in range(n_s)]
        Hd = sum(dipolar(S[i], S[j], pos[j] - pos[i]) for i in range(n_s) for j in range(i + 1, n_s))
        Hd = Hd + 2 * np.pi * J_hz * sum(S[0][k] @ S[1][k] for k in range(3))
        tot = [sum(s[k] for s in S) for k in range(3)]
        surv = {o: np.zeros(len(times_us)) for o in ("Pa", "Pb", "X", "total")}
        for i in range(x.shape[1]):
            n = x[:, i]; H = (Hd + OMEGA_H * sum(n[k] * tot[k] for k in range(3))).toarray()
            ev, V = la.eigh(np.ascontiguousarray(H, dtype=complex), driver="evr"); del H    # numpy's divide-and-conquer driver fails at this size here
            O = orders(S[0], S[1], n); Oe = {o: V.conj().T @ (O[o] @ V) for o in ("Pa", "Pb", "X")}
            Te = V.conj().T @ ((2 * sum(n[k] * tot[k] for k in range(3))) @ V); nrm = {o: float(np.sum(np.abs(Oe[o]) ** 2)) for o in Oe}
            for k, t in enumerate(times_us):
                ph = np.exp(-1j * ev * t * 1e-6); U = ph[:, None] * ph.conj()[None, :]
                for o in Oe:
                    surv[o][k] += w[i] * np.sum(np.abs(Oe[o]) ** 2 * U).real / nrm[o]
                surv["total"][k] += w[i] * np.sum(Te.T * Oe["Pa"] * U).real / nrm["Pa"]
        out["survival"][str(mm)] = dict(n_directions=int(x.shape[1]), **{o: v.tolist() for o, v in surv.items()})
        print(f"  {mm} neighbours ({x.shape[1]} directions), t (us) {list(times_us)}:\n" + "\n".join(f"     {o}: {np.round(v, 3)}" for o, v in surv.items()), flush=True)
        save("immobilised_large", out)
    return out


def immobilised_pair_state(ms=(4, 6, 8), times_us=(3, 10, 30, 100, 300, 1000)):
    """Immobilised protein: what is left, in any form, in the state of the two beta protons themselves. An order is put on
    the pair (polarisation of H-beta-1, or scalar order), the cluster evolves under the static couplings, and the other
    protons are traced out; given is the squared Hilbert-Schmidt norm of the traceless part of the two-proton state,
    relative to its initial value, averaged over field directions. A later pair that couples only to these two protons
    can respond to nothing else."""
    from scipy.integrate import lebedev_rule
    a, b, J_hz = PAIRS["geminal"]; out = dict(times_us=list(times_us), remaining={})
    half = [sp.csr_matrix(m) for m in spin_matrices(0.5)]; x, w = lebedev_rule(7); w = w / w.sum()
    for mm in ms:
        near = sorted((s for s in neighbours(a, b, 8.0) if s[3] == 2), key=lambda s: min(np.linalg.norm(s[1] - XYZ[a]), np.linalg.norm(s[1] - XYZ[b])))[:mm]
        pos = [XYZ[a], XYZ[b]] + [s[1] for s in near]; n_s = len(pos); dr = 2 ** mm
        S = [[sp.kron(sp.kron(sp.identity(2 ** i), half[k]), sp.identity(2 ** (n_s - i - 1)), format="csr") for k in range(3)] for i in range(n_s)]
        Hd = sum(dipolar(S[i], S[j], pos[j] - pos[i]) for i in range(n_s) for j in range(i + 1, n_s))
        Hd = Hd + 2 * np.pi * J_hz * sum(S[0][k] @ S[1][k] for k in range(3))
        tot = [sum(s[k] for s in S) for k in range(3)]
        left = {o: np.zeros(len(times_us)) for o in ("Pa", "X")}
        for i in range(x.shape[1]):
            n = x[:, i]; H = (Hd + OMEGA_H * sum(n[k] * tot[k] for k in range(3))).toarray()
            ev, V = la.eigh(np.ascontiguousarray(H, dtype=complex), driver="evr"); del H
            O = orders(S[0], S[1], n)
            for o in left:
                Oe = V.conj().T @ (O[o] @ V); red0 = np.trace(np.asarray(O[o].todense()).reshape(4, dr, 4, dr), axis1=1, axis2=3); n0 = np.sum(np.abs(red0) ** 2)
                for k, t in enumerate(times_us):
                    ph = np.exp(-1j * ev * t * 1e-6); Ot = V @ ((ph[:, None] * ph.conj()[None, :]) * Oe) @ V.conj().T
                    red = np.trace(Ot.reshape(4, dr, 4, dr), axis1=1, axis2=3)
                    left[o][k] += w[i] * float(np.sum(np.abs(red) ** 2) / n0)
        out["remaining"][str(mm)] = dict(n_directions=int(x.shape[1]), **{o: v.tolist() for o, v in left.items()})
        print(f"  {mm} neighbours: " + "; ".join(f"{o}: {np.round(v, 4)}" for o, v in left.items()), flush=True)
        save("immobilised_pair_state", out)
    return out


def sum_mode():
    """Initial decay rate of the polarisation pattern that one cycle generates on the two beta protons."""
    g = json.loads(MAPS.read_text())["isotropic"]["geminal"]["g"]; v = np.array([g["Pa"], g["Pb"]])
    G = np.array(json.loads(OUT.read_text())["rates"]["geminal"]["G"])[:2, :2]
    rate = float(-(v @ G @ v) / (v @ v))
    print(f"  pattern {v}: rate {rate:.0f} s^-1, {1e3 / rate:.2f} ms")
    return dict(pattern=v.tolist(), rate=rate, lifetime_ms=1e3 / rate)


def combine(times_ms=(0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)):
    """Steady orders and change of the singlet yield against the pause, in the isotropic limit of the pair."""
    maps = json.loads(MAPS.read_text())["isotropic"]; out = {}
    for pair in PAIRS:
        m = maps[pair]; G = generator(pair)[0]
        g = np.array([m["g"][o] for o in ORDERS]); r = np.array([[m["r"][i][j] for j in ORDERS] for i in ORDERS]); e = np.array([m["e"][o] for o in ORDERS])
        Phi = m["Phi"]

        def yield_change(Lam, keep=range(5), closed=False):
            k = list(keep); Lk = Lam[np.ix_(k, k)]; rk, gk = r[np.ix_(k, k)], g[k]
            if closed:      # every molecule returns; those that reacted forward return without spin order
                rk, gk = Phi * rk + np.outer(gk, e[k]), Phi * gk
            v = np.linalg.solve(np.eye(len(k)) - rk @ Lk, gk)                         # mean orders after a cycle
            return float(e[k] @ Lk @ v), (e[k] * (Lk @ v)).tolist()

        rows = []
        for t in times_ms:
            fixed = la.expm(G * t * 1e-3); spread = np.linalg.inv(np.eye(5) - G * t * 1e-3)    # exponentially distributed pauses
            row = dict(t_ms=t, survival_fixed=np.diag(fixed).tolist(), survival_spread=np.diag(spread).tolist())
            for lab, Lam in (("fixed", fixed), ("spread", spread)):
                d, parts = yield_change(Lam)
                dc = yield_change(Lam, closed=True)[0]
                row[lab] = dict(dPhi=d, contributions=dict(zip(ORDERS, parts)), N=Phi * (1 - Phi) / d ** 2, dPhi_closed=dc, N_closed=Phi * (1 - Phi) / dc ** 2,
                                dPhi_scalar_only=yield_change(Lam, [2])[0], dPhi_polarisation_only=yield_change(Lam, [0, 1])[0])
            rows.append(row)
        out[pair] = dict(Phi=Phi, rows=rows)
        print(f"  {pair}:\n" + "\n".join(f"     {r['t_ms']:6g} ms  fixed dPhi {r['fixed']['dPhi']:+.2e} (scalar only {r['fixed']['dPhi_scalar_only']:+.2e}, polarisation only "
                                          f"{r['fixed']['dPhi_polarisation_only']:+.2e})  spread {r['spread']['dPhi']:+.2e}  closed cycle {r['fixed']['dPhi_closed']:+.2e}" for r in rows))
    return out


def flavin_pair(times_ms=(0.0, 0.3, 1.0, 3.0)):
    """The proton H6 of the flavin and H-beta-1 of Trp-342, which are on different radicals: relaxation of their five
    orders on the tumbling protein from the structure with the cofactor (flavin_cluster.json), and the yield change of
    the closed cycle after a pause for the pair model of spin_orders.py. Rigid neighbours, among them the methyl group
    next to H6, make these rates upper estimates."""
    import spin_orders as so
    C = json.loads((HERE / "flavin_cluster.json").read_text()); xyz = {p["label"]: np.array(p["xyz"]) for p in C["protons"]}

    def gen(pos, a, b, cutoff, J_hz=0.0):
        M = rate_matrix((2, 2), [(0, 1, pos[b] - pos[a], K_HH)]); n = 0
        for lab, x in pos.items():
            if lab not in (a, b) and min(np.linalg.norm(x - pos[a]), np.linalg.norm(x - pos[b])) <= cutoff:
                M += rate_matrix((2, 2, 2), [(0, 2, x - pos[a], K_HH), (1, 2, x - pos[b], K_HH)]); n += 1
        return -M + (coherent_matrix(J_hz) if J_hz else 0.0), n

    out = {"n_protons": len(xyz), "checks": C["checks"]}
    # the same routine on the tryptophan cluster reproduces the generator of the geminal pair
    ga, gb, J_hz = PAIRS["geminal"]; G_old, _ = generator("geminal"); G_new, _ = gen(XYZ, ga, gb, 16.0, J_hz)
    out["agreement_with_generator"] = float(np.abs(G_old - G_new).max())
    # flavin hydrogens that the tryptophan cluster does not contain: their effect on the rates of the beta protons
    extra = {k: xyz[k] for k in C["checks"]["flavin_hydrogens_within_cutoff_of_beta_protons"]}
    G_with, _ = gen({**XYZ, **extra}, ga, gb, 16.0, J_hz)
    out["flavin_hydrogens_near_beta_protons"] = dict(labels=sorted(extra), largest_change_of_a_rate=float(np.abs(np.diag(G_with - G_old)).max()))
    a, b = "FAD:H6", "TRP342:HB2"; G, n = gen(xyz, a, b, 16.0)
    out.update(pair=[a, b], distance=float(np.linalg.norm(xyz[a] - xyz[b])), n_neighbours=n, G=G.tolist(),
               decay_rate={o: float(-G[i, i]) for i, o in enumerate(ORDERS)}, lifetime_ms={o: float(-1e3 / G[i, i]) for i, o in enumerate(ORDERS)},
               cutoff={str(c): {o: float(-gen(xyz, a, b, c)[0][i, i]) for i, o in enumerate(ORDERS)} for c in (4.0, 6.0, 8.0, 10.0, 12.0, 16.0)},
               largest_for_H6=sorted(((lab, float(np.linalg.norm(x - xyz[a])), float(K_HH ** 2 / np.linalg.norm(x - xyz[a]) ** 6 * TAU_C))
                                      for lab, x in xyz.items() if lab != a and np.linalg.norm(x - xyz[a]) < 4.0), key=lambda t: -t[2])[:6])
    out["sum_of_single_proton_rates"] = out["decay_rate"]["Pa"] + out["decay_rate"]["Pb"]
    # closed cycle with a pause: the map of the pair (N5, N10, H6, H-beta-1) per pair formed, v' = Phi g + (Phi R + g e^T) Lambda v
    m = so.pair_map(("N5", "N10", "H6", "Hb1"), "H6", "Hb1"); keys = list(ORDERS)
    gv = m["Phi"] * np.array([m["g"][k] for k in keys]); ev = np.array([m["e"][k] for k in keys])
    Cm = m["Phi"] * np.array([[m["r"][i][j] for j in keys] for i in keys]) + np.outer([m["g"][k] for k in keys], ev)
    rows = []
    for t in times_ms:
        Lam = la.expm(G * t * 1e-3); vbar = np.linalg.solve(np.eye(5) - Cm @ Lam, gv)
        rows.append(dict(t_ms=t, surviving={o: float(Lam[i, i]) for i, o in enumerate(ORDERS)}, dPhi_closed=float(ev @ Lam @ vbar)))
    out["pause"] = rows
    print(f"  H6: {out['lifetime_ms']['Pa']:.2f} ms  H-beta-1: {out['lifetime_ms']['Pb']:.2f} ms  scalar order {out['lifetime_ms']['X']:.2f} ms"
          f"  (rate {out['decay_rate']['X']:.0f} against {out['sum_of_single_proton_rates']:.0f} per s);  closed dPhi " + "  ".join(f"{r['t_ms']:g} ms {r['dPhi_closed']:+.2e}" for r in rows))
    return out


JOBS = {"immobilised_pair_state": immobilised_pair_state, "flavin_pair": flavin_pair, "validate": validate, "rates": rates, "solomon": solomon, "exact": exact, "immobilised": immobilised, "combine": combine,
        "sum_mode": sum_mode, "immobilised_large": immobilised_large}

if __name__ == "__main__":
    for name in (sys.argv[1:] or list(JOBS)):
        print(name, flush=True)
        save(name, JOBS[name]())
