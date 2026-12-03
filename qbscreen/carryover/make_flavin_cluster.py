#!/usr/bin/env python3
"""Protons around the flavin proton H6 and the beta protons of Trp-342 in DmCry (PDB 4GU5, chain A).

    python3 make_flavin_cluster.py <hydrogenated protein.pdb> <fad positions.npy (nm)> <fad.psf> [cutoff in angstrom]

The protein model (hydrogens added, crystal waters kept) does not contain the cofactor; the flavin adenine
dinucleotide with hydrogens is read from a separate coordinate file in the same crystal frame. Writes
flavin_cluster.json beside this script: every hydrogen within the cutoff of H6 of the flavin or of either beta
proton of Trp-342, labelled by residue and atom name.
"""
import json
import pathlib
import sys

import numpy as np

pdb, npy, psf = (pathlib.Path(p) for p in sys.argv[1:4]); cutoff = float(sys.argv[4]) if len(sys.argv) > 4 else 16.0
H = []
for line in pdb.read_text().splitlines():
    if line.startswith(("ATOM", "HETATM")):
        name = line[12:16].strip(); res = line[17:20].strip(); num = int(line[22:26]); el = line[76:78].strip() or name[0]
        if el == "H":
            H.append((f"{res}{num}:{name}", np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])]), res == "HOH"))
lines = psf.read_text().splitlines(); i = [k for k, l in enumerate(lines) if "!NATOM" in l][0]; n = int(lines[i].split()[0])
names = [l.split()[4] for l in lines[i + 1:i + 1 + n]]; xyz = 10.0 * np.load(npy)
assert len(names) == len(xyz)
fad = {nm: x for nm, x in zip(names, xyz)}
H += [(f"FAD:{nm}", x, False) for nm, x in fad.items() if nm.startswith("H")]
pos = {lab: x for lab, x, _ in H}
centres = [pos["FAD:H6"], pos["TRP342:HB2"], pos["TRP342:HB3"]]
keep = [(lab, x, w) for lab, x, w in H if min(np.linalg.norm(x - c) for c in centres) <= cutoff]
beta = [pos["TRP342:HB2"], pos["TRP342:HB3"]]
out = dict(
    provenance=dict(structure="Drosophila melanogaster cryptochrome, PDB 4GU5, chain A, with its flavin adenine dinucleotide",
                    hydrogens="added to the crystal coordinates (heavy atoms unchanged); crystal waters kept, no bulk water",
                    source_files=[pdb.name, npy.name, psf.name], cutoff_angstrom=cutoff),
    checks=dict(H6_C6=float(np.linalg.norm(fad["H6"] - fad["C6"])), H6_to_TRP342_HB2=float(np.linalg.norm(pos["FAD:H6"] - pos["TRP342:HB2"])),
                N5_to_TRP342_HB2=float(np.linalg.norm(fad["N5"] - pos["TRP342:HB2"])),
                nearest_to_H6=sorted(((lab, float(np.linalg.norm(x - pos["FAD:H6"]))) for lab, x, _ in H if lab != "FAD:H6"), key=lambda t: t[1])[:8],
                flavin_hydrogens_within_cutoff_of_beta_protons=sorted(lab for lab, x, _ in H if lab.startswith("FAD:") and min(np.linalg.norm(x - c) for c in beta) <= cutoff)),
    protons=[dict(label=lab, xyz=[float(v) for v in x], water=bool(w)) for lab, x, w in keep])
(pathlib.Path(__file__).resolve().parent / "flavin_cluster.json").write_text(json.dumps(out, indent=1))
print(len(keep), "protons;", json.dumps(out["checks"], indent=1))
