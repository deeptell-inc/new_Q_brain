#!/usr/bin/env python3
"""Extract the protons around Trp-342 from a hydrogenated model of DmCry (PDB 4GU5, chain A).

    python3 make_cluster.py <hydrogenated.pdb> [cutoff in angstrom]

Writes proton_cluster.json beside this script: coordinates (angstrom) of every hydrogen within the
cutoff of either beta proton of Trp-342, the heavy atoms of that residue, and geometric checks.
"""
import json
import pathlib
import sys

import numpy as np

src = pathlib.Path(sys.argv[1]); cutoff = float(sys.argv[2]) if len(sys.argv) > 2 else 16.0
atoms = []
for line in src.read_text().splitlines():
    if line.startswith(("ATOM", "HETATM")):
        name = line[12:16].strip(); res = line[17:20].strip(); chain = line[21]; num = int(line[22:26])
        xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        el = line[76:78].strip() or name[0]
        atoms.append(dict(name=name, res=res, chain=chain, num=num, xyz=xyz, el=el))
trp = {a["name"]: np.array(a["xyz"]) for a in atoms if a["res"] == "TRP" and a["num"] == 342 and a["chain"] == "A"}
assert {"HB2", "HB3", "CB", "CG", "CD1", "CD2", "HE1", "HA"} <= set(trp), sorted(trp)
centre = 0.5 * (trp["HB2"] + trp["HB3"])
H = [a for a in atoms if a["el"] == "H" and min(np.linalg.norm(np.array(a["xyz"]) - trp["HB2"]),
                                                np.linalg.norm(np.array(a["xyz"]) - trp["HB3"])) <= cutoff]
# hyperconjugation: a beta proton couples as cos^2 of the angle between its C-H bond and the ring normal
normal = np.cross(trp["CD1"] - trp["CG"], trp["CD2"] - trp["CG"]); normal /= np.linalg.norm(normal)
cos2 = {}
for h in ("HB2", "HB3"):
    v = trp[h] - trp["CB"]; v /= np.linalg.norm(v); cos2[h] = float(np.dot(v, normal) ** 2)
out = dict(
    provenance=dict(structure="Drosophila melanogaster cryptochrome, PDB 4GU5, chain A",
                    hydrogens="added to the crystal coordinates with OpenMM (heavy atoms unchanged); crystal waters kept, no bulk water",
                    source_file=src.name, cutoff_angstrom=cutoff),
    residue="TRP A 342",
    trp_atoms={k: [float(x) for x in v] for k, v in trp.items()},
    checks=dict(HB2_HB3_distance=float(np.linalg.norm(trp["HB2"] - trp["HB3"])),
                cos2_CH_to_ring_normal=cos2,
                HB2_HE1=float(np.linalg.norm(trp["HB2"] - trp["HE1"])), HB3_HE1=float(np.linalg.norm(trp["HB3"] - trp["HE1"])),
                HB2_HA=float(np.linalg.norm(trp["HB2"] - trp["HA"])), HB3_HA=float(np.linalg.norm(trp["HB3"] - trp["HA"]))),
    protons=[dict(label=f"{a['res']}{a['num']}:{a['name']}", xyz=a["xyz"],
                  water=(a["res"] == "HOH")) for a in H])
(pathlib.Path(__file__).resolve().parent / "proton_cluster.json").write_text(json.dumps(out, indent=1))
print(len(H), "protons within", cutoff, "A;", json.dumps(out["checks"], indent=1))
near = sorted(H, key=lambda a: np.linalg.norm(np.array(a["xyz"]) - trp["HB2"]))[:12]
for a in near:
    print(f"  {a['res']}{a['num']}:{a['name']:5s} d(HB2)={np.linalg.norm(np.array(a['xyz']) - trp['HB2']):.2f}  d(HB3)={np.linalg.norm(np.array(a['xyz']) - trp['HB3']):.2f}")
