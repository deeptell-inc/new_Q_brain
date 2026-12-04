# Nuclear spin order carried between cycles of a radical pair

Calculations for the paper "Nuclear polarisation carried between successive
cycles of a radical pair at the geomagnetic field": the flavin-tryptophan pair
of cryptochrome at 50 microtesla, one cycle of the pair as a map on the spin
orders of its protons, and the relaxation of those orders between cycles.

Each script writes the result file of the same name beside itself. Run from the
repository root; a script given job names runs only those jobs and keeps the
other blocks of its result file.

| Script | Result file | Content |
|---|---|---|
| `polarisation_map.py` | `polarisation_map.json` | One proton: generated polarisation, retention and yield sensitivity in the isotropic and static limits; field, kinetics and exchange-coupling variants; checks |
| `spin_orders.py [job ...]` | `spin_orders.json` | Two and three protons: the five spin orders of a proton pair, retention matrices, build-up factors, closed cycle, static survey; protons of the flavin radical carried with a tryptophan proton (job `flavin`); the recombination term of Jones and Hore (job `jones_hore`) |
| `between_cycles.py [job ...]` | `between_cycles.json` | Relaxation between cycles: dipolar relaxation on a tumbling protein with all neighbouring protons, coherent evolution on an immobilised protein, cycling with a pause; a proton on each radical (job `flavin_pair`); what remains in the two-proton state on an immobilised protein (job `immobilised_pair_state`) |
| `tumbling.py [job ...]` | `tumbling.json` | The pair on a tumbling molecule (random reorientation): scan of the correlation time, limits, convergence, comparison with second-order relaxation theory and with sampled trajectories |
| `tumbling.py trajectory_scan` (with `TUMBLING_OUT=tumbling_sampling.json`) | `tumbling_sampling.json`, `tumbling_sampling_values.csv` | Sampled trajectories at 30, 60 and 100 ns, 8000 at each, against the equation; the values of every trajectory |
| `methyl_relaxation.py [job ...]` | `methyl_relaxation.json` | A rotating methyl group of the flavin on the tumbling protein: decay of its polarisation and of its scalar orders, with the rotational correlation time as a parameter |
| `two_channel_cycle.py [job ...]` | `two_channel_cycle.json` | Two spin-1/2 nuclei in a cycle in which every pair recombines (the model of arXiv:2611.17497): its four examples, their resolution into generated orders, retention and yield sensitivity, and the same nuclei with the kinetics of the reference model, with and without the flavin nitrogens |
| `extra_checks.py [job ...]` | `extra_checks.json` | Zero-field symmetry tests, an independent implementation with QuTiP, orientation averages by Lebedev quadrature |

```
python3 qbscreen/carryover/polarisation_map.py
python3 qbscreen/carryover/spin_orders.py
python3 qbscreen/carryover/between_cycles.py
python3 qbscreen/carryover/tumbling.py
python3 qbscreen/carryover/extra_checks.py
python3 qbscreen/carryover/two_channel_cycle.py
python3 qbscreen/carryover/methyl_relaxation.py
TUMBLING_OUT=tumbling_sampling.json python3 qbscreen/carryover/tumbling.py trajectory_scan
```

`between_cycles.py` reads `spin_orders.json`, so run it after `spin_orders.py`.
All scripts use the hyperfine tensors and helpers of the `qbscreen` package and
the relaxation and turnover estimates in `simulation_results/panel/`.

## Input

`proton_cluster.json` is an input, not a result: the coordinates of the 574
hydrogens within 16 angstrom of the beta protons of Trp-342 in *Drosophila*
cryptochrome (PDB entry 4GU5, chain A), with hydrogens added to the crystal
coordinates with OpenMM and the crystal waters kept. `make_cluster.py` extracts
it from such a hydrogenated model; the model file itself is not part of this
repository. `flavin_cluster.json` is the corresponding input for the job
`flavin_pair`: the hydrogens within 16 angstrom of the flavin proton H6 or of the
beta protons of Trp-342, with the hydrogens of the flavin adenine dinucleotide
from the same crystal frame (`make_flavin_cluster.py`).

## Requirements

numpy and scipy (`scipy.integrate.lebedev_rule` is used); QuTiP for the two
`qutip` jobs. Tested with scipy 1.17.1 and QuTiP 5.2.3.
