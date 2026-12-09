# Third-party software and assets

This repository contains **no** model weights, binaries or datasets.  The
following components must be obtained and installed by the user, under their
own licenses.  Nothing here is legal advice; read the upstream terms.

| Component | Used for | License / terms | Redistributed here? |
|---|---|---|---|
| **AvgFlow 64M** (NVIDIA, ICML 2025) | GPU conformer generation | Model weights: [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). Code: see the official repository. | No — clone the repo and download the checkpoint from NGC yourself |
| **xTB** (Grimme group) | GFN2 optimisation, SPH+mRRHO | LGPL-3.0 | No — install separately |
| **ORCA** (F. Neese / Mülheim) | HF-3c single points | Free for academic use after registration; commercial use requires a license | No — install separately and comply with the EULA |
| **RDKit** | SMILES/XYZ handling, stereochemistry, RMSD | BSD-3-Clause | No — pip dependency |
| **NumPy** | numerics | BSD-3-Clause | No — pip dependency |
| **PyYAML** | configuration | MIT | No — pip dependency |
| **ReactionProfileHunter (RPH)** | upstream design and extracted code | MIT, Copyright (c) 2026 Peng Yangchao | Code portions only, see NOTICE |

## AvgFlow checkpoint acquisition

1. Clone the official AvgFlow repository and create its Python environment
   (the reference environment uses Python 3.11, `jax==0.5.0`,
   `jax-cuda12-plugin==0.5.0`, `flax==0.10.2`).
2. Download the 64M checkpoint from NGC:
   <https://catalog.ngc.nvidia.com/orgs/nvidia/teams/clara/resources/avgflow_64m_ckpt>
3. Point `avgflow.checkpoint` and `avgflow.generation_config` in
   `configs/local.yaml` at the downloaded files.

Do **not** commit weights, checkpoints or large datasets to this repository;
the `.gitignore` already excludes `*.pkl`.
