# Protein–Ligand Binding Affinity Prediction with E(n)-Equivariant GNNs

> An end-to-end deep learning pipeline for binding affinity prediction using geometry-aware graph neural networks — outperforming AutoDock Vina on real PDBbind crystal structures.

---

## Results at a Glance

| Metric | EGNN (ours) | AutoDock Vina | 
|--------|-------------|---------------|
| Pearson R ↑ | **0.736** | 0.666 |
| RMSE (pK) ↓ | **1.456** | 4.300 |
| MAE (pK) ↓ | **1.144** | 3.271 |

*Evaluated on 30 shared test complexes where Vina produced valid scores. Full test set (45 complexes): R = 0.728, RMSE = 1.350, MAE = 1.048.*

---

## Overview

Classical docking tools like AutoDock Vina use hand-crafted, static scoring functions that can't learn from new data. This project takes a different approach: train an **E(n)-Equivariant Graph Neural Network** directly on real protein–ligand structures to learn a scoring function end-to-end.

The key architectural property is **SE(3)-equivariance** — the model's predictions are invariant to how you orient the molecule in 3D space, which is a hard physical requirement that naive GNNs don't satisfy. The EGNN satisfies this by construction, updating both node feature vectors *and* atomic coordinates simultaneously during message passing.

<!-- FIGURE: pipeline overview -->
<img width="940" height="49" alt="image" src="https://github.com/user-attachments/assets/96dfee8a-a1e8-4ca1-9e5b-edc54ec99318" />


---

## Architecture

<!-- FIGURE: model architecture -->
<img width="646" height="1346" alt="image" src="https://github.com/user-attachments/assets/78ba3129-2fb7-45ed-85a4-34cb304bc12b" />


The model has three components:

**1. Graph construction**
- Protein pocket: all heavy atoms within **10 Å** of the ligand centroid
- Edges: all atom pairs within **5 Å**, built with a KD-tree
- Node features: 16-dim vector (element type, protein/ligand flag, B-factor, occupancy, backbone flag)

**2. EGCL message passing (×4 layers, hidden dim 128)**

Each E(n)-Equivariant Graph Convolutional Layer updates both node embeddings *h* and 3D coordinates *x*:

```
m_ij  = φ_e(h_i, h_j, ||x_i − x_j||², e_ij)
h_i'  = h_i + φ_h(h_i, Σ_j a_ij · m_ij)
x_i'  = x_i + Σ_j (x_i − x_j) · φ_x(m_ij)
```

The coordinate update is a weighted sum of displacement vectors — equivariant by construction.

**3. Readout**
- Separate global mean pooling over protein and ligand sub-graphs (prevents ligand signal dilution by the larger protein graph)
- Concatenated 256-dim representation → MLP (256 → 128 → 64 → 1)
- Output bias initialised to training set mean pKd (~7.0)

---

## Training

| Hyperparameter | Value |
|---|---|
| EGCL layers | 4 |
| Hidden dimension | 128 |
| Optimiser | Adam (lr=1e-3, wd=1e-5) |
| Loss | MSE |
| LR scheduler | ReduceLROnPlateau (factor=0.5, patience=10) |
| Gradient clipping | max_norm=10.0 |
| Early stopping | patience=20 |
| Batch size | 16 |
| Hardware | Google Colab T4 GPU |

Training ran for **48 epochs** with the best checkpoint saved at **epoch 28** (val_loss = 1.5688).

<!-- FIGURE: training curves -->
<img width="940" height="258" alt="image" src="https://github.com/user-attachments/assets/d76d60e8-23f6-46b6-a08b-42e515bfef07" />


---

## Results

<!-- FIGURE: scatter plot -->
<img width="774" height="775" alt="image" src="https://github.com/user-attachments/assets/378c0ff9-486a-4dad-a318-6330210944e5" />


<!-- FIGURE: error distribution -->
<img width="877" height="778" alt="image" src="https://github.com/user-attachments/assets/8db5df11-abf5-4d99-8d58-979b9e762774" />

### Case Studies

| PDB ID | True pKd | EGNN Pred. | EGNN Error | Vina |
|--------|----------|------------|------------|------|
| 2X15 | 3.95 | 4.06 | **0.11** | invalid (repulsive score) |
| 1T7M | 9.60 | 9.37 | **0.23** | 7.18 (underestimated by 2.42) |
| 3FLN | 9.70 | 7.66 | 2.04 | 7.06 |

---

## Dataset

- **Structures:** RCSB Protein Data Bank (300 complexes, BindingDB-curated subset)
- **Affinities:** BindingDB (pKd/pKi, clipped to [2.0, 12.0])
- **Split:** 210 train / 45 val / 45 test (random seed 42)

Due to PDB licensing, raw structure files are not included. To reproduce the dataset, download PDB files for your target complexes from [rcsb.org](https://www.rcsb.org) and binding affinities from [bindingdb.org](https://www.bindingdb.org).

---

## Repo Structure

```
EGNN-binding-affinity/
├── EGNN.ipynb              # main notebook — full pipeline end to end
├── requirements.txt
├── figures/
│   ├── training_curves.png
│   ├── scatter_plot.png
│   ├── error_dist.png
│   ├── architecture.png
│   └── pipeline.png
└── report/
    └── EGNN_Project_Report.pdf
```

---

## Setup

```bash
git clone https://github.com/dhruv0rathore/EGNN-for-protein-ligand-binding
cd EGNN-binding-affinity
pip install -r requirements.txt
```

**Requirements:**
```
torch>=2.1.0
torch-geometric>=2.4.0
rdkit>=2023.09.1
biopython>=1.81
scipy
matplotlib
py3Dmol
vina
openbabel-wheel
```

Or just open `EGNN.ipynb` directly in Google Colab — all installs are handled in the first cell.

---

## Limitations & Future Work

- Training set of 210 complexes is small by DL standards — scaling to full PDBbind 2020 refined set (~5,000 complexes) is the highest-impact next step
- Protein receptor treated as rigid; incorporating flexibility via MD snapshots would improve generalization
- No protein family stratification in the train/test split — temporal or scaffold splits would give a stricter generalization estimate
- Architectural directions: virtual node pooling, 6–8 EGCL layers, richer atom features (partial charges, solvent accessibility, ring membership)
- Long-term: adopt DiffDock-style diffusion over pose space rather than treating pose as fixed

---

## References

- Satorras et al. (2021). *E(n) Equivariant Graph Neural Networks.* ICML 2021. [[paper]](https://arxiv.org/abs/2102.09844)
- Corso et al. (2022). *DiffDock: Diffusion Steps, Twists, and Turns for Molecular Docking.* [[paper]](https://arxiv.org/abs/2210.01776)
- Trott & Olson (2010). *AutoDock Vina.* Journal of Computational Chemistry.
- Wang et al. (2004). *The PDBbind Database.* Journal of Medicinal Chemistry.

---

## Citation

If you find this useful, feel free to cite:

```bibtex
@misc{rathore2025egnn,
  author    = {Dhruv Singh Rathore},
  title     = {Protein–Ligand Binding Affinity Prediction with E(n)-Equivariant Graph Neural Networks},
  year      = {2025},
  publisher = {GitHub},
  url       = {https://github.com/dhruv0rathore/EGNN-for-protein-ligand-binding}

```

---

*B.Tech Project — Computer Science & Biosciences, Manipal University Jaipur*
