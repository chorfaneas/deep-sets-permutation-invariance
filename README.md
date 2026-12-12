# Permutation-Invariant Set Models: DeepSets vs. Set Transformer

Coursework for the MSc in *Advanced Informatics and Computing Systems – Software Development and Artificial Intelligence* (track: *Artificial Intelligence and Smart Software Applications*), Department of Informatics, University of Piraeus. Course: **Advanced Deep Learning with Python**.

## Purpose
Comparison of permutation-invariant architectures with MLP baselines on a synthetic set
classification task and on CiteSeer (each paper treated as the set of its neighbours' features).

- `src/models/deepsets.py` – DeepSets with sum or mean pooling.
- `src/models/settransformer.py` – Set Transformer blocks (MAB, SAB, ISAB, PMA) and a classifier.
- `src/baselines.py` – plain MLP and an "oracle" MLP baseline.
- `src/data_synth.py`, `src/data_citeseer.py` – data generation / loading and splits.
- `src/train.py` – synthetic experiments (4 models, 5 seeds).
- `src/train_citeseer.py` – CiteSeer experiments (MLP, DeepSets sum/mean, Set Transformer).
- `src/eval_adversarial.py` – robustness to perturbed sets and adversarial training as mitigation.
- `src/expressivity.py` – expressivity and generalization sweeps.
- `src/eval.py` – summary tables and plots.

`results/` contains the JSON metrics and figures from the original run (model weights are not included).

## Technologies
Python, PyTorch, NumPy, scikit-learn, Matplotlib.

## Installation
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

## Data
The synthetic data is generated in code. For CiteSeer, download the dataset from LINQS
(https://linqs.org/datasets/#citeseer-doc-classification) and place `citeseer.content` and
`citeseer.cites` in `data/`.

## Running
From the repository root:
```bash
python -m src.train              # synthetic task
python -m src.train_citeseer     # CiteSeer (needs data/)
python -m src.eval_adversarial   # uses weights saved by the two scripts above
python -m src.expressivity
python -m src.eval               # summaries and plots
```
