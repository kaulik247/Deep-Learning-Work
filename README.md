# CSA3007 – Deep Learning Lab Experiments

**Student Name:** Kaulik Chakraborty  
**Registration No:** 24BAI10208  
**Course:** CSA3007 – Deep Learning  
**Purpose:** CAT-1 Laboratory Experiments  

---

## Project Overview

This repository contains complete, reproducible implementations of five Artificial Neural Network (ANN) laboratory practicals for **CSA3007 – Deep Learning**. Each experiment is self-contained with both an executable Python script (`.py`) and an executed academic Jupyter Notebook (`.ipynb`) compatible with **VS Code**, **Jupyter**, and **Google Colab**, along with saved plots, evaluation metrics, and trained models inside its `outputs/` directory.

---

## Experiments & Datasets

| # | Experiment Title | Folder | Dataset Source | Expected / Measured Output |
| :--- | :--- | :--- | :--- | :--- |
| **1** | Handwritten Digit Recognition Using ANN | [Experiment-1-MNIST](./Experiment-1-MNIST/) | MNIST (`tensorflow.keras.datasets.mnist`) | Digit predictions, classification report, `97.90%` test accuracy |
| **2** | Email/SMS Spam Classification Using ANN | [Experiment-2-Spam-Classification](./Experiment-2-Spam-Classification/) | SMS Spam Collection (UCI Machine Learning Repository) | Spam/ham predictions, confusion matrix, `98.65%` accuracy, `0.9488` F1 |
| **3** | House Price Prediction Using ANN | [Experiment-3-House-Price-Prediction](./Experiment-3-House-Price-Prediction/) | California Housing (`sklearn.datasets.fetch_california_housing`) | House price predictions, `MAE=0.3566`, `RMSE=0.5322`, `R²=0.7838` |
| **4** | Multiclass Flower Classification Using ANN | [Experiment-4-Iris-Classification](./Experiment-4-Iris-Classification/) | Iris (`sklearn.datasets.load_iris`) | Species predictions, confusion matrix, `93.33%` test accuracy |
| **5** | Effect of Hidden Layers & Hyperparameters on ANN | [Experiment-5-ANN-Hyperparameter-Analysis](./Experiment-5-ANN-Hyperparameter-Analysis/) | Breast Cancer Wisconsin (`sklearn.datasets.load_breast_cancer`) | 10-config comparison table, underfit/overfit analysis, `95.61%` best test accuracy |

---

## Technologies & Libraries Used

- **Language:** Python 3.10+ (tested on Python 3.11)
- **Deep Learning:** TensorFlow / Keras
- **Data Processing & Metrics:** NumPy, Pandas, Scikit-learn
- **Visualization:** Matplotlib, Seaborn
- **Notebooks:** Jupyter, IPython, `nbformat`, `nbconvert`, `ipykernel`

---

## Repository Structure

```text
CSA3007-Deep-Learning-Lab/
│
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── PROJECT_STRUCTURE.md
│
├── Experiment-1-MNIST/
│   ├── experiment_1.ipynb
│   ├── experiment_1.py
│   ├── README.md
│   └── outputs/
│
├── Experiment-2-Spam-Classification/
│   ├── experiment_2.ipynb
│   ├── experiment_2.py
│   ├── README.md
│   └── outputs/
│
├── Experiment-3-House-Price-Prediction/
│   ├── experiment_3.ipynb
│   ├── experiment_3.py
│   ├── README.md
│   └── outputs/
│
├── Experiment-4-Iris-Classification/
│   ├── experiment_4.ipynb
│   ├── experiment_4.py
│   ├── README.md
│   └── outputs/
│
└── Experiment-5-ANN-Hyperparameter-Analysis/
    ├── experiment_5.ipynb
    ├── experiment_5.py
    ├── README.md
    └── outputs/
```

---

## Installation Instructions

### Local Setup

1. Clone or open the repository directory:
   ```bash
   cd CSA3007-Deep-Learning-Lab
   ```
2. Create and activate a Python virtual environment (Python 3.10–3.12 recommended for TensorFlow):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Google Colab

Upload any `experiment_X.ipynb` file to Google Colab and run all cells from top to bottom. Required packages (`tensorflow`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`) are pre-installed on Colab, and each notebook automatically creates its local `outputs/` directory.

---

## How to Execute Each Experiment

Each experiment can be run independently as a Python script or Jupyter Notebook:

```bash
# Experiment 1
python Experiment-1-MNIST/experiment_1.py

# Experiment 2
python Experiment-2-Spam-Classification/experiment_2.py

# Experiment 3
python Experiment-3-House-Price-Prediction/experiment_3.py

# Experiment 4
python Experiment-4-Iris-Classification/experiment_4.py

# Experiment 5
python Experiment-5-ANN-Hyperparameter-Analysis/experiment_5.py
```

Or open `experiment_X.ipynb` inside its folder and execute all cells.

---

## Reproducibility

All five scripts and notebooks fix random seeds (`SEED = 42`) across Python's `random`, `PYTHONHASHSEED`, `numpy.random`, and `tensorflow.random`. Note that minor floating-point variations may still occur across different CPU/GPU hardware or oneDNN backends.

---

## Output & Screenshot Submission Space

Generated plots (`.png`), metrics (`.json` / `.csv`), and saved Keras models (`.keras`) are stored in each experiment's `outputs/` folder. Each experiment's `README.md` also reserves space to attach terminal/IDE execution screenshots for lab submission.
