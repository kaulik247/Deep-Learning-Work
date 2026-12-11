# Project Structure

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
│       └── .gitkeep
│
├── Experiment-2-Spam-Classification/
│   ├── experiment_2.ipynb
│   ├── experiment_2.py
│   ├── README.md
│   └── outputs/
│       └── .gitkeep
│
├── Experiment-3-House-Price-Prediction/
│   ├── experiment_3.ipynb
│   ├── experiment_3.py
│   ├── README.md
│   └── outputs/
│       └── .gitkeep
│
├── Experiment-4-Iris-Classification/
│   ├── experiment_4.ipynb
│   ├── experiment_4.py
│   ├── README.md
│   └── outputs/
│       └── .gitkeep
│
└── Experiment-5-ANN-Hyperparameter-Analysis/
    ├── experiment_5.ipynb
    ├── experiment_5.py
    ├── README.md
    └── outputs/
        └── .gitkeep
```

## Directory and File Roles

- **Root Directory:** Project documentation, dependency specifications, license, and Git configuration.
- **`Experiment-X-*/`:** Self-contained directories for each laboratory experiment.
  - `experiment_X.ipynb`: Academic Jupyter Notebook compatible with VS Code and Google Colab.
  - `experiment_X.py`: Standalone Python script counterpart.
  - `README.md`: Experiment-specific aim, dataset reference, and output template.
  - `outputs/`: Directory reserved for generated plots, metrics, and saved models (tracked via `.gitkeep`).
