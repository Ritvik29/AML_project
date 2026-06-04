# Elliptic Bitcoin GNN — Fraud Detection Pipeline

A graph neural network pipeline for detecting illicit Bitcoin transactions using the [Elliptic Bitcoin Dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). The model learns from both transaction features and the transaction graph structure to classify nodes as fraudulent or legitimate.

## Dataset

The Elliptic dataset was published in 2019 by [Elliptic](https://www.elliptic.co/) in collaboration with MIT-IBM Watson AI Lab (Weber et al., *"Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics"*, 2019). It is one of the largest publicly available labelled graph datasets for financial crime detection.

### What it represents

Each **node** is a Bitcoin transaction. Each **directed edge** from node A to node B means that one or more outputs of transaction A are inputs to transaction B — i.e., money flowed from A to B. The graph captures a snapshot of the Bitcoin network from 2011 to 2013.

Nodes are labelled by Elliptic's expert analysts:
- **Illicit (class 1)**: transactions linked to darknet markets (e.g. Silk Road), ransomware, Ponzi schemes, malware, and other scams
- **Licit (class 2)**: transactions from exchanges, wallet services, merchants, and mining pools
- **Unknown**: unlabelled — these nodes participate in message passing but are excluded from loss and metrics

### Scale

| Statistic | Value |
|---|---|
| Total nodes (transactions) | 203,769 |
| Total edges (payment flows) | 234,355 |
| Labelled nodes | 46,564 (22.9%) |
| — Illicit | 4,545 (9.8% of labelled) |
| — Licit | 42,019 (90.2% of labelled) |
| Unknown nodes | 157,205 (77.1%) |
| Time steps | 49 |
| Features per node | 166 |

The illicit-to-licit ratio (~1:9) makes this a heavily imbalanced classification task.

### Features (166-dimensional)

The 166 node features are pre-computed and anonymised (individual feature semantics are not disclosed):

| Range | Count | Description |
|---|---|---|
| Feature 1 | 1 | Time step (1–49) |
| Features 2–94 | 93 | **Local** transaction features — encode properties of the transaction itself: number of inputs/outputs, transaction fees, BTC volume, aggregated Bitcoin flow statistics |
| Features 95–166 | 72 | **Aggregated neighbourhood** features — one-hop mean and standard deviation of the local features of neighbouring nodes, capturing the structural context of each transaction |

This pipeline appends a normalised version of the time step as a 167th feature to give the model an explicit temporal signal.

### Temporal structure

The dataset is divided into 49 discrete time steps, each representing roughly two weeks. The label distribution shifts over time — fraud rates vary significantly across time steps (from ~1% to over 50% in some windows), reflecting real-world events like marketplace takedowns. This motivates the **temporal train/val/test split** used here rather than a random split, which would leak future information into training.

### Files

| File | Description |
|---|---|
| `elliptic_txs_features.csv` | 203,769 × 167 matrix (no header; col 0 = txId, col 1 = time step, cols 2–166 = features) |
| `elliptic_txs_classes.csv` | txId → class label (`1`, `2`, or `unknown`) |
| `elliptic_txs_edgelist.csv` | Directed edges as (txId1, txId2) pairs |

Download the dataset from [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set) and place the three CSV files under `Data/elliptic_bitcoin_dataset/`. The `Data/` directory is excluded from this repo due to size (811 MB).

## Pipeline Overview

### 1. Exploratory Data Analysis
- Class distribution (pie chart + bar chart)
- Fraud rate across 49 time steps
- Feature statistics and distributions (illicit vs. licit)
- Graph degree distribution and ego-network visualisation
- Feature correlation heatmap

### 2. Graph Construction (PyTorch Geometric)
- Node features: 165 raw features + normalised time step = **166-dim input**
- Features are standardised with `StandardScaler`
- Edges are made bidirectional
- **Temporal split** (no data leakage across time):
  - Train: time steps 1–34
  - Val: time steps 35–43
  - Test: time steps 44–49

### 3. Model — `FraudGNN`

A two-layer GraphSAGE network with a skip connection:

```
Input (166)
  → SAGEConv → BatchNorm → ReLU → Dropout
  → SAGEConv → BatchNorm + skip(Input) → ReLU → Dropout
  → Linear(256→64) → ReLU → Dropout → Linear(64→2)
```

- **Hidden size**: 256
- **Dropout**: 0.4
- ~550k parameters

### 4. Training
- **Loss**: Focal Loss (`α=0.75`, `γ=2.0`) with class-weighted cross-entropy to handle severe class imbalance
- **Optimizer**: AdamW (`lr=5e-4`, `weight_decay=1e-3`)
- **Scheduler**: Cosine annealing over 200 epochs
- Best model checkpoint selected by validation AUC-ROC

### 5. Evaluation Metrics
- AUC-ROC
- AUC-PR (area under the precision-recall curve)
- F1 score (threshold at 0.5)

## Output Files

| File | Description |
|---|---|
| `fraud_gnn_local.pt` | Saved model weights + scaler + config |
| `class_distribution.png` | Node class pie chart and bar chart |
| `fraud_rate_over_time.png` | Fraud rate per time step |
| `feature_distributions.png` | Top 6 discriminating features |
| `degree_distribution.png` | Graph degree histogram + class comparison |
| `ego_network.png` | 2-hop neighbourhood around an illicit node |
| `feature_correlation.png` | Correlation heatmap of first 20 features |
| `training_curves.png` | Focal loss + val metrics over epochs |
| `pr_curve.png` | Test set precision-recall curve |
| `tsne_embeddings.png` | t-SNE of learned GNN embeddings (test set) |

## Requirements

```
torch
torch-geometric
numpy
pandas
matplotlib
seaborn
networkx
scikit-learn
```

## Usage

Run all cells in [gnn_elliptic.ipynb](gnn_elliptic.ipynb) top to bottom. The notebook is self-contained — it loads data, runs EDA, trains the model, evaluates on the test set, and saves outputs.

To load the saved model for inference:

```python
import torch
checkpoint = torch.load('fraud_gnn_local.pt')
model = FraudGNN(**checkpoint['config'])
model.load_state_dict(checkpoint['model_state'])
```
