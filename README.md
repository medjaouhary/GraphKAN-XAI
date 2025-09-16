# GraphKANMixer, LightGBM, LSTM-Attention, and XIA for Cancer Risk Prediction and New Biomarkers Identification

This repository contains the implementation of **GraphKANMixer**, a unified framework combining Graph Neural Networks, GraphKAN, LSTM with Attention, LightGBM, and Explainable AI (XIA) for cancer risk prediction and novel biomarker identification using heterogeneous biological networks.

---

## 📋 Prerequisites

- Python ≥ 3.7  
- PyTorch ≥ 1.9.0  
- CUDA ≥ 11.1  

---

## 🛠 Installation

Tested with **PyTorch 2.5.1** and **CUDA 12.1**:

```bash
!pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
!pip install torch-scatter -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
!pip install torch-sparse -f https://data.pyg.org/whl/torch-2.5.1+cu121.html
!pip install torch-geometric


## Getting Started
### preprocessing
1.To get the normalized adjacency matrix, you need to prepare the following files:
1)"%s.txt" is the edges' file. e.g., PP.txt: <P_node_idx>\t<P_node_idx>.
2)"%s.txt" is the nodes' file. e.g., P.txt: <P_node_idx>\t<node_name>,We represent node_name with numbers

run gen_adj.py

2.To construct the Graph Attention Aggregation Layer for the Gene–Outlying Network, you need to prepare the "%s.adj.npz",e.g. PO.adj.npz

run get_GAA.py

### pretrain
1.pan-cancer

path = "./data/pan-cancer"

run pretrain.py


### train
1.pan-cancer

path = "./data/pan-cancer"

run train.py


### result
return the AUC and AUPRC of ten-fold cross-validation.
