import numpy as np
import pandas as pd
import scipy.sparse as sp
import time
import pickle
import random
import torch
import torch.nn.functional as F
from torch_geometric.utils import remove_self_loops, add_self_loops
from sklearn import metrics
from model_all import Net
from sklearn import linear_model
import torch.backends.cudnn as cudnn
from sklearn.ensemble import RandomForestClassifier
import lightgbm as lgb
import torch
import torch.nn as nn
import shap

# fixed seed
seed = 10
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)  
torch.manual_seed(seed)
cudnn.benchmark = False
cudnn.deterministic = True

EPOCH = 1065       # pan-cancer


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def load_label_single(path):
    label = np.loadtxt(path + "label_file-P.txt")
    Y = torch.tensor(label).type(torch.FloatTensor).to(device).unsqueeze(1)
    label_pos = np.loadtxt(path + "pos.txt", dtype=int)
    label_neg = np.loadtxt(path + "neg.txt", dtype=int)


    return Y, label_pos, label_neg
import pandas as pd
import torch
import torch.nn as nn

class FeatureEmbedding(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(FeatureEmbedding, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        return self.encoder(x)

def clean_and_project_feature(file_path, id_column_name=None, target_dim=64, device='cpu'):
    """
    Lit un CSV de features, enlève la colonne ID si précisée, puis projette vers une embedding topologique.
    """
    df = pd.read_csv(file_path)

    if id_column_name and id_column_name in df.columns:
        df_clean = df.drop(columns=[id_column_name])
    else:
        df_clean = df

    df_clean = df_clean.apply(pd.to_numeric, errors='coerce').fillna(0)
    features = torch.tensor(df_clean.values, dtype=torch.float32).to(device)

    input_dim = features.shape[1]

    if input_dim != target_dim:
        model = FeatureEmbedding(input_dim, target_dim).to(device)
        with torch.no_grad():
            features = model(features)
        print(f"✅ Embedded features to shape: {features.shape}")
    else:
        print(f"✅ No projection needed, features already shape: {features.shape}")

    return features



def load_data(path):
    # load network
    network1 = []
    adj1 = sp.load_npz(path + "PP.adj.npz")      # gene-gene network
    adj2 = sp.load_npz(path + "PO.adj.npz")      # gene-outlying gene network
    adj3 = sp.load_npz(path + "PR.adj.npz")      # gene-miRNA network
    adj_HPO = sp.load_npz(path + "HPO.adj.npz")  # Assure-toi que ce fichier existe
    adj_GO = sp.load_npz(path + "GO.adj.npz")
    adj_OS = sp.load_npz(path + "OS.adj.npz")
    adj_Pathway = sp.load_npz(path + "Pathway.adj.npz")
    
    adj_PGS = sp.load_npz(path + "PGS.adj.npz")
    adj_Cell = sp.load_npz(path + "Cell.adj.npz")
    adj_CGS = sp.load_npz(path + "CGS.adj.npz")



    network1.append(adj1.tocsc())
    network1.append(adj2.tocsc())
    network1.append(adj3.tocsc())
    network1.append(adj_HPO.tocsc())
    network1.append(adj_GO.tocsc())
    network1.append(adj_OS.tocsc())
    network1.append(adj_Pathway.tocsc())
    # network1.append(adj_CTS.tocsc())
    network1.append(adj_PGS.tocsc())
    network1.append(adj_Cell.tocsc())
    network1.append(adj_CGS.tocsc())

    # netwroks for bilinear aggregation layer
    network2 = []
    adj4 = sp.load_npz(path + "O.adj_loop.npz")
    adj5 = sp.load_npz(path + "O.N_all.npz")

    network2.append(adj4.tocsc())
    network2.append(adj5.tocsc())

    # load node features
    l_feature = []      # gene
    feat1 = pd.read_csv(path + "P.feat-final.csv", sep=",").values[:, 1:]
    feat1 = torch.Tensor(feat1).to(device)
    feat2 = pd.read_csv(path + "P.feat-final.csv", sep=",").values[:, 1:]
    feat2 = torch.Tensor(feat2).to(device)
    feat3 = pd.read_csv(path + "P.feat-pre.csv", sep=",").values[:, 1:]
    feat3 = torch.Tensor(feat3).to(device)
    feat4 = pd.read_csv(path + "P.feat-pre.csv", sep=",").values[:, 1:]
    feat4 = torch.Tensor(feat4).to(device)

    l_feature.append(feat1)
    l_feature.append(feat2)
    l_feature.append(feat3)
    l_feature.append(feat4)

    r_feature = []
    feat5 = pd.read_csv(path + "P.feat-final.csv", sep=",").values[:, 1:]       # gene
    feat5 = torch.Tensor(feat5).to(device)
    # 
    feat6 = pd.read_csv(path + "O.feat-final.csv", sep=",").values[:, 1:]       # outlying gene
    feat6 = torch.Tensor(feat6).to(device)
    #
    feat7 = pd.read_csv(path + "R.feat-pre.csv", sep=",").values[:, 1:]         # miRNA
    feat7 = torch.Tensor(feat7).to(device)
    

    feat8 = clean_and_project_feature(path + "features_HPO_c5.csv", id_column_name="HPO_id", target_dim=64, device=device)
    feat9 = clean_and_project_feature(path + "features_GO_c4.csv", id_column_name="GO_id", target_dim=64, device=device)
    feat10 = clean_and_project_feature(path + "features_OS_c6.csv", id_column_name="OS_id", target_dim=64, device=device)
    feat11 = clean_and_project_feature(path + "features_Pathway_c2.csv", id_column_name="Pathway_id", target_dim=64, device=device)
    feat13 = clean_and_project_feature(path + "features_PGS_c1.csv", id_column_name="PGS_id", target_dim=64, device=device)
    feat14 = clean_and_project_feature(path + "features_CTS_c8.csv", id_column_name="CTS_id", target_dim=64, device=device)
    feat15 = clean_and_project_feature(path + "features_CGS_c5.csv", id_column_name="CGS_id", target_dim=64, device=device)

    # 

    r_feature.append(feat5)
    r_feature.append(feat6)
    r_feature.append(feat7)
    r_feature.append(feat8)
    r_feature.append(feat9)
    r_feature.append(feat10)
    r_feature.append(feat11)
    # r_feature.append(feat12)
    r_feature.append(feat13)
    r_feature.append(feat14)
    r_feature.append(feat15)


    # load edge
    pos_edge = np.array(np.loadtxt(path + "PP_pos.txt").transpose())
    pos_edge = torch.from_numpy(pos_edge).long()

    pb, _ = remove_self_loops(pos_edge)
    pos_edge1, _ = add_self_loops(pb)

    # divisions of ten-fold cross-validation
    with open(path + "/k_sets.pkl", 'rb') as handle:
        k_sets = pickle.load(handle)

    # label
    label = np.loadtxt(path + "label_file.txt")
    Y = torch.tensor(label).type(torch.FloatTensor).to(device).unsqueeze(1)
  
    return network1, network2, l_feature, r_feature, pos_edge, pos_edge1, k_sets, Y


def LGBM(train_x, train_y, test_x):
    model = lgb.LGBMClassifier(
        boosting_type='gbdt',  
        num_leaves=31,         
        learning_rate=0.05,    
        n_estimators=500,      
        max_depth=-1,          
        random_state=42,
        verbosity=-1
    )
    model.fit(train_x, train_y.ravel())
    pre = model.predict_proba(test_x)[:, 1]  
    return pre,model

def LR(train_x, train_y, test_x):
    regr = linear_model.LogisticRegression(max_iter=10000)
    regr.fit(train_x, train_y.ravel())
    pre = regr.predict_proba(test_x)
    pre = pre[:,1]

    return pre
    
def train(mask, Y):
    model.train()
    optimizer.zero_grad()

    pred, pred1, r_loss, _, _ = model()
    loss = F.binary_cross_entropy_with_logits(pred[mask], Y[mask])
    loss1 = F.binary_cross_entropy_with_logits(pred1[mask], Y[mask])
    loss = loss + 0.1 * loss1 + 0.01 * r_loss

    loss.backward()
    optimizer.step()

@torch.no_grad()
def test(mask1, mask2, Y,model):
    model.eval()
    final_feature, _, _, x, groups = model()

    
    train_x = torch.sigmoid(x[mask1]).cpu().detach().numpy()
    train_y = Y[mask1].cpu().numpy()
    test_x = torch.sigmoid(x[mask2]).cpu().detach().numpy()
    Yn = Y[mask2].cpu().numpy().reshape(-1)
    pred, lg = LGBM(train_x, train_y, test_x)
    precision, recall, _thresholds = metrics.precision_recall_curve(Yn, pred)
    area = metrics.auc(recall, precision)
    auc_val = metrics.roc_auc_score(Yn, pred)
    return auc_val, area, lg, train_x, test_x, groups

def explain_with_shap(lgb_model, train_x, test_x, groups, gene_idx=0, out_html="force_plot_gene_groups.html"):
    """
    Explique la prédiction d'un modèle LightGBM pour un gène spécifique (index gene_idx)
    en agrégeant les contributions SHAP par groupes présents dans `groups`.
    - lgb_model : objet LGBMClassifier entraîné
    - train_x, test_x : numpy arrays (shape: [n_samples, n_features])
    - groups : dictionnaire contenant "pre_fusion" (dict de vues) et éventuellement "fusion", "complement"
    - gene_idx : index de l'échantillon de test à expliquer (int)
    - out_html : nom du fichier html sauvegardé
    """
    import numpy as np
    import shap

    # --- Debug : montrer les vues disponibles ---
    pre_fusion = groups.get("pre_fusion", {})
    print("Vues présentes dans groups['pre_fusion']:", list(pre_fusion.keys()))
    extra_names = []
    if "fusion" in groups:
        extra_names.append("fusion")
    if "complement" in groups:
        extra_names.append("complement")
    if extra_names:
        print("Vues supplémentaires trouvées :", extra_names)

    # --- Construire la liste ordonnée des (nom, feature-matrix) ---
    ordered_groups = []
    group_names = []
    for name, feat in pre_fusion.items():
        ordered_groups.append((name, feat))
        group_names.append(name)
    for en in extra_names:
        ordered_groups.append((en, groups[en]))
        group_names.append(en)

    # --- Calcul des dimensions par groupe (d_i) ---
    dims = []
    for name, feat in ordered_groups:
        # feat peut être torch.Tensor ou np.ndarray
        if hasattr(feat, "shape"):
            s = feat.shape
            # si shape == (N,) -> dim = 1
            if len(s) == 1:
                d = 1
            else:
                d = s[1]
        else:
            raise ValueError(f"Format inattendu pour groups[{name}]")
        dims.append(int(d))

    # --- Indices cumulés pour découpage des features finales ---
    indices = []
    start = 0
    for d in dims:
        indices.append((start, start + d))
        start += d

    # --- SHAP : TreeExplainer pour LGBM ---
    explainer = shap.TreeExplainer(lgb_model)
    shap_values_all = explainer.shap_values(test_x)  # peut être liste (binaire) ou array
    # pour la prédiction, on conserve la shap-array de la classe positive si liste
    if isinstance(shap_values_all, list):
        shap_values_all = shap_values_all[1]

    # --- Préparer le vecteur du gène à expliquer ---
    if gene_idx < 0 or gene_idx >= test_x.shape[0]:
        raise IndexError("gene_idx hors limites de test_x")
    gene_feature = test_x[gene_idx].reshape(1, -1)  # (1, D)
    # shap pour ce gène
    shap_vals_gene = explainer.shap_values(gene_feature)
    if isinstance(shap_vals_gene, list):
        shap_vals_gene = shap_vals_gene[1]
    # shap_vals_gene a shape (1, D)

    # --- Calcul des contributions agrégées par groupe ---
    group_contributions = {}
    for (name, _), (s, e) in zip(ordered_groups, indices):
        # protection si s==e
        if e > s:
            group_contributions[name] = float(np.sum(shap_vals_gene[0, s:e]))
        else:
            group_contributions[name] = 0.0

    print("Contributions SHAP agrégées par groupe pour le gène testé :")
    for key, val in group_contributions.items():
        print(f"  {key}: {val:.6f}")

    # --- Construire vecteur agrégé (features & shap) pour le force_plot ---
    aggregated_feature_values = np.array([
        float(np.mean(gene_feature[0, s:e])) if (e > s) else 0.0
        for s, e in indices
    ]).reshape(1, -1)

    aggregated_shap_values = np.array([
        float(np.sum(shap_vals_gene[0, s:e])) if (e > s) else 0.0
        for s, e in indices
    ]).reshape(1, -1)

    # expected_value peut être scalaire ou tableau ; pour force_plot on prend la valeur correspondante
    exp_val = explainer.expected_value
    if isinstance(exp_val, (list, tuple, np.ndarray)):
        # si liste, on prend la valeur de la classe positive (index 1) si possible
        try:
            exp_val_use = exp_val[1]
        except Exception:
            exp_val_use = exp_val[0]
    else:
        exp_val_use = float(exp_val)

    # --- Force plot agrégé ---
    shap.initjs()
    force_plot = shap.force_plot(
        exp_val_use,
        aggregated_shap_values.reshape(-1),
        aggregated_feature_values.reshape(-1),
        feature_names=group_names
    )

    # sauvegarde
    shap.save_html(out_html, force_plot)
    print(f"Force plot agrégé sauvegardé sous '{out_html}'.")

    return force_plot, group_contributions



if __name__ == '__main__':
    time_start = time.time()

    # results
    AUC_test = np.zeros(shape=(10,5))
    AUPRC_test = np.zeros(shape=(10,5))
    best_auc = 0.0
    best_model_state = None
    # load data
    path = "/teamspace/studios/this_studio/MRNGCN/data/pan-cancer/"     
    
    network1, network2, l_feature, r_feature, pos_edge, pos_edge1, k_sets, Y = load_data(path)

    for i in range(10):
        print("\n", "times:", i, "\n")
        for cv_run in range(5):
            print("the %s five-fold cross:\n" % cv_run)
            _, _, tr_mask, te_mask = k_sets[i][cv_run]
            # load model
            model = Net(l_feature, r_feature, network1, network2, 1, 64, 256, 128, pos_edge, pos_edge1).to(device)    # hop=1
            optimizer = torch.optim.Adam(model.parameters(), lr=0.002, weight_decay=0.0005)
            decayRate = 0.96
            my_lr_scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer=optimizer, gamma=decayRate)
            for epoch in range(1,EPOCH+1):
                print(epoch)
                train(tr_mask, Y)
                if epoch % 50 ==0:
                    my_lr_scheduler.step()
            AUC, AUPRC,lg, train_x, test_x, groups = test(tr_mask, te_mask, Y, model)
            # force_plot,_ = explain_with_shap(lg, train_x, test_x, groups)
            print(AUC)
            print(AUPRC)
            AUC_test[i][cv_run] = AUC
            AUPRC_test[i][cv_run] = AUPRC
            print(time.time() - time_start)

            np.savetxt("./AUC_test.txt", AUC_test, delimiter="\t")
            np.savetxt("./AUPR_test.txt", AUPRC_test, delimiter="\t")
            if AUC > best_auc:
                best_auc = AUC
                best_model_state = model.state_dict()
                print(f"Meilleur modèle sauvegardé à l'epoch {epoch} avec AUC = {best_auc:.4f}")
    # Sauvegarder le meilleur modèle
    if best_model_state is not None:
        torch.save(best_model_state, "./best_model.pth")
        print("Meilleur modèle sauvegardé sous 'best_model.pth'.")
    
    # # Charger le meilleur modèle pour le test final et l'analyse XAI
    # model.load_state_dict(torch.load("./best_model.pth"))
    # auc_val, auprc_val, regr, train_x, test_x, groups = test(tr_mask, te_mask, Y, model)
    # print(f"Test final : AUC = {auc_val:.4f}, AUPRC = {auprc_val:.4f}")

    # XAI : Expliquer la prédiction pour un gène spécifique (par exemple, index 0)
    
