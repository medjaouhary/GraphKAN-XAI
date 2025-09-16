import cmath
import numpy as np
import scipy.sparse as sp
import torch
import torch_sparse
import torch.nn.functional as F
from torch.nn import Linear
from torch_geometric.utils import negative_sampling
from model_other import CNN, CNN1, MLP
from graph_kan import KAN
from model_GAA import GAA
from torch.nn import TransformerEncoder, TransformerEncoderLayer



import torch.nn as nn
import torch.nn.functional as F

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def sparse_to_tuple(matrix):
    if not sp.isspmatrix_coo(matrix):
        matrix=matrix.tocoo()
        coords = np.vstack((matrix.row, matrix.col)).transpose()
        values = matrix.data
        shape = matrix.shape
        return coords, values, shape

def sparse_to_matrix(matrix):
    tmp = sp.csr_matrix(matrix)
    coords, values, shape = sparse_to_tuple(tmp)
    coords = torch.LongTensor(coords.transpose())
    values = torch.FloatTensor(values)
    mat = torch.sparse.FloatTensor(coords, values, shape)
    mat = mat.to(device)

    coords_trans, values_trans = torch_sparse.transpose(coords, values, shape[0], shape[1])
    mat_trans = torch.sparse.FloatTensor(coords_trans, values_trans, (shape[1],shape[0]))
    mat_trans = mat_trans.to(device)

    return mat, mat_trans


def graph_inception_unit(network, Korder, weight):
    # print(f"Graph inception input Korder shape: {Korder.shape}")
    temp_Korder = torch.sparse.mm(network, Korder)
    # print(f"Graph inception intermediate shape: {temp_Korder.shape}")
    relfeature = weight(temp_Korder)
    # print(f"Graph inception output shape: {relfeature.shape}")
    return relfeature, temp_Korder


def Multiply(network, l_feat, r_feat, weight):
    l_feat = torch.mm(network, l_feat)
    mul = torch.mul(l_feat,r_feat)
    relfeature = weight(mul)

    return relfeature, mul

class layers(torch.nn.Module):
    def __init__(self):
        super(layers,self).__init__()
        self.conv1 = graph_inception(1, 64, 256)
        self.conv2 = graph_inception(1, 256, 128)
    def forward(self, l_feat, r_feat, network, weight1, weight2, weight3, weight4):
        # print(f"Layer input shapes: l_feat={l_feat.shape}, r_feat={r_feat.shape}")
        x1 = self.conv1(l_feat, r_feat, network, weight1, weight2)
        y1 = torch.relu(x1[0])
        z1 = torch.relu(x1[1])
        # print(f"Layer intermediate shapes: y1={y1.shape}, z1={z1.shape}")
        x2 = self.conv2(y1, z1, network, weight3, weight4)
        y2 = torch.relu(x2[0])
        z2 = torch.relu(x2[1])
        # print(f"Layer output shape: y2={y2.shape}")
        return y2


class graph_inception(torch.nn.Module):
    def __init__(self, hop, inputdims, outputdims):
        super(graph_inception, self).__init__()
        self.hop = hop
        self.inputdims = inputdims
        self.outputdims = outputdims
    def forward(self, l_feat, r_feat, network, weight1, weight2):
        Korder_list = [[l_feat],[r_feat]]
        convresults = [[] for _ in range(2)]
        l_index = 0
        r_index = 1
        network_l, network_r = sparse_to_matrix(network)
        for i in range(self.hop):
            temp_Korders = [[] for _ in range(2)]
            # l_node
            x0 = F.dropout(Korder_list[r_index][i],training=self.training)
            l_reFeat, l_Korder = graph_inception_unit(network_l, x0, weight1)
            convresults[l_index].append(l_reFeat)
            temp_Korders[l_index].append(l_Korder)

            # r_node
            x1 = F.dropout(Korder_list[l_index][i], training=self.training)
            r_reFeat, r_Korder = graph_inception_unit(network_r, x1, weight1)
            convresults[r_index].append(r_reFeat)
            temp_Korders[r_index].append(r_Korder)

            # Dot product feature with neighbors
            l_mul, l_Korder_mul = Multiply(network_l, x0, x1, weight2)
            r_mul, r_Korder_mul = Multiply(network_r, x1, x0, weight2)
            convresults[l_index].append(l_mul)
            convresults[r_index].append(r_mul)
            temp_Korders[l_index].append(l_Korder_mul)
            temp_Korders[r_index].append(r_Korder_mul)

            for j in range(len(temp_Korders)):
                if len(temp_Korders[j]) == 1:
                    temp = temp_Korders[j][0]
                else:
                    temp = temp_Korders[j][0]
                    for k in range(1, len(temp_Korders[j])):
                        temp = temp + temp_Korders[j][k]
                Korder_list[j].append(temp)

        final_convs = []
        for convresult in convresults:
            if len(convresult) == 1:
                final_convs.append(convresult[0])
            else:
                temp = convresult[0]
                for z in range(1, len(convresult)):
                    temp = temp + convresult[z]
                final_convs.append(temp)

        return final_convs

class LSTMAttention(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(LSTMAttention, self).__init__()
        self.hidden_dim = hidden_dim

        # LSTM Layer
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)

        # Attention Mechanism
        self.attention_layer = nn.Linear(hidden_dim, 1)

        # Output Transformation
        self.output_layer = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, seq_len, input_dim).

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, output_dim).
        """
        # LSTM Forward Pass
        lstm_out, _ = self.lstm(x)  # lstm_out: (batch_size, seq_len, hidden_dim)

        # Attention Weights
        attention_weights = F.softmax(self.attention_layer(lstm_out), dim=1)  # (batch_size, seq_len, 1)

        # Weighted Sum of LSTM Outputs
        weighted_output = torch.sum(attention_weights * lstm_out, dim=1)  # (batch_size, hidden_dim)

        # Final Transformation
        output = self.output_layer(weighted_output)  # (batch_size, output_dim)

        return output





class Net(torch.nn.Module):
    def __init__(self,l_feat, r_feat, network1, network2, hop, inputdims, hiddendims, outputdims, edge_index, edge_index1):
        super(Net, self).__init__()
        self.l_feat = l_feat
        self.r_feat = r_feat
        self.network1 = network1
        self.network2 = network2
        self.hop = hop
        self.edge_index = edge_index
        self.edge_index1 = edge_index1

        

        self.gcn1 = layers()
        self.gcn2 = layers()
        self.gcn3 = layers()
        self.gcn4 = layers()
        self.ba = GAA(inputdims, outputdims)
        self.LSTMAtt =  LSTMAttention(input_dim=outputdims, hidden_dim=128, output_dim=outputdims)
        
        self.expand_dim = Linear(64, 128)  # Augmentation des dimensions

        self.cnn1 = CNN()
        self.cnn2 = CNN()
        self.cnn3 = CNN()
        self.cnn4 = CNN()
        self.cnn5 = CNN1()
        self.mlp = MLP() 
        self.kan = KAN()  
        
        # self.lin0 = Linear(45, 64)   
        self.lin1 = Linear(32, 64)
        self.lin2 = Linear(2, 19)
        self.lin3 = Linear(inputdims, hiddendims)
        self.lin4 = Linear(inputdims, hiddendims)
        self.lin5 = Linear(hiddendims, outputdims)
        self.lin6 = Linear(hiddendims, outputdims)
        self.lin7 = Linear(256, 128)
        
    def forward(self):
        # gene-gene network
        l_feat1= self.kan(self.l_feat[0])
        r_feat1= self.kan(self.l_feat[0])
        p = self.gcn1(l_feat1, r_feat1, self.network1[0], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"x après gcn1: {x.shape}")
        p = self.LSTMAtt(p.unsqueeze(0)) + p
        # print(f"x après LSTMAtt: {x.shape}")

        # gene-outlying network
        r_feature1 = self.lin1(self.r_feat[1])
        # l_feat2= self.kan(self.l_feat[1])
        r_feat2= self.kan(r_feature1)
        # print(f"r_feature1: {r_feature1.shape}")
        y1 = self.gcn2(l_feat1, r_feat2, self.network1[1], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"y1 après gcn2: {y1.shape}")
        feat = torch.cat((self.l_feat[0], r_feature1), dim=0)
        # print(f"feat concat pour BA: {feat.shape}")
        y2 = self.ba(feat, self.network2[0], self.network2[1])[0:13627,:]
        # print(f"y2 après BA: {y2.shape}")
        o = (1-0.2) * y1 + 0.2 * y2
        # print(f"y après pondération: {y.shape}")
        o = self.LSTMAtt(o.unsqueeze(0)) + o
        # print(f"y après LSTMAtt: {y.shape}")

        # gene-miRNA network
        # l_feat3= self.kan(self.l_feat[2])
        
        r_feat3= self.kan(self.r_feat[2])
        # print(r_feat3.shape)
        r = self.gcn3(l_feat1, r_feat3, self.network1[2], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.shape}")
        r = self.LSTMAtt(r.unsqueeze(0)) + r
        # print(f"z après LSTMAtt: {z.shape}")
        # print(self.r_feat[3].shape)
        # r_feature2 = self.lin0(self.r_feat[3])

        # l_feat4= self.kan(self.l_feat[3])
        r_feat4= self.kan(self.r_feat[3])
        h = self.gcn4(l_feat1, r_feat4, self.network1[3], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.shape}")
        h = self.LSTMAtt(h.unsqueeze(0)) + h

        # print(f"z après LSTMAtt: {z.shape}")
        # l_feat5= self.kan(self.l_feat[3])
        r_feat5= self.kan(self.r_feat[4])
        g = self.gcn4(l_feat1, r_feat5, self.network1[4], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.shape}")
        g = self.LSTMAtt(g.unsqueeze(0)) + g
        # print(f"z après LSTMAtt: {z.shape}")

        # l_feat6= self.kan(self.l_feat[3])
        r_feat6= self.kan(self.r_feat[5])
        os = self.gcn4(l_feat1, r_feat6, self.network1[5], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.shape}")
        os = self.LSTMAtt(os.unsqueeze(0)) + os
        # print(f"z après LSTMAtt: {z.shape}")

        # l_feat7= self.kan(self.l_feat[3])
        r_feat7= self.kan(self.r_feat[6])
        pa = self.gcn4(l_feat1, r_feat7, self.network1[6], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.shape}")
        pa = self.LSTMAtt(pa.unsqueeze(0)) + pa
                
        # l_feat8= self.kan(self.l_feat[3])
        r_feat8= self.kan(self.r_feat[7])
        pg = self.gcn4(l_feat1, r_feat8, self.network1[7], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.spgape}")
        pg = self.LSTMAtt(pg.unsqueeze(0)) + pg
        # print(f"z après LSTMAtt: {z.shape}")

        # l_feat9= self.kan(self.l_feat[3])
        r_feat9= self.kan(self.r_feat[8])
        ct = self.gcn4(l_feat1, r_feat9, self.network1[8], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.shape}")
        ct = self.LSTMAtt(ct.unsqueeze(0)) + ct
        # print(f"z après LSTMAtt: {z.shape}")

        # l_feat10= self.kan(self.l_feat[3])
        r_feat10= self.kan(self.r_feat[9])
        cg = self.gcn4(l_feat1, r_feat10, self.network1[9], self.lin3, self.lin4, self.lin5, self.lin6)
        # print(f"z après gcn3: {z.shape}")
        cg = self.LSTMAtt(cg.unsqueeze(0)) + cg
        # print(f"z après LSTMAtt: {z.shape}")

        # convolution et fusion
        p = self.cnn1(p)
        # print(f"a après cnn1: {a}")
        o = self.cnn2(o)
        # print(f"b après cnn2: {b}")
        r = self.cnn3(r)
        # print(f"c après cnn3: {c}")
        h = self.cnn3(h)
        # print(f"d après cnn3: {d}")
        g = self.cnn3(g)
        # print(f"d après cnn3: {d}")
        os = self.cnn3(os)
        # print(f"d après cnn3: {d}")
        pa = self.cnn3(pa)
        # print(f"d après cnn3: {d}")
        # c = self.cnn4(c)
        # print(f"d après cnn3: {d}")
        pg = self.cnn3(pg)
        # print(f"d après cnn3: {d}")

        ct = self.cnn4(ct)
        # print(f"d après cnn3: {d}")

        cg = self.cnn4(cg)
        # print(f"d après cnn3: {d}")
        # === 2. Stockage pour XAI ===
        groups_pre_fusion = {
            "gene": p,
            "outlying": o,
            "miRNA": r,
            "HPO ": h,
            "GO ": g,
            "oncogenic": os,
            "pathways": pa,
            "positional": pg,
            "celltype": ct,
            "computational": cg
        }
        
        feat = torch.cat([p.unsqueeze(0), o.unsqueeze(0), r.unsqueeze(0), h.unsqueeze(0), g.unsqueeze(0), o.unsqueeze(0), pa.unsqueeze(0), pg.unsqueeze(0), ct.unsqueeze(0), cg.unsqueeze(0), ], dim=0)
        # print(f"feat concat pour cnn4: {feat.shape}")
        w1 = self.cnn5(feat)
        # print(f"w1 après cnn4: {w1.shape}")

        w0 = self.l_feat[0]
        # print('w0 Avant mlp:', w0.shape)   # Doit être [13627, 64]
        w2 = self.mlp(w0)
        # print('w2 après mlp:', w2.shape)   # Doit être [13627, 1]

        w = w1 + w2
        # print(f"w final feature fusion: {w.shape}")

        w3 = torch.cat((p, o, r, h, g, os, pa, pg, ct, cg, w1, w2), dim=1)
        # print(f"w3 pour LR: {w3.shape}")
        groups = {
            "pre_fusion": groups_pre_fusion,  # Dictionnaire des features spécifiques pour gene, outlying et miRNA
            "fusion": w1,                     # Fusion via CNN 2D (pour les gènes)
            "complement": w2,                 # Informations complémentaires via MLP
            "final": w3                       # Vecteur final pour la régression
        }
        # for view_name, features in groups["pre_fusion"].items():
        #     print(view_name, features.shape)

        # Calculate the reconstruction network loss
        pos_loss = -torch.log(torch.sigmoid((p[self.edge_index[0]] * p[self.edge_index[1]]).sum(dim=1)) + 1e-15).mean()
        neg_edge_index = negative_sampling(self.edge_index1, 13627, 504378)
        neg_loss = -torch.log(
            1 - torch.sigmoid((p[neg_edge_index[0]] * p[neg_edge_index[1]]).sum(dim=1)) + 1e-15).mean()
        r_loss = (pos_loss + neg_loss)/2

        return w, w1, r_loss, w3, groups
