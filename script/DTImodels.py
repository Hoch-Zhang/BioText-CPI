import torch.nn as nn
import torch.nn.functional as F
import torch
import numpy as np
from dgllife.model.gnn import GCN
import RetNet
from RetNet import RetNet
from einops import reduce
import pdb
import torch
import pandas as pd
import os


def binary_cross_entropy(pred_output, labels):
    loss_fct = torch.nn.BCELoss()
    m = nn.Sigmoid()
    n = torch.squeeze(m(pred_output), 1)
    loss = loss_fct(n, labels)
    return n, loss


def mean_square_error(v_d, v_s):
    loss_fct = torch.nn.MSELoss()
    loss = loss_fct(v_d, v_s)
    return loss


def cross_entropy_logits(linear_output, label, weights=None):
    class_output = F.log_softmax(linear_output, dim=1)
    n = F.softmax(linear_output, dim=1)[:, 1]
    max_class = class_output.max(1)
    y_hat = max_class[1]  # get the index of the max log-probability
    if weights is None:
        loss = nn.NLLLoss()(class_output, label.type_as(y_hat).view(label.size(0)))
    else:
        losses = nn.NLLLoss(reduction="none")(
            class_output, label.type_as(y_hat).view(label.size(0))
        )
        loss = torch.sum(weights * losses) / torch.sum(weights)
    return n, loss


def entropy_logits(linear_output):
    p = F.softmax(linear_output, dim=1)
    loss_ent = -torch.sum(p * (torch.log(p + 1e-5)), dim=1)
    return loss_ent


# 使用transformer进行特征提取
class ProteinTransformer(nn.Module):
    def __init__(
        self,
        embedding_dim,
        num_heads,
        num_layers,
        dim_feedforward,
        dropout=0.1,
        max_len=5000,
    ):
        super(ProteinTransformer, self).__init__()
        self.embedding = nn.Embedding(26, embedding_dim, padding_idx=0)

        in_ch = [embedding_dim]
        self.in_ch = in_ch[-1]
        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=embedding_dim, batch_first=True, nhead=num_heads
            ),
            num_layers=num_layers,
        )

        self.fc = nn.Linear(embedding_dim, embedding_dim)

    def forward(self, x):
        # x = self.embedding(x.long()) + self.positional_encoding[:, :x.size(1), :]

        # pdb.set_trace()
        x = self.embedding(x.long())
        batch_size, num_segments, seq_len, embedding_dim = x.size()
        x = x.view(batch_size * num_segments, seq_len, embedding_dim)

        # x = x.permute(1, 0, 2)  # Transformer expects (seq_len, batch_size, embedding_dim)
        x = self.transformer_encoder(x)
        x = x.view(batch_size, num_segments, seq_len, embedding_dim)
        # x = x.permute(1, 0, 2)  # Back to (batch_size, seq_len, embedding_dim)
        x = self.fc(x)
        return x


class MGNDTI(nn.Module):
    def __init__(self, protein_model, text_model, **config):
        super(MGNDTI, self).__init__()
        drug_in_feats = config["DRUG"]["NODE_IN_FEATS"]
        drug_embedding = config["DRUG"]["NODE_IN_EMBEDDING"]
        drug_hidden_feats = config["DRUG"]["HIDDEN_LAYERS"]
        drug_layers = config["DRUG"]["LAYERS"]
        drug_num_head = config["DRUG"]["NUM_HEAD"]
        drug_padding = config["DRUG"]["PADDING"]

        protein_layers = config["PROTEIN"]["LAYERS"]
        protein_emb_dim = config["PROTEIN"]["EMBEDDING_DIM"]
        protein_num_head = config["PROTEIN"]["NUM_HEAD"]
        protein_padding = config["PROTEIN"]["PADDING"]

        mgn_emb_dim = config["MGN"]["EMBEDDING_DIM"]

        mlp_in_dim = config["DECODER"]["IN_DIM"]
        mlp_hidden_dim = config["DECODER"]["HIDDEN_DIM"]
        mlp_out_dim = config["DECODER"]["OUT_DIM"]
        out_binary = config["DECODER"]["BINARY"]

        self.taskName = config["TASK"]["NAME"]

        self.drug_extractor = MolecularGCN(
            in_feats=drug_in_feats,
            dim_embedding=drug_embedding,
            padding=drug_padding,
            hidden_feats=drug_hidden_feats,
        )
        self.smiles_extractor = MolecularRetNet(
            embedding_dim=drug_embedding,
            num_head=drug_num_head,
            layers=drug_layers,
            padding=drug_padding,
        )
        # if proteinModel is None:
        #     self.protein_extractor = ProteinRetNet(embedding_dim=protein_emb_dim,
        #                                         num_head=protein_num_head, layers=protein_layers, padding=protein_padding)
        # else:
        #     self.protein_extractor = proteinModel


        self.protein_extractor = protein_model
        self.text_extractor = text_model

        # Multimodal Gating Network
        self.multi_gating_network = MultimodalGatingNetwork4(mgn_emb_dim)
        # MLPDecoder
        self.mlp_classifier = MLPDecoder(
            mlp_in_dim, mlp_hidden_dim, mlp_out_dim, binary=out_binary
        )
        
        self.config = config

    def forward(self, smi_d, bg_d, v_p, v_t, mode="train"):
        # Drug Encoder
        v_d = self.drug_extractor(bg_d)            # torch.Size([8, 290, 512])
        v_s = self.smiles_extractor(smi_d)         # torch.Size([8, 290, 512])
        # Protein Encoder
        with torch.no_grad():  # 固定模型参数  #  batch  seq embedding
            # v_p = self.protein_extractor(v_p.unsqueeze(1)).squeeze(
            #     1
            # )  # 需要做个维度转换
            # b, s = v_p.shape
            # v_p, _ = self.protein_extractor.forward_prot_data(
            #     v_p.long().view((b, 30, 40)), None
            # )  # 只提取蛋白质表征
            batch_size = v_p.batch_size
            size = v_p.num_residues  #每个蛋白质的氨基酸长度
            # if (size == 1709).any():
            #     pdb.set_trace()
            protein_output = self.protein_extractor(v_p, v_p.residue_feature.float(), None, None)
            v_p = protein_output["graph_feature"]
            #v_p = v_p.reshape(batch_size, -1, self.config["MGN"]["EMBEDDING_DIM"])
        v_t = v_t
            #v_p = self.protein_extractor(v_p)
        # pooled_tensor, _ = torch.max(v_p, dim=1)
        # pooled_tensor = pooled_tensor.cpu()  # 如果在 GPU 上，先移到 CPU
        # pooled_array = pooled_tensor.numpy()

        
        # Multimodal Gating Network

        if self.taskName == "both":
            f, v_d, v_s, v_p, v_t = self.multi_gating_network(v_d, v_s, v_p, v_t) #512
        elif self.taskName =="seq":
            f, v_d, v_s, v_p, v_t = self.multi_gating_network(v_d, v_s, v_p, v_p) #512
        elif self.taskName =="text":
            f, v_d, v_s, v_p, v_t = self.multi_gating_network(v_d, v_s, v_t, v_t) #512


        
        # pooled_v_d, _ = torch.max(v_d, dim=1)
        # pooled_v_s, _ = torch.max(v_s, dim=1)
        # if self.taskName == "both":
        #     f = torch.cat([pooled_v_d, pooled_v_s, v_p, v_t],dim = 1)
        # elif self.taskName =="seq":
        #     f = torch.cat([pooled_v_d, pooled_v_s, v_p, v_p],dim = 1)
        # elif self.taskName =="text":
        #     f = torch.cat([pooled_v_d, pooled_v_s, v_t, v_t],dim = 1)

        # Decoder
        score = self.mlp_classifier(f)
        if mode == "train":
            return v_d, v_s, v_p, v_t, f, score
        elif mode == "eval":
            return v_d, v_s, v_p, v_t, score, None


class MolecularGCN(nn.Module):
    def __init__(
        self,
        in_feats,
        dim_embedding=128,
        padding=True,
        hidden_feats=None,
        activation=None,
    ):
        super(MolecularGCN, self).__init__()
        self.init_transform = nn.Linear(in_feats, dim_embedding, bias=False)
        if padding:
            with torch.no_grad():
                self.init_transform.weight[-1].fill_(0)
        self.gnn = GCN(
            in_feats=dim_embedding, hidden_feats=hidden_feats, activation=activation
        )
        self.output_feats = hidden_feats[-1]

    def forward(self, batch_graph):
        node_feats = batch_graph.ndata.pop("h")
        node_feats = self.init_transform(node_feats)
        node_feats = self.gnn(batch_graph, node_feats)
        batch_size = batch_graph.batch_size
        node_feats = node_feats.view(batch_size, -1, self.output_feats)
        return node_feats


class ProteinRetNet(nn.Module):
    def __init__(self, embedding_dim, num_head, layers, padding=True):
        super(ProteinRetNet, self).__init__()
        if padding:
            self.embedding = nn.Embedding(26, embedding_dim, padding_idx=0)
        else:
            self.embedding = nn.Embedding(26, embedding_dim)

        self.retnet = RetNet(
            layers=layers,
            hidden_dim=embedding_dim,
            ffn_size=embedding_dim // 2,
            heads=num_head,
            double_v_dim=False,
        )

    def forward(self, v):
        v = self.embedding(v.long())
        v = self.retnet(F.relu(v))

        return v


class GLU(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(GLU, self).__init__()
        self.W = nn.Linear(in_dim, out_dim)
        self.V = nn.Linear(in_dim, out_dim)
        self.sigmoid = nn.Sigmoid()

    def forward(self, X):
        Y = self.W(X) * self.sigmoid(self.V(X))
        return Y


class MultimodalGatingNetwork(nn.Module):
    def __init__(self, dim):
        super(MultimodalGatingNetwork, self).__init__()
        self.gated_g = GLU(dim, dim)
        self.gated_s = GLU(dim, dim)
        self.gated_p = GLU(dim, dim)
        self.tanh = nn.Tanh()

    def forward(self, mg, ms, mp):
        mg = self.gated_g(mg)
        ms = self.gated_s(ms)
        mp = self.gated_p(mp)
        v_d = reduce(mg, "b h w -> b w", "max")
        v_s = reduce(ms, "b h w -> b w", "max")
        v_p = reduce(mp, "b h w -> b w", "max")
        v_dp = v_d * v_p
        v_sp = v_s * v_p
        f = self.tanh(torch.cat([v_dp, v_sp], dim=-1))
        return f, v_d, v_s, v_p

class MultimodalGatingNetwork4(nn.Module):
    def __init__(self, dim):
        super(MultimodalGatingNetwork4, self).__init__()
        self.gated_g = GLU(dim, dim)
        self.gated_s = GLU(dim, dim)
        self.gated_p = GLU(dim, dim)
        self.gated_t = GLU(dim, dim)
        self.tanh = nn.Tanh()

    def forward(self, mg, ms, mp, mt):
        mg = self.gated_g(mg)
        ms = self.gated_s(ms)
        mp = self.gated_p(mp)
        mt = self.gated_p(mt)
        v_d = reduce(mg, "b h w -> b w", "max")
        v_s = reduce(ms, "b h w -> b w", "max")
        v_p = reduce(mp, "b w -> b w", "max")
        v_t = reduce(mt, "b w -> b w", "max")
        v_dp = v_d * v_p
        v_sp = v_s * v_p
        v_dt = v_d * v_t
        v_st = v_s * v_t
        f = self.tanh(torch.cat([v_dp, v_sp, v_dt, v_st], dim=-1))
        return f, v_d, v_s, v_p, v_t


class MolecularRetNet(nn.Module):
    def __init__(self, embedding_dim, num_head, layers, padding=True):
        super(MolecularRetNet, self).__init__()
        if padding:
            self.embedding = nn.Embedding(65, embedding_dim, padding_idx=0)
        else:
            self.embedding = nn.Embedding(65, embedding_dim)

        self.retnet = RetNet(
            layers=layers,
            hidden_dim=embedding_dim,
            ffn_size=embedding_dim // 2,
            heads=num_head,
            double_v_dim=False,
        )

    def forward(self, v):
        v = self.embedding(v.long())
        v = self.retnet(F.relu(v))
        return v


class MLPDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, binary=1):
        super(MLPDecoder, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)
        self.bn3 = nn.BatchNorm1d(out_dim)
        self.fc4 = nn.Linear(out_dim, binary)

    def forward(self, x):  # x.shpae[64, 256] --> x.shape[64,512]
        x = self.bn1(F.relu(self.fc1(x)))
        x = self.bn2(F.relu(self.fc2(x)))
        x = self.bn3(F.relu(self.fc3(x)))
        x = self.fc4(x)
        return x


class ProteinEmbed_Model(nn.Module):
    def __init__(self, param):
        super().__init__()

        # self.use_ESM_embed = param["use_ESM_embed"]
        # if self.use_ESM_embed:
        #     self.esm_encoder, self.esm_alphabet = esm.pretrained.esm2_t6_8M_UR50D()
        #     self.batch_converter = self.esm_alphabet.get_batch_converter()
        #     self.esm_encoder.eval()
        #     for p in self.esm_encoder.parameters():
        #         p.requires_grad = False
        #     self.linear_esm2hidden = nn.Linear(
        #         self.esm_encoder.embed_dim, param["hidden_dim"]
        #     )
        # else:
        self.aminoAcid_embedding = nn.Embedding(29, param["hidden_dim"])
        if param["seq_encoder"] == "HRNN":
            self.gru0 = nn.GRU(
                param["hidden_dim"], param["hidden_dim"], batch_first=True
            )
            self.gru1 = nn.GRU(
                param["hidden_dim"], param["hidden_dim"], batch_first=True
            )
        elif param["seq_encoder"] == "LSTM":
            self.lstm0 = nn.LSTM(
                param["hidden_dim"], param["hidden_dim"], batch_first=True
            )
            self.lstm1 = nn.LSTM(
                param["hidden_dim"], param["hidden_dim"], batch_first=True
            )
        elif param["seq_encoder"] == "Bi_LSTM":
            self.bi_lstm0 = nn.LSTM(
                param["hidden_dim"],
                int(param["hidden_dim"] / 2),
                batch_first=True,
                bidirectional=True,
            )
            self.bi_lstm1 = nn.LSTM(
                param["hidden_dim"],
                int(param["hidden_dim"] / 2),
                batch_first=True,
                bidirectional=True,
            )
        elif param["seq_encoder"] == "Transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                param["hidden_dim"], 8, param["hidden_dim"], 0.5
            )
            self.transformer = nn.TransformerEncoder(encoder_layer, 6)

        if param["str_encoder"] == "GAT":
            self.gat = net_prot_gat(param)
        elif param["str_encoder"] == "GCN":
            self.gat = net_prot_gcn(param)
        elif param["str_encoder"] == "SAGE":
            self.gat = net_prot_sage(param)

        self.crossInteraction = crossInteraction(param)
        self.gcn_comp = net_comp_gcn(param)

        self.joint_attn_prot, self.joint_attn_comp = nn.Linear(
            param["hidden_dim"], param["hidden_dim"]
        ), nn.Linear(param["hidden_dim"], param["hidden_dim"])
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

        self.regressor0 = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.1),
            nn.MaxPool1d(kernel_size=4, stride=4),
        )
        self.regressor1 = nn.Sequential(
            nn.Linear(int(64 * param["hidden_dim"] / 8), 600),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(600, 300),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.5),
            nn.Linear(300, 1),
        )

        self.projection_head_seq = nn.Sequential(
            nn.Linear(param["hidden_dim"], 256), nn.ReLU(), nn.Linear(256, 256)
        )
        self.projection_head_graph = nn.Sequential(
            nn.Linear(param["hidden_dim"], 256), nn.ReLU(), nn.Linear(256, 256)
        )

        self.task_mode = param["task_mode"]
        self.seq_encoder = param["seq_encoder"]

        self.hidden_dim = param["hidden_dim"]
        self.temp = param["temp"]
        self.aug_left = param["aug_left"]
        self.aug_right = param["aug_right"]
        self.intra_loss = param["intra_loss"]
        self.modality = param["modality"]

        self.device = torch.device(
            f"cuda:{param['cuda_id']}" if torch.cuda.is_available() else "cpu"
        )

    def forward(
        self,
        prot_data,
        drug_data_ver,
        drug_data_adj,
        prot_contacts,
        prot_inter,
        prot_inter_exist,
        label,
        fused_matrix,
        pre_train_mode="fine-tune",
    ):

        if pre_train_mode == "pre-train":
            prot_seq_embedding, prot_graph_embedding = self.forward_prot_data(
                prot_data, prot_contacts
            )
            loss = self.loss_contras(
                prot_data, prot_contacts, prot_seq_embedding, prot_graph_embedding
            )
        else:
            inter_comp_prot, affn_comp_prot = self.forward_inter_affn(
                prot_data, drug_data_ver, drug_data_adj, prot_contacts
            )
            if self.task_mode == 0:
                loss = self.loss_affn(affn_comp_prot, label)
            elif self.task_mode == 1:
                loss = self.loss_reg(
                    inter_comp_prot,
                    fused_matrix.to(inter_comp_prot.device),
                    prot_contacts,
                ) + self.loss_inter(inter_comp_prot, prot_inter, prot_inter_exist)
            elif self.task_mode == 2:
                loss = self.loss_classify_interaction(
                    affn_comp_prot, label.unsqueeze(1)
                )

        return loss

    def forward_inter_affn(
        self, prot_data, drug_data_ver, drug_data_adj, prot_contacts
    ):
        # protein embedding
        prot_seq_embedding, prot_graph_embedding = self.forward_prot_data(
            prot_data, prot_contacts
        )
        b, s, d = prot_seq_embedding.size()

        prot_embedding = self.crossInteraction(prot_seq_embedding, prot_graph_embedding)

        # compound embedding
        comp_embedding = self.gcn_comp(drug_data_ver, drug_data_adj)

        # compound-protein interaction
        inter_comp_prot = self.sigmoid(
            torch.einsum(
                "bij,bkj->bik",
                self.joint_attn_prot(self.relu(prot_embedding)),
                self.joint_attn_comp(self.relu(comp_embedding)),
            )
        )
        inter_comp_prot_sum = torch.einsum("bij->b", inter_comp_prot)
        inter_comp_prot = torch.einsum(
            "bij,b->bij", inter_comp_prot, 1 / inter_comp_prot_sum
        )

        # compound-protein joint embedding
        cp_embedding = self.tanh(
            torch.einsum("bij,bkj->bikj", prot_embedding, comp_embedding)
        )
        cp_embedding = torch.einsum("bijk,bij->bk", cp_embedding, inter_comp_prot)

        # compound-protein affinity
        affn_comp_prot = cp_embedding[:, None, :]
        affn_comp_prot = self.regressor0(affn_comp_prot)
        affn_comp_prot = affn_comp_prot.view(b, int(64 * self.hidden_dim / 8))
        affn_comp_prot = self.regressor1(affn_comp_prot)

        return inter_comp_prot, affn_comp_prot

    def forward_prot_data(self, prot_data, prot_contacts):
        # if self.use_ESM_embed:
        #     with torch.no_grad():
        #         # seq_prot_data = []
        #         # for prot in prot_data:
        #         #     seq_prot_data.append(("seq", prot))
        #         # batch_labels, batch_strs, batch_tokens = self.batch_converter(
        #         #     seq_prot_data
        #         # )
        #         # batch_tokens = batch_tokens.to(drug_data_adj.device)
        #         b, i, j = prot_data.size()
        #         prot_seq_embedding = esm_encoder(
        #             prot_data.reshape(b, i * j), repr_layers=[6]
        #         )["representations"][6]
        #         # seq_len = prot_seq_embedding.shape[1]
        #         # prot_seq_embedding = prot_seq_embedding[:, 1 : seq_len - 1, :]
        #         prot_seq_embedding = self.linear_esm2hidden(prot_seq_embedding)
        # else:
        aminoAcid_embedding = self.aminoAcid_embedding(prot_data)

        b, i, j, d = aminoAcid_embedding.size()
        prot_seq_embedding = aminoAcid_embedding.reshape(b * i, j, d)
        if self.seq_encoder == "HRNN":
            prot_seq_embedding, _ = self.gru0(prot_seq_embedding)
            prot_seq_embedding = prot_seq_embedding.reshape(b * j, i, d)
            prot_seq_embedding, _ = self.gru1(prot_seq_embedding)
        elif self.seq_encoder == "LSTM":
            prot_seq_embedding, _ = self.lstm0(prot_seq_embedding)
            prot_seq_embedding = prot_seq_embedding.reshape(b * j, i, d)
            prot_seq_embedding, _ = self.lstm1(prot_seq_embedding)
        elif self.seq_encoder == "Bi_LSTM":
            prot_seq_embedding, _ = self.bi_lstm0(prot_seq_embedding)
            prot_seq_embedding = prot_seq_embedding.reshape(b * j, i, d)
            prot_seq_embedding, _ = self.bi_lstm1(prot_seq_embedding)
        elif self.seq_encoder == "Transformer":
            prot_seq_embedding = self.transformer(
                prot_seq_embedding.transpose(0, 1)
            ).transpose(0, 1)

        prot_seq_embedding = prot_seq_embedding.reshape(b, i * j, d)

        if self.modality == "sequence":
            prot_graph_embedding = None
        else:
            # if self.use_ESM_embed:
            #     prot_graph_embedding = prot_seq_embedding
            # else:
            prot_graph_embedding = aminoAcid_embedding.reshape(b, i * j, d)
            prot_graph_embedding = self.gat(prot_graph_embedding, prot_contacts)

        return prot_seq_embedding, prot_graph_embedding

    def prot_data_aug(self, prot_data, prot_contacts):

        b, i, j = prot_data.size()
        prot_data = prot_data.reshape(b, i * j)
        mat_mask = torch.zeros((b, i * j), dtype=torch.float32).to(self.device)
        p_sub = np.random.uniform(self.aug_left, self.aug_right, (b,))
        pro_mat_mask = torch.zeros((b, i * j), dtype=torch.float32).to(self.device)
        # if self.use_ESM_embed:
        #     pro_mat_mask[prot_data != self.esm_alphabet.padding_idx] = 1
        # else:
        pro_mat_mask[prot_data != 0] = 1

        idx_subcentre = np.array(
            [np.random.choice(int(1000 * (1 - p_sub[n])), 1)[0] for n in range(b)]
        )
        idx_sub = np.array(
            [
                [n, m]
                for n in range(b)
                for m in range(
                    int(idx_subcentre[n]), int(idx_subcentre[n] + 1000 * p_sub[n])
                )
            ]
        )

        # if self.use_ESM_embed:
        #     _prot_data = torch.ones(prot_data.size(), dtype=torch.int64).to(device)
        #     _prot_data = _prot_data * self.esm_alphabet.padding_idx
        # else:
        _prot_data = torch.zeros(prot_data.size(), dtype=torch.int64).to(self.device)
        _prot_data[idx_sub[:, 0], idx_sub[:, 1]] = prot_data[
            idx_sub[:, 0], idx_sub[:, 1]
        ]
        _prot_data = _prot_data.reshape(b, i, j)

        mat_mask[idx_sub[:, 0], idx_sub[:, 1]] = 1

        for n in range(b):
            idx_nonsub = torch.nonzero(1 - mat_mask[n, :])[:, 0]
            prot_contacts[n][idx_nonsub] = 0
            prot_contacts[n][:, idx_nonsub] = 0
            prot_contacts[n][list(range(1000)), list(range(1000))] = 1

        return _prot_data, prot_contacts, mat_mask, pro_mat_mask

    def loss_reg(self, inter, fused_matrix, prot_contacts):
        reg_l1 = torch.abs(inter).sum(dim=(1, 2)).mean()

        reg_fused = (
            torch.abs(torch.einsum("bij,ti->bjt", inter, fused_matrix))
            .sum(dim=(1, 2))
            .mean()
        )

        group = torch.einsum("bij,bki->bjk", inter**2, prot_contacts).sum(dim=1)
        group[group == 0] = group[group == 0] + 1e10
        reg_group = (
            (torch.sqrt(group) * torch.sqrt(prot_contacts.sum(dim=2))).sum(dim=1).mean()
        )

        reg_loss = (reg_l1 + reg_fused + reg_group) * 0.001

        return reg_loss

    def loss_inter(self, inter, prot_inter, prot_inter_exist):
        label = torch.einsum("b,bij->bij", prot_inter_exist, prot_inter)
        loss = torch.sqrt(((inter - label) ** 2).sum(dim=(1, 2))).mean()
        return loss * 1000

    def loss_affn(self, affn, label):
        loss = ((affn - label) ** 2).mean()
        return loss

    def loss_classify_interaction(self, pred, label):
        loss = F.binary_cross_entropy_with_logits(input=pred, target=label)
        return loss

    def loss_contras(
        self,
        prot_data,
        prot_contacts,
        prot_full_seq_embedding,
        prot_full_graph_embedding,
    ):

        prot_data_clone = prot_data.detach().clone()
        prot_contacts_clone = prot_contacts.detach().clone()
        prot_data_aug, prot_contacts_aug, mat_mask, pro_mat_mask = self.prot_data_aug(
            prot_data_clone, prot_contacts_clone
        )
        prot_seq_embedding, prot_graph_embedding = self.forward_prot_data(
            prot_data_aug, prot_contacts_aug
        )

        output1 = self.projection_head_seq(
            torch.einsum(
                "bij,bi,b->bj",
                prot_seq_embedding,
                (mat_mask * pro_mat_mask),
                1 / ((mat_mask * pro_mat_mask).sum(dim=1) + 1e-12),
            )
        )
        output2 = self.projection_head_graph(
            torch.einsum(
                "bij,bi,b->bj",
                prot_graph_embedding,
                (mat_mask * pro_mat_mask),
                1 / ((mat_mask * pro_mat_mask).sum(dim=1) + 1e-12),
            )
        )
        output3 = self.projection_head_seq(
            torch.einsum(
                "bij,bi,b->bj",
                prot_full_seq_embedding,
                pro_mat_mask,
                1 / pro_mat_mask.sum(dim=1),
            )
        )
        output4 = self.projection_head_graph(
            torch.einsum(
                "bij,bi,b->bj",
                prot_full_graph_embedding,
                pro_mat_mask,
                1 / pro_mat_mask.sum(dim=1),
            )
        )

        loss = (
            self.com_cl_loss(output1, output2) + self.com_cl_loss(output2, output1)
        ) / 2 + (
            (self.com_cl_loss(output1, output3) + self.com_cl_loss(output3, output1))
            / 2
            + (self.com_cl_loss(output2, output4) + self.com_cl_loss(output4, output2))
            / 2
        ) * self.intra_loss

        return loss

    def com_cl_loss(self, output1, output2):
        norm1, norm2 = output1.norm(dim=1), output2.norm(dim=1)

        mat_norm = torch.einsum("i,j->ij", norm1, norm2)
        mat_sim = torch.exp(
            torch.einsum("ik,jk,ij->ij", output1, output2, 1 / mat_norm) / self.temp
        )

        b, _ = output1.size()
        loss = -torch.log(
            mat_sim[list(range(b)), list(range(b))]
            / (mat_sim.sum(dim=1) - mat_sim[list(range(b)), list(range(b))])
        ).mean()

        return loss


class net_prot_gat(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.linear0 = nn.ModuleList(
            [nn.Linear(param["hidden_dim"], param["hidden_dim"]) for _ in range(7)]
        )
        self.linear1 = nn.ModuleList(
            [nn.Linear(param["hidden_dim"], param["hidden_dim"]) for _ in range(7)]
        )
        self.w_attn = nn.ModuleList(
            [nn.Linear(param["hidden_dim"], param["hidden_dim"]) for _ in range(7)]
        )
        self.linear_final = nn.Linear(param["hidden_dim"], param["hidden_dim"])

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, adj):
        adj[:, list(range(1000)), list(range(1000))] = 1

        for l in range(7):
            x0 = x

            adj_attn = self.sigmoid(torch.einsum("bij,bkj->bik", self.w_attn[l](x), x))
            adj_attn = adj_attn + 1e-5 * torch.eye(1000).to(x.device)
            adj_attn = torch.einsum("bij,bij->bij", adj_attn, adj)
            adj_attn_sum = torch.einsum("bij->bi", adj_attn)
            adj_attn = torch.einsum("bij,bi->bij", adj_attn, 1 / adj_attn_sum)

            x = torch.einsum("bij,bjd->bid", adj_attn, x)
            x = self.relu(self.linear0[l](x))
            x = self.relu(self.linear1[l](x))

            x = (
                x + x0
            )  # 原来使用的是 x+=x0，似乎是一个inplace操作会在反向传播的时候报错

        x = self.linear_final(x)
        return x


class net_prot_gcn(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.linear = nn.ModuleList(
            [nn.Linear(param["hidden_dim"], param["hidden_dim"]) for _ in range(7)]
        )
        self.linear_final = nn.Linear(param["hidden_dim"], param["hidden_dim"])

        self.relu = nn.ReLU()

    def forward(self, x, adj):
        adj[:, list(range(1000)), list(range(1000))] = 1
        degrees = adj.sum(dim=2)
        degree_mat_inv_sqrt = torch.diag_embed(torch.pow(degrees, -0.5))
        adj_norm = torch.einsum(
            "bij,bjk->bik",
            torch.einsum("bij,bjk->bik", degree_mat_inv_sqrt, adj),
            degree_mat_inv_sqrt,
        )

        for l in range(7):
            x0 = x

            x = torch.einsum("bij,bjd->bid", adj_norm, x)
            x = self.relu(self.linear[l](x))

            x = (
                x + x0
            )  # 原来使用的是 x+=x0，似乎是一个inplace操作会在反向传播的时候报错

        x = self.linear_final(x)
        return x


class net_prot_sage(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.linear = nn.ModuleList(
            [nn.Linear(param["hidden_dim"] * 2, param["hidden_dim"]) for _ in range(7)]
        )
        self.linear_final = nn.Linear(param["hidden_dim"], param["hidden_dim"])

        self.relu = nn.ReLU()

    def forward(self, x, adj):
        adj[:, list(range(1000)), list(range(1000))] = 1
        degrees = adj.sum(dim=2)
        degree_mat_inv_sqrt = torch.diag_embed(torch.pow(degrees, -0.5))
        adj_norm = torch.einsum(
            "bij,bjk->bik",
            torch.einsum("bij,bjk->bik", degree_mat_inv_sqrt, adj),
            degree_mat_inv_sqrt,
        )

        for l in range(7):
            x0 = x

            neigh_x = torch.einsum("bij,bjd->bid", adj_norm, x)
            x = torch.cat([neigh_x, x], dim=-1)
            x = self.relu(self.linear[l](x))

            x = (
                x + x0
            )  # 原来使用的是 x+=x0，似乎是一个inplace操作会在反向传播的时候报错

        x = self.linear_final(x)
        return x


class crossInteraction(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.linear = nn.Linear(param["hidden_dim"] * 2, param["hidden_dim"])
        self.modality = param["modality"]

        if self.modality == "seq_str_cross":
            self.crossInteraction0 = nn.Sequential(
                nn.Linear(param["hidden_dim"], param["hidden_dim"]),
                nn.ReLU(),
                nn.Linear(param["hidden_dim"], param["hidden_dim"]),
            )
            self.crossInteraction1 = nn.Sequential(
                nn.Linear(param["hidden_dim"], param["hidden_dim"]),
                nn.ReLU(),
                nn.Linear(param["hidden_dim"], param["hidden_dim"]),
            )
            self.tanh = nn.Tanh()

    def forward(self, x_seq, x_graph):
        if self.modality == "seq_str_linear":
            x = torch.cat((x_seq, x_graph), dim=2)
            x = self.linear(x)
        elif self.modality == "sequence":
            x = x_seq
        elif self.modality == "structure":
            x = x_graph
        elif self.modality == "seq_str_cross":
            CI0 = (
                self.tanh(
                    torch.einsum("bij,bij->bi", self.crossInteraction0(x_graph), x_seq)
                )
                + 1
            )
            CI1 = (
                self.tanh(
                    torch.einsum("bij,bij->bi", self.crossInteraction1(x_seq), x_graph)
                )
                + 1
            )
            x_seq = torch.einsum("bij,bi->bij", x_seq, CI0)
            x_graph = torch.einsum("bij,bi->bij", x_graph, CI1)

            x = torch.cat((x_seq, x_graph), dim=2)
            x = self.linear(x)

        return x


class net_comp_gcn(nn.Module):
    def __init__(self, param):
        super().__init__()
        self.linear = nn.ModuleList(
            [
                nn.Linear(43, param["hidden_dim"]),
                nn.Linear(param["hidden_dim"], param["hidden_dim"]),
                nn.Linear(param["hidden_dim"], param["hidden_dim"]),
            ]
        )
        self.linear_final = nn.Linear(param["hidden_dim"], param["hidden_dim"])
        self.relu = nn.ReLU()

    def forward(self, x, adj):
        for l in range(3):
            x = self.linear[l](x)
            x = torch.einsum("bij,bjd->bid", adj, x)
            x = self.relu(x)
        x = self.linear_final(x)

        return x
