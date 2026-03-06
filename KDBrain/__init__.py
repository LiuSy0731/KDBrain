
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class E2E(nn.Module):
    def __init__(self, in_channel, out_channel, A_dim):
        super().__init__()
        self.d = A_dim
        self.in_channel = in_channel
        self.conv1xd = nn.Conv2d(in_channel, out_channel, (self.d, 1))
        self.convdx1 = nn.Conv2d(in_channel, out_channel, (1, self.d))
        torch.nn.init.xavier_uniform_(self.conv1xd.weight)
        torch.nn.init.xavier_uniform_(self.convdx1.weight)

    def forward(self, A):
        A = A.view(-1, self.in_channel, self.d, self.d)
        a = self.conv1xd(A)
        b = self.convdx1(A)
        return torch.cat([a] * self.d, 2) + torch.cat([b] * self.d, 3)


class EdgeEncoder(nn.Module):
    def __init__(self, out_dim, A_dim):
        super().__init__()
        self.e2e = nn.Sequential(
            E2E(in_channel=1, out_channel=8, A_dim=A_dim),
            nn.LeakyReLU(0.33),
            E2E(in_channel=8, out_channel=48, A_dim=A_dim),
            nn.LeakyReLU(0.33),
            nn.BatchNorm2d(48)
        )
        self.e2n = nn.Sequential(
            nn.Conv2d(in_channels=48, out_channels=out_dim, kernel_size=(1, A_dim)),
            nn.LeakyReLU(0.33),
            nn.BatchNorm2d(out_dim)
        )

    def forward(self, adj):
        out = self.e2n(self.e2e(adj))
        out = out.squeeze(-1).permute(0, 2, 1)
        return F.dropout(out, p=0.33, training=self.training)


class ECN_enc(nn.Module):
    def __init__(self, nfeat, nhid, node_num, dropout, hiddim):
        super().__init__()
        self.gcnout = 32
        self.ec = EdgeEncoder(self.gcnout, node_num)
        self.GraphEmbDim = 64

        self.GraphN2G = nn.Sequential(
            nn.Conv2d(in_channels=self.gcnout, out_channels=self.GraphEmbDim, kernel_size=(nfeat, 1)),
            nn.LeakyReLU(0.33),
        )

        self.dropout = 0.5
        self.gcbn = nn.BatchNorm1d(node_num)

    def forward(self, adj):
        x = self.gcbn(F.relu(self.ec(adj)))
        x = F.dropout(x, self.dropout, training=self.training)
        new_emb = self.GraphN2G(x.permute(0, 2, 1).unsqueeze(-1)).squeeze()
        return new_emb


class Attention_AggregateLayer(nn.Module):
    def __init__(self, curr_k, in_layer_shape, out_shape, net_schema):
        super().__init__()
        self.curr_k = curr_k
        self.net_schema = net_schema

        self.type_att_size = 4 * out_shape

        self.w_query = nn.Parameter(torch.FloatTensor(out_shape, self.type_att_size))
        self.w_keys = nn.Parameter(torch.FloatTensor(out_shape, self.type_att_size))
        self.w_att = nn.Parameter(torch.FloatTensor(out_shape, out_shape))

        nn.init.xavier_uniform_(self.w_query.data, gain=1.414)
        nn.init.xavier_uniform_(self.w_keys.data, gain=1.414)
        nn.init.xavier_uniform_(self.w_att.data, gain=1.414)

        self.text_projector = nn.Linear(768, out_shape)
        self.text_gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, x_dict, k, text_embs_dict):

        self_ft = x_dict[self.curr_k]
        self_ft = self_ft.unsqueeze(0) if self_ft.dim() == 1 else self_ft

        curr_text_emb = text_embs_dict[self.curr_k]
        if self_ft.shape[0] > 1:
            curr_text_emb = curr_text_emb.expand(self_ft.shape[0], -1)

        text_ft_proj = torch.tanh(self.text_projector(curr_text_emb))
        guided_query_ft = self_ft + self.text_gate * text_ft_proj

        nb_ft_list = [self_ft]

        for k in self.net_schema:
            if k != self.curr_k:
                nb_ft = x_dict[k]
                nb_ft = nb_ft.unsqueeze(0) if nb_ft.dim() == 1 else nb_ft
                nb_ft_list.append(nb_ft)

        att_query = torch.mm(guided_query_ft.double(), self.w_query.double()).repeat(len(nb_ft_list), 1)
        att_keys = torch.mm(torch.cat(nb_ft_list, 0).float(), self.w_keys)

        att_input = torch.mm(att_keys.double(), att_query.T.double()) / math.sqrt(att_query.shape[1])
        att_input = att_input.mean(dim=1)

        e = F.elu(att_input)

        k_split = [nb_ft_list[i].shape[0] for i in range(len(nb_ft_list))]
        e_t = torch.split(e, k_split)

        score = [torch.sum(chunk) for chunk in e_t]
        score = torch.stack(score).to(e.device)

        att_score = F.softmax(score, dim=0)

        attention = F.softmax(e.view(len(nb_ft_list), -1).transpose(0, 1), dim=1)

        agg_nb_ft = torch.cat([nb.unsqueeze(1) for nb in nb_ft_list], 1).mul(
            attention.unsqueeze(-1)
        ).sum(1)

        output = torch.mm(agg_nb_ft, self.w_att.double())

        return output, att_score


class AggregateLayer(nn.Module):
    def __init__(self, net_schema, in_layer_shape, out_layer_shape):
        super().__init__()

        self.att_agg = nn.ModuleDict()

        for k in net_schema:
            self.att_agg[k] = Attention_AggregateLayer(
                k,
                in_layer_shape,
                out_layer_shape,
                net_schema
            )

    def forward(self, x_dict, text_embs_dict):

        ret_x_dict = {}
        layer_att_scores = {}

        for k in self.att_agg.keys():
            out, att_score = self.att_agg[k](x_dict, k, text_embs_dict)
            ret_x_dict[k] = out
            layer_att_scores[k] = (att_score, self.att_agg[k].net_schema)

        return ret_x_dict, layer_att_scores


class Individual_subN(nn.Module):
    def __init__(self, node_num_1, node_num_2, node_num_3, nhid, dropout, hiddim, text_embs_dict):
        super().__init__()

        self.emb1 = ECN_enc(node_num_1, nhid, node_num_1, dropout, hiddim)
        self.emb2 = ECN_enc(node_num_2, nhid, node_num_2, dropout, hiddim)
        self.emb3 = ECN_enc(node_num_3, nhid, node_num_3, dropout, hiddim)

        self.netschema = ['1', '2', '3']
        self.text_embs_dict = text_embs_dict

        self.agg1 = AggregateLayer(self.netschema, 64, 64)
        self.agg2 = AggregateLayer(self.netschema, 64, 64)
        self.agg3 = AggregateLayer(self.netschema, 64, 64)

        self.embT = nn.Sequential(
            nn.Linear(64 * 3, hiddim, bias=True),
            nn.Dropout(dropout),
            nn.LeakyReLU(0.33)
        )

        self.cla = nn.Sequential(
            nn.Linear(hiddim, 2, bias=True)
        )

        self.bn = nn.BatchNorm1d(hiddim)

        self._init_weights(self.embT)
        self._init_weights(self.cla)

    def _init_weights(self, layers):
        for layer in layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, adj1, adj2, adj3):

        node_list = {
            '1': self.emb1(adj1),
            '2': self.emb2(adj2),
            '3': self.emb3(adj3)
        }

        x_dict, att_scores = self.agg1(node_list, self.text_embs_dict)
        x_dict, att_scores = self.agg2(x_dict, self.text_embs_dict)
        x_dict, att_scores = self.agg3(x_dict, self.text_embs_dict)

        x_emb = torch.cat([x_dict[k] for k in x_dict], 1)

        emb_final = torch.tanh(x_emb).float()

        if emb_final.shape[0] == 1:
            cla_v = self.cla(self.embT(emb_final))
        else:
            cla_v = self.cla(self.bn(self.embT(emb_final)))

        return cla_v, att_scores
