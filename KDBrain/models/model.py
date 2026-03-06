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
        nn.init.xavier_uniform_(self.conv1xd.weight)
        nn.init.xavier_uniform_(self.convdx1.weight)

    def forward(self, A):
        A = A.view(-1, self.in_channel, self.d, self.d)
        a = self.conv1xd(A)
        b = self.convdx1(A)
        return torch.cat([a]*self.d, 2)+torch.cat([b] * self.d, 3)

class EdgeEncoder(nn.Module):
    def __init__(self, out_dim, A_dim):
        super().__init__()
        self.e2e = nn.Sequential(
            E2E(1, 8, A_dim), 
            nn.LeakyReLU(0.33), 
            E2E(8, 48, A_dim), 
            nn.LeakyReLU(0.33), 
            nn.BatchNorm2d(48)
        )
        self.e2n = nn.Sequential(
            nn.Conv2d(48, out_dim, kernel_size = (1, A_dim)),
            nn.LeakyReLU(0.33), 
            nn.BatchNorm2d(out_dim)
        )

    def forward(self, adj):
        out = self.e2n(self.e2e(adj))
        out = out.squeeze(-1).permute(0, 2, 1)
        return F.dropout(out, p = 0.33, training = self.training)

class ECN_enc(nn.Module):

    def __init__(self, nfeat, nhid, node_num, dropout, hiddim):
        super().__init__()

        self.gcnout = 32
        self.ec = EdgeEncoder(self.gcnout, node_num)
        self.GraphEmbDim = 64

        self.GraphN2G = nn.Sequential(
            nn.Conv2d(self.gcnout, self.GraphEmbDim, kernel_size = (nfeat, 1)),
            nn.LeakyReLU(0.33), 
        )

        self.dropout = 0.5
        self.gcbn = nn.BatchNorm1d(node_num)

    def forward(self, adj):

        x = self.gcbn(F.relu(self.ec(adj)))
        x = F.dropout(x, self.dropout, training = self.training)

        new_emb = self.GraphN2G(
            x.permute(0, 2, 1).unsqueeze(-1)
        ).squeeze()

        return new_emb

class Attention_AggregateLayer(nn.Module):

    def __init__(self, curr_k, in_shape, out_shape, net_schema):

        super().__init__()

        self.curr_k = curr_k
        self.net_schema = net_schema
        self.type_att_size = 4*out_shape

        self.w_query = nn.Parameter(torch.FloatTensor(out_shape, self.type_att_size))
        self.w_keys = nn.Parameter(torch.FloatTensor(out_shape, self.type_att_size))
        self.w_att = nn.Parameter(torch.FloatTensor(out_shape, out_shape))

        nn.init.xavier_uniform_(self.w_query)
        nn.init.xavier_uniform_(self.w_keys)
        nn.init.xavier_uniform_(self.w_att)

        self.text_projector = nn.Linear(768,  out_shape)
        self.text_gate = nn.Parameter(torch.tensor(0.5))

    def forward(self,  x_dict,  k,  text_embs_dict):

        self_ft = x_dict[self.curr_k]
        self_ft = self_ft.unsqueeze(0) if self_ft.dim() == 1 else self_ft

        curr_text = text_embs_dict[self.curr_k]
        if self_ft.shape[0] > 1:
            curr_text = curr_text.expand(self_ft.shape[0], -1)

        text_proj = torch.tanh(self.text_projector(curr_text))
        guided_query = self_ft+self.text_gate * text_proj

        nb = [self_ft]

        for kk in self.net_schema:
            if kk != self.curr_k:
                nb_ft = x_dict[kk]
                nb_ft = nb_ft.unsqueeze(0) if nb_ft.dim() == 1 else nb_ft
                nb.append(nb_ft)

        att_query = torch.mm(guided_query.double(),  self.w_query.double()).repeat(len(nb),  1)
        att_keys = torch.mm(torch.cat(nb,  0).float(),  self.w_keys)

        att_input = torch.mm(att_keys.double(),  att_query.T.double())/math.sqrt(att_query.shape[1])
        att_input = att_input.mean(dim = 1)

        e = F.elu(att_input)

        split = [n.shape[0] for n in nb]
        e_t = torch.split(e,  split)

        score = [torch.sum(c) for c in e_t]
        score = torch.stack(score).to(e.device)

        att_score = F.softmax(score,  dim = 0)

        attention = F.softmax(e.view(len(nb),  -1).transpose(0,  1),  dim = 1)

        agg = torch.cat([n.unsqueeze(1) for n in nb],  1).mul(attention.unsqueeze(-1)).sum(1)

        output = torch.mm(agg,  self.w_att.double())

        return output,  att_score

class AggregateLayer(nn.Module):

    def __init__(self,  net_schema,  in_shape,  out_shape):
        super().__init__()

        self.att = nn.ModuleDict()

        for k in net_schema:
            self.att[k] = Attention_AggregateLayer(k,  in_shape,  out_shape, net_schema)

    def forward(self, x_dict, text_embs):

        ret = {}
        scores = {}

        for k in self.att.keys():
            out, sc = self.att[k](x_dict, k, text_embs)
            ret[k] = out
            scores[k] = (sc, self.att[k].net_schema)

        return ret, scores

class Individual_subN(nn.Module):

    def __init__(self, n1, n2, n3, nhid, dropout, hiddim, text_embs):

        super().__init__()

        self.emb1 = ECN_enc(n1, nhid, n1, dropout, hiddim)
        self.emb2 = ECN_enc(n2, nhid, n2, dropout, hiddim)
        self.emb3 = ECN_enc(n3, nhid, n3, dropout, hiddim)

        self.nets = ['1', '2', '3']
        self.text_embs = text_embs

        self.agg1 = AggregateLayer(self.nets, 64, 64)
        self.agg2 = AggregateLayer(self.nets, 64, 64)
        self.agg3 = AggregateLayer(self.nets, 64, 64)

        self.embT = nn.Sequential(
            nn.Linear(64*3, hiddim), 
            nn.Dropout(dropout), 
            nn.LeakyReLU(0.33)
        )

        self.cla = nn.Linear(hiddim, 2)
        self.bn = nn.BatchNorm1d(hiddim)

    def forward(self, a1, a2, a3):

        node = {
            '1':self.emb1(a1), 
            '2':self.emb2(a2), 
            '3':self.emb3(a3)
        }

        x, att = self.agg1(node, self.text_embs)
        x, att = self.agg2(x, self.text_embs)
        x, att = self.agg3(x, self.text_embs)

        emb = torch.cat([x[k] for k in x], 1)
        emb = torch.tanh(emb).float()

        if emb.shape[0] == 1:
            out = self.cla(self.embT(emb))
        else:
            out = self.cla(self.bn(self.embT(emb)))

        return out, att
