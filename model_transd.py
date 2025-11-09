# -*- coding:utf-8 -*-

'''
 - 文件：model_transd.py
 - 说明：该文件的功能是基于PyTorch的TransD模型的实现，其中TransD是知识图谱中用于链接预测（link prediction）的模型之一。
'''

import torch
import torch.nn as nn
import torch.nn.functional as f


class TransD(nn.Module):
    # 常规的初始化方法，同时定义一些所需的参数。
    def __init__(self, entity_num, relation_num, entity_dim=128, relation_dim=128, margin=1, batch_size=128):
        super(TransD, self).__init__()
        self.ent_num = entity_num  # 实体数量
        self.rel_num = relation_num  # 关系数量
        self.ent_dim = entity_dim  # 实体维度
        self.rel_dim = relation_dim  # 关系维度
        self.margin = margin
        self.batch_size = batch_size

        # 此处并非创建 ent_num 的嵌入，而是创建容器来承载 ent_num 的嵌入。
        self.ent_embeddings = nn.Embedding(self.ent_num, self.ent_dim)
        self.rel_embeddings = nn.Embedding(self.rel_num, self.rel_dim)
        self.ent_projections = nn.Embedding(self.ent_num, self.ent_dim)
        self.rel_projections = nn.Embedding(self.rel_num, self.rel_dim)

        nn.init.xavier_normal_(self.ent_embeddings.weight.data)
        nn.init.xavier_normal_(self.rel_embeddings.weight.data)
        nn.init.xavier_normal_(self.ent_projections.weight.data)
        nn.init.xavier_normal_(self.rel_projections.weight.data)

    # 该方法用于计算实体和关系的嵌入向量。根据输入的实体和关系的索引，从嵌入层中获取对应的向量，并进行投影操作。
    def embedding(self, _h, _r, _t):
        h = self.ent_embeddings(_h)
        r = self.rel_embeddings(_r)
        t = self.ent_embeddings(_t)

        h_p = self.ent_projections(_h)
        r_p = self.rel_projections(_r)
        t_p = self.ent_projections(_t)

        # 构建映射矩阵
        r_p = r_p.reshape(self.batch_size, self.rel_dim, 1)
        h_p = h_p.reshape(self.batch_size, 1, self.ent_dim)
        t_p = t_p.reshape(self.batch_size, 1, self.ent_dim)

        # 构建 I^m*n
        eye = torch.eye(self.rel_dim, self.ent_dim)

        # pytorch 所提供的张量乘法
        M_rh = torch.bmm(r_p, h_p) + eye.repeat(self.batch_size, 1, 1)
        M_rt = torch.bmm(r_p, t_p) + eye.repeat(self.batch_size, 1, 1)

        # print("matrix shape", M_rh.shape)

        # print("recontructed ent", (h.reshape(self.batch_size, self.ent_dim, 1)).shape)

        # 将实体投影到超平面，矢量投影。
        h = h.reshape(self.batch_size, self.ent_dim, 1)
        t = t.reshape(self.batch_size, self.ent_dim, 1)
        h_ = torch.bmm(M_rh, h)
        t_ = torch.bmm(M_rt, t)

        h_ = torch.squeeze(h_)
        t_ = torch.squeeze(t_)
        r = torch.squeeze(r)

        # h_ = f.normalize(h_, p=2, dim=1)
        # r = f.normalize(r, p=2, dim=1)
        # t_ = f.normalize(t_, p=2, dim=1)
        return h_, r, t_

    # 该方法用于计算得分，在知识图谱中，正确的三元组应当得分高于错误的三元组。这个方法计算了一个得分，用来衡量输入三元组的合理性。
    def score(self, h_, r, t_):
        h_ = f.normalize(h_, p=2, dim=1)
        r = f.normalize(r, p=2, dim=1)
        t_ = f.normalize(t_, p=2, dim=1)

        score = h_ + r - t_

        return torch.norm(score, p=2, dim=1).flatten()

    # 该方法用于计算损失，通过合页损失函数（hinge loss）来衡量正确的三元组与错误的三元组之间的距离。
    def hinge_loss(self, positive_loss, negative_loss):
        loss = positive_loss - negative_loss + self.margin
        return torch.maximum(loss, torch.tensor(0))

    # 该方法是一个前向传播的方法，接受两个批次的三元组作为输入，分别是正样本批次（golden_triple_batch）和负样本批次（negative_tripe_batch），它会计算出两个批次的损失，并返回总的损失。
    def forward(self, X, Y):
        # X = golden_triple_batch, Y = negative_tripe_batch
        h = X[:, 0]
        r = X[:, 1]
        t = X[:, 2]

        h_0 = Y[:, 0]
        r_0 = Y[:, 1]
        t_0 = Y[:, 2]

        p_h_, p_r, p_t_ = self.embedding(h, r, t)
        n_h_, n_r, n_t_ = self.embedding(h_0, r_0, t_0)

        p_loss = self.score(p_h_, p_r, p_t_)
        n_loss = self.score(n_h_, n_r, n_t_)

        total_loss = self.hinge_loss(p_loss, n_loss)

        return total_loss