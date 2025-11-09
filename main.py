# -*- coding:utf-8 -*-

'''
 - 文件：main.py
 - 说明：该文件是程序的主程序文件。
'''

import data_loader
import torch
import model_transd
import json
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch import optim
import matplotlib.pyplot as plt
import config


entity, relation, triplets, entity_entities = data_loader.load_data(config.entity_dictionary_file_path, config.relation_dictionary_file_path, config.triplet_file_path, config.relation_entity_to_entities_file_path)
golden_triplets, negative_triplets = data_loader.Data(entity, triplets, entity_entities).data()

dataset = torch.utils.data.TensorDataset(torch.IntTensor(golden_triplets), torch.IntTensor(negative_triplets))
dataiter = DataLoader(dataset, batch_size=128, drop_last=True)
sample = next(iter(dataiter))
print('The lenth of the dataset', len(dataset))
print("This is golden triples", sample[0])
print("This is negative triples", sample[1])

learning_rate = 1e-3
epochs = 10
model = model_transd.TransD(len(entity), len(relation))
optimizer = optim.Adam(model.parameters(), lr=learning_rate)
emdeds = model.ent_embeddings


def train(model, dataiter):
    lost_list = []

    for epoch in range(epochs):
        epoch_loss = 0
        for X in tqdm(dataiter):
            loss = model.forward(X[0], X[1])

            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()

            epoch_loss = epoch_loss + (torch.sum(loss)).item()

        print("Epoch {}, average loss:{}".format(epoch, epoch_loss / len(dataset)))
        lost_list.append(epoch_loss / len(dataset))

        plt.plot(lost_list)
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.savefig(config.result_average_loss_figure_file_path)
        with open(config.result_average_loss_file_path, 'w', encoding='utf-8') as file:
            for loss in lost_list:
                file.write(str(loss)+'\n')


train(model, dataiter)

sequence = torch.arange(len(entity))
output = emdeds(torch.LongTensor(sequence))

list_ = output.detach().numpy().tolist()

num = range(len(entity))
dic = dict(zip(num, list_))

json_file = json.dumps(dic, indent=4, ensure_ascii=False)
with open(config.result_entity_embeddings_file_path, 'w', encoding='utf-8') as w:
    tqdm(w.write(json_file), desc='WRITING', ncols=80)
    # 文件中的保存的是实体的嵌入向量，每一行的数字代表了一个实体的嵌入向量中的分量值。