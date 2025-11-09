# -*- coding:utf-8 -*-

'''
 - 文件：relations_extractor.py
 - 说明：该文件主要实现从经过预处理的三元组数据中提取信息，并将这些信息保存为JSON格式的功能。即从一种特定格式的输入数据，提取用户与课程（或其他实体）之间的关系，并将这些关系存储在两个不同的JSON文件中。
'''

import json
from collections import defaultdict
from tqdm import tqdm
import config


# 由于标准JSON格式不直接支持set类型的数据，因此重写json.JSONEncoder.default方法，以便正确处理set类型的数据，这里将set转换为list。
class SetEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, set):
            return list(obj)
        return json.JSONEncoder.default(self, obj)


def extract_relation_from_triplet(triplets_path, entity_items_path, user_courses_path):
    entity_entities = defaultdict(set)
    user_courses = defaultdict(set)

    with open(triplets_path, 'r') as r:
        for line in tqdm(r.readlines()):
            u, _, i = line.split(" ")
            u = int(u)
            i = int(i)
            entity_entities[u].add(i)
            if (u < 2000) and (2000 <= i <= 2705):
                user_courses[u].add(i)

    json_file_1 = json.dumps(entity_entities, indent=4, ensure_ascii=False, cls=SetEncoder)
    with open(entity_items_path, 'w', encoding='utf-8') as w:
        tqdm(w.write(json_file_1), desc='WRITING', ncols=80)

    json_file_2 = json.dumps(user_courses, indent=4, ensure_ascii=False, cls=SetEncoder)
    with open(user_courses_path, 'w', encoding='utf-8') as w:
        tqdm(w.write(json_file_2), desc='WRITING', ncols=80)


if __name__ == '__main__':
    extract_relation_from_triplet(config.triplet_file_path,
                                  config.relation_entity_to_entities_file_path,
                                  config.relation_user_to_courses_file_path)