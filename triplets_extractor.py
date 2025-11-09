# -*- coding:utf-8 -*-

'''
 - 文件：triplets_extractor.py
 - 说明：该文件主要实现从原始数据集中提取并生成训练所需的三元组数据，即对经筛选后的数据进行整理并格式化。
'''

# 导入库
import json
import tqdm
from collections import Counter
import config


class Extractor:
    def __init__(self):
        super(Extractor, self).__init__()

        # 初始化集合
        self.user = set()
        self.course = set()
        self.teacher = set()
        self.school = set()
        self.video = set()
        self.concept = set()

        # 初始化用于储存三元组的列表
        self.triplets = []

        # 初始化用于记录各种类型实体数量的计数器
        self.user_counter = []
        self.concept_counter = []
        self.video_counter = []

    # 抽取实体方法
    def extract_entity(self):
        print('-------------user-course.json----------------')
        with open(config.dataset_relation_user_to_course_file_path, 'r', encoding='utf-8') as u_c:
            for line in tqdm.tqdm(u_c.readlines(), desc='user-course', ncols=80):
                line = line.split()
                self.user.add(line[0].strip())
                self.course.add(line[1].strip())

                self.user_counter.append(line[0].strip())

        print('-------------teacher-course.json---------------------')
        with open(config.dataset_relation_teacher_to_course_file_path, 'r', encoding='utf-8') as t_c:
            for line in tqdm.tqdm(t_c.readlines(), desc='teacher-course', ncols=80):
                line = line.split()
                self.teacher.add(line[0].strip())
                self.course.add(line[1].strip())

        print('-------------school-course.json---------------------')
        with open(config.dataset_relation_school_to_course_file_path, 'r', encoding='utf-8') as s_c:
            for line in tqdm.tqdm(s_c.readlines(), desc='school-course', ncols=80):
                line = line.split()
                self.school.add(line[0].strip())
                self.course.add(line[1].strip())

        print('-------------school-teacher.json----------------------')
        with open(config.dataset_relation_school_to_teacher_file_path, 'r', encoding='utf-8') as s_t:
            for line in tqdm.tqdm(s_t.readlines(), desc='school-teacher', ncols=80):
                line = line.split()
                self.school.add(line[0].strip())
                self.teacher.add(line[1].strip())

        print('-------------course-concept.json--------------------')
        with open(config.dataset_relation_course_to_concept_file_path, 'r', encoding='utf-8') as c_c:
            for line in tqdm.tqdm(c_c.readlines(), desc='course-concept', ncols=80):
                line = line.split()
                self.course.add(line[0].strip())
                self.concept.add(line[1].strip())

                self.concept_counter.append(line[1].strip())

        print('-------------user-video.json ----------------')
        with open(config.dataset_relation_user_to_video_file_path, 'r', encoding='utf-8') as u_v:
            for line in tqdm.tqdm(u_v.readlines(), desc='user-video', ncols=80):
                line = line.split()
                self.user.add(line[0].strip())
                self.video.add(line[1].strip())

                self.video_counter.append(line[1].strip())

        print('-------------course-video.json--------------------')
        with open(config.dataset_relation_course_to_video_file_path, 'r', encoding='utf-8') as c_v:
            for line in tqdm.tqdm(c_v.readlines(), desc='course-video', ncols=80):
                line = line.split()
                self.course.add(line[0].strip())
                self.video.add(line[1].strip())

        print('-------------video-concept.json--------------------')
        with open(config.dataset_relation_video_to_concept_file_path, 'r', encoding='utf-8') as v_k:
            for line in tqdm.tqdm(v_k.readlines(), desc='video-concept', ncols=80):
                line = line.split()
                self.video.add(line[0].strip())
                self.concept.add(line[1].strip())

                self.concept_counter.append(line[1].strip())

        user_statistic = Counter(self.user_counter)
        user_data = sorted(user_statistic.items(), key=lambda x: x[1], reverse=True)[:2000]
        user = [x[0] for x in user_data]

        video_statistic = Counter(self.video_counter)
        video_data = sorted(video_statistic.items(), key=lambda y: y[1], reverse=True)[:5000]
        video = [y[0] for y in video_data]

        concept_statistic = Counter(self.concept_counter)
        concept_data = sorted(concept_statistic.items(), key=lambda z: z[1], reverse=True)[:5000]
        concept = [z[0] for z in concept_data]

        print('user number: {}'.format(len(user)))
        print('video number: {}'.format(len(video)))
        print('concept number: {}'.format(len(concept)))
        print('course number: {}'.format(len(self.course)))
        print('school number: {}'.format(len(self.school)))
        print('teacher number: {}'.format(len(self.teacher)))

        print('-------------create entity dictionary-------------------')
        keys = user + list(self.course) + list(self.school) + list(self.teacher) + video + concept
        entity_dict = dict(zip(keys, range(len(keys))))

        json_file = json.dumps(entity_dict, indent=4, ensure_ascii=False)
        with open(config.entity_dictionary_file_path, 'w', encoding='utf-8') as w:
            tqdm.tqdm(w.write(json_file))
        print('-------------finish entity dictionary-----------------')

        return entity_dict

    def extract_relation(self):
        print('-------------create relation dictionary-------------------')
        relations = ['enroll', 'refer', 'offer', 'teach', 'in', 'contain', 'watch']
        keys = relations
        relation_dict = dict(zip(keys, range(len(keys))))

        json_file = json.dumps(relation_dict, indent=4, ensure_ascii=False)
        with open(config.relation_dictionary_file_path, 'w', encoding='utf-8') as w:
            tqdm.tqdm(w.write(json_file))
        print('-------------finish relation dictionary-----------------')

        return relation_dict

    def create_triplets(self, entity_dict, relation_dict):
        print('-------------user-course.json----------------')
        zero = []
        with open(config.dataset_relation_user_to_course_file_path, 'r', encoding='utf-8') as u_c:
            for line in tqdm.tqdm(u_c.readlines(), desc='user-course', ncols=80):
                line = line.split()
                if line[0] in entity_dict.keys():
                    zero.append(entity_dict[line[0]])
                    zero.append(relation_dict['enroll'])
                    zero.append(entity_dict[line[1]])
                    self.triplets.append(zero)
                    zero = []

        print('-------------teacher-course.json---------------------')
        one = []
        with open(config.dataset_relation_teacher_to_course_file_path, 'r', encoding='utf-8') as t_c:
            for line in tqdm.tqdm(t_c.readlines(), desc='teacher-course', ncols=80):
                line = line.split()
                one.append(entity_dict[line[0]])
                one.append(relation_dict['teach'])
                one.append(entity_dict[line[1]])
                self.triplets.append(one)
                one = []

        print('-------------school-course.json---------------------')
        two = []
        with open(config.dataset_relation_school_to_course_file_path, 'r', encoding='utf-8') as s_c:
            for line in tqdm.tqdm(s_c.readlines(), desc='school-course', ncols=80):
                line = line.split()
                two.append(entity_dict[line[0]])
                two.append(relation_dict['offer'])
                two.append(entity_dict[line[1]])
                self.triplets.append(two)
                two = []

        print('-------------school-teacher.json----------------------')
        three = []
        with open(config.dataset_relation_school_to_teacher_file_path, 'r', encoding='utf-8') as s_t:
            for line in tqdm.tqdm(s_t.readlines(), desc='school-teacher', ncols=80):
                line = line.split()
                three.append(entity_dict[line[1]])
                three.append(relation_dict['in'])
                three.append(entity_dict[line[0]])
                self.triplets.append(three)
                three = []

        print('-------------course-concept.json--------------------')
        four = []
        with open(config.dataset_relation_course_to_concept_file_path, 'r', encoding='utf-8') as c_c:
            for line in tqdm.tqdm(c_c.readlines(), desc='course-concept', ncols=80):
                line = line.split()
                if line[1] in entity_dict.keys():
                    four.append(entity_dict[line[0]])
                    four.append(relation_dict['refer'])
                    four.append(entity_dict[line[1]])
                    self.triplets.append(four)
                    four = []

        print('-------------user-video.json ----------------')
        five = []
        with open(config.dataset_relation_user_to_video_file_path, 'r', encoding='utf-8') as u_v:
            for line in tqdm.tqdm(u_v.readlines(), desc='user-video', ncols=80):
                line = line.split()
                if line[0] in entity_dict.keys() and line[1] in entity_dict.keys():
                    five.append(entity_dict[line[0]])
                    five.append(relation_dict['watch'])
                    five.append(entity_dict[line[1]])
                    self.triplets.append(five)
                    five = []

        print('-------------course-video.json--------------------')
        six = []
        with open(config.dataset_relation_course_to_video_file_path, 'r', encoding='utf-8') as c_v:
            for line in tqdm.tqdm(c_v.readlines(), desc='course-video', ncols=80):
                line = line.split()
                if line[1] in entity_dict.keys():
                    six.append(entity_dict[line[0]])
                    six.append(relation_dict['contain'])
                    six.append(entity_dict[line[1]])
                    self.triplets.append(six)
                    six = []

        print('-------------video-concept.json--------------------')
        seven = []
        with open(config.dataset_relation_video_to_concept_file_path, 'r', encoding='utf-8') as v_k:
            for line in tqdm.tqdm(v_k.readlines(), desc='video-concept', ncols=80):
                line = line.split()
                if line[0] in entity_dict.keys() and line[1] in entity_dict.keys():
                    seven.append(entity_dict[line[0]])
                    seven.append(relation_dict['refer'])
                    seven.append(entity_dict[line[1]])
                    self.triplets.append(seven)
                    seven = []

        t = ''
        with open(config.triplet_file_path, 'w', encoding='utf-8') as w2:
            for items in self.triplets:
                for i in range(len(self.triplets[0])):
                    t = t + str(items[i]) + ' '
                w2.write(t.strip(' '))
                w2.write('\n')
                t = ''


if __name__ == '__main__':
    entity_dictionary = Extractor().extract_entity()
    relation_dictionary = Extractor().extract_relation()
    triplets = Extractor().create_triplets(entity_dictionary, relation_dictionary)