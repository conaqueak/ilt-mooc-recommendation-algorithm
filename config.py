'''
 - 文件：config.py
 - 说明：该文件主要用于集中存放常用且固定的参数，例如需要读取的文件路径或需要保存的文件路径。
'''

dataset_relation_user_to_course_file_path = r'./dataset/relation_user-course.json'
dataset_relation_teacher_to_course_file_path = r'./dataset/relation_teacher-course.json'
dataset_relation_school_to_course_file_path = r'./dataset/relation_school-course.json'
dataset_relation_school_to_teacher_file_path = r'./dataset/relation_school-teacher.json'
dataset_relation_course_to_concept_file_path = r'./dataset/relation_course-concept.json'
dataset_relation_user_to_video_file_path = r'./dataset/relation_user-video.json'
dataset_relation_course_to_video_file_path = r'./dataset/relation_course-video.json'
dataset_relation_video_to_concept_file_path = r'./dataset/relation_video-concept.json'

entity_dictionary_file_path = r'./preprocessed/triplets/generated_entity_dictionary.json'
relation_dictionary_file_path = r'./preprocessed/triplets/generated_relation_dictionary.json'
triplet_file_path = r'./preprocessed/triplets/generated_triplets.txt'
relation_entity_to_entities_file_path = r'./preprocessed/relations/generated_relation_entity-entities.json'
relation_user_to_courses_file_path = r'./preprocessed/relations/generated_relation_user-courses.json'

result_average_loss_file_path = r'./result/generated_loss.txt'
result_average_loss_figure_file_path = r'./result/generated_loss.png'
result_entity_embeddings_file_path = r'./result/generated_entity_embeddings.json'