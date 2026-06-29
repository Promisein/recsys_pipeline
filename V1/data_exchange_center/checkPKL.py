import pickle

imp = pickle.load(open("offline/common/imp_term.pkl", "rb"))
user = pickle.load(open("offline_to_online/recall/user_term.pkl", "rb"))
item = pickle.load(open("offline_to_online/recall/item_term.pkl", "rb"))

print(list(imp.items())[:3])
print(list(user.items())[:3])
print(list(item.items())[:3])

# user_term.pkl
# 外层字典
# Key：userid（用户 ID）
# Value：内层字典 {类型编码: [总次数, 标签累加和]}
#       内层字典说明：
#           Key：电影类型编码（来自 GENRES_MAPPING，如 1 = 动作、5 = 喜剧）
#           Value 是长度为 2 的列表：
#               第 1 位：count → 该类型在用户最近行为中出现总次数
#               第 2 位：sum_label → 该类型所有行为的 label 累加和（label=1 喜欢 / 0 不喜欢）



# item_term.pkl
# 外层字典
# Key：itemid（电影 ID）
# Value：set 集合，存放该电影对应的所有类型编码



