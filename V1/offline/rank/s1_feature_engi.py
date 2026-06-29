import sys
import os

# 将项目根目录加入 sys.path，保证从 offline/rank 目录直接运行脚本时，
# 也能正确导入 data_exchange_center 里的常量和路径配置。
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pickle
import pandas as pd
from data_exchange_center.constants import *
from data_exchange_center.paths import RAW_USER_PATH, RAW_ITEM_PATH, OFFLINE_IMP_PATH, IMP_TERM_PATH, \
    USER_TERM_PATH, ITEM_TERM_PATH, USER_ENTITY_PATH, ITEM_ENTITY_PATH, FEAT_META_PATH, TRAIN_DATA_PATH, TEST_DATA_PATH


def load_data():
    """
    加载排序特征工程需要的全部原始数据和中间产物。

    数据来源：
    - users.dat：MovieLens 用户画像，包含 gender、age、occupation、zipcode。
    - movies.dat：MovieLens item 画像，包含 title、genres。
    - offline_imp.csv：s1_data_split.py 产出的离线行为样本。
    - imp_term.pkl：每条行为发生时刻的用户兴趣，做离线 point-in-time 特征。
    - user_term.pkl：每个用户最新兴趣画像，用于线上用户实体特征。
    - item_term.pkl：item 类型标签集合，本脚本当前只加载备用，核心 item 特征来自 movies.dat。
    """
    user_data = pd.read_csv(RAW_USER_PATH, sep="::", engine="python", header=None, names=[USERID, GENDER, AGE, OCCUPATION, ZIPCODE])
    item_data = pd.read_csv(RAW_ITEM_PATH, sep="::", engine="python", header=None, names=[ITEMID, TITLE, GENRES], encoding="ISO-8859-1")
    offline_imp = pd.read_csv(OFFLINE_IMP_PATH)
    imp_dict = pickle.load(open(IMP_TERM_PATH, "rb"))
    user_dict = pickle.load(open(USER_TERM_PATH, "rb"))
    item_dict = pickle.load(open(ITEM_TERM_PATH, "rb"))
    return user_data, item_data, offline_imp, imp_dict, user_dict, item_dict


def get_one_hot_feat(df, col, prefix=""):
    """
    把单值类别特征映射成整数编码。

    这里函数名叫 one_hot，但实际产物不是展开后的 one-hot 多列，
    而是一个可进入 embedding 层的类别 ID 列。例如：
    - gender: M/F -> 1/2
    - age: 1/18/25/... -> 离散 ID
    - occupation: 0~20 -> 离散 ID

    返回：
    - df：新增/覆盖后的特征列。
    - new_cols：有效特征列名。如果该列只有一个取值，就丢弃，避免无信息特征进入模型。
    """
    mapping = eval(col.upper() + "_MAPPING")
    new_cols = []
    df[f"{prefix}{col}"] = df[col].map(lambda x: mapping.get(x, mapping.get(EMPTY_KEY)))
    if len(df[f"{prefix}{col}"].value_counts()) == 1:
        print("get_one_hot_feat delete feat:", col)
        return df, new_cols
    new_cols.append(col)
    return df, new_cols


def get_multi_hot_feat(df, col, prefix=""):
    """
    把多值类别特征展开成 multi-hot 多列。

    MovieLens 的 genres 是 "Action|Comedy|Drama" 这种多标签字符串。
    本函数会按 GENRES_MAPPING 中的每个类型生成一列：
    - item_g1: 是否包含 Action
    - item_g5: 是否包含 Comedy
    - ...

    返回的 new_cols 只包含有区分度的列。若某个类型在当前数据中全为 0 或全为 1，
    该列对模型没有信息增益，会被跳过。
    """
    mapping = eval(col.upper() + "_MAPPING")
    new_cols = []
    for key, val in mapping.items():
        df[f"{prefix}{val}"] = df[col].map(lambda x: 1 if key in x.split("|") else 0)
        if len(df[f"{prefix}{val}"].value_counts()) == 1:
            print("get_multi_hot_feat delete feat:", f"{prefix}{val}")
            continue
        new_cols.append(f"{prefix}{val}")
    return df, new_cols


def get_pit_join_feat(df, col, prefix=""):
    """
    从 point-in-time 用户兴趣字典中展开 dense 行为特征。

    输入列 f"{col}_pit" 的结构类似：
    {
        genre_id: [imp_count, positive_label_count],
        ...
    }

    对每个 genre_id 展开两类特征：
    - user_g{genre_id}_imp：用户近期该类型出现次数。
    - user_g{genre_id}_clk：用户近期该类型正反馈次数。

    这些特征是 dense 数值特征，会在后面用训练集均值/标准差做标准化。
    """
    mapping = eval(col.upper() + "_MAPPING")
    new_cols = []
    for val in mapping.values():
        df[f"{prefix}{val}_imp"] = df[f"{col}_pit"].map(lambda x: x.get(val, [0, 0])[0])
        df[f"{prefix}{val}_clk"] = df[f"{col}_pit"].map(lambda x: x.get(val, [0, 0])[1])
        if len(df[f"{prefix}{val}_imp"].value_counts()) == 1:
            print("get_pit_join_feat delete feat:", f"{prefix}{val}_imp", f"{prefix}{val}_clk")
            continue
        new_cols += [f"{prefix}{val}_imp", f"{prefix}{val}_clk"]
    return df, new_cols


def dense_feat_scaling(train_data, test_data, user_data, item_data, user_dense, item_dense):
    """
    对 dense 数值特征做标准化。

    重要口径：
    - 均值和标准差只从 train_data 统计，避免测试集信息泄露。
    - 同一套均值/标准差同时作用到 train_data、test_data 和线上 user_data/item_data。
    - 这样可以保证离线训练和线上推理看到的特征尺度一致。

    当前 dense 特征主要是用户历史类型偏好计数，如 user_g8_imp、user_g8_clk。
    """
    dense_feat_mean_std_dict = {}
    for col in user_dense + item_dense:
        m, s = train_data[col].agg(["mean", "std"])
        if pd.isna(m):
            m = 0
        if pd.isna(s) or s <= 0:
            s = 1
        train_data[col] = (train_data[col] - m) / s
        test_data[col] = (test_data[col] - m) / s
        user_data[col] = (user_data[col] - m) / s
        dense_feat_mean_std_dict[col] = (m, s)
    return train_data, test_data, user_data, item_data, dense_feat_mean_std_dict


def make_feat_meta(user_sparse, item_sparse, user_dense, item_dense):
    """
    构造排序模型和线上服务都需要的特征元信息。

    feat_meta 描述每个特征属于哪一侧、是 sparse 还是 dense，以及在模型输入中的位置：
    {
        "sparse": {
            "user": {feature_name: (field_index, n_categories)},
            "item": {feature_name: (field_index, n_categories)}
        },
        "dense": {
            "user": {feature_name: (field_index,)},
            "item": {feature_name: (field_index,)}
        }
    }

    s2_model_train.py 会读取它来构造 DeepFM 的输入定义；
    线上服务也会读取它，保证在线拼接特征时字段顺序与离线训练一致。
    """
    feat_meta = {"sparse": {"user": {}, "item": {}}, "dense": {"user": {}, "item": {}}}
    i = 1
    for col in user_sparse:
        n_cat = offline_joined[col].max() + 1
        feat_meta["sparse"]["user"][col] = (i, n_cat)
        i += 1
    for col in item_sparse:
        n_cat = offline_joined[col].max() + 1
        feat_meta["sparse"]["item"][col] = (i, n_cat)
        i += 1
    for col in user_dense:
        feat_meta["dense"]["user"][col] = (i, )
        i += 1
    for col in item_dense:
        feat_meta["dense"]["item"][col] = (i, )
        i += 1
    return feat_meta


if __name__ == "__main__":
    # 加载用户画像、item 画像、离线样本以及 s2_term_trans.py 产出的兴趣特征字典。
    user_data, item_data, offline_imp, imp_dict, user_dict, item_dict = load_data()

    # 四组特征列：
    # - user_sparse：用户侧离散特征，进入 embedding。
    # - item_sparse：item 侧离散/multi-hot 特征，进入 embedding 或 sparse 侧输入。
    # - user_dense：用户侧连续特征，例如历史类型偏好计数。
    # - item_dense：item 侧连续特征，当前项目里暂时为空。
    user_sparse, item_sparse, user_dense, item_dense = [USERID], [ITEMID], [], []

    # 1. 用户侧基础画像特征：gender、age、occupation。
    # 这些特征都是单值类别特征，映射成整数 ID 后交给模型 embedding。
    for col in [GENDER, AGE, OCCUPATION]:
        user_data, new_cols = get_one_hot_feat(user_data, col, prefix="")
        user_sparse += new_cols

    # 2. item 侧类型特征：genres。
    # 一部电影可属于多个类型，因此展开成 multi-hot 多列。
    item_data, new_cols = get_multi_hot_feat(item_data, GENRES, prefix="item_g")
    item_sparse += new_cols

    # 3. 线上用户实体特征。
    # user_term.pkl 是每个用户在离线数据结束时的最新兴趣画像，
    # 用它生成 user_entity.csv，后续会同步到 Feast / 在线特征服务。
    user_data[f"{GENRES}_pit"] = user_data.apply(lambda x: user_dict.get(x[USERID]), axis=1)
    user_data, new_cols = get_pit_join_feat(user_data, GENRES, prefix="user_g")
    user_dense += new_cols

    # 4. 离线训练样本特征。
    # 这里必须使用 imp_term.pkl，而不是 user_term.pkl：
    # - imp_term.pkl 表示每条行为发生当时的历史兴趣。
    # - user_term.pkl 表示最终最新兴趣。
    # 如果离线训练使用 user_term.pkl，会把未来行为泄露给历史样本。
    offline_joined = pd.merge(pd.merge(offline_imp, user_data, on=USERID, how="left", right_index=False),
                              item_data, on=ITEMID, how="left", right_index=False)

    # QUERYID 对应 offline_imp 的行号，用来从 imp_dict 中取每条样本自己的 PIT 特征。
    offline_joined[QUERYID] = offline_joined.index
    offline_joined[f"{GENRES}_pit"] = offline_joined.apply(lambda x: imp_dict.get(x[QUERYID]), axis=1)
    offline_joined, _ = get_pit_join_feat(offline_joined, GENRES, prefix="user_g")

    # 5. 构造排序模型训练/测试数据。
    # istest=0 是离线训练集，istest=1 是离线测试集，istest=2 已在 s1_data_split.py 中留给在线仿真。
    all_cols = [QUERYID, LABEL] + user_sparse + item_sparse + user_dense + item_dense
    train_data = offline_joined.loc[offline_joined[ISTEST] == 0][all_cols].reset_index(drop=True)
    test_data = offline_joined.loc[offline_joined[ISTEST] == 1][all_cols].reset_index(drop=True)

    # dense 特征标准化后再喂给 DeepFM，避免不同量纲影响训练。
    train_data, test_data, user_data, item_data, _ = dense_feat_scaling(train_data, test_data,
                                                                        user_data, item_data, user_dense, item_dense)

    # 打印测试集标准化后的均值和标准差，用于快速检查特征尺度是否异常。
    for col in user_dense + item_dense:
        print(test_data[col].agg(["mean", "std"]))

    # 6. 拆出线上实体特征。
    # user_entity.csv 和 item_entity.csv 是在线排序阶段按 userid/itemid 取特征的来源。
    user_entity = user_data[user_sparse + user_dense]
    item_entity = item_data[item_sparse + item_dense]

    # 7. 生成特征元信息，确保训练、导出、在线推理使用同一套字段定义。
    feat_meta = make_feat_meta(user_sparse, item_sparse, user_dense, item_dense)

    # 8. 保存离线训练数据。
    train_data.to_csv(TRAIN_DATA_PATH, index=False)
    test_data.to_csv(TEST_DATA_PATH, index=False)

    # 9. 保存在线特征实体，后续 offline_to_online/rank 会同步到 Feast。
    user_entity.to_csv(USER_ENTITY_PATH, index=False)
    item_entity.to_csv(ITEM_ENTITY_PATH, index=False)

    # 10. 保存特征元信息，供 s2_model_train.py 和线上服务解析模型输入。
    pickle.dump(feat_meta, open(FEAT_META_PATH, 'wb'), protocol=4)
    print(f"saved: train_data: {train_data.shape}, test_data: {test_data.shape}, "
          f"user_entity: {user_entity.shape}, item_entity: {item_entity.shape}, feat_meta: {feat_meta}")

