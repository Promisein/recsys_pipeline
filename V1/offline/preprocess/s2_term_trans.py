# 导入系统路径模块，解决项目跨目录模块导入问题
import sys
import os

# 向上回溯三级目录，加入Python环境变量
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import copy
import pandas as pd
import pickle

# 导入项目全局常量（字段名、映射表、配置参数）
from data_exchange_center.constants import *
# 导入预定义文件路径：电影原始数据、离线行为数据、各类特征输出路径
from data_exchange_center.paths import (
    RAW_ITEM_PATH,
    OFFLINE_IMP_PATH,
    USER_FILTER_PATH,
    IMP_TERM_PATH,
    USER_TERM_PATH,
    ITEM_TERM_PATH
)


def load_data():
    """
    加载数据源并做关联拼接
    返回：
        item_data: 电影元数据 DataFrame
        offline_imp: 离线用户-电影交互行为数据
        offline_joined: 行为数据 + 电影类型 关联后的总表
    """
    # 读取电影原始数据 movies.dat
    # 分隔符::，编码ISO-8859-1适配原始文件，自定义列：物品ID、标题、电影类型
    item_data = pd.read_csv(
        RAW_ITEM_PATH,
        sep="::",
        engine="python",
        header=None,
        names=[ITEMID, TITLE, GENRES],
        encoding="ISO-8859-1"
    )
    # 读取上一步预处理好的离线交互样本（userid, itemid, ts, label）
    offline_imp = pd.read_csv(OFFLINE_IMP_PATH)
    # 左连接：给每条用户行为补上对应电影的类型标签
    offline_joined = pd.merge(
        offline_imp,
        item_data,
        on=ITEMID,
        how="left",
        right_index=False
    )
    return item_data, offline_imp, offline_joined


def update_genre_dict(_genres, _label, genre_dict, type):
    """
    更新用户电影类型统计字典：累加/扣减 类型次数 & 正负标签总和
    :param _genres: 单部电影的类型字符串（多个类型用 | 分隔）
    :param _label: 当前行为标签 1(喜欢)/0(不喜欢)
    :param genre_dict: 统计字典 key=类型编码, value=[出现次数, 标签累加和]
    :param type: 操作类型 "add"累加 / "sub"扣减（队列淘汰旧数据时使用）
    :return: 更新后的 genre_dict
    """
    # 强制校验操作类型只能是 add / sub
    assert type in ("add", "sub")

    # 拆分多类型（一部电影可能属于多个分类）
    for _genre in _genres.split("|"):
        # 将文本类型转为数字编码，缺失则取空值默认编码
        genre = GENRES_MAPPING.get(_genre, GENRES_MAPPING.get(EMPTY_KEY))
        # 该类型首次出现，初始化 [总次数, 标签和]
        if genre not in genre_dict:
            genre_dict[genre] = [0, 0]
        # 次数：add+1 / sub-1
        cnt_op = 1 if type == "add" else -1
        genre_dict[genre][0] += cnt_op
        # 标签和：叠加当前label，用于表征用户对该类型的偏好程度
        genre_dict[genre][1] += _label * cnt_op
    return genre_dict


if __name__ == "__main__":
    # 1. 加载所有基础数据并关联
    item_data, offline_imp, offline_joined = load_data()

    # ===================== 一、构建用户已推荐物品过滤表（防重复推荐） =====================
    # 按用户分组，收集每个用户所有交互过的物品ID列表
    user_filter_dict = offline_imp.groupby(USERID)[ITEMID].agg(list).to_dict()
    # 序列化保存到文件，线上召回时用作黑名单，过滤已曝光/已交互物品
    pickle.dump(user_filter_dict, open(USER_FILTER_PATH, 'wb'), protocol=4)

    # ===================== 二、构建行为粒度Term特征 & 用户粒度Term特征（类型偏好） =====================
    # 提取三列：用户ID、行为标签、电影类型，转为二维列表遍历
    vals = offline_joined[[USERID, LABEL, GENRES]].values.tolist()
    imp_dict = dict()  # 每条行为对应的即时类型特征
    user_dict = dict()  # 每个用户最终的近期类型偏好特征

    pre_userid = -1  # 记录上一个遍历的用户ID，用于区分不同用户
    i = 0  # 行为全局索引，作为imp_dict的key
    dequeue = []  # 滑动窗口队列：保存用户最近 LAST_N_GENRE_CNT 条行为(类型, label)
    genre_dict = dict()  # 单用户类型统计字典：{类型编码: [次数, 标签和]}

    # 末尾追加[-1,-1,-1]作为遍历结束标记
    for userid, label, genres in vals + [[-1, -1, -1]]:
        # 检测到用户切换 / 遍历结束
        if userid != pre_userid:
            # 不是第一个用户，把上一个用户的最终偏好存入用户特征字典
            if pre_userid != -1:
                # 取出窗口最后一条行为，更新统计字典
                new_genres, new_label = dequeue[-1]
                genre_dict = update_genre_dict(new_genres, new_label, genre_dict, "add")
                user_dict[pre_userid] = copy.deepcopy(genre_dict)
            # 新用户：清空队列、清空统计字典
            dequeue = []
            genre_dict = dict()
            # 碰到结束标记，跳出循环
            if userid == -1:
                break

        # 滑动窗口控制：超过最大长度，弹出队首旧行为，并从统计中扣减
        if len(dequeue) > LAST_N_GENRE_CNT:
            timeout_genres, timeout_label = dequeue.pop(0)
            genre_dict = update_genre_dict(timeout_genres, timeout_label, genre_dict, "sub")

        # 窗口内已有数据：先叠加当前队尾行为的统计（延续偏好）
        if len(dequeue) > 0:
            new_genres, new_label = dequeue[-1]
            genre_dict = update_genre_dict(new_genres, new_label, genre_dict, "add")

        # 当前行为加入滑动窗口队尾
        dequeue.append((genres, label))
        # 保存当前这条行为时刻下，用户的实时类型偏好（行为级Term特征）
        imp_dict[i] = copy.deepcopy(genre_dict)
        i += 1
        # 更新上一个用户标记
        pre_userid = userid

    # 序列化保存：行为级特征、用户级特征（供给标签召回链路）
    pickle.dump(imp_dict, open(IMP_TERM_PATH, 'wb'), protocol=4)
    pickle.dump(user_dict, open(USER_TERM_PATH, 'wb'), protocol=4)

    # ===================== 三、构建物品Term特征（电影自身类型集合） =====================
    vals = item_data[[ITEMID, GENRES]].values
    item_dict = dict()
    for itemid, genres in vals:
        item_dict[itemid] = set()
        # 拆分电影多类型，转为数字编码存入集合
        for _genre in genres.split("|"):
            genre = GENRES_MAPPING.get(_genre, GENRES_MAPPING.get(EMPTY_KEY))
            item_dict[itemid].add(genre)
    # 序列化保存：每个电影对应的类型编码集合，ES/标签召回使用
    pickle.dump(item_dict, open(ITEM_TERM_PATH, 'wb'), protocol=4)

    # 打印输出统计信息
    print(f"saved: imp_dict: {len(imp_dict)}, user_dict: {len(user_dict)}, item_dict: {len(item_dict)}")
