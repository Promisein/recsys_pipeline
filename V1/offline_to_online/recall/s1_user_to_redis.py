import sys
import os
# 将项目根目录加入 Python 模块搜索路径，保证能导入项目内的 data_exchange_center 模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from redis import Redis, ConnectionPool  # Redis 客户端工具：连接池和客户端对象
import pickle                            # 用于读取 .pkl 序列化文件
import tqdm                              # 进度条工具，方便查看数据加载进度
from data_exchange_center.constants import *  # 项目常量（如 Redis key 前缀、字段名等）
from data_exchange_center.config import settings
from data_exchange_center.paths import USER_FILTER_PATH, USER_TERM_PATH, USER_VECTOR_PATH  # 数据文件路径


def load_data():
    """
    加载推荐系统用户相关的三个核心数据文件：
    1. 用户已交互黑名单（过滤掉已推荐/已看的物品）
    2. 用户兴趣标签（类型偏好，用于标签召回）
    3. 用户向量（用于向量召回）
    """
    # 加载用户黑名单：记录用户已经看过/交互过的物品ID，避免重复推荐
    user_filter_dict = pickle.load(open(USER_FILTER_PATH, "rb"))
    # 加载用户兴趣标签：每个用户对不同电影类型的偏好统计（如出现次数、正反馈次数）
    user_dict = pickle.load(open(USER_TERM_PATH, "rb"))
    # 加载用户向量：MF模型训练得到的用户隐向量，用于向量召回的相似度计算
    user_vector = pickle.load(open(USER_VECTOR_PATH, "rb"))
    return user_filter_dict, user_dict, user_vector


if __name__ == '__main__':
    # 1. 加载本地三个核心数据文件
    user_filter_dict, user_dict, user_vector = load_data()

    # 2. 初始化 Redis 连接池
    # host: Redis 服务地址（本地就是 localhost）
    # port: Redis 默认端口 6379
    # decode_responses=True: 自动将 Redis 返回的 bytes 类型转为字符串，方便处理
    pool = ConnectionPool(
        host=settings.redis.host,
        port=settings.redis.port,
        decode_responses=True,
    )
    r = Redis(connection_pool=pool)  # 创建 Redis 客户端实例，后续所有操作都用这个对象

    # 3. 批量将用户数据写入 Redis（哈希表结构）
    for userid in tqdm.tqdm(user_dict):  # tqdm 显示进度条，方便观察写入进度
        # 取出当前用户的类型偏好字典：key=类型，value=[曝光次数, 正反馈次数]
        genre_dict = user_dict[userid]
        cur_user_genre_list = []  # 用来存储用户“有效偏好类型”（曝光次数≥3的类型）

        # 筛选用户真正感兴趣的类型（过滤掉曝光次数过少的类型，减少噪声）
        for genre in genre_dict:
            # genre_dict[genre] = [曝光次数, 正反馈次数]，取第1个元素（曝光次数）判断
            if genre_dict[genre][1] >= 3:
                cur_user_genre_list.append(genre)

        # 取出当前用户的向量和黑名单数据
        cur_user_vector = user_vector[userid]
        cur_user_filter = user_filter_dict[userid]

        # 构造 Redis 中当前用户的 key，格式为：前缀 + 用户ID（如 "user:1234"）
        cur_user_key = RECALL_REDIS_PREFIX + str(userid)

        # 写入用户的有效兴趣标签（逗号分隔的字符串）
        # 后续标签召回时，直接读取这个字段，去匹配同类型电影
        r.hset(cur_user_key, RECALL_REDIS_TERM_KEY, ",".join([str(v) for v in cur_user_genre_list]))
        # 写入用户向量（逗号分隔的字符串）
        # 后续向量召回时，读取这个字段，做向量相似度计算
        r.hset(cur_user_key, RECALL_REDIS_VECTOR_KEY, ",".join([str(v) for v in cur_user_vector]))
        # 写入用户黑名单（逗号分隔的字符串）
        # 召回时过滤掉这些已交互物品，避免重复推荐
        r.hset(cur_user_key, RECALL_REDIS_FILTER_KEY, ",".join([str(v) for v in cur_user_filter]))

    # 4. 验证写入是否成功（读取一个测试用户的数据）
    test_userid = 1234  # 可以改成你数据中存在的用户ID，验证是否正确写入
    test_user_key = "user" + str(test_userid)  # 注意：这里最好和上面的 RECALL_REDIS_PREFIX 保持一致
    print("userid:", test_userid)
    print("keys: ", r.hkeys(test_user_key))  # 打印当前用户key下的所有字段名
    print("term: ", r.hget(test_user_key, RECALL_REDIS_TERM_KEY))    # 读取并打印用户兴趣标签
    print("vector: ", r.hget(test_user_key, RECALL_REDIS_VECTOR_KEY)) # 读取并打印用户向量
    print("filter: ", r.hget(test_user_key, RECALL_REDIS_FILTER_KEY)) # 读取并打印用户黑名单
