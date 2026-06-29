# 导入系统与文件路径模块，用于处理项目目录和模块导入
import sys
import os

# 动态将项目根目录加入Python环境变量，解决跨层级模块导入失败问题
# __file__：当前脚本文件路径，逐层向上回溯三级目录作为项目根路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# 导入数据分析库pandas，用于数据读取、清洗、处理
import pandas as pd

# 导入项目全局常量（字段名、划分比例、截取条数等配置）
from data_exchange_center.constants import *
# 导入预定义的文件路径（原始评分数据、输出离线/线上数据路径）
from data_exchange_center.paths import RAW_RATING_PATH, OFFLINE_IMP_PATH, ONLINE_IMP_PATH


def load_data():
    """
    加载MovieLens原始评分数据
    返回值：
        rating_data: DataFrame 原始评分数据集
    """
    # 读取评分文件，文件分隔符为::，指定python解析引擎
    # header=None：文件无表头；names：自定义列名，依次为用户ID、物品ID、评分、时间戳
    rating_data = pd.read_csv(
        RAW_RATING_PATH,
        sep="::",
        engine="python",
        header=None,
        names=[USERID, ITEMID, RATING, TS]
    )
    return rating_data


def split_data(x):
    """
    单条数据划分逻辑函数，按规则标记数据归属类别
    参数：
        x: Series 单行数据，包含单条行为的所有字段
    返回值：
        0：离线训练集
        1：离线测试集
        2：线上仿真数据集
    划分规则：
        1. 每个用户最后 ONLINE_LAST_N 条行为 → 线上集(2)
        2. 剩余行为的前 (1-OFFLINE_TEST_RATIO) 比例 → 离线训练集(0)
        3. 剩余行为的最后 OFFLINE_TEST_RATIO 比例 → 离线测试集(1)
    """
    # 判断：当前行为是否属于该用户最后N条，是则划分为线上服务数据
    if x["rn"] >= x["u_cnt"] - ONLINE_LAST_N:
        return 2
    # 判断：剩余行为中，前80%（默认）划分为离线训练集
    if x["rn"] < (x["u_cnt"] - ONLINE_LAST_N) * (1 - OFFLINE_TEST_RATIO):
        return 1
    # 剩余部分划分为离线测试集
    return 1


if __name__ == "__main__":
    # 1. 加载原始用户-电影评分数据
    rating_data = load_data()

    # ===================== 步骤1：显式评分转为隐式反馈标签 =====================
    # 规则：评分>3 标记为1（正样本，代表用户喜欢/正向交互）
    #       评分≤3 标记为0（负样本，代表用户不感兴趣）
    rating_data[LABEL] = rating_data[RATING].map(lambda x: 1 if x > 3 else 0)
    # 删除原评分列，后续不再使用原始分值
    rating_data = rating_data.drop(RATING, axis=1)

    # ===================== 步骤2：按时序完成数据集分层划分 =====================
    # 统计每个用户的总行为条数，列名重命名为u_cnt
    tmp = rating_data.groupby(USERID)[ITEMID].count().rename("u_cnt")
    # 将每个用户的行为总数，关联合并到原数据表中
    rating_data = pd.merge(rating_data, tmp, on=USERID)

    # 按【用户ID、时间戳】升序排序，保证用户行为严格遵循真实发生时序
    rating_data = rating_data.sort_values([USERID, TS], ascending=[True, True]).reset_index(drop=True)

    # 对每个用户的行为按顺序编号（从0开始自增），用于后续位置判断
    rating_data["rn"] = rating_data.groupby(USERID).cumcount()

    # 逐行应用划分规则，生成数据集标记列ISTEST
    rating_data[ISTEST] = rating_data.apply(split_data, axis=1)

    # 筛选：排除线上数据(2)，合并离线训练集(0)+离线测试集(1)，删除临时字段
    offline_imp = rating_data.loc[rating_data[ISTEST] != 2].drop(["rn", "u_cnt"], axis=1).reset_index(drop=True)
    # 筛选：仅保留线上仿真数据(2)，删除临时字段与标记列
    online_imp = rating_data.loc[rating_data[ISTEST] == 2].drop(["rn", ISTEST, "u_cnt"], axis=1).reset_index(drop=True)

    # 打印输出数据集维度，校验处理结果
    print(f"saved: offline_imp: {offline_imp.shape}, online_imp: {online_imp.shape}")

    # 保存离线数据集到指定路径，不输出行索引
    offline_imp.to_csv(OFFLINE_IMP_PATH, index=False)
    # 保存线上仿真数据集到指定路径，不输出行索引
    online_imp.to_csv(ONLINE_IMP_PATH, index=False)