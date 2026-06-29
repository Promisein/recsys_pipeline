import sys
import os
# 递归向上追溯三层目录，将项目根目录加入Python环境变量
# 保证当前脚本可以正常导入项目内路径、常量等模块
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import pandas as pd
# 处理日期、时间与时区
from datetime import datetime

# 导入项目路径配置：原始实体数据路径、Feast特征存储路径
from data_exchange_center.paths import USER_ENTITY_PATH, ITEM_ENTITY_PATH, USER_ENTITY_FEAST_PATH, ITEM_ENTITY_FEAST_PATH

# 1. 读取原始用户、物品实体特征CSV文件
# 用户基础属性表（性别、年龄、职业等静态特征）
user_entity = pd.read_csv(USER_ENTITY_PATH)
# 物品基础属性表（电影基础信息等静态特征）
item_entity = pd.read_csv(ITEM_ENTITY_PATH)

# 2. 生成当前北京时间，并绑定上海时区
# Feast特征框架强制要求特征数据携带时区信息，用于时间点对齐(PIT)
tstz = pd.to_datetime(datetime.today()).tz_localize('Asia/Shanghai')

# 3. 为数据集添加Feast规定的时间戳字段
# timestamp_field：特征生效时间戳，Feast用于特征时间检索、PIT对齐
user_entity["timestamp_field"] = tstz
# created_timestamp_column：数据创建时间戳，用于数据溯源与版本管理
user_entity["created_timestamp_column"] = tstz

# 给物品表添加相同的时间戳字段，统一适配Feast格式
item_entity["timestamp_field"] = tstz
item_entity["created_timestamp_column"] = tstz

# 4. 将处理后的DataFrame导出为Parquet格式文件
# Parquet是Feast推荐的列式存储格式，读写效率高、压缩比大，专为特征数据设计
user_entity.to_parquet(USER_ENTITY_FEAST_PATH)
item_entity.to_parquet(ITEM_ENTITY_FEAST_PATH)