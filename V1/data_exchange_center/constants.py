import os
from pathlib import Path
from data_exchange_center.config import settings


def _load_dotenv():
    """Load simple KEY=VALUE pairs from the project .env file if present."""
    env_path = Path(__file__).resolve().parents[1] / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()

# ===================== 字段名常量定义 =====================
# 原始交互数据(ratings.dat)字段名
USERID = "userid"       # 用户ID
ITEMID = "itemid"       # 电影/物品ID
RATING = "rating"       # 原始星级评分
TS = "ts"               # 行为时间戳

# 用户画像数据(users.dat)字段名
GENDER = "gender"       # 性别
AGE = "age"             # 年龄段编码
OCCUPATION = "occupation" # 职业编码
ZIPCODE = "zipcode"     # 邮编/地域信息

# 电影元数据(movies.dat)字段名
TITLE = "title"         # 电影名称
GENRES = "genres"       # 电影类型（多类型用 | 分隔）

# 数据处理、模型新增字段名
QUERYID = "queryid"     # 请求ID，用于链路追踪、样本关联
LABEL = "label"         # 隐式反馈标签：1=喜欢(正样本)，0=不喜欢(负样本)
ISTEST = "istest"       # 数据集划分标记：0离线训练、1离线测试、2线上仿真
ONLINE_LAST_N = 10      # 截取每个用户最后10条行为作为线上仿真数据
OFFLINE_TEST_RATIO = 0.2# 离线数据中测试集占比 20%，训练集占比 80%
LAST_N_GENRE_CNT = 10   # 统计用户最近N个电影类型的数量上限
USER_VECTOR = "user_vector" # 用户Embedding向量字段名
ITEM_VECTOR = "item_vector"  # 物品Embedding向量字段名
HOT_SCORE = "hot_score"      # 物品热门召回分数字段名

# ===================== 类别映射字典（文本/编码 → 数字ID，用于模型输入） =====================
EMPTY_KEY = "empty_key" # 空值占位标识，缺失数据统一映射为0

# 电影类型映射：字符串类型转为离散数字编码
GENRES_MAPPING = {
    EMPTY_KEY: 0,
    "Action": 1,        # 动作
    "Adventure": 2,     # 冒险
    "Animation": 3,     # 动画
    "Children's": 4,    # 儿童
    "Comedy": 5,        # 喜剧
    "Crime": 6,         # 犯罪
    "Documentary": 7,   # 纪录片
    "Drama": 8,         # 剧情
    "Fantasy": 9,       # 奇幻
    "Film-Noir": 10,    # 黑色电影
    "Horror": 11,       # 恐怖
    "Musical": 12,      # 音乐剧
    "Mystery": 13,      # 悬疑
    "Romance": 14,      # 浪漫
    "Sci-Fi": 15,       # 科幻
    "Thriller": 16,     # 惊悚
    "War": 17,          # 战争
    "Western": 18       # 西部
}

# 性别映射：M/F转为数字编码
GENDER_MAPPING = {
    EMPTY_KEY: 0,
    "M": 1,  # 男
    "F": 2   # 女
}

# 年龄段映射：原始年龄编码转为连续数字
AGE_MAPPING = {
    EMPTY_KEY: 0,
    1: 1,   # 18岁以下
    18: 2,  # 18-24岁
    25: 3,  # 25-34岁
    35: 4,  # 35-44岁
    45: 5,  # 45-49岁
    50: 6,  # 50-55岁
    56: 7   # 56岁以上
}

# 职业映射：原始0-20职业编码，统一偏移+1，空值为0
OCCUPATION_MAPPING = {
    EMPTY_KEY: 0
}
# 遍历0~20共21种职业，编码+1做映射
for i in range(21):
    OCCUPATION_MAPPING[i] = i + 1

# ===================== 召回、中间件、数据集全局配置 =====================
RECALL_EMB_DIM = 16                 # 召回模型Embedding向量维度：16维
RECALL_REDIS_PREFIX = "user"        # Redis中用户相关数据的key前缀
RECALL_REDIS_TERM_KEY = "term"      # Redis中存储用户标签/词特征的子key
RECALL_REDIS_VECTOR_KEY = "vector"   # Redis中存储用户Embedding向量的子key
RECALL_REDIS_FILTER_KEY = "filter"  # Redis中存储过滤规则/黑名单的子key
ITEM_ES_INDEX = "item_index"        # Elasticsearch 物品(电影)索引名
MAX_USERID = 6040                   # MovieLens数据集最大用户ID
MAX_ITEMID = 3952                   # MovieLens数据集最大电影ID
ES_KEY = settings.elasticsearch.password  # Legacy alias. Prefer ES_PASSWORD in .env.
