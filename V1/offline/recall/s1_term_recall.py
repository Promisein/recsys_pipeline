# 将项目根目录加入 sys.path，解决跨目录模块导入问题
# __file__：当前脚本路径，向上回溯三级得到项目根目录
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import pickle
import pandas as pd
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

# 导入项目全局常量：字段名、映射字典、配置参数（如 USERID、ITEMID、LABEL、GENRES_MAPPING 等）
from data_exchange_center.constants import *
# 导入预定义的文件路径：用户标签、物品标签、用户过滤表、线上仿真数据
from data_exchange_center.paths import USER_TERM_PATH, ITEM_TERM_PATH, USER_FILTER_PATH, ONLINE_IMP_PATH

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "offline" / "recall" / "outputs"
METRIC_PLOT_PATH = OUTPUT_DIR / "term_recall_metrics.png"
EVAL_KS = [50, 100, 200, 300, 500, 800, 1000]


# ==============================================================================
# 第1步：数据加载
# ==============================================================================

def load_data():
    """
    加载标签召回所需的四类数据

    数据文件结构与含义：
    ┌─────────────────────┬─────────────────────────────────────────────────┐
    │ 文件                │ 内容                                            │
    ├─────────────────────┼─────────────────────────────────────────────────┤
    │ user_term.pkl       │ Dict[userid, Dict[genre_code, [次数, 正标签和]]] │
    │                     │ 每个用户近期最感兴趣的电影类型及偏好强度          │
    │                     │ 示例：{1234: {1: [5, 3], 5: [2, 2]}}            │
    │                     │ → 用户1234近期看了5部动作片(3部喜欢)、2部喜剧    │
    ├─────────────────────┼─────────────────────────────────────────────────┤
    │ item_term.pkl       │ Dict[itemid, Set[genre_code]]                   │
    │                     │ 每部电影所属的类型标签集合                       │
    │                     │ 示例：{789: {1, 5, 8}} → 电影789是动作+喜剧+剧情 │
    ├─────────────────────┼─────────────────────────────────────────────────┤
    │ user_filter_term.pkl│ Dict[userid, List[itemid]]                      │
    │                     │ 每个用户历史交互过的所有物品，召回时需过滤       │
    ├─────────────────────┼─────────────────────────────────────────────────┤
    │ online_imp.csv      │ DataFrame[userid, itemid, ts, label]             │
    │                     │ 线上仿真数据：每个用户最后10条行为                │
    │                     │ label=1表示正样本，用作离线召回的 ground truth   │
    └─────────────────────┴─────────────────────────────────────────────────┘
    """
    user_term = pickle.load(open(USER_TERM_PATH, "rb"))
    item_term = pickle.load(open(ITEM_TERM_PATH, "rb"))
    user_filter = pickle.load(open(USER_FILTER_PATH, "rb"))
    online_imp = pd.read_csv(ONLINE_IMP_PATH)
    return user_term, item_term, user_filter, online_imp


# ==============================================================================
# 第2步：构建倒排索引
# ==============================================================================

def build_genre_inverted_index(item_term: Dict[int, Set[int]]) -> Dict[int, List[int]]:
    """
    构建标签 → 物品倒排索引（Inverted Index）

    【核心概念：正排 vs 倒排】
      - 正排索引：item → 它的标签列表（即 item_term 本身）
        → 适合回答："电影 789 是什么类型的？"
      - 倒排索引：标签 → 包含该标签的所有 item 列表
        → 适合回答："有哪些喜剧片？"（这正是标签召回要做的事）

    【类比搜索引擎】
      如果把 item 看作网页，标签看作关键词：
      - 用户搜索"喜剧" → 倒排索引返回所有包含"喜剧"标签的电影
      - ES 的 term 召回本质就是利用倒排索引实现 O(1) 的标签匹配

    【性能优势】
      倒排索引查询时间复杂度 O(1) —— 给定一个标签，直接取对应列表，无需遍历全量物品
      这就是标签召回"快"的原因：不需要像向量召回那样做 ANN 近似搜索

    参数：
      item_term: 正排索引，Dict[itemid, Set[genre_code]]
    返回：
      genre2items: Dict[genre_code, List[itemid]]
           每个标签编码 → 拥有该标签的所有物品ID列表
           示例：{1(动作): [1, 47, 110, ...], 5(喜剧): [2, 34, 89, ...]}
    """
    # defaultdict(list) 优势：首次访问不存在的 key 时自动创建空列表，无需手动判空
    genre2items = defaultdict(list)
    for itemid, genre_set in item_term.items():
        for genre in genre_set:
            # 将当前物品ID追加到对应标签的物品列表中
            genre2items[genre].append(itemid)

    total_items = len(item_term)
    # 统计倒排索引概况
    print(f"\n倒排索引构建完成:")
    print(f"  - 标签总数: {len(genre2items)} 个（反向映射自 {total_items} 个物品）")
    for genre_code, item_list in sorted(genre2items.items(), key=lambda x: -len(x[1]))[:18]:
        genre_name = {v: k for k, v in GENRES_MAPPING.items()}.get(genre_code, "未知")
        print(f"  - 标签 [{genre_name}](编码={genre_code}): {len(item_list)} 个物品")

    return genre2items


# ==============================================================================
# 第3步：单用户标签召回
# ==============================================================================

def term_recall_for_user(
    userid: int,
    user_term: Dict[int, Dict[int, List[int]]],
    genre2items: Dict[int, List[int]],
    user_filter: Dict[int, List[int]],
    top_k: int = 200
) -> List[Tuple[int, float]]:
    """
    对单个用户执行标签召回

    【召回流程】
      ┌──────────────┐
      │ 用户兴趣标签   │  user_term[userid] = {genre: [次数, 正标签和]}
      └──────┬───────┘
             │ 遍历每个兴趣标签
             ▼
      ┌──────────────┐
      │ 倒排索引查询  │  genre → [itemid1, itemid2, ...]
      └──────┬───────┘
             │ 收集所有命中标签的候选物品
             ▼
      ┌──────────────┐
      │ 物品打分      │  累计每个物品命中的标签权重之和
      └──────┬───────┘
             │ 按得分降序排列
             ▼
      ┌──────────────┐
      │ 过滤已交互    │  去掉用户历史看过的物品（user_filter）
      └──────┬───────┘
             │ 截断 TopK
             ▼
      ┌──────────────┐
      │ 返回召回结果  │  [(itemid, score), ...]
      └──────────────┘

    【得分策略说明】
      采用"加权匹配"策略：每个命中的标签用用户的偏好强度做加权
        - genre_weight = sum_label / imp_cnt（该标签的正反馈率，0~1之间）
        - 最终得分 = 所有命中标签的偏好权重之和
      例如：用户喜欢动作片(偏好=0.8)，不喜欢科幻片(偏好=0.2)
           → 同时有动作+科幻标签的电影得分 = 0.8 + 0.2 = 1.0
           → 只有动作标签的电影得分 = 0.8
           → 只有科幻标签的电影得分 = 0.2
      这样做的优势：用户真正喜欢的类型会被赋予更高的召回权重

    【为什么必须过滤已交互物品？】
      1. 用户体验：推荐已看过的内容，用户会觉得系统很蠢
      2. 评测准确性：不过滤会导致"召回旧物"被误判为"命中新兴趣"
      3. 探索发现：过滤是避免信息茧房的第一步

    参数：
      userid: 用户ID
      user_term: 全量用户的最新兴趣特征
      genre2items: 标签倒排索引
      user_filter: 全量用户的历史交互物品列表
      top_k: 召回数量上限（默认200，工业界召回量级通常为千级别）
    返回：
      [(itemid, score), ...] 按得分降序排列的 topK 物品及对应打分
    """
    # ---- 步骤 3-1：获取用户兴趣标签 ----
    if userid not in user_term:
        return []  # 冷启动用户：无历史行为，无法生成兴趣标签，返回空列表
    cur_user_genre_dict = user_term[userid]  # {genre_code: [出现次数, 正样本标签和]}

    # ---- 步骤 3-2：通过倒排索引收集候选物品并打分 ----
    item_score = defaultdict(float)  # {itemid: 累计得分}

    for genre_code, (imp_cnt, sum_label) in cur_user_genre_dict.items():
        # 跳过无效标签：出现次数为 0，无统计意义
        if imp_cnt <= 0:
            continue

        # 获取该标签下的所有候选物品（倒排索引 O(1) 查询）
        candidate_items = genre2items.get(genre_code, [])
        if len(candidate_items) == 0:
            continue

        # 计算当前标签的偏好权重
        # 权重 = 正反馈率 = sum_label / imp_cnt
        # 解释：用户对该类型电影的喜欢程度
        #   - 权重接近 1.0：用户非常喜欢（看了5部，4部给正反馈）0.8
        #   - 权重接近 0.0：用户不喜欢（看了5部，都不给正反馈）
        #   - 权重 = 0.5：无偏好（看了5部，2-3部给正反馈）
        genre_weight = sum_label / imp_cnt

        # 将该标签的权重累加到每个候选物品上
        for itemid in candidate_items:
            item_score[itemid] += genre_weight

    # ---- 步骤 3-3：过滤已交互物品 ----
    filter_set = set(user_filter.get(userid, []))
    # 只保留用户没看过的物品
    item_score = {iid: score for iid, score in item_score.items() if iid not in filter_set}

    # ---- 步骤 3-4：按得分降序排序 + TopK 截断 ----
    sorted_items = sorted(item_score.items(), key=lambda x: x[1], reverse=True)
    return sorted_items[:top_k]


# ==============================================================================
# 第4步：构造 Ground Truth
# ==============================================================================

def build_ground_truth(online_imp: pd.DataFrame) -> Dict[int, Set[int]]:
    """
    构造离线评估的 ground truth：用户 → 未来正反馈物品集合

    【为什么用 online_imp 中的正样本来评估？】
      1. online_imp 是每个用户最后10条行为 → 代表"未来"
      2. user_term 基于历史行为（不含这10条） → 代表"过去的知识"
      3. 用"过去的知识"去预测"未来的喜好" → 模拟真实推荐场景
      4. 如果召回的物品命中了"未来正样本" → 召回策略有效

    【为什么只用 label=1（正样本）？】
      label=0 表示用户不喜欢的物品，不应该出现在推荐结果中
      推荐系统的目标是"推荐用户会喜欢的东西"，不是"推荐所有东西"

    参数：
      online_imp: DataFrame，列=[userid, itemid, ts, label]
    返回：
      gt: Dict[userid, Set[positive_itemid]]
          每个用户未来正反馈物品的集合
          注意：如果某个用户完全没有正样本，则该用户不在 gt 中
    """
    gt = defaultdict(set)
    for _, row in online_imp.iterrows():
        if row[LABEL] == 1:  # 只取正样本（用户喜欢的物品）
            gt[row[USERID]].add(row[ITEMID])

    total_pos = sum(len(v) for v in gt.values())
    print(f"\nGround Truth 构造完成: {len(gt)} 个用户有正反馈，总正样本数 {total_pos}")
    return gt


# ==============================================================================
# 第5步：召回评估
# ==============================================================================

def evaluate_recall(
    recall_results: Dict[int, List[int]],
    gt: Dict[int, Set[int]],
    ks: List[int] = [20, 50, 100, 200]
) -> pd.DataFrame:
    """
    评估标签召回效果：计算不同 K 值下的 HitRate@K、Recall@K、Precision@K

    【三个核心指标的数学定义与物理意义】

    设对用户 u：
      - G_u = ground truth 集合（用户真正喜欢的物品）
      - R_u^K = 召回 topK 结果集合
      - N = 有 ground truth 的用户总数

    ┌────────────────────────────────────────────────────────────────┐
    │ 指标          │ 公式                           │ 召回阶段重要性  │
    ├────────────────────────────────────────────────────────────────┤
    │ HitRate@K     │ Σ(1, if |R_u^K ∩ G_u| > 0)   │ ★★★            │
    │ 命中率        │ ───────────────────────────── │                 │
    │               │          N                     │ 衡量"能不能     │
    │               │                                │ 至少找到一个"   │
    │               │ 含义：至少命中一个正样本的     │                 │
    │               │       用户占总用户的比例       │                 │
    ├────────────────────────────────────────────────────────────────┤
    │ Recall@K      │ Σ|R_u^K ∩ G_u|                 │ ★★★★★          │
    │ 召回率        │ ───────────────                 │                 │
    │               │    Σ|G_u|                       │ 召回阶段最重要的│
    │               │                                │ 指标！          │
    │               │ 含义：所有正样本中被找回的     │                 │
    │               │       比例                     │                 │
    ├────────────────────────────────────────────────────────────────┤
    │ Precision@K   │ Σ|R_u^K ∩ G_u|                 │ ★★             │
    │ 精确率        │ ───────────────                 │                 │
    │               │    N × K                        │ 召回阶段次要    │
    │               │                                │ 排序阶段更重要  │
    │               │ 含义：推荐列表中正样本的占比   │                 │
    └────────────────────────────────────────────────────────────────┘

    【为什么召回阶段主要看 Recall，不是 Precision？】
      1. 召回是漏斗的最上游 → 目标：高覆盖、不遗漏
      2. 召回之后还有排序模型精排 → Precision 由排序阶段兜底
      3. 若召回 Recall 低 → 排序模型再强也无好料可排 → 天花板被召回拉低
      4. 类比：捕鱼时，渔网（召回）要大 → 捕回来再挑好的（排序）

    参数：
      recall_results: Dict[userid, List[itemid]] 每个用户的召回结果
      gt: Dict[userid, Set[itemid]]              每个用户的 ground truth
      ks: List[int]                               需要评估的 K 值列表
    返回：
      eval_df: DataFrame  列为 K、HitRate@K、Recall@K、Precision@K
    """
    rows = []
    for k in ks:
        total_hit_users = 0       # 至少命中一个正样本的用户数
        total_hit_pos = 0         # 命中的正样本总数（分子：被召回找回来的正样本）
        total_rec_items = 0       # 推荐的物品总数
        total_gt_pos = 0          # ground truth 正样本总数（分母：所有正样本）

        for userid, gt_set in gt.items():
            # 取该用户在 K 限制下的召回物品列表
            rec_items = recall_results.get(userid, [])[:k]

            # 计算召回列表与 ground truth 的交集
            hit_set = gt_set & set(rec_items)
            hit_count = len(hit_set)

            # 累加各项统计
            if hit_count > 0:
                total_hit_users += 1
            total_hit_pos += hit_count
            total_rec_items += len(rec_items)
            total_gt_pos += len(gt_set)

        n_users = len(gt)  # 有 ground truth 的用户总数

        # 安全计算：分母为 0 时返回 0，避免 ZeroDivisionError
        hit_rate = total_hit_users / n_users if n_users > 0 else 0
        recall = total_hit_pos / total_gt_pos if total_gt_pos > 0 else 0
        precision = total_hit_pos / total_rec_items if total_rec_items > 0 else 0

        rows.append({
            "K": k,
            "HitRate@K": round(hit_rate, 4),
            "Recall@K": round(recall, 4),
            "Precision@K": round(precision, 4),
        })
    return pd.DataFrame(rows)


# ==============================================================================
# 第6步：指标趋势分析和可视化
# ==============================================================================

def build_metric_trend_analysis(eval_df: pd.DataFrame) -> str:
    """
    基于不同 TopK 下的评估结果，生成 HitRate、Recall、Precision 的趋势分析文本。
    """
    if eval_df.empty:
        return "评估结果为空，无法分析指标趋势。"

    lines = ["\n指标变化分析:"]
    first = eval_df.iloc[0]
    last = eval_df.iloc[-1]

    metric_names = ["HitRate@K", "Recall@K", "Precision@K"]
    for metric in metric_names:
        start = first[metric]
        end = last[metric]
        delta = end - start
        direction = "上升" if delta > 0 else "下降" if delta < 0 else "持平"
        lines.append(
            f"- {metric}: {start:.4f} -> {end:.4f}, 变化 {delta:+.4f}，整体{direction}。"
        )

        step_parts = []
        for i in range(1, len(eval_df)):
            prev = eval_df.iloc[i - 1]
            cur = eval_df.iloc[i]
            step_parts.append(
                f"K={int(prev['K'])}->{int(cur['K'])}: {cur[metric] - prev[metric]:+.4f}"
            )
        lines.append(f"  分段变化: {'; '.join(step_parts)}")

    hit_delta = last["HitRate@K"] - first["HitRate@K"]
    recall_delta = last["Recall@K"] - first["Recall@K"]
    precision_delta = last["Precision@K"] - first["Precision@K"]

    lines.append("\n结论:")
    if hit_delta > 0:
        lines.append("- TopK 增大后，HitRate 提升，说明更多用户至少能命中一个未来正反馈。")
    if recall_delta > 0:
        lines.append("- Recall 随 TopK 提升，说明更大的候选池能覆盖更多未来正样本。")
    if precision_delta < 0:
        lines.append("- Precision 下降是召回阶段的常见现象：候选池变大后，新增候选中正样本占比会被稀释。")
    lines.append("- 召回阶段更关注 Recall 和 HitRate；Precision 偏低可以留给后续排序模型继续筛选。")

    return "\n".join(lines)


def plot_metric_trends(eval_df: pd.DataFrame, output_path: Path = METRIC_PLOT_PATH) -> Path:
    """
    绘制不同 TopK 下 HitRate、Recall、Precision 的变化趋势。
    """
    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metrics = ["HitRate@K", "Recall@K", "Precision@K"]
    titles = ["HitRate@K", "Recall@K", "Precision@K"]
    colors = ["#2563eb", "#16a34a", "#dc2626"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric, title, color in zip(axes, metrics, titles, colors):
        ax.plot(eval_df["K"], eval_df[metric], marker="o", linewidth=2, color=color)
        ax.set_title(title)
        ax.set_xlabel("TopK")
        ax.set_ylabel(metric)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


# ==============================================================================
# 第7步：召回样例展示（可解释性）
# ==============================================================================

def print_recall_samples(
    recall_results: Dict[int, List[Tuple[int, float]]],
    user_term: Dict[int, Dict[int, List[int]]],
    gt: Dict[int, Set[int]],
    n_samples: int = 5
):
    """
    打印标签召回样例，展示"用户喜欢什么类型 → 因此召回了该类型的哪些电影"

    【为什么需要这个功能？】
      1. 可解释性：标签召回的最大优势就是"你知道为什么推荐了这部电影"
         - 向量召回：不知道 → 黑盒
         - 标签召回：因为用户喜欢 Comedy → 所以推荐了 Comedy 电影 → 白盒
      2. 面试展示：能直观向面试官展示召回的实际效果
      3. 调试排错：可以快速发现"召回偏差"（比如所有召回都是某一个类型）

    【输出格式示例】
      用户 1234 的兴趣标签: Comedy(偏好=0.80), Action(偏好=0.50)
        -> 召回 Top10: 789|命中, 456|命中, 234, 567, 890, ...
        -> Ground Truth: [789, 456, 111, 222]

    参数：
      recall_results: 所有用户的召回结果（含得分）
      user_term: 用户兴趣标签数据
      gt: ground truth
      n_samples: 展示的样例用户数量
    """
    # 反转 GENRES_MAPPING，将数字编码转回可读的类型名
    # 示例：{1: "Action", 5: "Comedy", 8: "Drama", ...}
    genre_names = {v: k for k, v in GENRES_MAPPING.items()}

    print("\n" + "=" * 80)
    print("标签召回样例展示（可解释性验证）")
    print("=" * 80)

    cnt = 0
    for userid, rec_list in recall_results.items():
        if cnt >= n_samples:
            break
        if len(rec_list) == 0:
            continue  # 跳过无召回结果的用户

        # ---- 解析用户兴趣标签（可读化） ----
        cur_genre_dict = user_term.get(userid, {})
        genre_desc_parts = []
        for genre_code, (imp_cnt, sum_label) in cur_genre_dict.items():
            genre_name = genre_names.get(genre_code, f"未知标签{genre_code}")
            # 偏好强度 = 正样本数 / 出现次数（值域 0~1）
            pref = sum_label / imp_cnt if imp_cnt > 0 else 0
            genre_desc_parts.append(f"{genre_name}(偏好={pref:.2f}, 出现{imp_cnt}次/{int(sum_label)}正)")
        genre_desc = " | ".join(genre_desc_parts) if genre_desc_parts else "无兴趣标签"

        # ---- 解析召回 Top10 结果（标注是否命中 ground truth） ----
        gt_set = gt.get(userid, set())
        top10 = rec_list[:10]
        rec_desc_parts = []
        for itemid, score in top10:
            hit_mark = "★命中" if itemid in gt_set else ""
            tag = f"{itemid}{hit_mark}" if hit_mark else str(itemid)
            rec_desc_parts.append(tag)
        rec_desc = " → ".join(rec_desc_parts)

        # ---- 解析 ground truth（作为比较基准） ----
        gt_items_str = ", ".join(str(iid) for iid in sorted(gt_set)[:15])
        if len(gt_set) > 15:
            gt_items_str += f"...（共{len(gt_set)}个）"

        top10_itemids = [itemid for itemid, _ in top10]
        hit_count = len(set(top10_itemids) & gt_set)
        print(f"\n{'─' * 70}")
        print(f"【样例 {cnt + 1}】用户 ID: {userid}")
        print(f"  兴趣标签: {genre_desc}")
        print(f"  召回 Top10: {rec_desc}")
        print(f"  Ground Truth: [{gt_items_str}]")
        print(f"  命中统计: {hit_count}/{min(10, len(top10))} 命中, GT 共 {len(gt_set)} 个正样本")

        cnt += 1

    print(f"\n{'─' * 70}")
    print(f"（以上展示了 {cnt} 个样例用户的召回结果）")


# ==============================================================================
# 主流程
# ==============================================================================

if __name__ == "__main__":
    # ─── 第1步：加载数据 ───
    user_term, item_term, user_filter, online_imp = load_data()
    print(f"数据加载完毕:")
    print(f"  - user_term: {len(user_term)} 个用户（有近期兴趣画像）")
    print(f"  - item_term: {len(item_term)} 个物品（有类型标签）")
    print(f"  - user_filter: {len(user_filter)} 个用户（有历史交互记录）")
    print(f"  - online_imp: {online_imp.shape[0]} 条线上仿真行为")

    # ─── 第2步：构建倒排索引 ───
    # 将"物品→标签"的正排索引转为"标签→物品列表"的倒排索引
    # 倒排索引是标签召回能实现 O(1) 查询的核心数据结构
    genre2items = build_genre_inverted_index(item_term)

    # ─── 第3步：批量标签召回 ───
    # 找出所有需要进行召回评估的用户（同时有 user_term 和 online 行为数据的用户）
    online_users = set(online_imp[USERID].unique())
    eval_users = online_users & set(user_term.keys())
    print(f"\n评估用户范围: {len(eval_users)} 个用户 "
          f"（online_imp 中有 {len(online_users)} 个用户, "
          f"user_term 中有 {len(user_term)} 个用户, 取交集）")

    recall_results = {}   # Dict[userid, List[(itemid, score)]]  保留得分，用于样例展示
    recall_itemids = {}   # Dict[userid, List[itemid]]          仅保留ID，用于评估计算
    top_k = max(EVAL_KS)   # 召回到最大评估 K，避免高 K 指标被提前截断

    for userid in eval_users:
        items_with_scores = term_recall_for_user(
            userid, user_term, genre2items, user_filter, top_k=top_k
        )
        recall_results[userid] = items_with_scores
        recall_itemids[userid] = [iid for iid, _ in items_with_scores]

    # 统计召回覆盖率
    recalled_users = sum(1 for v in recall_itemids.values() if len(v) > 0)
    print(f"召回执行完毕: {recalled_users}/{len(eval_users)} 用户有召回结果"
          f"（覆盖率 {recalled_users / max(len(eval_users), 1) * 100:.1f}%）")

    # ─── 第4步：构造 ground truth ───
    gt = build_ground_truth(online_imp)

    # ─── 第5步：多 K 值离线评估 ───
    print("\n" + "=" * 80)
    print("标签召回离线评估结果")
    print("=" * 80)
    eval_df = evaluate_recall(recall_itemids, gt, ks=EVAL_KS)
    print(eval_df.to_string(index=False))
    metric_plot_path = plot_metric_trends(eval_df)
    print(f"\n指标趋势图已保存: {metric_plot_path}")
    print(build_metric_trend_analysis(eval_df))

    # 解读：观察 Recall@K 随 K 的变化趋势
    # - K 越大 → Recall 越高（候选池更大，更可能命中）
    # - 但 K 不能无限大 → 排序阶段有计算开销（K=1000 意味着排序模型要打 1000 个分）
    # - 召回阶段需要在 Recall 和效率之间做折中

    # ─── 第6步：展示召回样例 ───
    print_recall_samples(recall_results, user_term, gt, n_samples=5)

    print("\n" + "=" * 80)
    print("标签召回脚本执行完毕")
    print("=" * 80)
