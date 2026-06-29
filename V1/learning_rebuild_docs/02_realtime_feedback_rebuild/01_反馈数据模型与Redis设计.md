# 第 1 章：反馈数据模型与 Redis 设计

## 本章目标

本章定义实时反馈数据怎么表示、怎么写入 Redis、怎么被推荐接口读取。这里必须和 MovieLens 原始标签原则保持一致：

```text
rating > 3  -> label = 1，表示用户喜欢这部电影
rating <= 3 -> label = 0，表示用户不喜欢这部电影
```

前端或模拟脚本提交的是用户评分 `rating`，不是直接提交 `label`。后端接收评分后，统一转换出 `label`，再决定如何更新实时画像。

## 反馈事件格式

新增反馈接口建议使用下面的请求体：

```json
{
  "userid": 1,
  "itemid": 1193,
  "rating": 5,
  "request_id": "abc123",
  "ts": 1710000000
}
```

字段含义：

| 字段 | 作用 |
|---|---|
| `userid` | 哪个用户产生反馈 |
| `itemid` | 用户反馈的是哪部电影 |
| `rating` | 用户评分，建议取值 1 到 5 |
| `request_id` | 关联本次反馈来自哪次推荐请求 |
| `ts` | 反馈发生时间，服务端可兜底生成 |

后端处理规则：

```python
label = 1 if rating > 3 else 0
```

如果前端没有传 `ts`，后端用当前时间生成，避免客户端时间不准。第一版不需要 `event_type=click`，因为用户行为语义由 `rating` 和后端生成的 `label` 表达。

## Redis Key 设计

当前项目已有离线画像：

```text
user{userid}
  term
  vector
  filter
```

实时反馈不要直接覆盖离线画像，而是新增实时 key：

```text
rt:user:{userid}:recent_feedback
rt:user:{userid}:positive_items
rt:user:{userid}:negative_items
rt:user:{userid}:filter
rt:user:{userid}:term_delta
rt:user:{userid}:events
```

## recent_feedback

类型：Redis List。

内容：用户最近反馈过的 item、rating、label。

示例：

```text
LPUSH rt:user:1:recent_feedback "{\"itemid\":1193,\"rating\":5,\"label\":1,\"ts\":1710000000}"
LTRIM rt:user:1:recent_feedback 0 49
EXPIRE rt:user:1:recent_feedback 604800
```

保留最近 50 条，过期时间 7 天。它用于调试和解释用户最近兴趣变化。

## positive_items 与 negative_items

类型：Redis Set。

内容：

```text
positive_items: label=1 的 itemid
negative_items: label=0 的 itemid
```

示例：

```text
SADD rt:user:1:positive_items 1193
SADD rt:user:1:negative_items 1721
EXPIRE rt:user:1:positive_items 604800
EXPIRE rt:user:1:negative_items 604800
```

这样可以明确区分用户喜欢和不喜欢的电影，后续也方便做离线训练样本回放。

## filter

类型：Redis Set。

内容：用户已经反馈过的 itemid，不区分正负。

示例：

```text
SADD rt:user:1:filter 1193
SADD rt:user:1:filter 1721
EXPIRE rt:user:1:filter 604800
```

推荐接口读取时把它和离线 `filter` 合并，避免用户已经评分过的电影继续出现在推荐结果里。

## term_delta

类型：Redis Hash。

内容：用户实时兴趣的 genre 增量。

关键原则：

```text
label = 1：对电影 genres 做正向加分
label = 0：不做正向兴趣加分，可选做负向记录
```

例如 item 1193 的 genres 是 `Drama|Romance`，用户评分 `rating=5`，后端得到 `label=1`，则写：

```text
HINCRBYFLOAT rt:user:1:term_delta 8 1.0
HINCRBYFLOAT rt:user:1:term_delta 14 1.0
EXPIRE rt:user:1:term_delta 604800
```

如果用户评分 `rating=2`，后端得到 `label=0`，第一版建议：

```text
1. itemid 写入 negative_items
2. itemid 写入 filter
3. 原始事件写入 events
4. 不给 term_delta 正向加分
```

后续如果想做得更细，可以新增：

```text
rt:user:{userid}:term_negative_delta
```

用来记录用户近期不喜欢的 genres，但第一版先不引入，避免召回逻辑过复杂。

## events

类型：Redis List。

内容：原始反馈事件 JSON，包含后端生成的 `label`。

示例：

```json
{"userid":1,"itemid":1193,"rating":5,"label":1,"request_id":"abc123","ts":1710000000}
```

它用于调试和演示，说明反馈数据是如何产生的。第一版可以只保留最近 200 条。

## 为什么不直接让前端传 label

不要让前端直接传 `label`，原因是：

1. 项目原始数据的标签规则来自评分，应该由后端统一执行。
2. 前端只表达用户行为事实，也就是用户给了几分。
3. 后端统一生成 `label`，可以保证实时反馈和离线训练样本语义一致。

这能避免出现离线数据里 `rating > 3` 是正样本，而实时接口里前端随意传 `label` 的语义不一致问题。

## 推荐合并方式

推荐接口读取时构造：

```text
final_filter = offline_filter + realtime_filter
final_term_score = offline_term_score * 0.7 + realtime_positive_term_score * 0.3
```

第一版可以更简单：

```text
final_user_term = offline_user_term + realtime_positive_top_genres
```

也就是只把 `label=1` 的实时评分电影 genres 放进用户 term 列表，让 ES term 召回感知近期正向兴趣。`label=0` 的电影主要用于过滤和负反馈记录。

## 本章验收

完成本章相关实现后，应能通过 Redis 命令看到：

```bash
LRANGE rt:user:1:recent_feedback 0 -1
SMEMBERS rt:user:1:positive_items
SMEMBERS rt:user:1:negative_items
SMEMBERS rt:user:1:filter
HGETALL rt:user:1:term_delta
LRANGE rt:user:1:events 0 5
```

验收规则：

```text
rating=5 时：
  label=1
  itemid 进入 positive_items 和 filter
  对应 genres 写入 term_delta

rating=2 时：
  label=0
  itemid 进入 negative_items 和 filter
  term_delta 不做正向加分
```

只要这些 key 在用户评分后马上出现，就说明反馈数据已经成功产生并进入在线存储。
