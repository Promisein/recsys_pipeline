import redis

# 连接 Redis
r = redis.Redis(host='localhost', port=6379, decode_responses=True)

# 定义要检查的用户ID
user_ids = [-1, -2, 0, 1, 5]

print("=== Redis Key 检查结果 ===\n")
for userid in user_ids:
    # 正确的 key 格式："user" + 用户ID（没有冒号！）
    key = f"user{userid}"

    # 检查 key 是否存在
    exists = r.exists(key)

    # 获取 key 的所有字段
    data = r.hgetall(key)

    print(f"userid={userid}")
    print(f"  key: {key}")
    print(f"  存在: {'是' if exists else '否'}")
    print(f"  数据: {data}")

    if data:
        print(f"  user_term: {data.get('term', 'N/A')}")
        print(f"  user_vector: {'存在' if data.get('vector') else '空'}")
        print(f"  user_filter: {data.get('filter', 'N/A')}")

    print()