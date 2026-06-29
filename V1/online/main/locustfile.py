# -*- coding: utf-8 -*-
"""
推荐系统 Locust 并发压测脚本

功能：
1. 模拟多个用户并发请求推荐 API
2. 测试健康检查接口
3. 支持配置不同的用户行为模式

使用方法：
    # 启动 Web UI（推荐）
    locust --host=http://localhost:5000
    
    # 无界面模式（直接运行）
    locust --host=http://localhost:5000 --headless -u 10 -r 2 -t 30s
    
参数说明：
    -u: 用户数（并发数）
    -r: 每秒启动用户数
    -t: 测试时长

访问地址：
    Web UI: http://localhost:8089
"""

import random
from locust import HttpUser, task, between, constant


class RecSysUser(HttpUser):
    """
    推荐系统压测用户类
    
    模拟真实用户行为：
    1. 定期检查服务健康状态
    2. 发送推荐请求
    """
    
    # 用户等待时间：0.5-2秒（模拟用户思考时间）
    wait_time = between(0.5, 2.0)
    
    # 或者使用固定间隔（用于稳定压测）
    # wait_time = constant(1.0)
    
    @task(10)  # 权重：10（最频繁）
    def recommend(self):
        """发送推荐请求（核心测试任务）"""
        # 随机选择用户 ID（1-100）
        userid = random.randint(1, 100)
        
        self.client.post(
            "/ml/rec",
            json={"userid": userid},
            headers={"Content-Type": "application/json"},
            name="/ml/rec"  # 用于聚合统计
        )
    
    @task(1)  # 权重：1（较少执行）
    def health_check(self):
        """健康检查（辅助测试）"""
        self.client.get("/health", name="/health")
    
    @task(5)  # 权重：5（中等频率）
    def recommend_with_different_users(self):
        """使用不同用户ID测试（覆盖更多场景）"""
        # 使用特定的用户ID测试（包含有行为和无行为的用户）
        test_userids = [1, 5, 10, 50, 100, 999]
        userid = random.choice(test_userids)
        
        self.client.post(
            "/ml/rec",
            json={"userid": userid, "request_id": f"locust-{userid}-{random.randint(1, 9999)}"},
            headers={"Content-Type": "application/json"},
            name="/ml/rec [special-users]"
        )


class HeavyLoadUser(HttpUser):
    """
    高负载测试用户类（用于极端场景测试）
    
    特点：
    - 更短的等待时间
    - 更高的请求频率
    - 适合测试系统极限
    """
    
    # 短等待时间：0.1-0.5秒
    wait_time = between(0.1, 0.5)
    
    @task
    def continuous_recommend(self):
        """持续发送推荐请求"""
        userid = random.randint(1, 1000)
        self.client.post(
            "/ml/rec",
            json={"userid": userid},
            name="/ml/rec [heavy]"
        )


# 可选：配置测试参数
# if __name__ == "__main__":
#     import locust.stats
#     locust.stats.CSV_STATS_INTERVAL_SEC = 10  # CSV 统计间隔
#     locust.stats.STATS_LOG_INTERVAL_SEC = 5   # 日志统计间隔