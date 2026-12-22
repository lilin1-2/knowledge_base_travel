"""旅游知识库 v1.1 压测脚本（Locust）。

默认每个虚拟用户先用测试账号登录（Cookie 会话），再执行登录后的真实接口：
- 只读链路压测（推荐生成报告用，不消耗 LLM 额度）：
    uvx locust -f practice/locustfile.py --host http://127.0.0.1:8001 \
        --headless -u 3 -r 1 -t 15s --tags health,read \
        --html docs/perf/locust-report.html
- 完整问答压测（会真实调用 LLM 并写入该测试账号的历史/查询日志，小并发）：
    uvx locust -f practice/locustfile.py --host http://127.0.0.1:8001 \
        --headless -u 2 -r 1 -t 30s --tags health,ask \
        --html docs/perf/locust-report.html

账号通过环境变量传入（默认使用演示测试账号；不存在时请先在登录页注册）：
    set LOCUST_USERNAME=locust_demo
    set LOCUST_PASSWORD=locust123456

说明：报告只保存统计结果；不要把 cookie.txt 或真实账号密码写进仓库。
"""
import os
import uuid

from locust import HttpUser, between, tag, task


QUESTIONS = [
    "三亚有哪些必去景点？",
    "从北京到三亚怎么去？",
    "三亚4日游怎么安排？",
    "三亚住哪个区域比较方便？",
]
USERNAME = os.getenv("LOCUST_USERNAME", "locust_demo")
PASSWORD = os.getenv("LOCUST_PASSWORD", "locust123456")


class TravelKBUser(HttpUser):
    wait_time = between(1, 3)
    host = "http://127.0.0.1:8001"

    def on_start(self):
        self.login()

    def login(self):
        with self.client.post(
            "/auth/login",
            json={"username": USERNAME, "password": PASSWORD},
            name="/auth/login [登录]",
            catch_response=True,
            timeout=20,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"登录失败 HTTP {resp.status_code}: {resp.text[:200]}")
                from locust.exception import StopUser
                raise StopUser()

    @tag("health")
    @task(2)
    def health(self):
        self.client.get("/health", name="/health")

    @tag("read")
    @task(3)
    def history_sessions(self):
        with self.client.get(
            "/api/history/sessions",
            params={"page": 1, "page_size": 20},
            name="/api/history/sessions [我的历史会话]",
            catch_response=True,
            timeout=30,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            else:
                body = resp.json()
                if not isinstance(body, dict) or "items" not in body:
                    resp.failure("返回结构缺少 items")

    @tag("read")
    @task(3)
    def query_logs(self):
        with self.client.get(
            "/api/logs/queries",
            params={"page": 1, "page_size": 20},
            name="/api/logs/queries [我的查询日志]",
            catch_response=True,
            timeout=30,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
            else:
                body = resp.json()
                if not isinstance(body, dict) or "items" not in body:
                    resp.failure("返回结构缺少 items")

    @tag("ask")
    @task(1)
    def ask(self):
        session_id = f"locust-{uuid.uuid4().hex[:12]}"
        question = QUESTIONS[uuid.uuid4().int % len(QUESTIONS)]
        with self.client.post(
            "/query",
            json={"query": question, "session_id": session_id, "is_stream": False},
            name="/query [旅游问答]",
            catch_response=True,
            timeout=180,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}: {resp.text[:200]}")
                return
            try:
                body = resp.json()
            except Exception:
                resp.failure("返回的不是 JSON")
                return
            if body.get("error"):
                resp.failure(f"业务错误: {body.get('error')}")
            elif not body.get("answer"):
                resp.failure("answer 为空")
