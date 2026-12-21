"""项目压测剧本（Locust）：模拟用户提问，压 /query 接口的完整处理耗时。

运行（在项目根目录，两个终端）：
    # 1) 启动被测服务（注意 PYTHONPATH=.，否则 import processor 会报错）
    PYTHONPATH=. .venv/Scripts/python.exe web/api/query_service.py

    # 2) 带界面压测，浏览器打开 http://localhost:8089 填并发用户数和爬坡
    .venv/Scripts/locust.exe -f practice/locustfile.py --host http://127.0.0.1:8001

    # 3) 无界面压测：50 并发、每秒加 5 个、压 2 分钟，导出 CSV 到 reports/
    mkdir -p reports
    .venv/Scripts/locust.exe -f practice/locustfile.py --host http://127.0.0.1:8001 \
        --headless -u 50 -r 5 -t 2m --csv reports/rag

    # 只验证 Locust 可用、不打模型（只请求 /health）：
    .venv/Scripts/locust.exe -f practice/locustfile.py --host http://127.0.0.1:8001 \
        --headless -u 5 -r 5 -t 10s --tags health

说明：
- 问答用 is_stream=false：接口会等完整答案生成后一次性返回，Locust 统计到的耗时
  才是「一次问答的完整耗时」；网页端实际用的 SSE 流式只是把同一套工作流逐段吐出来。
- 每次提问用新的 session_id，避免压测请求互相串历史。
- 会真实调用 LLM 并写入 MongoDB 历史，先用小并发（5~10 用户）试水；
  压测数据会留在历史记录里，必要时另写脚本清理 locust- 开头的 session。
- 三个问题取自项目自带示例，能命中知识库并触发完整「改写 → 检索 → 重排 → 生成」流程。
"""

import uuid

from locust import HttpUser, between, tag, task

QUESTIONS = [
    "HAK 180 烫金机怎么操作？",
    "迅饶网关这个东东，咋鼓捣上啊？",
    "老铁，那啥，华为MateBookB5这个东东，咋鼓捣上啊？",
]


class KBUser(HttpUser):
    wait_time = between(1, 3)
    host = "http://127.0.0.1:8001"

    @tag("health")
    @task(1)
    def health(self):
        self.client.get("/health", name="/health")

    @tag("ask")
    @task(3)
    def ask(self):
        session_id = f"locust-{uuid.uuid4().hex[:12]}"
        question = QUESTIONS[uuid.uuid4().int % len(QUESTIONS)]

        with self.client.post(
            "/query",
            json={"query": question, "session_id": session_id, "is_stream": False},
            name="/query [提问]",
            catch_response=True,
            timeout=180,
        ) as resp:
            if resp.status_code != 200:
                resp.failure(f"HTTP {resp.status_code}")
                return
            try:
                body = resp.json()
            except Exception:
                resp.failure("返回的不是 JSON")
                return
            if body.get("message") != "处理完成！" or body.get("error"):
                resp.failure(f"业务失败: {body.get('message')} {body.get('error') or ''}")
                return
            if not body.get("answer"):
                resp.failure("answer 为空")
