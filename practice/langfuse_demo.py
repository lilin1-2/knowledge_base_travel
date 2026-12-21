"""Langfuse 最小连通性验证脚本（云版），运行前需在项目 .env 里配好三个变量：
LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY / LANGFUSE_BASE_URL

用项目自带的 .venv 运行：
    .venv/Scripts/python.exe practice/langfuse_demo.py
"""

from dotenv import load_dotenv

load_dotenv()

from langfuse import get_client, observe, propagate_attributes

langfuse = get_client()
print("auth_check:", langfuse.auth_check())  # 密钥被拒会抛 UnauthorizedError；没配密钥返回 False

DOCS = ["退款政策：订单支付后 30 天内可以申请全额退款。"]


@observe(name="retrieve", as_type="retriever")
def retrieve(question: str) -> list[str]:
    """检索步骤：入参、出参、耗时自动记录。"""
    return [doc for doc in DOCS if any(word in doc for word in question)]


@observe(name="generate", as_type="generation")
def generate(question: str, contexts: list[str]) -> str:
    """生成步骤：generation 会额外记录模型、token 用量与成本。"""
    return " ".join(contexts) or "知识库里没有相关内容。"


@observe(name="rag-answer")
def rag_answer(question: str, user_id: str, session_id: str) -> str:
    """一次完整问答 = 一条 trace；retrieve / generate 是它的子步骤。"""
    with propagate_attributes(user_id=user_id, session_id=session_id, tags=["demo"]):
        contexts = retrieve(question)
        answer = generate(question, contexts)
        langfuse.score_current_trace(name="faithfulness", value=0.9)  # 演示用固定分
        return answer


if __name__ == "__main__":
    print(rag_answer("退款要多久？", user_id="user_001", session_id="session_abc"))
    langfuse.flush()  # 脚本、CI、Serverless 结尾必须 flush；长跑服务不用
    print("已 flush，去 Langfuse 界面 Tracing 查看 rag-answer 调用树")
