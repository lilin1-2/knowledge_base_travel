"""
L0 最小可跑图：把"节点 + 边 + 状态"从抽象变成能跑的东西

运行（在项目根目录 knowledge_base 下）：
    python practice/step0_min_graph.py

预期输出见文件末尾注释。这段代码和项目里的 ImportGraphState / BaseNode 是同一个套路，
只是把业务换成了 +1 和拼接字符串，方便先看清楚"图是怎么跑的"。
"""

from typing import TypedDict

from langgraph.constants import END
from langgraph.graph import StateGraph


# 1. 状态：节点之间只通过它传数据（相当于档案袋）
class S(TypedDict, total=False):
    n: int      # 计数
    log: str    # 谁跑过的痕迹


# 2. 节点：一个普通函数，吃 state、吐"要改的键"
def node_a(state: S):
    return {"n": state.get("n", 0) + 1, "log": state.get("log", "") + "A"}


def node_b(state: S):
    return {"n": state["n"] + 10, "log": state["log"] + "B"}


# 3. 路由函数：读状态，返回"下一个节点的名字"（返回字符串，不执行节点）
def route_after_a(state: S) -> str:
    return "node_b" if state["n"] % 2 == 1 else END


# 4. 建图：先 add_node 注册名字，再用名字连边
graph = StateGraph(S)
graph.add_node("node_a", node_a)   # 名字 -> 函数
graph.add_node("node_b", node_b)
graph.set_entry_point("node_a")    # 等价于 add_edge(START, "node_a")
graph.add_conditional_edges("node_a", route_after_a, {"node_b": "node_b", END: END})
graph.add_edge("node_b", END)

# 5. 编译 + 执行
app = graph.compile()

if __name__ == "__main__":
    # 先看图的"结构"是不是你以为的样子：节点名、边、条件边
    print("--- 图结构 ---")
    app.get_graph().print_ascii()

    # stream_mode="values"：每跑完一个节点，吐一份"完整 state"
    print("\n--- 逐节点看 state ---")
    for event in app.stream({"n": 0}, stream_mode="values"):
        print(event)

    # invoke：只关心最终 state
    print("\n--- 一次性执行（只要最终结果）---")
    print(app.invoke({"n": 0}))

# 预期输出（逐节点那一段是确定的，图结构以你机器打印为准）：
# --- 逐节点看 state ---
# {'n': 0}
# {'n': 1, 'log': 'A'}
# {'n': 11, 'log': 'AB'}
#
# --- 一次性执行 ---
# {'n': 11, 'log': 'AB'}
