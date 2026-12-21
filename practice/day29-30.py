# pip install langgraph langchain-core
# day29～30 串讲：六步把 LangGraph 从头走到「Agent 就是一张图」
# 不调任何模型，纯本地，输出可复现
import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, StateGraph, add_messages


# ============================================================
# 第 1 步：最小的图 —— 节点收到完整 state，只回自己要改的键
# ============================================================
print("=" * 20, "第 1 步：最小的图", "=" * 20)


class S1(TypedDict):
    x: str
    log: Annotated[list, operator.add]


def node_a(state: S1) -> dict:
    # 节点看到的是「整块黑板」，不是上一个节点的返回值
    print("  node_a 收到的完整 state：", state)
    # 只写自己要改的键：x 覆盖、log 追加（log 挂了 operator.add）
    return {"x": state["x"] + "!", "log": ["a 跑过"]}


g1 = StateGraph(S1)
g1.add_node(node_a)          # 节点名默认取函数名
g1.add_edge(START, "node_a")
g1.add_edge("node_a", END)
app1 = g1.compile()

print("  最终 state：", app1.invoke({"x": "hi", "log": []}))


# ============================================================
# 第 2 步：reducer —— 同一个键写两次，是覆盖还是合并
# ============================================================
print("\n" + "=" * 20, "第 2 步：reducer 决定合并规则", "=" * 20)


class S2(TypedDict):
    items: Annotated[list, operator.add]   # 累加
    note: str                              # 没注解 → 默认覆盖


class S2b(TypedDict):
    items: list                            # 这里故意不挂 reducer
    note: str


def first(state) -> dict:
    return {"items": ["A"], "note": "第一次"}


def second(state) -> dict:
    print("  second 看到的：", state)
    return {"items": ["B"], "note": "第二次"}


g2 = StateGraph(S2)
g2.add_node(first)
g2.add_node(second)
g2.add_edge(START, "first")
g2.add_edge("first", "second")
g2.add_edge("second", END)
print("  items 挂了 operator.add：", g2.compile().invoke({"items": [], "note": ""}))

# 同样的两个节点，换成没挂 reducer 的状态：列表被覆盖，只剩最后写的
g2b = StateGraph(S2b)
g2b.add_node(first)
g2b.add_node(second)
g2b.add_edge(START, "first")
g2b.add_edge("first", "second")
g2b.add_edge("second", END)
print("  items 没挂 reducer  ：", g2b.compile().invoke({"items": [], "note": ""}))


# ============================================================
# 第 3 步：条件边 —— 自己造循环，再用 recursion_limit 兜底
# ============================================================
print("\n" + "=" * 20, "第 3 步：条件边造循环", "=" * 20)


class S3(TypedDict):
    count: int
    path: Annotated[list, operator.add]


def work(state: S3) -> dict:
    print(f"  work 第 {state['count'] + 1} 次")
    return {"count": state["count"] + 1, "path": ["work"]}


def done(state: S3) -> dict:
    return {"path": ["done"]}


def route(state: S3) -> Literal["work", "done"]:
    # 路由函数只读状态，返回下一个节点的名字（或 END）
    return "work" if state["count"] < 3 else "done"


g3 = StateGraph(S3)
g3.add_node(work)
g3.add_node(done)
g3.add_edge(START, "work")
g3.add_conditional_edges("work", route)   # work 跑完由 route 决定去哪
g3.add_edge("done", END)
print("  循环结果：", g3.compile().invoke({"count": 0, "path": []}))


# 永远不会结束的循环：路由永远返回 work，只能靠引擎的 recursion_limit 拦住
def always_work(state: S3) -> Literal["work"]:
    return "work"


g3_bad = StateGraph(S3)
g3_bad.add_node(work)
g3_bad.add_edge(START, "work")
g3_bad.add_conditional_edges("work", always_work)
try:
    g3_bad.compile().invoke({"count": 0, "path": []}, config={"recursion_limit": 5})
except GraphRecursionError as e:
    print("  死循环被拦住：", type(e).__name__, "|", str(e).splitlines()[0])


# ============================================================
# 第 4 步：checkpointer —— 记忆、会话隔离、历史快照
# ============================================================
print("\n" + "=" * 20, "第 4 步：checkpointer 与 thread_id", "=" * 20)


class S4(TypedDict):
    messages: Annotated[list, add_messages]


def respond(state: S4) -> dict:
    # 假模型：把用户的话回声一遍，顺便数第几条
    n = len(state["messages"])
    last = state["messages"][-1].content
    return {"messages": [AIMessage(content=f"第 {n} 条收到：{last}")]}


g4 = StateGraph(S4)
g4.add_node(respond)
g4.add_edge(START, "respond")
g4.add_edge("respond", END)
app4 = g4.compile(checkpointer=InMemorySaver())

cfg_u1 = {"configurable": {"thread_id": "user-1"}}
cfg_u2 = {"configurable": {"thread_id": "user-2"}}

app4.invoke({"messages": [HumanMessage("你好")]}, config=cfg_u1)
app4.invoke({"messages": [HumanMessage("我叫小明")]}, config=cfg_u1)     # 同一个 thread
r_u2 = app4.invoke({"messages": [HumanMessage("你好")]}, config=cfg_u2)  # 换 thread

print("  user-1 的历史条数：", len(app4.get_state(cfg_u1).values["messages"]))
print("  user-2 的历史条数：", len(r_u2["messages"]), "（换 thread_id 就是新会话）")
print("  user-1 的历史快照（倒序，next 表示下一步该跑谁）：")
for snap in app4.get_state_history(cfg_u1):
    print("    ", snap.next, "|", [m.content for m in snap.values["messages"]])


# ============================================================
# 第 5 步：断点恢复 —— 第二个节点炸了，不想重跑第一个
# ============================================================
print("\n" + "=" * 20, "第 5 步：断点恢复", "=" * 20)


class S5(TypedDict):
    a: str
    b: str


calls = []


def step1(state: S5) -> dict:
    print("  step1 执行（只该跑一次）")
    return {"a": "第一步的成果"}


def step2(state: S5) -> dict:
    calls.append(1)
    if len(calls) == 1:                  # 第一次故意炸
        raise RuntimeError("假装网络断了")
    print("  step2 执行（第二次，成功）")
    return {"b": "第二步的成果"}


def step3(state: S5) -> dict:
    print("  step3 执行")
    return {}


g5 = StateGraph(S5)
g5.add_node(step1)
g5.add_node(step2)
g5.add_node(step3)
g5.add_edge(START, "step1")
g5.add_edge("step1", "step2")
g5.add_edge("step2", "step3")
g5.add_edge("step3", END)
app5 = g5.compile(checkpointer=InMemorySaver())
cfg5 = {"configurable": {"thread_id": "job-1"}}

try:
    app5.invoke({}, config=cfg5)
except RuntimeError as e:
    print("  崩了：", e)

snap = app5.get_state(cfg5)
print("  崩溃后的快照 values：", snap.values)
print("  下一步该跑：", snap.next)

print("  从断点续跑（invoke(None) 表示不重新给输入）：")
print("  最终：", app5.invoke(None, config=cfg5))


# ============================================================
# 第 6 步：Agent 就是一张图 —— 把 create_agent 拆开看
# ============================================================
print("\n" + "=" * 20, "第 6 步：手画一个 mini Agent", "=" * 20)


class S6(TypedDict):
    messages: Annotated[list, add_messages]
    steps: int


def add(a: int, b: int) -> int:
    return a + b


def model_node(state: S6) -> dict:
    # 假模型：第 0 轮说「我要调工具」，之后给最终答案
    if state["steps"] == 0:
        print("  [model] 决定调工具 add(2, 3)")
        return {
            "messages": [AIMessage(content="", tool_calls=[
                {"name": "add", "args": {"a": 2, "b": 3}, "id": "call_1", "type": "tool_call"}
            ])],
            "steps": 1,
        }
    print("  [model] 拿到工具结果，生成最终回答")
    return {"messages": [AIMessage(content="2 + 3 = 5")], "steps": state["steps"] + 1}


def tool_node(state: S6) -> dict:
    call = state["messages"][-1].tool_calls[0]
    result = add(**call["args"])
    print(f"  [tool] 执行 add，返回 {result}")
    return {"messages": [ToolMessage(content=str(result), tool_call_id=call["id"])]}


def should_continue(state: S6) -> Literal["tools", "__end__"]:
    # 这就是 create_agent 里那个「要不要再转一圈」的条件边
    return "tools" if state["messages"][-1].tool_calls else END


g6 = StateGraph(S6)
g6.add_node("model", model_node)
g6.add_node("tools", tool_node)
g6.add_edge(START, "model")
g6.add_conditional_edges("model", should_continue, {"tools": "tools", "__end__": END})
g6.add_edge("tools", "model")          # 工具跑完回模型，形成循环
result = g6.compile().invoke({"messages": [HumanMessage("2+3 等于几")], "steps": 0})

print("  最终消息序列：")
for m in result["messages"]:
    print(f"    {type(m).__name__}: {m.content or '(tool_calls)'}")

print("\n一句话：create_agent = 上面这张图 + 真模型 + 真工具 + checkpointer。")
