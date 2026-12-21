import operator
from typing import TypedDict, Annotated

from langgraph.graph import StateGraph
from langgraph.graph import END, START, StateGraph, add_messages

class S1(TypedDict):
    x: str
    log: Annotated[list, operator.add]

def node_a(state: S1) -> dict:
    print(" node_a 收到的完整 state: ", state)
    return{"x": state["x"] + "!", "log": ["a 跑过"]}

g1 = StateGraph(S1)
g1.add_node(node_a)
g1.add_edge(START,"node_a")
g1.add_edge("node_a", END)
app1 = g1.compile()

print(" 最终 state: ", app1.invoke({"x": "hi", "log": []}))


class S2(TypedDict):
    items: Annotated[list, operator.add]
    note: str

class S2b(TypedDict):
    items: list
    note: str

def first(state) -> dict:
    return {"items": ["A"], "note": "第一次"}

def second(state) -> dict:
    print(" second 看到的: ", state)
    return {"items": ["B"], "note": "第二次"}

g2 = StateGraph(S2)
g2.add_node(first)
g2.add_node(second)
g2.add_edge(START, "first")
g2.add_edge("first", "second")
g2.add_edge("second", END)
print(" items 挂了 operator.add: ", g2.compile().invoke({"items": [], "note": ""}))

g2b = StateGraph(S2b)
g2b.add_node(first)
g2b.add_node(second)
g2b.add_edge(START, "first")
g2b.add_edge("first", "second")
g2b.add_edge("second", END)
print(" items 没挂 reducer : ", g2b.compile().invoke({"items": [], "note": ""}))



















