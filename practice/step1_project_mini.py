"""
L0.5 用你熟悉的「函数式」写法，把今天的项目主图先跑一遍

为什么先写这个：
    你在 01-day29到30-一条线.py 里学的六步，节点都是普通函数 def node(state) -> dict。
    而项目里节点是「类 + __call__」，看着像另一套东西，其实只是同一件事换了层皮。
    先在这里用函数式把「导入主图」跑通，再把它改写成 BaseNode 子类，今天作业就过半了。

对应项目的简化：
    真项目： entry -> (pdf? pdf_to_md) -> md_img -> split -> item_name -> embedding -> milvus -> END
    这里：   entry -> (pdf? pdf_to_md) -> split -> embedding -> END
    （去掉的 3 个节点业务是调模型/入库，跟「图怎么跑」无关，先不写）

运行（项目根目录 knowledge_base 下）：
    python practice/step1_project_mini.py
"""

from typing import Literal, TypedDict

from langgraph.constants import END
from langgraph.graph import StateGraph


# ============================================================
# 1. 状态：只挑项目里这条线真正用到的字段（对应 state.py 的子集）
#    total=False：字段可以先不写，用到时 state.get 拿 None / 默认值
# ============================================================
class MiniState(TypedDict, total=False):
    import_file_path: str
    file_title: str
    is_pdf_read_enabled: bool
    is_md_read_enabled: bool
    pdf_path: str
    md_path: str
    md_content: str
    chunks: list


# ============================================================
# 2. 四个节点：每个都是「吃 state、吐要改的键」的普通函数
#    注意这里故意不做「文件是否存在」的检查，为了脱离真实文件也能跑
# ============================================================
def node_entry(state: MiniState) -> dict:
    path = state.get("import_file_path", "")
    if not path:
        raise ValueError("import_file_path 为空")          # 项目里是 StateFieldError

    suffix = path[path.rfind("."):]                        # 项目里用 Path(path).suffix
    title = path.split("/")[-1].rsplit(".", 1)[0]          # 项目里用 Path(path).stem

    if suffix == ".pdf":
        return {"is_pdf_read_enabled": True, "pdf_path": path, "file_title": title}
    if suffix == ".md":
        return {"is_md_read_enabled": True, "md_path": path, "file_title": title}
    raise ValueError(f"不支持的后缀：{suffix}")             # 项目里是 ValidationError


def node_pdf_to_md(state: MiniState) -> dict:
    # 真项目里这一步是 MinerU 把 PDF 解析成 Markdown，这里用假内容代替
    return {
        "md_path": state["pdf_path"].rsplit(".", 1)[0] + ".md",
        "md_content": f"# {state['file_title']}\n\n这是从 PDF 转换来的正文。",
    }


def node_document_split(state: MiniState) -> dict:
    # 真项目是按标题/长度切，这里每 12 个字一段，只为看到 chunks 变长
    content = state.get("md_content", "")
    return {"chunks": [content[i:i + 12] for i in range(0, len(content), 12)]}


def node_bge_embedding(state: MiniState) -> dict:
    # 真项目里调 BGE-M3 出 1024 维向量，这里只打印条数
    print(f"    [embedding] 收到 {len(state['chunks'])} 个切片，假装转成向量")
    return {}


# ============================================================
# 3. 路由：只读 state，返回字符串（和项目 route_after_entry 一模一样）
# ============================================================
def route_after_entry(state: MiniState) -> Literal["node_pdf_to_md", "node_document_split"]:
    if state.get("is_pdf_read_enabled"):
        return "node_pdf_to_md"
    return "node_document_split"


# ============================================================
# 4. 建图：六步，和项目 build_graph 逐个对应
# ============================================================
g = StateGraph(MiniState)                                  # ① 状态类型
g.add_node("node_entry", node_entry)                       # ② 注册节点（项目这里传的是类实例）
g.add_node("node_pdf_to_md", node_pdf_to_md)
g.add_node("node_document_split", node_document_split)
g.add_node("node_bge_embedding", node_bge_embedding)
g.set_entry_point("node_entry")                            # ③ 入口
g.add_conditional_edges(                                   # ④ 条件边：第三参是「返回值 -> 节点名」
    "node_entry",
    route_after_entry,
    {"node_pdf_to_md": "node_pdf_to_md", "node_document_split": "node_document_split"},
)
g.add_edge("node_pdf_to_md", "node_document_split")        # ⑤ 直连边
g.add_edge("node_document_split", "node_bge_embedding")
g.add_edge("node_bge_embedding", END)
app = g.compile()                                          # ⑥ 编译

if __name__ == "__main__":
    for path in ["D:/doc/hak180产品安全手册.pdf", "D:/doc/产品说明.md"]:
        print(f"\n===== 输入：{path} =====")
        for step, event in enumerate(app.stream({"import_file_path": path}, stream_mode="values")):
            print(f"  [{step}] {event}")
