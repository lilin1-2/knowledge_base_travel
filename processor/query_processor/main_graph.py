import pprint

from langgraph.constants import START
from langgraph.graph import StateGraph

from processor.query_processor.nodes.a_node_item_name_confirm import NodeItemNameConfirm
from processor.query_processor.nodes.b_node_search_embedding import NodeSearchEmbedding
from processor.query_processor.nodes.c_node_search_embedding_hyde import NodeSearchEmbeddingHyde
from processor.query_processor.nodes.d_node_web_search_mcp import NodeWebSearchMcp
from processor.query_processor.nodes.e_node_rrf import NodeRrf
from processor.query_processor.nodes.f_node_rerank import NodeRerank
from processor.query_processor.nodes.g_node_answer_output import NodeAnswerOutput
from processor.query_processor.state import QueryGraphState


class KBQueryWorkflow:

    # 构造
    def __init__(self):
        print("构造检索工作流...")
        self.workflow = StateGraph(QueryGraphState)
        self._init_nodes()
        self._regist_nodes()
        self._setup_routes()
        self._compiled_graph = None

    # 运行
    def run(self, init_state: QueryGraphState, stream: bool = False) -> QueryGraphState:
        print("检索工作流，运行图，...")
        if not self._compiled_graph:
            self.compile()  # 编译图
        if stream:
            return self._compiled_graph.stream(init_state)
        else:
            return self._compiled_graph.invoke(init_state)

    # 初始化节点
    def _init_nodes(self):
        print("初始化节点...")
        self.a_node_item_name_confirm = NodeItemNameConfirm()
        self.b_node_search_embedding = NodeSearchEmbedding()
        self.c_node_search_embedding_hyde = NodeSearchEmbeddingHyde()
        self.d_node_web_search_mcp = NodeWebSearchMcp()
        self.e_node_rrf = NodeRrf()
        self.f_node_rerank = NodeRerank()
        self.g_node_answer_output = NodeAnswerOutput()

    # 注册节点
    def _regist_nodes(self):
        print("注册节点...")
        self.workflow.add_node("a_node_item_name_confirm", self.a_node_item_name_confirm)
        self.workflow.add_node("b_node_search_embedding", self.b_node_search_embedding)
        self.workflow.add_node("c_node_search_embedding_hyde", self.c_node_search_embedding_hyde)
        self.workflow.add_node("d_node_web_search_mcp", self.d_node_web_search_mcp)
        self.workflow.add_node("e_node_rrf", self.e_node_rrf)
        self.workflow.add_node("f_node_rerank", self.f_node_rerank)
        self.workflow.add_node("g_node_answer_output", self.g_node_answer_output)

    # 注册边
    def _setup_routes(self):
        print("注册边...")

        # 起始边
        self.workflow.add_edge(START, "a_node_item_name_confirm")

        # 条件边
        self.workflow.add_conditional_edges(
            "a_node_item_name_confirm",
            self._route_after_item_name_confirm,
            {
                "b_node_search_embedding": "b_node_search_embedding",
                "c_node_search_embedding_hyde": "c_node_search_embedding_hyde",
                "d_node_web_search_mcp": "d_node_web_search_mcp",
                "g_node_answer_output": "g_node_answer_output",
            }
        )

        # 普通边
        self.workflow.add_edge("b_node_search_embedding", "e_node_rrf")
        self.workflow.add_edge("c_node_search_embedding_hyde", "e_node_rrf")
        # d 不参与 e 的融合，但必须连到 e 上做"汇合点"：
        # e 等 b/c/d 三个兄弟节点都完成才执行，f 才能拿到 d 写的 web_search_docs。
        # 如果直接 d->f、e->f，d 比 e 慢时 f 会被触发两次（InvalidUpdateError）
        self.workflow.add_edge("d_node_web_search_mcp", "e_node_rrf")
        self.workflow.add_edge("e_node_rrf", "f_node_rerank")
        self.workflow.add_edge("f_node_rerank", "g_node_answer_output")

    # 路由
    def _route_after_item_name_confirm(self, state: QueryGraphState):
        print("条件边...")
        if state.get("answer"):
            print("没有识别到意图...")
            return "g_node_answer_output"  # 没有识别到意图
        else:
            print("识别到意图...")
            return ["b_node_search_embedding", "c_node_search_embedding_hyde", "d_node_web_search_mcp"]  # 有识别到意图

    # 编译图
    def compile(self):
        print("检索流程，编译图...")
        if not self._compiled_graph:
            self._compiled_graph = self.workflow.compile()
        return self._compiled_graph

if __name__ == "__main__":
    workflow = KBQueryWorkflow()
    init_state = {
        "session_id": "debug_002",
        "original_query": "迅饶网关这个东东，咋鼓捣上啊？",
    }
    # 这几个字段是 a 节点的产出，event 里只打它们就够看
    KEY_FIELDS = ("message_id", "item_names", "rewritten_query", "answer")

    for i, res in enumerate(workflow.run(init_state, stream=True)):
        print(f"\n===== 第 {i} 个 event =====")
        # 默认 stream_mode="updates"：每个 event 是 {"节点名": 该节点对 state 的更新}
        for node_name, update in res.items():
            if not isinstance(update, dict):
                print(f"  [{node_name}] -> {update}")
                continue

            brief = {k: update[k] for k in KEY_FIELDS if k in update}
            if brief:
                print(f"  [{node_name}] 关键字段：")
                pprint.pprint(brief, width=100, sort_dicts=False)
            else:
                # 其他节点（空壳）：只打一句，说明它本次返回了几个字段
                print(f"  [{node_name}] 已执行（本次返回 {len(update)} 个字段）")