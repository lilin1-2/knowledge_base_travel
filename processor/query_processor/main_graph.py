import pprint

from langgraph.constants import START
from langgraph.graph import StateGraph

from processor.query_processor.nodes.a_node_item_name_confirm import NodeItemNameConfirm
from processor.query_processor.nodes.b_node_search_embedding import NodeSearchEmbedding
from processor.query_processor.nodes.d_node_web_search_mcp import NodeWebSearchMcp
from processor.query_processor.nodes.e_node_rrf import NodeRrf
from processor.query_processor.nodes.f_node_rerank import NodeRerank
from processor.query_processor.nodes.g_node_answer_output import NodeAnswerOutput
from processor.query_processor.state import QueryGraphState


class KBQueryWorkflow:
    """旅游知识库检索工作流：a(问题改写) -> [b(全局向量检索) || d(可选联网搜索)] -> e(RRF) -> f(重排) -> g(生成)。

    不再按资料主题提取/过滤/澄清，所有本地资料切片都在全局范围内召回。
    c(HyDE) 节点不注册、不路由；d(联网 MCP) 默认关闭，仅当 enable_web_search=True 时与 b 并行执行。
    d 不参与 RRF 融合，但连到 e 作为并行汇合点，e 等待 b/d 都完成后再交给 f 统一重排。
    """

    def __init__(self):
        print("构造检索工作流...")
        self.workflow = StateGraph(QueryGraphState)
        self._init_nodes()
        self._regist_nodes()
        self._setup_routes()
        self._compiled_graph = None

    def run(self, init_state: QueryGraphState, stream: bool = False) -> QueryGraphState:
        print("检索工作流，运行图，...")
        if not self._compiled_graph:
            self.compile()
        if stream:
            return self._compiled_graph.stream(init_state)
        return self._compiled_graph.invoke(init_state)

    def _init_nodes(self):
        print("初始化节点...")
        self.a_node_item_name_confirm = NodeItemNameConfirm()
        self.b_node_search_embedding = NodeSearchEmbedding()
        self.d_node_web_search_mcp = NodeWebSearchMcp()
        self.e_node_rrf = NodeRrf()
        self.f_node_rerank = NodeRerank()
        self.g_node_answer_output = NodeAnswerOutput()

    def _regist_nodes(self):
        print("注册节点...")
        self.workflow.add_node("a_node_item_name_confirm", self.a_node_item_name_confirm)
        self.workflow.add_node("b_node_search_embedding", self.b_node_search_embedding)
        self.workflow.add_node("d_node_web_search_mcp", self.d_node_web_search_mcp)
        self.workflow.add_node("e_node_rrf", self.e_node_rrf)
        self.workflow.add_node("f_node_rerank", self.f_node_rerank)
        self.workflow.add_node("g_node_answer_output", self.g_node_answer_output)

    def _setup_routes(self):
        print("注册边...")
        self.workflow.add_edge(START, "a_node_item_name_confirm")
        self.workflow.add_conditional_edges(
            "a_node_item_name_confirm",
            self._route_after_item_name_confirm,
            {
                "b_node_search_embedding": "b_node_search_embedding",
                "d_node_web_search_mcp": "d_node_web_search_mcp",
                "g_node_answer_output": "g_node_answer_output",
            },
        )
        self.workflow.add_edge("b_node_search_embedding", "e_node_rrf")
        self.workflow.add_edge("d_node_web_search_mcp", "e_node_rrf")
        self.workflow.add_edge("e_node_rrf", "f_node_rerank")
        self.workflow.add_edge("f_node_rerank", "g_node_answer_output")

    def _route_after_item_name_confirm(self, state: QueryGraphState):
        print("条件边...")
        # a 节点守卫已给出固定回答（澄清/实时信息/未收录）：直接到 g 输出，不检索
        if state.get("answer"):
            print("守卫短路：进入 g_node_answer_output")
            return "g_node_answer_output"
        # 始终先做全局本地检索；开启联网搜索时并行调用 MCP，绝不做主题对齐/澄清短路
        routes = ["b_node_search_embedding"]
        if state.get("enable_web_search"):
            routes.append("d_node_web_search_mcp")
        print(f"进入检索节点：{routes}")
        return routes

    def compile(self):
        print("检索流程，编译图...")
        if not self._compiled_graph:
            self._compiled_graph = self.workflow.compile()
        return self._compiled_graph


if __name__ == "__main__":
    workflow = KBQueryWorkflow()
    init_state = {
        "session_id": "debug_travel_001",
        "original_query": "三亚有哪些必去景点？",
        "is_stream": False,
    }
    result = workflow.run(init_state, stream=False)
    print(result.get("answer"))
    print(result.get("sources"))
