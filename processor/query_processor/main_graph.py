import pprint

from langgraph.constants import START
from langgraph.graph import StateGraph

from processor.query_processor.nodes.a_node_item_name_confirm import NodeItemNameConfirm
from processor.query_processor.nodes.b_node_search_embedding import NodeSearchEmbedding
from processor.query_processor.nodes.e_node_rrf import NodeRrf
from processor.query_processor.nodes.f_node_rerank import NodeRerank
from processor.query_processor.nodes.g_node_answer_output import NodeAnswerOutput
from processor.query_processor.state import QueryGraphState


class KBQueryWorkflow:
    """旅游知识库检索工作流：a(意图识别) -> b(向量检索) -> e(RRF) -> f(重排) -> g(生成)。

    c(HyDE)、d(联网 MCP) 节点不注册、不路由，源文件保留但不参与运行。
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
        self.e_node_rrf = NodeRrf()
        self.f_node_rerank = NodeRerank()
        self.g_node_answer_output = NodeAnswerOutput()

    def _regist_nodes(self):
        print("注册节点...")
        self.workflow.add_node("a_node_item_name_confirm", self.a_node_item_name_confirm)
        self.workflow.add_node("b_node_search_embedding", self.b_node_search_embedding)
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
                "g_node_answer_output": "g_node_answer_output",
            },
        )
        self.workflow.add_edge("b_node_search_embedding", "e_node_rrf")
        self.workflow.add_edge("e_node_rrf", "f_node_rerank")
        self.workflow.add_edge("f_node_rerank", "g_node_answer_output")

    def _route_after_item_name_confirm(self, state: QueryGraphState):
        print("条件边...")
        if state.get("answer"):
            print("已有澄清/范围说明，跳转到答案输出...")
            return "g_node_answer_output"
        print("识别到旅游知识项，进入本地检索...")
        return "b_node_search_embedding"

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
