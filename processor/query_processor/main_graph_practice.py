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
    def __init__(self):
        print("构造检索工具流...")
        #StateGraph：负责创建工作流
        #QueryGraphState规定工作流中传递的数据结构
        #self.workflow保存创建好的工作流对象
        self.workflow = StateGraph(QueryGraphState)
        self._init_nodes()
        self._regist_nodes()
        self._setup_routes()
        self._compiled_graph = None

    def run(self, init_state: QueryGraphState, stream: bool = False) -> QueryGraphState:
        print("检索工作流，运行图...")
        if self._compiled_graph is None:
            self.compile()
        if stream:
            return self._compiled_graph.stream(init_state)
        else:
            return self._compiled_graph.invoke(init_state)

    def _init_nodes(self):
        print("初始化节点...")
        #创建一个(NodeItemNameConfirm())实例，并将它保存到当前对象的属性中
        self.a_node_item_name_confirm = NodeItemNameConfirm()
        self.b_node_search_embedding = NodeSearchEmbedding()
        self.c_node_search_embedding_hyde = NodeSearchEmbeddingHyde()
        self.d_node_web_search_mcp = NodeWebSearchMcp()
        self.e_node_rrf = NodeRrf()
        self.f_node_rerank = NodeRerank()
        self.g_node_answer_output = NodeAnswerOutput()

    def _regist_nodes(self):
        print("注册节点...")
        #add_nide()将已经创建好的接待你对象注册到LangGraph中，并为它指定名称
        self.workflow.add_node("a_node_item_name_confirm", self.a_node_item_name_confirm)
        self.workflow.add_node("b_node_search_embedding", self.b_node_search_embedding)
        self.workflow.add_node("c_node_search_embedding_hyde", self.c_node_search_embedding_hyde)
        self.workflow.add_node("d_node_web_search_mcp", self.d_node_web_search_mcp)
        self.workflow.add_node("e_node_rrf", self.e_node_rrf)
        self.workflow.add_node("f_node_rerank", self.f_node_rerank)
        self.workflow.add_node("g_node_answer_output", self.g_node_answer_output)

    def _setup_routes(self):
        print("注册边...")
        #工作流启动后，第一个执行的节点
        self.workflow.add_edge(START, "a_node_item_name_confirm")
        #条件边add_conditional_edges
        self.workflow.add_conditional_edges(
            "a_node_item_name_confirm",
            #传入路由函数,根据当前状态，并决定下一步执行哪个或哪些节点
            self._route_after_item_name_confirm,
            {
                "b_node_search_embedding": "b_node_search_embedding",
                "c_node_search_embedding_hyde": "c_node_search_embedding_hyde",
                "d_node_web_search_mcp": "d_node_web_search_mcp",
                "g_node_answer_output": "g_node_answer_output",
            }
        )

        self.workflow.add_edge("b_node_search_embedding", "e_node_rrf")
        self.workflow.add_edge("c_node_search_embedding_hyde", "e_node_rrf")
        self.workflow.add_edge("d_node_web_search_mcp", "e_node_rrf")
        self.workflow.add_edge("e_node_rrf", "f_node_rerank")
        self.workflow.add_edge("f_node_rerank", "g_node_answer_output")

    #真正的路由函数
    def _route_after_item_name_confirm(self, state: QueryGraphState):
        print("条件边...")
        if state.get("answer"):
            print("没有识别到意图...")
            return "g_node_answer_output"
        else:
            print("识别到意图...")
            return ["b_node_search_embedding", "c_node_search_embedding_hyde", "d_node_web_search_mcp"]
    #检查并且组装流程图，让它变成可以运行的程序
    def compile(self):
        print("检索流程，编译图...")
        #只有还没有编译过，才执行编译
        if self._compiled_graph is None:
            self._compiled_graph = self.workflow.compile()
        return self._compiled_graph


if __name__ == "__main__":
    #自动调用__init__()，初始化整个工作流
    workflow = KBQueryWorkflow()
    #提供工作流运行所需的初始化状态数据
    init_state = {
        "session_id": "123",
        "original_query": "老铁，那啥，华为MateBookB5这个东东，咋鼓捣上啊？",
    }
    for i, res in enumerate(workflow.run(init_state, stream=True)):
        print(f"===== 第 {i} 个 event =====")
        for k in ("session_id", "item_names", "rewritten_query", "answer"):
            if k in res:
                print(f"  {k} = {str(res[k])[:100]}")
