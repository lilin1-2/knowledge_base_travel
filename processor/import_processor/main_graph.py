from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.import_processor.nodes.a_node_entry import NodeEntry
from processor.import_processor.nodes.b_node_pdf_to_md import NodePDFToMD
from processor.import_processor.nodes.c_node_md_img import NodeMDImg
from processor.import_processor.nodes.d_node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.e_node_item_name_recognition import NodeItemNameRecognition
from processor.import_processor.nodes.f_node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.g_node_import_milvus import NodeImportMilvus
from processor.import_processor.state import ImportGraphState


class KBImportWorkflow:
    """导入工作流：入口分流 -> 解析 -> 切分 -> 主体识别 -> 向量化 -> 入库"""

    def __init__(self, config=None):
        # 编译好的图缓存在这里，避免每次调用 run 都重新 build
        self._compiled_graph = None

    def run(self, state: ImportGraphState, stream: bool = False):
        print("KBImportWorkflow is running...")
        if stream:
            # updates 模式：每执行完一个节点，吐出 {节点名: 该节点更新}，供导入服务记录节点进度
            return self.graph.stream(state, stream_mode="updates")
        else:
            # invoke：跑到底，只返回最终 state
            return self.graph.invoke(state)

    @property
    def graph(self):
        # 懒加载：第一次访问 self.graph 时才真正 build + compile
        print("graph is creating...")
        if self._compiled_graph is None:
            self._compiled_graph = self.build_graph()
        return self._compiled_graph

    def build_graph(self):
        # 1 创建图：告诉它 state 长什么样
        graph_builder = StateGraph(ImportGraphState)

        # 2 设置节点：名字只是节点在图里的标签，和节点自己的 name 属性可以不同
        graph_builder.add_node("a_node_entry", NodeEntry())
        graph_builder.add_node("b_node_pdf_to_md", NodePDFToMD())
        graph_builder.add_node("c_node_md_img", NodeMDImg())
        graph_builder.add_node("d_node_document_split", NodeDocumentSplit())
        graph_builder.add_node("e_node_item_name_recognition", NodeItemNameRecognition())
        graph_builder.add_node("f_node_bge_embedding", NodeBGEEmbedding())
        graph_builder.add_node("g_node_import_milvus", NodeImportMilvus())

        # 3 设置边
        # 3.1 入口：图从 a_node_entry 开始
        graph_builder.set_entry_point("a_node_entry")

        # 3.2 条件边：入口执行完，由 route_after_entry 看 state 决定下一个是谁
        #     第三个参数是映射表：路由函数返回的字符串 -> 真实节点名（含特殊值 END）
        graph_builder.add_conditional_edges(
            "a_node_entry",
            self.route_after_entry,
            {
                "b_node_pdf_to_md": "b_node_pdf_to_md",
                "c_node_md_img": "c_node_md_img",
                END: END,
            },
        )

        # 3.3 普通边：一条直线走到底
        graph_builder.add_edge("b_node_pdf_to_md", "c_node_md_img")
        graph_builder.add_edge("c_node_md_img", "d_node_document_split")
        graph_builder.add_edge("d_node_document_split", "e_node_item_name_recognition")
        graph_builder.add_edge("e_node_item_name_recognition", "f_node_bge_embedding")
        graph_builder.add_edge("f_node_bge_embedding", "g_node_import_milvus")
        # 老师版没写这行（无出边的节点默认就是终点），写上更明确，两种都能跑
        graph_builder.add_edge("g_node_import_milvus", END)

        # 4 编译：把图纸变成可执行的机器
        graph = graph_builder.compile()

        return graph

    @staticmethod
    def route_after_entry(state: ImportGraphState):
        """入口路由：只读 state，不改 state，返回值必须是映射表里的键"""
        print("route_after_entry is running, 判断是 pdf 还是 md 的路由...")
        if state.get("is_pdf_read_enabled"):
            return "b_node_pdf_to_md"
        elif state.get("is_md_read_enabled"):
            return "c_node_md_img"
        else:
            print("路由判断用户上传的文档既不是 pdf 又不是 md，直接结束工作流...")
            return END


if __name__ == "__main__":
    workflow = KBImportWorkflow()

    # 换成你自己电脑上真实存在的文件路径
    #init_state = {"import_file_path": r"D:\尚硅谷\安装包\资料\LangGraph-课件\LangChain vs LangGraph.md"}
    # 想试 pdf 链路就把上面那行注释掉，打开下面这行
    #init_state = {"import_file_path": r"D:\尚硅谷\安装包\资料\掌柜智库课件1015\掌柜智库课件1015\2.资料\04-设备手册汇总\doc\室内无线网关的用户手册.pdf"}
    init_state = {"import_file_path": r"D:\尚硅谷\安装包\资料\掌柜智库课件1015\掌柜智库课件1015\2.资料\04-设备手册汇总\doc\万用表RS-12的使用.pdf"}
    # init_state = {"import_file_path": r""}
    # init_state = {"import_file_path": r""}
    # init_state = {"import_file_path": r""}
    # invoke 方式：跑完只打印最终 state
    for i, event in enumerate(workflow.run(init_state, stream=True)):
        print(f"===== 第 {i} 个 event =====")
        for k, v in event.items():
            print(f"  {k:22} = {str(v)[:70]}")
