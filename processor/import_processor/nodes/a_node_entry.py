'''

###########################################   第一版   ####################################

# processor/import_processor/nodes/a_node_entry.py
import logging
from pathlib import Path

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import (
    FileProcessingError,      # 文件不存在 / 读写失败
    StateFieldError,          # state 里字段缺失或为空
    ValidationError,          # 后缀不支持
)
from processor.import_processor.state import ImportGraphState


class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    """
    name = "node_entry"        # 类属性：BaseNode.__init__ 用它建 logger，不能写进 __init__

    def process(self, state: ImportGraphState):

        # 1. 从 state 取路径：用 .get 不用 []，因为 total=False 的字段可能压根没写
        import_file_path = state.get("import_file_path")
        if not import_file_path:
            raise StateFieldError(field_name="import_file_path", expected_type=str)

        # 2. 转成 Path 对象：后面要反复用 .exists() / .suffix / .stem
        path = Path(import_file_path)
        if not path.exists():
            raise StateFieldError(field_name="文件不存在...")

        # 3. 按后缀打标记（TODO：三个分支，标记要能区分“是 PDF 还是 MD”）
        if path.suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif path.suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        # 4. 取标题（不带扩展名），后面当元数据用
        state["file_title"] = path.stem  # hak180使用说明书
        state["file_dir"] = r"D:\尚硅谷\项目\knowledge_base\output" #输出目录

        return state


if __name__ == "__main__":
    setup_logging()                     # 打开日志，你才能看到“开始/完成”两行

    node_entry = NodeEntry()
    cases = [
        r"D:\尚硅谷\安装包\资料\LangGraph-课件\LangChain vs LangGraph.md",   # 换成你机器上真实存在的 .md
        r"D:\尚硅谷\安装包\资料\掌柜智库课件1015\掌柜智库课件1015\2.资料\04-设备手册汇总\doc\hak180产品安全手册.pdf",
        r"D:\doc\a.txt",                                                    # 不存在的 .txt：先触发“文件不存在”才对
        {},                                                                 # 空 state
    ]

    for case in cases:
        init_state = {"import_file_path": case} if case else {}
        try:
            result = node_entry(init_state)     # 调的是 __call__，不是你写的 process
            print("成功 ->", result.get("is_pdf_read_enabled"), result.get("is_md_read_enabled"), result.get("file_title"))
        except Exception as e:
            print("异常 ->", type(e).__name__, "|", e)
'''


'''


###########################################   第二版   ####################################
# processor/import_processor/nodes/a_node_entry.py
from pathlib import Path

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import (
    FileProcessingError,   # 文件不存在 / 读写失败 / 目录创建失败
    StateFieldError,       # state 里字段缺失或为空
    ValidationError,       # 后缀不支持
)
from processor.import_processor.state import ImportGraphState


class NodeEntry(BaseNode):
    """
    入口节点：任务分发

    职责：
    1. 从 state 读取 import_file_path，校验非空。
    2. 转为 Path 对象，校验文件存在。
    3. 先重置两个分支标记，再按后缀打标记：
       .pdf → is_pdf_read_enabled / pdf_path
       .md  → is_md_read_enabled  / md_path
       其他后缀直接抛 ValidationError，不静默放过。
       注意：这里抛错之后，主图 route_after_entry 的 else 不会再被"非法后缀"命中，
       那个 else 只剩一种兜底场景 —— state 被外部直接构造、没经过本节点。
    4. 提取 file_title（不带扩展名的文件名），供后续元数据使用。
    5. 设置 file_dir（项目根下的 output），目录不存在时自动创建。
       因此下游节点不必再关心目录是否存在。
    """

    # processor/import_processor/nodes/a_node_entry.py
    from pathlib import Path

    from processor.import_processor.base import BaseNode, setup_logging
    from processor.import_processor.exceptions import (
        FileProcessingError,  # 文件不存在 / 读写失败 / 目录创建失败
        StateFieldError,  # state 里字段缺失或为空
        ValidationError,  # 后缀不支持
    )
    from processor.import_processor.state import ImportGraphState

    class NodeEntry(BaseNode):
        """
        入口节点：任务分发

        职责：
        1. 从 state 读取 import_file_path，校验非空。
        2. 转为 Path 对象，校验文件存在。
        3. 先重置两个分支标记，再按后缀打标记：
           .pdf → is_pdf_read_enabled / pdf_path
           .md  → is_md_read_enabled  / md_path
           其他后缀直接抛 ValidationError，不静默放过。
           注意：这里抛错之后，主图 route_after_entry 的 else 不会再被"非法后缀"命中，
           那个 else 只剩一种兜底场景 —— state 被外部直接构造、没经过本节点。
        4. 提取 file_title（不带扩展名的文件名），供后续元数据使用。
        5. 设置 file_dir（项目根下的 output），目录不存在时自动创建。
           因此下游节点不必再关心目录是否存在。
        """

        name = "node_entry"  # BaseNode.__init__ 用它建 logger，不能写进 __init__

        def process(self, state: ImportGraphState) -> ImportGraphState:
            # 1 取路径：用 .get 不用 []，因为 total=False 的字段可能压根没写
            import_file_path = state.get("import_file_path")
            if not import_file_path:
                raise StateFieldError(field_name="import_file_path", expected_type=str)

            # 2 转成 Path 对象：后面要反复用 .exists() / .suffix / .stem
            path = Path(import_file_path)
            if not path.exists():
                raise FileProcessingError(message=f"文件 {path.name} 不存在")

            # 3 先清标记：同一个 state 被复用时，上一次的 pdf 标记不能残留到这次的 md 上
            state["is_pdf_read_enabled"] = False
            state["is_md_read_enabled"] = False

            #    按后缀打标记，供主图 route_after_entry 分流
            if path.suffix == ".pdf":
                state["is_pdf_read_enabled"] = True
                state["pdf_path"] = import_file_path
            elif path.suffix == ".md":
                state["is_md_read_enabled"] = True
                state["md_path"] = import_file_path
            else:
                raise ValidationError(message=f"该文件的后缀格式 {path.suffix} 不支持")

            # 4 取标题（不带扩展名），后面当元数据用
            state["file_title"] = path.stem

            # 5 输出目录：项目根/output，不存在就建
            #   parents[0]=nodes  [1]=import_processor  [2]=processor  [3]=knowledge_base
            output_dir = Path(__file__).resolve().parents[3] / "output"
            try:
                output_dir.mkdir(parents=True, exist_ok=True)
            except OSError as e:
                raise FileProcessingError(message=f"输出目录创建失败：{output_dir}（{e}）")
            state["file_dir"] = str(output_dir)

            return state

    if __name__ == "__main__":
        setup_logging()  # 打开日志，才能看到 BaseNode 的"开始/完成"两行

        node_entry = NodeEntry()
        cases = [
            r"D:\尚硅谷\安装包\资料\LangGraph-课件\LangChain vs LangGraph.md",
            r"D:\尚硅谷\安装包\资料\掌柜智库课件1015\掌柜智库课件1015\2.资料\04-设备手册汇总\doc\室内无线网关的用户手册.pdf",
            r"D:\doc\a.txt",
            {},
        ]

        for case in cases:
            init_state = {"import_file_path": case} if case else {}
            try:
                # 调的是 BaseNode.__call__，不是 process
                result = node_entry(init_state)
                print(
                    "成功 ->",
                    result.get("is_pdf_read_enabled"),
                    result.get("is_md_read_enabled"),
                    result.get("file_title"),
                    "| file_dir =", result.get("file_dir"),
                )
            except Exception as e:
                # base.py 会把所有异常包成 ImportProcessError，真实类型在 e.cause 里
                print("异常 ->", type(getattr(e, "cause", e)).__name__, "|", e)

'''


###########################################   第三版   ####################################

# processor/import_processor/nodes/a_node_entry.py
from pathlib import Path

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import (
    FileProcessingError,
    StateFieldError,
    ValidationError,
)
from processor.import_processor.state import ImportGraphState


class NodeEntry(BaseNode):
    """入口节点：校验文件、按后缀打标记、填标题和输出目录"""

    name = "node_entry"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        # 1 取路径（total=False，字段可能不存在，所以用 get）
        import_file_path = state.get("import_file_path")
        if not import_file_path:
            raise StateFieldError(field_name="import_file_path", expected_type=str)

        # 2 校验文件存在
        path = Path(import_file_path)
        if not path.exists():
            raise FileProcessingError(message=f"文件 {path.name} 不存在")

        # 3 按后缀打标记（先清零，避免同一个 state 被复用时报错）
        state["is_pdf_read_enabled"] = False
        state["is_md_read_enabled"] = False
        if path.suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["pdf_path"] = import_file_path
        elif path.suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise ValidationError(message=f"文件后缀 {path.suffix} 不支持")

        # 4 标题（不带后缀，后面当元数据）
        state["file_title"] = path.stem

        # 5 输出目录：项目根/output，顺手建好，下游不用再判断
        output_dir = Path(__file__).resolve().parents[3] / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        state["file_dir"] = str(output_dir)

        return state


if __name__ == "__main__":
    setup_logging()
    node = NodeEntry()

    cases = [
        r"D:\尚硅谷\安装包\资料\LangGraph-课件\LangChain vs LangGraph.md",
        r"D:\尚硅谷\安装包\资料\掌柜智库课件1015\掌柜智库课件1015\2.资料\04-设备手册汇总\doc\室内无线网关的用户手册.pdf",
        r"D:\doc\a.txt",
        {},
    ]

    for case in cases:
        try:
            result = node({"import_file_path": case} if case else {})
            print("成功 ->", result.get("is_pdf_read_enabled"),
                  result.get("is_md_read_enabled"),
                  result.get("file_title"),
                  "|", result.get("file_dir"))
        except Exception as e:
            # base.py 会把异常包成 ImportProcessError，真实类型在 e.cause 里
            print("异常 ->", type(getattr(e, "cause", e)).__name__, "|", e)
