# 练习文件：不接入主图，随便改。
# 目标：不看 a_node_entry.py，自己把 process 的 5 步写出来。
#
# 验收标准（4 个用例跑完应该是这样）：
#   成功 -> False True LangChain vs LangGraph | D:\尚硅谷\项目\knowledge_base\output
#   成功 -> True False 室内无线网关的用户手册 | D:\尚硅谷\项目\knowledge_base\output
#   异常 -> FileProcessingError | 文件 a.txt 不存在
#   异常 -> StateFieldError | 状态字段 'import_file_path' 缺失或无效
#
# 提示：写不出来时，只问自己三件事 ——
#   这一步的输入是什么？要改哪个字段？失败时该抛哪个异常？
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
        import_file_path = state.get("import_file_path")
        if not import_file_path:
            raise StateFieldError(field_name="import_file_path",expected_type=str)

        path = Path(import_file_path)
        if not path.exists():
            raise FileProcessingError(message=f"文件 {path.name} 不存在")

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

        state["file_title"] = path.stem

        output_dir = Path(__file__).resolve().parent[3] / "output"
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
            print("异常 ->", type(getattr(e, "cause", e)).__name__, "|", e)
