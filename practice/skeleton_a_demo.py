"""
演示：a 节点的「骨架」到底怎么敲。

这不是要你背的代码，是一个"敲的顺序"的示范。
照着这个顺序，你在新文件里也敲一遍，30 行以内就能跑起来。

==================== 敲的顺序（一共 5 步） ====================

第 1 步：先抄 5 行，别的什么都不写
        class Xxx(BaseNode) / name = "..." / def process(self, state): / return state
        这时文件是能跑的（虽然什么也没干），先确认 import 没问题。

第 2 步：在 process 里排好步骤顺序，每个 _step_ 只写"名字 + 收什么 + 返回什么"
        不写方法体，连 pass 都不写，先让 IDE 报红——报红说明签名还没对上。

第 3 步：把每个 _step_ 写成空方法体，return 一个假值
        目的：让整条链能从头跑到尾，看到 print。这一步最容易有成就感。

第 4 步：一次只把一个 _step_ 的假值换成真代码，跑一次
        换完一个就跑，坏了立刻知道是这一步的问题。

第 5 步：跑通后，打开项目里真正的 a_node_entry.py，只对"签名"和"顺序"
        方法体里的具体写法不比对——那是业务，不是骨架。

==================== 验收标准 ====================

1. 不看这个文件，能在 10 分钟内敲出第 1~3 步的版本，并且跑出输出。
2. 能说出每个 _step_ 收什么、返回什么。
3. 知道哪一步是"核心分叉"（提示：按后缀判断 pdf/md 那一步）。
"""

import sys
from pathlib import Path

# 让脚本在任意目录下运行都能 import 到项目里的 processor
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.state import ImportGraphState


class NodeEntrySkeleton(BaseNode):
    """a 节点的骨架版：只关心"几步、每步收什么返回什么"，不关心细节"""

    name = "node_entry_skeleton"

    def process(self, state: ImportGraphState):
        # ---- 第 2 步：先把顺序排出来，这就是整个节点的"目录" ----
        file_path = self._step_1_get_path(state)          # 收 state，返回一个路径字符串
        self._step_2_check_exists(file_path)              # 收路径，返回 None（错了就抛异常）
        kind = self._step_3_mark(state, file_path)        # 收 state + 路径，返回 "pdf" / "md"
        self._step_4_set_title(state, file_path)          # 收 state + 路径，返回 None

        print(f"[骨架] 处理完成：{file_path} 类型={kind}")
        return state

    # ---- 第 3 步：每个方法先给假值，让链能跑通 ----

    def _step_1_get_path(self, state: ImportGraphState) -> str:
        # 真代码：为空要抛 StateFieldError
        return state.get("import_file_path") or "demo_placeholder.pdf"

    def _step_2_check_exists(self, file_path: str) -> None:
        # 真代码：Path(file_path).exists()，不存在抛 FileProcessingError
        print(f"[骨架] step2 假装检查了文件是否存在：{file_path}")
        return None

    def _step_3_mark(self, state: ImportGraphState, file_path: str) -> str:
        # 这一步是"核心分叉"，骨架里值得写真代码（就 5 行）
        suffix = Path(file_path).suffix.lower()
        if suffix == ".pdf":
            state["is_pdf_read_enabled"] = True
            state["is_md_read_enabled"] = False
            state["pdf_path"] = file_path
            return "pdf"
        if suffix == ".md":
            state["is_md_read_enabled"] = True
            state["is_pdf_read_enabled"] = False
            state["md_path"] = file_path
            return "md"
        # 真代码：else 抛 ValidationError
        print(f"[骨架] 不认识的后缀：{suffix}（真代码这里抛 ValidationError）")
        return "unknown"

    def _step_4_set_title(self, state: ImportGraphState, file_path: str) -> None:
        # 真代码：还要算 file_dir 并 mkdir
        state["file_title"] = Path(file_path).stem
        state["file_dir"] = str(PROJECT_ROOT / "output")
        return None


if __name__ == "__main__":
    setup_logging()

    cases = [
        r"D:\doc\室内无线网关的用户手册.pdf",
        r"D:\doc\LangChain vs LangGraph.md",
        r"D:\doc\说明.txt",
    ]

    for path in cases:
        print("\n" + "=" * 60)
        print("输入：", path)
        before = {"import_file_path": path}
        print("处理前：", before)

        node = NodeEntrySkeleton()
        after = node(before)

        print("处理后：", after)
        print("新增的键：", sorted(set(after) - set(before)))
