"""旅游知识项识别节点（e 节点）。

优先级：
1. 文件名前缀“知识项-文档名”（如 景点-三亚必去景点.md）；
2. 未命中前缀时，用文件名 + 前若干切片调用 LLM，输出仅允许 6 个规范知识项之一；
3. 仍无法识别则抛出 ValidationError，由导入服务记录可读失败原因。

与旧版的主要差异：不再对知识项做向量化，也不再写入 ITEM_NAME_COLLECTION。
"""

import json
from pathlib import Path
from typing import List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage

from config.travel_kb_config import (
    KNOWLEDGE_ITEMS,
    detect_prefix_knowledge_item,
    normalize_knowledge_items,
)
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError, ValidationError
from processor.import_processor.state import ImportGraphState
from utils.llm_utils import get_llm_client

ITEM_NAME_SYSTEM_PROMPT = (
    "你是旅游知识库的文档分类助手。"
    "请只从以下 6 个知识项中选择最匹配的一个：旅游需求、交通、景点、线路、美食、酒店。"
    "只输出知识项名称本身，不要解释、不要标点、不要引号。"
)

ITEM_NAME_USER_PROMPT_TEMPLATE = """请判断下面这份旅游资料属于哪个知识项。

可选知识项（只能返回其中一个）：
旅游需求、交通、景点、线路、美食、酒店

文件名：{file_title}

正文切片（辅助判断）：
{context}

只返回知识项名称。"""


class NodeItemNameRecognition(BaseNode):
    """旅游知识项识别：写入 chunks 的 item_name，并备份 json。"""

    name = "node_item_name_recognition"

    def process(self, state: ImportGraphState):
        print("node_item_name_recognition is running...")

        # 1 参数校验
        file_title, chunks = self._step_1_get_inputs(state)

        # 2 识别知识项：文件名前缀优先，未命中再调用 LLM
        item_name = detect_prefix_knowledge_item(file_title)
        if item_name:
            print(f"从文件名前缀识别到知识项：{item_name}")
        else:
            context = self._step_2_build_context(chunks)
            item_name = self._step_3_call_llm(file_title, context)
            print(f"LLM 识别到的知识项：{item_name}")

        # 3 回填 state / chunks，并备份 json
        self._step_4_update_chunks(state, chunks, item_name)
        return state

    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, list]:
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(
                node_name=self.name,
                field_name="file_title",
                message="file_title不能为空",
                expected_type=str,
            )

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(
                node_name=self.name,
                field_name="chunks",
                message="chunks不能为空",
                expected_type=list,
            )
        return file_title, chunks

    def _step_2_build_context(self, chunks: list) -> str:
        k = getattr(self.config, "item_name_chunk_k", 3)
        chunk_size = getattr(self.config, "item_name_chunk_size", 2500)

        parts: List[str] = []
        total_chars = 0
        for index, chunk in enumerate(chunks[:k], start=1):
            chunk_title = chunk.get("title", "")
            chunk_content = chunk.get("content", "")
            piece = f"[切片{index}]\n标题:{chunk_title}\n内容:{chunk_content}"
            if parts and total_chars + len(piece) > chunk_size:
                break
            parts.append(piece)
            total_chars += len(piece)
        return "\n\n".join(parts).strip()

    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        try:
            ai = get_llm_client()
            prompt = ITEM_NAME_USER_PROMPT_TEMPLATE.format(
                file_title=file_title, context=context or "（无正文切片）"
            )
            response = ai.invoke([
                SystemMessage(content=ITEM_NAME_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ])
            raw = (getattr(response, "content", "") or "").strip()
        except Exception as e:
            print(f"调用 LLM 识别知识项失败：{e}")
            raise ValidationError(
                message="无法识别文档所属知识项，请按“知识项-文档名”命名后重试"
            ) from e

        normalized = normalize_knowledge_items([raw])
        if not normalized:
            # 模型偶尔会输出带解释的文本，尝试在返回中找规范名
            for item in KNOWLEDGE_ITEMS:
                if item in raw:
                    normalized = [item]
                    break
        if not normalized:
            print(f"无法从 LLM 返回中识别知识项：{raw!r}")
            raise ValidationError(
                message="无法识别文档所属知识项，请按“知识项-文档名”命名后重试"
            )
        return normalized[0]

    def _step_4_update_chunks(self, state: ImportGraphState, chunks: list, item_name: str) -> None:
        state["item_name"] = item_name
        for chunk in chunks:
            chunk["item_name"] = item_name

        # 备份一份带 item_name 的切片（固定文件名，重跑不会累积 _new_new_new）
        md_path = state.get("md_path")
        if not md_path:
            print("md_path 为空，跳过 json 备份")
            return

        backup_path = Path(md_path).parent / f"{state.get('file_title')}_chunks_with_item.json"
        with open(backup_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"带 item_name 的切片已备份：{backup_path}")


if __name__ == "__main__":
    setup_logging()
    node = NodeItemNameRecognition()
    demo_state = {
        "file_title": "景点-三亚必去景点",
        "md_path": str(Path(__file__).resolve().parents[3] / "output" / "demo.md"),
        "chunks": [
            {"title": "必去景点清单", "content": "亚龙湾、蜈支洲岛、天涯海角。"},
        ],
    }
    result = node(demo_state)
    print(result["item_name"], result["chunks"][0]["item_name"])
