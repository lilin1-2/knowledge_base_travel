import json
import re
from pathlib import Path
from typing import Dict, List

from langchain_text_splitters import RecursiveCharacterTextSplitter

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState


class NodeDocumentSplit(BaseNode):
    """
    文档切分节点：把整篇 md 切成检索用的 chunk。

    输入 state: md_content / file_title / md_path
    输出 state: chunks = [{title, content, parent_title, file_title, part?}, ...]

    六步：校验 -> 标题初切 -> 无标题兜底 -> 长切短合 -> 打统计 -> 备份 JSON
    """

    name = "node_document_split"

    def process(self, state: ImportGraphState):
        print("node_document_split is running...")

        # 1 参数校验
        md_content, file_title, md_path = self._step_1_get_inputs(state)

        # 2 标题初切
        sections, title_count, lines_count = self._step_2_split_by_title(md_content, file_title)

        # 3 无标题兜底
        sections = self._step_3_handle_no_title(md_content, sections, title_count, file_title)

        # 4 长切短合
        chunks = self._step_4_refine_chunks(sections)

        # 5 打印统计
        self._step_5_print_stats(lines_count, chunks)

        # 6 备份 chunks（方便出问题时翻看）
        self._step_6_backup(md_path, file_title, chunks)

        state["chunks"] = chunks
        return state

    # ---------- 步骤1：参数校验 ----------
    def _step_1_get_inputs(self, state):
        print("节点4，step_1_get_inputs is running...")

        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        md_content = state.get("md_content")
        if not md_content:
            raise StateFieldError(field_name="md_content", message="文件内容不能为空", expected_type=str)

        # 统一换行符，不然后面按 \n 切行会把 \r 留在行尾
        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name="md_path", message="路径不能为空", expected_type=str)

        return md_content, file_title, md_path

    # ---------- 步骤2：按标题初切 ----------
    def _step_2_split_by_title(self, md_content, file_title):
        print("节点4，step_2_split_by_title is running...")

        sections: List[Dict[str, str]] = []
        lines = md_content.split("\n")
        current_lines: List[str] = []
        current_title = ""
        title_count = 0
        in_code_block = False

        title_pattern = r"\s*#{1,6}\s+.+"

        def _flush_section():
            """把缓冲区攒的内容倒成一个 section。"""
            if not current_lines:
                return
            # 改动1：第一个标题之前的正文没有标题，用文件名兜底
            # 改动2：parent_title 在这里就填好，不再等 step4 补
            name = current_title or file_title
            sections.append(
                {
                    "title": name,
                    "content": "\n".join(current_lines),
                    "parent_title": name,
                    "file_title": file_title,
                }
            )

        for line in lines:
            striped_line = line.strip()

            # 代码块开关：``` 或 ~~~ 里面的 # 不算标题
            if striped_line.startswith("```") or striped_line.startswith("~~~"):
                in_code_block = not in_code_block
                current_lines.append(line)
                continue

            if (not in_code_block) and re.match(title_pattern, line):
                _flush_section()
                current_title = striped_line
                current_lines = [current_title]
                title_count += 1
            else:
                current_lines.append(line)

        _flush_section()
        return sections, title_count, len(lines)

    # ---------- 步骤3：整篇没标题时兜底 ----------
    def _step_3_handle_no_title(self, md_content, sections, title_count, file_title):
        print("节点4，step_3_handle_no_title is running...")

        if title_count == 0:
            return [
                {
                    "title": file_title,
                    "content": md_content,
                    "parent_title": file_title,
                    "file_title": file_title,
                }
            ]
        return sections

    # ---------- 步骤4：长切 + 短合 ----------
    def _step_4_refine_chunks(self, sections):
        print("节点4，step_4_refine_chunks is running...")

        refined: List[Dict[str, str]] = []
        for section in sections:
            refined.extend(self.split_long_section(section))  # 长的切开

        return self.merge_short_sections(refined)  # 短的合并

    # ---------- 步骤5：打统计 ----------
    def _step_5_print_stats(self, lines_count, chunks):
        print("节点4，step_5_print_stats is running...")
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{len(chunks)}")
        if chunks:
            self.logger.info(f"首块预览：{chunks[0]['title']} | {len(chunks[0]['content'])} 字")

    # ---------- 步骤6：备份 chunks ----------
    def _step_6_backup(self, md_path, file_title, chunks):
        print("节点4，step_6_backup is running...")

        path = Path(md_path).parent / f"{file_title}_chunks.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=2)
        print(f"chunks 已备份：{path}")

    # ---------- 步骤4 的子方法1：长切 ----------
    def split_long_section(self, section):
        content = section["content"]

        # 改动3：可用长度至少留 100，否则超长标题会把 chunk_size 算成 0 或负数直接抛错
        max_len = self.config.max_content_length
        if len(content) <= max_len:
            return [section]

        title = section.get("title") or ""
        prefix = f"{title}\n\n" if title else ""
        available_len = max(max_len - len(prefix), 100)

        # 砍头：section 的 content 自带标题行，先去掉，切完再用 prefix 加回去
        body = content
        if title and body.strip().lstrip().startswith(title):
            body = body[body.find(title) + len(title):].lstrip()

        spliter = RecursiveCharacterTextSplitter(
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "],
            # 改动4：中文按 10 字重叠会在边界重复内容，检索时同一句命中两次，这里改成不重叠
            chunk_overlap=0,
            chunk_size=available_len,
        )

        sub_sections: List[Dict[str, str]] = []
        for index, chunk in enumerate(spliter.split_text(body), start=1):
            text = chunk.strip()
            if not text:
                continue
            sub_sections.append(
                {
                    "title": f"{title} - {index}" if title else f"chunk - {index}",
                    "content": (prefix + text).strip(),
                    "parent_title": title,
                    "file_title": section["file_title"],
                    "part": index,
                }
            )

        return sub_sections

    # ---------- 步骤4 的子方法2：短合 ----------
    def merge_short_sections(self, chunks):
        if not chunks:
            return []

        merged: List[Dict[str, str]] = []
        current = chunks[0]

        for chunk in chunks[1:]:
            is_current_short = len(current["content"]) < self.config.min_content_length
            is_same_parent = current.get("parent_title") == chunk.get("parent_title")
            # 改动5：合并后不能超过 max_content_length，否则又造出超长块
            fits = len(current["content"]) + len(chunk["content"]) <= self.config.max_content_length

            if is_current_short and is_same_parent and fits:
                next_content = chunk["content"]
                parent_title = chunk.get("parent_title") or ""
                if parent_title and next_content.startswith(parent_title):
                    next_content = next_content[len(parent_title):].lstrip()
                current["content"] = current["content"] + "\n\n" + next_content
                if "part" in chunk:
                    current["part"] = chunk["part"]  # 记录合并到第几段，方便追溯
            else:
                merged.append(current)
                current = chunk

        merged.append(current)
        return merged


if __name__ == "__main__":
    from processor.import_processor.base import setup_logging

    setup_logging()
    node = NodeDocumentSplit()

    # c 节点跑出来的最终 md（图片已换成网络链接）
    md_path = r"D:\尚硅谷\项目\knowledge_base\output\室内无线网关的用户手册\室内无线网关的用户手册_img.md"
    md_path_obj = Path(md_path)
    if not md_path_obj.exists():
        raise SystemExit(f"先跑 b、c 节点生成 md：{md_path}")

    init_state = {
        "md_content": md_path_obj.read_text(encoding="utf-8"),
        "file_title": "室内无线网关的用户手册",
        "md_path": md_path,
    }

    response = node(init_state)
    chunks = response["chunks"]

    print("=" * 60)
    print(f"chunk 总数：{len(chunks)}")
    for i, c in enumerate(chunks[:5], start=1):
        print(f"[{i}] {c['title']} | 父：{c['parent_title']} | {len(c['content'])} 字")
    print("=" * 60)
