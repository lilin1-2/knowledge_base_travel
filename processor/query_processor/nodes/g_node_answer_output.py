import logging
import re
from typing import Any, Dict, List, Tuple

from config.travel_kb_config import (
    LLM_ERROR_TEXT,
    LLMServiceError,
    MAX_CONTEXT_CHARS,
    MAX_CONTEXT_DOCS,
    NOT_FOUND_TEXT,
    RERANK_MIN_SCORE,
    TOP_K_SOURCES,
    detect_prefix_knowledge_item,
    normalize_knowledge_items,
)
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.answer_prompt import ANSWER_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.llm_utils import get_llm_client
from utils.mongo_history_utils import save_chat_message
from utils.sse_utils import SSEEvent, push_to_session
from utils.task_utils import (
    TASK_STATUS_COMPLETED,
    add_done_task,
    set_task_result,
    update_task_status,
)

logger = logging.getLogger(__name__)


class NodeAnswerOutput(NodeBase):
    """旅游知识库答案生成节点：决定是否回答、拼装 Top3 上下文与来源。"""

    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        print("答案生成 is running ...")

        session_id = state["session_id"]
        is_stream = bool(state.get("is_stream"))
        knowledge_items = [
            item for item in (state.get("knowledge_items") or state.get("item_names") or [])
            if isinstance(item, str) and item
        ]
        sources: List[Dict[str, Any]] = []
        image_urls: List[str] = []
        generated_by_llm = False

        # 1 a 节点守卫已有 answer（澄清/越界/实时信息/未收录）：直接输出并保存 assistant 供多轮使用
        if state.get("answer"):
            self._push_answer(state, state["answer"], is_stream)
            self._step_4_write_history(state, [], [], knowledge_items)
        else:
            # 2 选出本轮最终上下文（本地 + 可选联网结果，去重、Top3）
            docs = self._step_select_docs(state)
            if not docs:
                state["answer"] = NOT_FOUND_TEXT
                self._push_answer(state, state["answer"], is_stream)
                # 拒答也保存 assistant（保留已识别知识项供页面标签展示，来源为空）
                self._step_4_write_history(state, [], [], knowledge_items)
            else:
                # 3 有相关资料：生成答案
                # a 节点已改为全局检索、不再提取主题，这里按命中的文档回填知识项
                inferred_items = self._infer_knowledge_items(docs)
                if inferred_items:
                    knowledge_items = inferred_items
                sources = self._build_sources(docs, knowledge_items)
                prompt = self._step_2_construct_prompt(state, docs, knowledge_items)
                self._step_3_generate_response(state, prompt)
                generated_by_llm = True
                image_urls = self._extract_images_from_docs(docs)

                # 4 保存 assistant（含 sources/item_names/rewritten_query/image_urls）
                self._step_4_write_history(state, sources, image_urls, knowledge_items)

        state["sources"] = sources
        state["knowledge_items"] = knowledge_items
        state["image_urls"] = image_urls
        state["error"] = ""

        # 5 非流式任务结果（统一从任务结果读取）
        set_task_result(session_id, "answer", state.get("answer") or "")
        set_task_result(session_id, "sources", sources)
        set_task_result(session_id, "knowledge_items", knowledge_items)
        set_task_result(session_id, "image_urls", image_urls)

        # 6 收尾：改状态 → 推进度 → FINAL
        update_task_status(session_id, TASK_STATUS_COMPLETED)
        add_done_task(session_id, self.name, is_stream)
        if is_stream:
            push_to_session(
                session_id,
                SSEEvent.FINAL,
                {
                    "answer": state.get("answer") or "",
                    "status": "completed",
                    "image_urls": image_urls,
                    "sources": sources,
                    "knowledge_items": knowledge_items,
                },
            )
        print(f"输出节点工作已完成... generated_by_llm={generated_by_llm}")
        return state

    @staticmethod
    def _infer_knowledge_items(docs) -> List[str]:
        """按命中资料回填规范知识项，优先级：
        1) 文件名“知识项-文档名”前缀；
        2) 切片标题 title（最贴近问题主题）；
        3) item_name；4) file_title。避免合并文档的 item_name/文件名误标多个知识项。"""
        texts: List[str] = []
        for doc in docs:
            if doc.get("source") == "web":
                continue
            prefix = detect_prefix_knowledge_item(doc.get("file_title") or "")
            if prefix:
                texts.append(prefix)
                continue
            for key in ("title", "item_name", "file_title"):
                value = doc.get(key)
                if not value:
                    continue
                items = normalize_knowledge_items(str(value))
                if items:
                    texts.extend(items)
                    break
        return normalize_knowledge_items(texts)

    def _push_answer(self, state, answer, is_stream):
        session_id = state["session_id"]
        if is_stream:
            push_to_session(session_id, SSEEvent.DELTA, {"delta": answer})
        else:
            set_task_result(session_id, "answer", answer)

    def _step_select_docs(self, state) -> List[Dict[str, Any]]:
        """本地文档优先保留原有阈值规则；联网结果作为补充与本地一起按重排分数取 Top3。"""
        local_docs = self._step_select_local_docs(state)
        web_docs = self._select_web_docs(state.get("reranked_docs") or [])
        if not local_docs:
            return web_docs[:TOP_K_SOURCES]
        if not web_docs:
            return local_docs[:TOP_K_SOURCES]

        combined = local_docs + web_docs

        def _sort_key(doc):
            score = doc.get("score")
            if isinstance(score, (int, float)):
                return (0, -float(score))
            return (1, 0.0)

        combined.sort(key=_sort_key)
        return combined[:MAX_CONTEXT_DOCS]

    @staticmethod
    def _select_web_docs(reranked_docs) -> List[Dict[str, Any]]:
        """从已重排结果中筛选联网文档，按 URL/标题去重，最多保留 Top3。"""
        web_docs: List[Dict[str, Any]] = []
        seen = set()
        for doc in reranked_docs:
            if doc.get("source") != "web":
                continue
            content = str(doc.get("content") or doc.get("snippet") or "").strip()
            if not content:
                continue
            url = str(doc.get("url") or "").strip()
            title = str(doc.get("title") or url or "联网搜索").strip()
            key = url or title
            if not key or key in seen:
                continue
            seen.add(key)
            web_docs.append({
                **doc,
                "content": content,
                "title": title,
                "url": url,
                "source": "web",
            })
            if len(web_docs) >= TOP_K_SOURCES:
                break
        return web_docs

    def _step_select_local_docs(self, state) -> List[Dict[str, Any]]:
        """过滤本地文档、按 (file_title, title) 去重、Top3、相关度阈值判断。"""
        reranked_docs = state.get("reranked_docs") or []
        knowledge_items = state.get("knowledge_items") or state.get("item_names") or []

        deduped: List[Dict[str, Any]] = []
        seen: set = set()
        for doc in reranked_docs:
            if doc.get("source") != "local":
                continue
            file_title = (doc.get("file_title") or "").strip()
            item_name = (doc.get("item_name") or "").strip()
            title = (doc.get("title") or file_title or item_name or "").strip()
            if not title:
                title = file_title or item_name or "资料主题"
            if not item_name and len(knowledge_items) == 1:
                item_name = knowledge_items[0]

            key = (file_title, title)
            if key in seen:
                continue
            seen.add(key)

            normalized = {
                **doc,
                "file_title": file_title,
                "item_name": item_name,
                "title": title,
                "source": "local",
            }
            deduped.append(normalized)
            if len(deduped) >= MAX_CONTEXT_DOCS:
                break

        if not deduped:
            return []
        first_score = deduped[0].get("score")
        if isinstance(first_score, (int, float)) and first_score < RERANK_MIN_SCORE:
            logger.info(
                "首条重排分数 %.4f 低于阈值 %.2f，按未收录处理", first_score, RERANK_MIN_SCORE
            )
            return []
        return deduped[:TOP_K_SOURCES]

    @staticmethod
    def _build_sources(docs, knowledge_items) -> List[Dict[str, Any]]:
        sources = []
        for doc in docs[:TOP_K_SOURCES]:
            if doc.get("source") == "web":
                url = str(doc.get("url") or "").strip()
                sources.append({
                    "file_title": "联网搜索",
                    "title": str(doc.get("title") or url or "联网搜索").strip(),
                    "url": url,
                    "source": "web",
                    "chunk_id": None,
                    "item_name": "",
                    "score": doc.get("score"),
                })
                continue
            item_name = (doc.get("item_name") or "").strip()
            if not item_name and len(knowledge_items) == 1:
                item_name = knowledge_items[0]
            sources.append({
                "file_title": doc.get("file_title") or "",
                "title": doc.get("title") or doc.get("file_title") or item_name or "资料主题",
                "chunk_id": doc.get("chunk_id"),
                "item_name": item_name,
                "score": doc.get("score"),
            })
        return sources

    def _step_2_construct_prompt(self, state, docs, knowledge_items):
        print("输出节点,_step_2_construct_prompt...")
        char_budget = MAX_CONTEXT_CHARS
        context_str, char_budget = self._format_reranked_docs(docs, char_budget)
        history_str, char_budget = self._format_chat_history(state.get("history") or [], char_budget)
        return ANSWER_PROMPT.format(
            context=context_str,
            history=history_str,
            question=state.get("rewritten_query") or state.get("original_query") or "",
        )

    def _step_3_generate_response(self, state, prompt):
        print("输出节点,_step_3_generate_response...")
        session_id = state.get("session_id")
        try:
            ai = get_llm_client()
            if state.get("is_stream"):
                final_text = ""
                for chunk in ai.stream(prompt):
                    delta = getattr(chunk, "content", "") or ""
                    if delta:
                        final_text += delta
                        push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
                if not final_text.strip():
                    raise ValueError("LLM 返回空内容")
                state["answer"] = final_text
            else:
                content = ai.invoke(prompt).content or ""
                if not content.strip():
                    raise ValueError("LLM 返回空内容")
                state["answer"] = content
        except Exception as e:
            logger.exception("回答模型调用失败：%s", e)
            raise LLMServiceError(LLM_ERROR_TEXT) from e

    def _extract_images_from_docs(self, docs):
        print("输出节点,_extract_images_from_docs...")
        images = []
        seen = set()
        md_img_pattern = re.compile(
            r"!\[.*?\]\((.*?\.(?:png|jpg|jpeg|gif|webp|bmp|svg))\)"
        )
        for doc in docs:
            # 网页 URL 是来源链接而非图片地址，只从正文抽取 Markdown 图片
            for img_url in md_img_pattern.findall(doc.get("content") or ""):
                img_url = img_url.strip()
                if img_url and img_url not in seen:
                    seen.add(img_url)
                    images.append(img_url)
        return images

    def _step_4_write_history(self, state, sources, image_urls, knowledge_items):
        print("输出节点,_step_4_write_history...")
        answer = (state.get("answer") or "").strip()
        if answer:
            save_chat_message(
                session_id=state.get("session_id", "default"),
                role="assistant",
                text=answer,
                rewritten_query=state.get("rewritten_query") or "",
                item_names=knowledge_items,
                sources=sources,
                image_urls=image_urls,
                message_id=None,
                user_id=str(state.get("user_id") or ""),
                username=str(state.get("username") or ""),
            )

    def _format_reranked_docs(self, reranked_docs, char_budget) -> Tuple[str, int]:
        formatted_lines = []
        used_chars = 0
        for idx, doc in enumerate(reranked_docs, start=1):
            meta = [f"[{idx}]"]
            if doc.get("source") == "web":
                meta.append("[source=web]")
                if doc.get("url"):
                    meta.append(f"[url={doc.get('url')}]")
            file_title = doc.get("file_title")
            title = doc.get("title")
            if file_title:
                meta.append(f"[file_title={file_title}]")
            if title:
                meta.append(f"[title={title}]")
            if doc.get("chunk_id") is not None:
                meta.append(f"[chunk_id={doc.get('chunk_id')}]")
            if doc.get("score") is not None:
                meta.append(f"[score={float(doc['score']):.4f}]")

            doc_entry = " ".join(meta) + "\n" + (doc.get("content") or "")
            if used_chars + len(doc_entry) > char_budget:
                break
            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2

        return "\n\n".join(formatted_lines), char_budget - used_chars

    def _format_chat_history(self, history, char_budget) -> Tuple[str, int]:
        formatted_lines = []
        used_chars = 0
        role_label_map = {"user": "用户", "assistant": "助手"}
        for message in history:
            text = message.get("text", "")
            role = message.get("role", "")
            if not text or role not in role_label_map:
                continue
            line = f"{role_label_map[role]}: {text}"
            used_chars += len(line) + 1
            if used_chars > char_budget:
                break
            formatted_lines.append(line)
        return "\n".join(formatted_lines), char_budget - used_chars
