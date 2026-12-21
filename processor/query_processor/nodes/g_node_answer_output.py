import re

from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.answer_prompt import ANSWER_PROMPT
from processor.query_processor.state import QueryGraphState
from utils.llm_utils import get_llm_client
from utils.mongo_history_utils import save_chat_message
from utils.sse_utils import push_to_session, SSEEvent
from utils.task_utils import add_done_task, set_task_result, update_task_status, TASK_STATUS_COMPLETED

MAX_CONTEXT_CHARS = 12000


class NodeAnswerOutput(NodeBase):

    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        节点逻辑：流式输出，容器存储，sse，fastapi
        """
        print("答案生成 is running ...")

        # 1 判断是否已有 answer（a 节点澄清/查无时短路到这里）
        answer_exists = self._step_1_check_answer(state)
        print("是否短路：", answer_exists)

        # 2 没有 answer，用 reranked_docs 拼 prompt 并调模型
        if not answer_exists:
            prompt = self._step_2_construct_prompt(state)
            self._step_3_generate_response(state, prompt)

        # 3 从文档里抽图片
        image_urls = self._extract_images_from_docs(state.get("reranked_docs") or [])

        # 4 只有 g 自己生成的答案才入库（a 已存过 assistant，再存就重复了）
        if state.get("answer") and not answer_exists:
            self._step_4_write_history(state, image_urls)

        # 5 收尾：改状态 → 推进度 → FINAL
        session_id = state["session_id"]
        is_stream = state.get("is_stream")
        update_task_status(session_id, TASK_STATUS_COMPLETED)
        add_done_task(session_id, self.name, is_stream)

        if is_stream:
            push_to_session(
                session_id,
                SSEEvent.FINAL,
                {"answer": state.get("answer") or "", "status": "completed", "image_urls": image_urls},
            )
        print("输出节点工作已完成...")
        return state

    # 步骤1-检查是否有answer
    def _step_1_check_answer(self, state):
        print("输出节点,_step_1_check_answer...")
        answer = state.get("answer")
        if not answer:
            return False

        if state.get("is_stream"):
            push_to_session(state["session_id"], SSEEvent.DELTA, {"delta": answer})
        else:
            set_task_result(state["session_id"], "answer", answer)
        return True

    # 步骤2-根据reranked_docs生成提示词
    def _step_2_construct_prompt(self, state):
        print("输出节点,_step_2_construct_prompt...")
        char_budget = MAX_CONTEXT_CHARS

        context_str, char_budget = self._format_reranked_docs(state.get("reranked_docs") or [], char_budget)
        history_str, char_budget = self._format_chat_history(state.get("history") or [], char_budget)
        item_names = state.get("item_names")

        return ANSWER_PROMPT.format(
            context=context_str,
            history=history_str,
            item_names=",".join(item_names) if item_names else "无指定商品",
            question=state.get("rewritten_query"),
        )

    # 步骤3-调用模型生成答案
    def _step_3_generate_response(self, state, prompt):
        print("输出节点,_step_3_generate_response...")
        ai = get_llm_client()
        session_id = state.get("session_id")

        if state.get("is_stream"):
            final_text = ""
            for chunk in ai.stream(prompt):
                delta = getattr(chunk, "content", "") or ""
                if delta:
                    final_text += delta
                    push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})
            state["answer"] = final_text
        else:
            content = ai.invoke(prompt).content or ""
            state["answer"] = content
            set_task_result(session_id, "answer", content)

    # 步骤3-提取图片
    def _extract_images_from_docs(self, docs):
        print("输出节点,_extract_images_from_docs...")
        images = []
        seen = set()

        # 图片正则
        md_img_pattern = re.compile(r"!\[.*?\]\((.*?\.(?:png|jpg|jpeg|gif|webp|bmp|svg))\)")

        for doc in docs:
            url = (doc.get("url") or "").strip()  # 网络搜索的文档，或者 rag 的空字符串
            if url and url not in seen:
                seen.add(url)
                images.append(url)

            for img_url in md_img_pattern.findall(doc.get("content") or ""):
                img_url = img_url.strip()
                if img_url and img_url not in seen:
                    seen.add(img_url)
                    images.append(img_url)

        return images

    # 步骤4-保存记忆
    def _step_4_write_history(self, state, image_urls):
        print("输出节点,_step_4_write_history...")
        answer = (state.get("answer") or "").strip()
        if answer:
            save_chat_message(
                session_id=state.get("session_id", "default"),
                role="assistant",
                text=answer,
                rewritten_query=state.get("rewritten_query") or "",
                item_names=state.get("item_names") or [],
                image_urls=image_urls,
                message_id=None,
            )

    # 步骤2-方法1-格式化上下文
    def _format_reranked_docs(self, reranked_docs, char_budget):
        formatted_lines = []
        used_chars = 0

        for idx, doc in enumerate(reranked_docs, start=1):
            meta_tags = [f"[{idx}]"]
            for field, template in [
                ("source", "[source={}]"),
                ("chunk_id", "[chunk_id={}]"),
                ("url", "[url={}]"),
                ("title", "[title={}]"),
            ]:
                value = doc.get(field)
                # 先判空再 str：str(None) == "None" 会把 [url=None] 拼进 prompt
                if value is not None and value != "":
                    meta_tags.append(template.format(str(value).strip()))

            if doc.get("score") is not None:
                meta_tags.append(f"[score={float(doc['score']):.4f}]")

            doc_entry = " ".join(meta_tags) + "\n" + (doc.get("content") or "")
            if used_chars + len(doc_entry) > char_budget:
                break

            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2

        return "\n\n".join(formatted_lines), char_budget - used_chars

    # 步骤2-方法2-格式化历史消息
    def _format_chat_history(self, history, char_budget):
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
