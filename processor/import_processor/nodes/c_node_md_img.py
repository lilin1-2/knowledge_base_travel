import base64
import os
import re
import time
from collections import deque
from pathlib import Path
from urllib.parse import quote

from config.lm_config import lm_config
from config.minio_config import minio_config
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from utils.llm_utils import get_llm_client
from utils.minio_utils import get_minio_client

MIME = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".webp": "image/webp",
}


class NodeMDImg(BaseNode):
    """Markdown 图片处理：扫图 → 视觉摘要 → 上传 MinIO → 替换链接 → 备份"""

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        # 1 读 md 内容和图片目录
        md_content, md_path_obj, images_dir = self._step_1_get_content(state)

        # 2 扫描图片，拿到 (文件名, 路径, 上下文)
        targets = self._step_2_scan_images(md_content, images_dir)
        print(f"待处理图片 {len(targets)} 张")

        # 3 调视觉模型生成摘要
        summaries = self._step_3_summaries(targets, md_path_obj.stem)

        # 4 上传 MinIO 并替换 md 里的图片链接
        new_content = self._step_4_upload_and_replace(targets, summaries, md_content, md_path_obj.stem)

        # 5 备份新 md
        new_path = self._step_5_backup(md_path_obj, new_content)

        state["md_path"] = str(new_path)
        state["md_content"] = new_content
        return state

    # 步骤1：读内容
    def _step_1_get_content(self, state):
        md_path = state.get("md_path")
        if not md_path:
            raise StateFieldError(field_name="md_path")

        md_path_obj = Path(md_path)
        md_content = state.get("md_content") or md_path_obj.read_text(encoding="utf-8")
        return md_content, md_path_obj, md_path_obj.parent / "images"

    # 步骤2：扫描图片
    def _step_2_scan_images(self, md_content, images_dir):
        if not images_dir.is_dir():
            print(f"没有图片目录，跳过：{images_dir}")
            return []

        targets = []
        for name in sorted(os.listdir(images_dir)):
            path = images_dir / name
            if path.suffix.lower() not in self.config.image_extensions:
                continue
            ctx = self._find_context(md_content, name)
            if ctx:
                targets.append((name, path, ctx))
            else:
                print(f"{name} 在 md 里没有引用，跳过")
        return targets

    def _find_context(self, md_content, image_file, context_len=100):
        """找 ![](images/xxx.jpg) 前后的文字，返回 (上文, 下文)"""
        m = re.search(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)", md_content)
        if not m:
            return None
        start, end = m.span()
        return md_content[max(0, start - context_len):start], md_content[end:end + context_len]

    # 步骤3：视觉摘要
    def _step_3_summaries(self, targets, title):
        summaries = {}
        if not targets:
            return summaries

        times = deque()
        client = get_llm_client(lm_config.vl_model)  # 只建一次

        for name, path, ctx in targets:
            self._rate_limit(times)  # 限流
            try:
                summaries[name] = self._summarize(client, path, title, ctx)
                print(f"摘要完成 {name} -> {summaries[name]}")
            except Exception as e:
                print(f"摘要失败，跳过 {name}: {e}")  # 单图失败不中断
        return summaries

    def _rate_limit(self, times, max_per_minute=10, window=60):
        """滑动窗口：window 秒内最多 max_per_minute 次"""
        now = time.time()
        while times and now - times[0] >= window:
            times.popleft()
        if len(times) >= max_per_minute:
            wait = window - (now - times[0])
            if wait > 0:
                print(f"触发限流，等待 {wait:.1f} 秒")
                time.sleep(wait)
                now = time.time()
                while times and now - times[0] >= window:
                    times.popleft()
        times.append(now)

    def _summarize(self, client, image_path, title, ctx):
        image_path = Path(image_path)
        b64 = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        mime = MIME.get(image_path.suffix.lower(), "image/jpeg")

        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": f'这是"{title}"里的图片。上文：{ctx[0]}；下文：{ctx[1]}。用中文简短总结，不超过 40 字。'},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ],
        }]
        text = client.invoke(messages).content.strip()
        text = re.sub(r"[\[\]()\r\n]+", "", text)  # 括号换行会破坏 ![]()
        return text[:60] or "图片"

    # 步骤4：上传 + 替换
    def _step_4_upload_and_replace(self, targets, summaries, md_content, title):
        if not targets:
            return md_content

        client = get_minio_client()
        prefix = "/".join(p for p in (minio_config.img_dir, title) if p)

        urls = {}
        for name, path, _ in targets:
            obj = f"{prefix}/{name}"
            client.fput_object(
                minio_config.bucket_name,
                obj,
                str(path),
                content_type=MIME.get(path.suffix.lower(), "image/jpeg"),  # 否则浏览器打开是下载
            )
            # quote 转义中文/空格，否则 markdown 链接会断
            urls[name] = f"http://{minio_config.endpoint}/{minio_config.bucket_name}/{quote(obj)}"
        print(f"已上传 {len(urls)} 张图片到 MinIO")

        for name, url in urls.items():
            alt = summaries.get(name) or Path(name).stem
            md_content = re.sub(
                # 注意 \(.*? 这一段：MinerU 写的是 ![](images/xxx.jpg)，中间隔着 images/
                r"!\[.*?\]\(.*?" + re.escape(name) + r".*?\)",
                lambda _m: f"![{alt}]({url})",
                md_content,
            )
        return md_content

    # 步骤5：备份
    def _step_5_backup(self, md_path_obj, new_content):
        stem = md_path_obj.stem.removesuffix("_img")  # 重跑不会 _img_img_img
        new_path = md_path_obj.with_name(f"{stem}_img.md")
        new_path.write_text(new_content, encoding="utf-8")
        print(f"写回：{new_path}")
        return new_path


if __name__ == "__main__":
    setup_logging()

    md_path = r"D:\尚硅谷\项目\knowledge_base\output\室内无线网关的用户手册\室内无线网关的用户手册.md"
    md_path_obj = Path(md_path)
    if not md_path_obj.exists():
        raise SystemExit(f"先跑 b 节点生成 md：{md_path}")

    state = {"md_path": md_path, "md_content": md_path_obj.read_text(encoding="utf-8")}
    result = NodeMDImg()(state)

    print("新 md:", result["md_path"])
    print("图片数:", result["md_content"].count("!["))
    print("前 3 个图链：")
    for line in re.findall(r"!\[.*?\]\(.*?\)", result["md_content"])[:3]:
        print("  ", line)
