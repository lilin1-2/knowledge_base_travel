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

def process(self, state: ImportGraphState):
    md_content, md_path_obj, images_dir = self._step_1_get_content(state)

    targets = self._step_2_scan_images(md_content, images_dir)
    print(f"待处理图片 {len(targets)} 张")

    summaries = self._step_3_summaries(targets, md_path_obj.stem)

    new_content = self._step_4_upload_and_replace(targets, md_content, md_path_obj.stem)

    new_path = self._step_5_backup(md_path_obj, new_content)

    state["md_path"] = str(new_path)
    state["md_content"] = new_content
    return state

def _step_1_get_content(self, state):
    md_path = state.get("md_path")
    if not md_path:
        raise StateFieldError(field_name="md_path")

    md_path_obj = Path(md_path)
    md_content = state.get("md_content") or md_path_obj.read_text(encoding="utf-8")
    return md_content, md_path_obj, md_path, md_path_obj.parent / "images"

def _step_2_scan_images(self, md_content, images_dir):
    if not images_dir.is_dir():
        print(f"没有图片目录,跳过: {images_dir}")
        return []

    targets = []
    for name in sorted(os.listdir(images_dir)):
        path = images_dir / name
        if path.suffix.lower() not in self.config.image_extensions:
            continue
        ctx = self._find_context(md_content, name)
        if ctx:
            targets.append((name,path, ctx))
        else:
            print(f"{name} 在 md 里没有引用, 跳过")
    return targets

def _find_context(self, md_content, image_file, context_len=100):
    m = re.search(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)", md_content)
    if not m:
        return None
    start, end = m.span()
    return md_content[max(0, start-context_len):start], md_content[end:end+context_len]

def _step_3_summaries(self, targets, title):
    summaries = {}
    if not targets:
        return summaries

    times = deque()
    client = get_llm_client(lm_config.v1_model)

    for name, path, ctx in targets:
        self._rate_limit(times)
        try:
            summaries[name] = self._summarize(client, path, ctx)
            print(f"摘要完成 {name} -> {summaries[name]}")
        except Exception as e:
            print(f"摘要失败,跳过 {name}: {e}")
    return summaries

def _rate_limit(self, times, max_per_minute=10, window=60):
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

    messsages = [{
        "role" : "user",
        "content": [
            {"type": "text", "text": f'这是"{title}"里的图片。上文：{ctx[0]}；下文：{ctx[1]}。用中文简短总结，不超过 40 字。'},
            {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
        ]
    }]
    text = client.invoke(messages).content.strip()
    text = re.sub(r"[\[\]()\r\n]+", "", text)
    return text[:60] or "图片"

def _step_4_(self, targets, summaries, md_content, title):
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
            content_type=MIME.get(path.suffix.lower(), "image/jpeg"),
        )
        urls[name] = f"http://{minio_config.endpoint}/{minio_config.bucket_name}/{quote(obj)}"
    print(f"已上传 {len(urls)} 张图片到 MinIO")

    for name, url in urls.items():
        alt = summaries.get(name) or Path(name).stem
        md_content = re.sub(
            r"!\[.*?\]\(.*?" + re.escape(name) + r".*?\)",
            lambda _m: f"![{alt}]({url})",
            md_content,
        )
    return md_content





