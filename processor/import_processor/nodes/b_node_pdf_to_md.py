import time
import zipfile
import re
from pathlib import Path

import requests

from config.mineru_config import mineru_config
from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import (
    StateFieldError,
    FileProcessingError,
    ValidationError,
)
from processor.import_processor.state import ImportGraphState


class NodePDFToMD(BaseNode):
    """PDF 转 Markdown 节点：调 MinerU 把 PDF 解析成 md + images。

    分三步：
        1 _step_1_validate_paths      校验 pdf_path / file_dir 存在
        2 _step_2_upload_and_pull     上传 PDF、轮询解析结果，拿 zip 下载链接
        3 _step_3_download_and_extract 下载 zip、解压、把 full.md 改名成 {标题}.md
    最后读 md 写进 state["md_content"] 和 state["md_path"]。
    """

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        print("node_pdf_to_md is running...")

        pdf_path_obj, output_dir_obj = self._step_1_validate_paths(state)

        zip_url = self._step_2_upload_and_pull(pdf_path_obj)
        print("成功获得下载链接", zip_url)

        md_path = self._step_3_download_and_extract(
            zip_url, output_dir_obj, pdf_path_obj.stem
        )
        print(f"解压完成，解压后的文件名：{md_path}")

        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        # 扫描件/加密 PDF 可能解析出空文本或只有图片占位
        plain_text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", md_content or "")
        plain_text = re.sub(r"<[^>]+>", "", plain_text)
        plain_text = re.sub(r"[#>*_`\-\s]+", "", plain_text)
        if not plain_text:
            raise ValidationError(
                message="PDF 未解析出可用文本（可能为扫描件/加密 PDF），请改用可读文本 PDF 或 Markdown"
            )

        state["md_content"] = md_content
        state["md_path"] = md_path
        return state

    def _step_1_validate_paths(self, state: ImportGraphState):
        print("NodePDFToMD,_step_1_validate_paths is running...")

        pdf_path = state.get("pdf_path")
        if not pdf_path:
            raise StateFieldError(field_name="_step_1_validate_paths -> pdf_path 没有值")

        file_dir = state.get("file_dir")
        if not file_dir:
            raise StateFieldError(field_name="_step_1_validate_paths -> file_dir 没有值")

        pdf_path_obj = Path(pdf_path)
        output_dir_obj = Path(file_dir)

        if not pdf_path_obj.exists():
            raise StateFieldError(field_name="_step_1_validate_paths -> pdf 路径不存在")

        if not output_dir_obj.exists():
            raise StateFieldError(field_name="_step_1_validate_paths -> file_dir 路径不存在")

        return pdf_path_obj, output_dir_obj

    def _step_2_upload_and_pull(self, pdf_path_obj: Path):
        api_token = mineru_config.api_token
        base_url = mineru_config.base_url

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_token}",
        }

        data = {
            "files": [{"name": pdf_path_obj.name}],
            "model_version": "vlm",
        }

        # 1 申请上传链接
        get_url = f"{base_url}/file-urls/batch"
        get_response = requests.post(get_url, headers=headers, json=data, timeout=30)

        if get_response.status_code != 200:
            print("上传链接获取失败", get_response.json())
            raise FileProcessingError(message="上传链接获取失败")

        get_result = get_response.json()
        if get_result["code"] != 0:
            print("上传链接获取失败", get_response.json())
            raise FileProcessingError(message="上传链接获取失败")

        batch_id = get_result["data"]["batch_id"]
        url = get_result["data"]["file_urls"][0]

        # 2 用预签名链接把文件本体 PUT 上去
        #    注意：要打开完整路径，pdf_path_obj.name 只是文件名，当前目录下没有这个文件
        with open(pdf_path_obj, "rb") as f:
            res_upload = requests.put(url, data=f, timeout=120)

        if res_upload.status_code != 200:
            raise FileProcessingError(message="文件上传失败")

        print("文档上传成功...")

        # 3 轮询解析结果
        pull_url = f"{base_url}/extract-results/batch/{batch_id}"
        start_time = time.time()
        timeout_seconds = 300
        pull_interval = 3

        while True:
            elapsed = time.time() - start_time
            if elapsed > timeout_seconds:
                raise FileProcessingError(
                    message=f"获取任务结果超时，已等待 {elapsed:.0f} 秒"
                )

            try:
                res_pull = requests.get(pull_url, headers=headers, timeout=10)
            except Exception as e:
                print("获取任务结果失败，稍后重试：", e)
                time.sleep(pull_interval)
                continue

            if res_pull.status_code != 200:
                raise FileProcessingError(message="获取任务结果失败")

            result = res_pull.json()
            if result["code"] != 0:
                raise FileProcessingError(message="服务器转换任务失败")

            extract_result = result["data"]["extract_result"][0]
            # 变量名别叫 state：会遮蔽 process 传进来的 state
            task_state = extract_result["state"]

            if task_state == "done":
                return extract_result["full_zip_url"]
            if task_state == "failed":
                raise ValidationError(
                    message="PDF 解析失败，请确认文件未损坏、未加密且为可读文本 PDF 或 Markdown"
                )

            print(f"--- 轮询 处理中... 已耗时 {elapsed:.0f}s ---")
            time.sleep(pull_interval)

    def _step_3_download_and_extract(self, zip_url, output_dir_obj, title):
        # 1 下载 zip
        response = requests.get(zip_url, timeout=120)
        if response.status_code != 200:
            raise FileProcessingError(message="下载请求失败")

        zip_save_path = output_dir_obj / f"{title}_result.zip"
        with open(zip_save_path, "wb") as f:
            f.write(response.content)
        print(f"将 zip 压缩包放在 {zip_save_path} 目录下")

        # 2 创建解压目录
        extract_target_dir = output_dir_obj / title
        extract_target_dir.mkdir(parents=True, exist_ok=True)

        # 3 解压
        with zipfile.ZipFile(zip_save_path, "r") as f:
            f.extractall(extract_target_dir)
        print(f"已将 {zip_save_path} 压缩包解压到 {extract_target_dir} 目录下...")

        # 4 把 full.md 改名成 {标题}.md
        target_md_file = extract_target_dir / "full.md"
        new_md_path = target_md_file.with_name(f"{title}.md")
        target_md_file.replace(new_md_path)

        return str(new_md_path.absolute())


if __name__ == "__main__":
    setup_logging()

    init_state = {
        "pdf_path": r"D:\尚硅谷\安装包\资料\掌柜智库课件1015\掌柜智库课件1015\2.资料\04-设备手册汇总\doc\室内无线网关的用户手册.pdf",
        "file_dir": r"D:\尚硅谷\项目\knowledge_base\output",
    }

    node = NodePDFToMD()
    response = node(init_state)

    # md_content 几千字，别直接 print
    for k, v in response.items():
        print(f"{k:12} = {str(v)[:80]}")
