"""
诊断 VL_MODEL：找出 .env 里哪个模型名在 DashScope 兼容模式下真的能用。

用法（项目根目录）：
    uv run .venv/Scripts/python.exe test/check_vl_model.py

它做三件事：
1. 把 .env 里读到的配置原样打印出来（用 repr，能看出多余空格/引号）
2. 拿一张真实图片，逐个试候选模型名，第一个成功的就告诉你该把 VL_MODEL 改成什么
3. 报错信息按「401 是 key 错 / 404 是模型名错 / 403 是没权限」帮你判断
"""

import base64
import sys
from pathlib import Path

# 把项目根目录塞进 sys.path：这样在终端里直接跑本脚本也能 import 到 config/utils
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_openai import ChatOpenAI  # noqa: E402

from config.lm_config import lm_config  # noqa: E402

# 拿一张 b 节点解压出来的图来试（路径按你机器改）
IMAGES_DIR = Path(r"D:\尚硅谷\项目\knowledge_base\output\室内无线网关的用户手册\images")


def mask(key: str) -> str:
    """key 只露头尾，别把整串打到日志里"""
    return f"{key[:6]}...{key[-4:]}" if key else "(空)"


def main():
    print("=" * 60)
    print("1. 当前 .env 读到的配置（repr 能看出多余空格）")
    print("=" * 60)
    print("base_url   =", repr(lm_config.base_url))
    print("vl_model   =", repr(lm_config.vl_model))
    print("llm_model  =", repr(lm_config.llm_model))
    print("item_model =", repr(lm_config.item_model))
    print("api_key    =", mask(lm_config.api_key))
    print()

    # 候选模型名：第一个是 .env 里现在的值，后面是 DashScope 常见可用的 VL 模型
    candidates = [
        lm_config.vl_model,     # 先试 .env 里现在的值
        "qwen3.7-flash",        # 新一代原生多模态，便宜
        "qwen3.8-flash",        # 更新一代
        "qwen3.5-flash",
        "qwen-vl-max",          # 老牌视觉理解，名字最稳
        "qwen-vl-plus",
    ]

    image = next(IMAGES_DIR.glob("*.jpg"), None)
    if image is None:
        print(f"找不到图片：{IMAGES_DIR}，先跑一遍 b 节点再试")
        return

    b64 = base64.b64encode(image.read_bytes()).decode("utf-8")
    message = [{
        "role": "user",
        "content": [
            {"type": "text", "text": "这张图里是什么？用一句话说，不超过 20 字。"},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ],
    }]

    print("=" * 60)
    print(f"2. 逐个试模型（测试图：{image.name[:20]}...）")
    print("=" * 60)
    seen = set()
    for model in candidates:
        if not model:
            print("[跳过] 模型名为空 -> .env 里没写 VL_MODEL")
            continue
        if model in seen:
            continue
        seen.add(model)
        try:
            client = ChatOpenAI(
                model=model,
                base_url=lm_config.base_url,
                api_key=lm_config.api_key,
                temperature=0,
            )
            reply = client.invoke(message)
            print(f"[OK ] {model!r}")
            print(f"      回复：{reply.content.strip()[:60]}")
            print()
            print(f">>> 把 .env 里的 VL_MODEL 改成：{model}")
            return
        except Exception as e:  # noqa: BLE001 诊断脚本就要把所有错都打出来
            print(f"[ERR] {model!r} -> {type(e).__name__}: {str(e)[:140]}")

    print()
    print("全部失败。按报错对照：")
    print("  401 / invalid_api_key  -> OPENAI_API_KEY 不对（和模型名无关）")
    print("  404 / Model not exist  -> 模型名不对，或这个模型你没开通")
    print("  403                    -> 这个 key 没有该模型权限")


if __name__ == "__main__":
    main()
