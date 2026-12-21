# 1.1 旅游知识库项目实战（旅游领域知识库问答）

基于掌柜智库 RAG 底层框架改造的 **旅游领域知识库问答系统**：支持上传旅游 PDF/Markdown 资料，按 6 个知识项（旅游需求、交通、景点、线路、美食、酒店）解析、切分、向量化并入库；问答时先判断是否属于旅游领域、识别知识项与改写问题，再按知识项过滤检索，经 RRF 融合与重排后生成带来源引用的回答，支持 SSE 流式输出、多轮对话与历史记录。

本版本与旧“掌柜智库”商品/万用表资料隔离，使用独立的 Milvus collection 与 MongoDB 数据库。

---

## 1. 功能概览

### 导入端（端口 8000）

- 支持 `.pdf`、`.md` 上传，前端与后端双重校验；非法类型、空文件在导入页直接提示。
- PDF 经 MinerU 转为 Markdown；空文本/扫描件/加密或损坏 PDF 会失败并给出可读原因。
- Markdown 按标题切分（`d_node_document_split`），旅游知识项由文件名前缀 `知识项-文档名` 识别，无法识别时回退 LLM 判定，仍失败则报错。
- BGE-M3 生成稠密 + 稀疏向量，写入 Milvus `CHUNKS_COLLECTION`（默认 `kb_chunks_travel`）。
- 导入进度以中文节点名展示：开始上传文件 → 检查文件 →（PDF转Markdown）→ Markdown图片处理 → 文档切分 → 旅游知识项识别 → 向量生成 → 导入向量库。
- 导入服务提供 `/health`；同名 `file_title` 重传时先删后插，幂等覆盖。

### 问答端（端口 8001）

- 范围识别（`travel` / `clarify` / `out_of_scope`）与 6 类知识项识别，结果做规范枚举校验；LLM 异常时关键词兜底。
- 检索时按识别出的知识项过滤（`item_name in [...]`），Milvus 混合检索 + RRF 融合 + 重排，最多取 Top 3 来源。
- 领域外问题、资料不足或检索/向量库异常时不编造，返回固定提示且 `sources=[]`；重排失败时降级保留前 3 条且 `score=None`。
- 返回 `answer`、`sources`（含 `file_title/title/chunk_id/item_name/score`）、`knowledge_items`、`image_urls`；流式模式 SSE 输出 `delta` + `final`。
- 问答页支持来源卡片、命中知识项标签、多轮上下文、历史回看与清空对话。

---

## 2. 目录结构（主要新增/修改部分）

```
knowledge_base_travel/
├─ config/travel_kb_config.py              # 旅游知识项常量、文案、阈值、别名映射
├─ web/api/import_service.py               # 导入服务（8000）：上传、状态、健康检查、错误脱敏
├─ web/api/query_service.py                # 问答服务（8001）：非流式/流式、历史、清空、健康检查
├─ web/page/import.html                    # 导入页（校验、进度、失败原因）
├─ web/page/chat.html                      # 问答页（来源卡片、知识项、多轮、流式、清空）
├─ processor/import_processor/
│  ├─ main_graph.py                        # 导入图（a→b/c→c→d→e→f→g），stream_mode="updates"
│  ├─ nodes/b_node_pdf_to_md.py            # PDF 解析失败/空文本可读报错
│  ├─ nodes/e_node_item_name_recognition.py# 旅游知识项识别（前缀→LLM）
│  └─ nodes/d_node_document_split.py       # 沿用：按标题切分
├─ processor/query_processor/
│  ├─ main_graph.py                        # 问答图（a→b→e→f→g，c/d 停用）
│  ├─ nodes/a_node_item_name_confirm.py    # 领域/知识项识别、澄清、改写
│  ├─ nodes/b_node_search_embedding.py     # 知识项过滤检索
│  ├─ nodes/f_node_rerank.py               # 重排 + 透传来源字段
│  ├─ nodes/g_node_generate_answer.py      # Top3 生成、拒答、来源、SSE、历史
│  └─ prompt/                              # 领域识别与回答提示词
├─ utils/mongo_history_utils.py            # 历史消息（含 sources）
├─ utils/milvus_utils.py                   # 混合检索异常向上传递
├─ data/travel/docs/                       # 旅游演示资料（9 MD + 1 PDF）
├─ data/travel/资料清单与演示问题.md        # 资料清单与演示问题
├─ docs/screenshots/travel/                # 验收截图目录（待补充截图）
├─ notes/1.1知识库项目实战_PRD.md
├─ notes/1.1知识库项目实战_SPEC.md
└─ README_TRAVEL_KB.md
```

---

## 3. 启动前置

1. **Python 3.11** 虚拟环境（项目已配 `.venv`，`.venv/Scripts/python.exe`）；依赖由 `pyproject.toml` / `uv.lock` 管理，可运行 `uv sync --frozen` 补齐。`.venv` 不纳入提交。
2. **中间件可访问**（当前课程环境为远程共享环境，具体地址写在 `.env`）：
   - MongoDB（历史记录）：`MONGO_URL`、`MONGO_DB_NAME=kb_travel`
   - Milvus（向量库）：`MILVUS_URL`、`CHUNKS_COLLECTION=kb_chunks_travel`
   - MinIO（图片上传，非问答必需）：`MINIO_ENDPOINT`、`MINIO_BUCKET_NAME=knowledge-base`
   - MinerU（PDF 解析）：`MINERU_API_TOKEN`、`MINERU_BASE_URL`
3. **模型与网络**：
   - BGE-M3 本地模型路径 `BGE_M3_PATH`（需存在）；
   - LLM/嵌入/重排通过 DashScope 兼容接口（`OPENAI_API_BASE`、`OPENAI_API_KEY`、`LLM_DEFAULT_MODEL=qwen-flash` 等），需能访问外网；
   - 联网搜索节点（`d`）已停用，不依赖搜索服务。
4. **`.env` 配置**（本文件不写任何真实密钥）：
   - 必须包含上述连接信息与模型配置；
   - 旅游项目使用独立 collection/DB：`CHUNKS_COLLECTION=kb_chunks_travel`、`MONGO_DB_NAME=kb_travel`；
   - 若上传时出现 `DATA_BASED_ROOT_DIR` 目录无权限，可将 `.env` 中该项临时改为 `./output/uploads`（并确保目录存在）。

---

## 4. 启动方式（在项目根目录 `knowledge_base_travel` 下执行）

> 必须使用 `python -m` 模块方式启动。直接执行 `python web\api\import_service.py` 会因 `sys.path` 只包含 `web\api` 而报 `ModuleNotFoundError: No module named 'config'` / `'processor'`。

### 4.1 启动导入服务（8000）

```bat
cd /d D:\尚硅谷\项目\knowledge_base_travel
.venv\Scripts\python.exe -m web.api.import_service
```

- 导入页：<http://127.0.0.1:8000/import.html>
- 接口文档：<http://127.0.0.1:8000/docs>
- 健康检查：<http://127.0.0.1:8000/health>

### 4.2 启动问答服务（8001）

```bat
cd /d D:\尚硅谷\项目\knowledge_base_travel
.venv\Scripts\python.exe -m web.api.query_service
```

- 问答页：<http://127.0.0.1:8001/chat.html>
- 接口文档：<http://127.0.0.1:8001/docs>
- 健康检查：<http://127.0.0.1:8001/health>

> 两个服务需在不同终端窗口同时运行；页面内 `API_BASE` 固定为 `http://127.0.0.1:8000` / `8001`，如需改端口请同步修改 `import.html` / `chat.html`。

---

## 5. 导入旅游资料与重建向量库

### 5.1 首次导入

1. 启动导入服务；
2. 打开导入页，将 `data/travel/docs/` 下全部 10 篇资料（9 篇 MD + 1 篇 PDF，覆盖 6 类知识项）一次或逐篇上传；
3. 观察每个文件状态：`处理中 → 已完成/失败`；成功任务日志应包含“检查文件、Markdown图片处理、文档切分、旅游知识项识别、向量生成、导入向量库”，PDF 另有“PDF转Markdown”；
4. 也可用 curl：

```bat
curl -F "files=@data/travel/docs/景点-三亚必去景点.md" http://127.0.0.1:8000/upload
curl http://127.0.0.1:8000/status/<task_id>
```

### 5.2 远程共享环境注意事项

- 本项目写入 `kb_chunks_travel`，与旧项目的 `kb_chunks` 隔离；历史库为 `kb_travel`。
- 如果向量库被旧数据污染或需要重建：
  1. 确认 `.env` 中 `CHUNKS_COLLECTION` 为新的 collection 名（例如 `kb_chunks_travel_日期`）；
  2. 重启两个服务；
  3. 将 `data/travel/docs/` 全部文件重新上传即可。
- 同名文档重传会自动覆盖（按 `file_title` 先删后插），无需手动清理。
- 可在 Milvus 中核对：每篇文档的 `item_name` 均属于 6 个规范名、`file_title` 与 `title` 正确。

### 5.3 失败文件处理

- 上传 `.txt`：前端直接提示“仅支持 PDF/Markdown（.pdf/.md）”；
- 空文件：提示“文件为空”；
- 损坏/加密/扫描版 PDF：任务失败并提示“PDF 解析失败，请确认文件未损坏、未加密且为可读文本 PDF 或 Markdown”或“PDF 未解析出可用文本…”，不影响其他文件与后续上传。

---

## 6. 接口速查

### 导入服务（8000）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| POST | `/upload` | 上传文件，返回 `task_ids`、`failed_files`（含原因） |
| GET | `/status/{task_id}` | 返回 `status`（processing/completed/failed）、`done_list`、`running_list`、`error` |

### 问答服务（8001）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| POST | `/query` | 请求体 `{query, session_id, is_stream}`；非流式直接返回 `answer/sources/knowledge_items/image_urls/error`，流式返回任务受理信息 |
| GET | `/stream/{session_id}` | SSE 事件流（`progress/delta/final` 等） |
| GET | `/history/{session_id}` | 返回 `{items:[{role,text,ts,image_urls,sources,knowledge_items}]}` |
| DELETE | `/history/{session_id}` | 清空该会话历史 |

---

## 7. 验收结果（2026-12-21 实测）

| 编号 | 场景 | 结果 |
| --- | --- | --- |
| AC-01 | 上传 9 篇旅游 MD + 1 篇旅游 PDF | ✅ 10 个任务全部 completed；Milvus `kb_chunks_travel` 入库正常 |
| AC-02 | “旅游知识库需求包含哪些资料类型？” / “覆盖哪些目的地？” | ✅ 答案正确，来源为旅游需求文档 |
| AC-03 | “三亚有哪些必去景点？” | ✅ 答案完整，来源包含 MD 与 PDF 对应章节 |
| AC-04 | “从北京到三亚怎么去？” | ✅ 答案基于交通资料并展示来源 |
| AC-05 | “三亚4日游怎么安排？” | ✅ 返回行程、住宿/交通与美食建议，来源 ≤3 条 |
| AC-06 | “三亚有什么好吃的？” / “三亚住哪个区域比较方便？” | ✅ 分别命中美食、酒店知识项 |
| AC-07 | 先问“三亚4天3晚带老人孩子怎么玩？”再问“有哪些适合带孩子的景点？” | ✅ 结合上文继续回答，来源正确 |
| AC-08 | “今天北京天气怎么样？” | ✅ 返回固定领域外提示，`sources=[]` |
| AC-09 | “退款怎么处理？” → “酒店” | ✅ 先澄清；追问“酒店”后返回酒店取消与退款规则及来源 |
| AC-10 | “基金亏损了怎么处理？” | ✅ 返回固定领域外提示，不出现金融答案 |
| AC-11 | 上传 `.txt`、空文件、损坏 PDF | ✅ 前端/任务给出可读失败原因，系统仍可继续使用 |
| AC-12 | 流式问答、历史回看、清空后 `/history` 为空 | ✅ SSE 正常（ready/progress/delta/final）；历史含来源；清空后为空 |

说明：以上接口验收均已实测通过；页面截图待按第 9 节清单补充到 `docs/screenshots/travel/`。

---

## 8. 演示流程（约 5 分钟）

1. 打开导入页，展示已导入状态/上传一篇合法 MD，再上传一个损坏 PDF 展示失败原因（AC-11）。
2. 打开问答页，依次问：
   - `旅游知识库需求包含哪些资料类型？`（AC-02）
   - `三亚有哪些必去景点？`（AC-03）
   - `从北京到三亚怎么去？`（AC-04）
   - `三亚4日游怎么安排？`（AC-05）
   - `三亚有什么好吃的？`、`三亚住哪个区域比较方便？`（AC-06）
   - `三亚有哪些必去景点？` → 追问 `哪些适合带孩子？`（AC-07）
   - `今天天气怎么样？`（AC-08）
   - `退款怎么处理？` → `酒店`（AC-09）
   - `基金风险揭示包含哪些内容？`（AC-10）
3. 刷新页面展示历史回看（含来源），点击“清空对话”后再提问（AC-12）。
4. 更多演示问题见 `data/travel/资料清单与演示问题.md`。

---

## 9. 截图索引（待补充）

截图目录：`docs/screenshots/travel/`，建议命名：

| 文件名 | 内容 | 对应验收 |
| --- | --- | --- |
| `01-import-success.png` | 导入页 10 篇旅游资料已完成状态/进度日志 | AC-01 |
| `02-import-failed-pdf.png` | 上传损坏 PDF 显示失败原因 | AC-11 |
| `03-import-failed-txt.png` | 上传 `.txt` 显示类型校验提示 | AC-11 |
| `04-chat-requirements.png` | 旅游需求问答 + 来源卡片 | AC-02 |
| `05-chat-sanya-attractions.png` | 三亚必去景点 + 来源 | AC-03 |
| `06-chat-transport.png` | 北京到三亚交通 + 来源 | AC-04 |
| `07-chat-route.png` | 三亚 4 日游线路 + 多来源 | AC-05 |
| `08-chat-food.png` | 三亚美食 + 来源 | AC-06 |
| `09-chat-hotel.png` | 三亚住宿区域 + 来源 | AC-06 |
| `10-chat-multiturn.png` | 多轮追问 + 来源 | AC-07 |
| `11-chat-out-of-scope.png` | 天气/基金越界拒答、无来源 | AC-08 / AC-10 |
| `12-chat-clarify.png` | 退款澄清轮 | AC-09 |
| `13-chat-clarify-followup.png` | 澄清后酒店退改回答 + 来源 | AC-09 |
| `14-chat-streaming.png` | 流式输出/进度展示 | AC-12 |
| `15-chat-history-clear.png` | 刷新后历史回看或清空后状态 | AC-12 |

> 建议用浏览器窗口截取完整问答区域（包含问题、回答、来源卡片与命中知识项标签）。

---

## 10. 常见问题

- **启动报 `ModuleNotFoundError: No module named 'config'` / `'processor'`**：请用 `.venv\Scripts\python.exe -m web.api.import_service` / `-m web.api.query_service`，并确认当前目录为 `knowledge_base_travel`。
- **问答页提示 API 未连接 / 请求失败**：确认 8001（问答）和 8000（导入）服务均已启动，端口未被占用。
- **导入任务失败 `PermissionError ... D:\file ... 拒绝访问`**：将 `.env` 中 `DATA_BASED_ROOT_DIR` 临时改为 `./output/uploads`（并创建目录）后重启导入服务。
- **PDF 失败**：确认 PDF 可正常打开、非加密/扫描件；MinerU 账号 token 与网络可用。演示时优先保留 MD 版本。
- **知识项识别失败**：文件命名为 `知识项-文档名`（如 `景点-三亚必去景点.md`），知识项只能是 6 个规范名之一，或保证正文清晰可识别。
- **MongoDB 连接失败**：确认 VPN/校园网可访问 `MONGO_URL` 对应地址与端口，再启动问答服务。
- **旧商品内容混入**：确认 `CHUNKS_COLLECTION` 为旅游专用 collection（`kb_chunks_travel`），不要复用旧 `kb_chunks`；必要时新建 collection 并重新导入旅游资料。
- **接口返回 `知识库暂时不可用`**：检查 Milvus 地址/collection 是否存在并已导入资料、BGE-M3 模型路径是否可读。
- **流式模式无回答**：确认 `streamToggle` 勾选且浏览器可访问 `/stream/{session_id}`；可先切回非流式排查。

---

## 11. 交付与提交检查

- 交付目录建议命名：`组名_姓名_知识库_旅游`；包含源码（不含 `.venv/`、`.env`、`output/`、`__pycache__/`、`.git/`）、`data/travel/docs/`、`README_TRAVEL_KB.md`、`docs/screenshots/travel/`、`notes/1.1知识库项目实战_PRD.md`、`notes/1.1知识库项目实战_SPEC.md`。
- `.gitignore` 已忽略 `.env`、`.venv`、`output` 等；提交前执行 `git status` 复核，确保无密钥与环境文件。
