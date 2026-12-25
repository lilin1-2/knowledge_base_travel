# 1.1 旅游知识库项目实战（旅游领域知识库问答）

基于掌柜智库 RAG 底层框架改造的 **旅游领域知识库问答系统**：支持上传旅游 PDF/Markdown 资料，解析、切分、向量化并入库；问答阶段**不划分资料主题、不按主题过滤、不做主题澄清**，所有资料切片统一参与全局混合检索，经 RRF 融合与重排后生成带来源引用的回答，支持 SSE 流式输出、多轮对话与历史记录；问答页提供“联网搜索”复选框（默认关闭），开启后并行调用百炼联网搜索 MCP 补充外部信息，关闭时完全不访问联网搜索。导入时仍保留 LLM 主题识别（`item_name`）作为来源元数据兼容字段，但不影响问答召回。

本版本与旧“掌柜智库”商品/万用表资料隔离，使用独立的 Milvus collection 与 MongoDB 数据库。

> 文档版本：v1.1（2026-12-22）。在 v1.0 旅游知识库基础上增补方案 B：注册/登录/退出、`user`/`admin` 角色、按用户隔离历史、查询/审计日志、管理员用户管理、Langfuse trace 跳转与 Locust 报告入口（详见下面“用户、权限与可观测”）。

---

## 1. 功能概览

### 导入端（端口 8000）

- 支持 `.pdf`、`.md` 上传，前端与后端双重校验；非法类型、空文件在导入页直接提示。
- PDF 经 MinerU 转为 Markdown；空文本/扫描件/加密或损坏 PDF 会失败并给出可读原因。
- Markdown 按标题切分（`d_node_document_split`）；导入时 e 节点仍会用 LLM 识别一个 `item_name` 写入切片元数据及 `ITEM_NAME_COLLECTION`（仅保留兼容，不参与问答过滤，无需按主题组织资料）。
- BGE-M3 生成稠密 + 稀疏向量，写入 Milvus `CHUNKS_COLLECTION`（默认 `kb_chunks_travel`）。
- 导入进度以中文节点名展示：开始上传文件 → 检查文件 →（PDF转Markdown）→ Markdown图片处理 → 文档切分 → 资料主题识别 → 向量生成 → 导入向量库。
- 导入服务提供 `/health`；同名 `file_title` 重传时先删后插，幂等覆盖。

### 问答端（端口 8001）

- 问题改写：a 节点读取最近 10 条历史；无历史时直接使用原问题（不调用 LLM），有历史时用 LLM 结合上下文补全指代关系得到 `rewritten_query`，改写失败自动回退原问题；不再调用 LLM 提取主题，也不再访问 `ITEM_NAME_COLLECTION`。改写后先过轻量守卫（`guards.py`）：退款未指明产品类型 → 澄清反问；真正的动态信息（天气/气温/下雨、时间词 + 航班/机票/房价/班次/时刻、余票/房态/库存）→ 明确说明动态信息不在知识库范围；未收录目的地/景区（如北京环球影城）→ 直接返回未收录模板；命中即短路到 g 节点，不进入检索、`sources=[]`。静态票价、开放时间、优惠等不拦截，进入检索由 Prompt 照原文回答并提示“以官方最新公告为准”。
- 全局检索：b 节点直接对 `CHUNKS_COLLECTION` 全部正文切片做 Milvus 稠密+稀疏混合检索（不带 `item_name` 过滤表达式），再经 RRF 融合与重排（相对阈值 `RERANK_RELATIVE_CUTOFF=0.65` 过滤低分尾部 + 断崖截断，最多取 Top 3 来源）。联网搜索默认关闭：开启后 `d` 节点与 `b` 节点并行，本地文档优先、联网结果作为补充（`source=web`，按 URL/标题去重），由 `f` 统一重排后取 Top 3；联网失败或未配置 MCP 时自动降级为空，不影响本地问答。
- 无相关资料、资料不足或检索/向量库异常时不编造，返回固定提示且 `sources=[]`；重排失败时降级保留前 3 条且 `score=None`。
- 返回 `answer`、`sources`（本地含 `file_title/title/chunk_id/item_name/score`，联网另含 `url/source=web`）、`knowledge_items`（按命中资料的“知识项-文档名”前缀、切片 title、item_name 回填规范知识项）、`image_urls`；流式模式 SSE 输出 `delta` + `final`。
- 问答页支持来源卡片（联网来源显示可点击 URL）、多轮上下文、历史回看与清空对话；顶部有“流式输出”“联网搜索”两个复选框，联网搜索默认不勾选。

### 用户、权限与可观测（v1.1 方案 B）

- 用户体系：开放注册（默认 `user`）、登录/退出、`/auth/me`；`HttpOnly` Cookie `kb_token`；默认管理员由 `ADMIN_USERNAME`/`ADMIN_PASSWORD` 在首次启动创建（默认 `admin`/`admin123456`，仅用于本地演示，提交前/部署时请修改）。
- 权限：普通用户只能问答、回看本人历史与本人日志；普通用户上传资料返回 403；管理员可上传资料、查看全部会话与日志、启停用户（不能禁用自己）、查看管理概览。
- 页面：`login.html`（登录/注册）、`chat.html`（问答+我的历史）、`history.html`（会话历史查询）、`logs.html`（查询日志/审计日志/管理后台）、`import.html`（管理员导入）。
- 日志：问答写入 `query_logs`，关键操作写入 `audit_logs`，历史消息 `chat_message` 带 `user_id`/`username`；日志写失败不影响主流程。
- Langfuse：配置 `LANGFUSE_PUBLIC_KEY`/`LANGFUSE_SECRET_KEY`/`LANGFUSE_BASE_URL` 时自动产生 trace；日志页/管理概览提供 trace 深链；未配置/失败自动降级为空操作。
- Locust：压测脚本 `practice/locustfile.py`，报告输出到 `docs/perf/locust-report.html`，管理员通过 `/perf/locust-report.html` 查看；报告缺失时入口隐藏。
- RAGAS 评估：`practice/eval/` 包含 10 条核心样本 + 8 条边界用例、`test.csv` / `test_result.csv` / `boundary_result.csv`（模板格式）、采集/评分/导出脚本；判官模型 `qwen4-max`，与老师模板对齐；报告见 `notes/1.1知识库项目实战_RAGAS评估报告.md`，公开结果见 `docs/perf/ragas-results.json`。

---

## 2. 目录结构（主要新增/修改部分）

```
knowledge_base_travel/
├─ config/travel_kb_config.py              # 阈值、文案与旧版 6 类兼容常量
├─ config/bailian_mcp_config.py            # 百炼联网搜索 MCP 配置（URL/Key/工具名/返回条数）
├─ web/api/import_service.py               # 导入服务（8000）：上传、状态、健康检查、错误脱敏（仅管理员）
├─ web/api/query_service.py                # 问答服务（8001）：问答/流、历史、日志、账号/管理/压测报告路由
├─ web/page/import.html                    # 导入页（登录/管理员门禁、校验、进度、失败原因）
├─ web/page/login.html                     # 登录/注册页（v1.1）
├─ web/page/chat.html                      # 问答页（账号、来源卡片、多轮、流式、联网搜索、清空）
├─ web/page/history.html                   # 会话历史查询页（v1.1，本人/管理员全部）
├─ web/page/logs.html                      # 查询/审计日志 + 管理后台/可观测（v1.1）
├─ processor/import_processor/
│  ├─ main_graph.py                        # 导入图（a→b/c→c→d→e→f→g），stream_mode="updates"
│  ├─ nodes/b_node_pdf_to_md.py            # PDF 解析失败/空文本可读报错
│  ├─ nodes/e_node_item_name_recognition.py# 资料主题 item_name 识别（LLM）并写入 item_name 集合
│  └─ nodes/d_node_document_split.py       # 沿用：按标题切分
├─ processor/query_processor/
│  ├─ main_graph.py                        # 问答图（a→b→e→f→g；开启联网后 a→[b,d]→e→f→g，c 停用）
│  ├─ guards.py                            # 轻量守卫（澄清/实时信息/未收录实体，检索前短路）
│  ├─ nodes/a_node_item_name_confirm.py    # 多轮问题改写 + 守卫调用
│  ├─ nodes/b_node_search_embedding.py     # 对全部正文切片做全局混合检索（不按 item_name 过滤）
│  ├─ nodes/d_node_web_search_mcp.py       # 可选联网搜索（百炼 MCP，默认关闭）
│  ├─ nodes/f_node_rerank.py               # 合并本地/联网文档并重排（相对阈值 + 断崖截断）+ 透传来源字段
│  ├─ nodes/g_node_answer_output.py        # Top3 生成、拒答、来源、SSE、历史
│  └─ prompt/                              # 问题改写与回答提示词
├─ utils/auth_utils.py                     # 密码哈希、token/Cookie、用户、日志、权限依赖（v1.1 新增）
├─ utils/langfuse_utils.py                 # Langfuse 埋点与 trace 链接（v1.1 新增）
├─ utils/mongo_history_utils.py            # 历史消息（含 sources、user_id/username）
├─ utils/milvus_utils.py                   # 混合检索异常向上传递
├─ data/travel/delivery/                   # 正式交付资料（13 份：10 官方 PDF + 2 自编合并 PDF + 1 MD）
├─ data/travel/docs/                       # 早期演示资料（9 MD + 1 PDF）
├─ data/travel/real_docs/                  # 官方资料整理稿（7 份 MD，交付 PDF 的来源）
├─ practice/locustfile.py                  # Locust 压测脚本（v1.1 旅行/认证版）
├─ practice/eval/                          # RAGAS 评估：test.csv/test_result.csv/boundary_result.csv、ragas_dataset.jsonl、采集/评分/导出脚本
├─ docs/perf/locust-report.html            # Locust HTML 压测报告（管理员可访问）
├─ docs/perf/ragas-results.json            # RAGAS 公开结果（汇总 + 逐题分数 + 边界用例）
├─ docs/screenshots/travel/                # 验收截图目录（v1.0 9 张 + v1.1 8 张，见第 9 节）
├─ notes/1.1知识库项目实战_PRD.md
├─ notes/1.1知识库项目实战_SPEC.md
├─ notes/1.1知识库项目实战_RAGAS评估报告.md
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
   - 联网搜索默认关闭，不开启时不依赖搜索服务；开启需配置 `MCP_DASHSCOPE_BASE_URL` 与 `OPENAI_API_KEY`（用于调用 `bailian_web_search` 工具，`count=3`，超时/失败自动降级），并保证能访问 DashScope 联网搜索服务。
   - **MongoDB 必连**：v1.1 的用户/登录态/历史/日志均在 MongoDB（`MONGO_DB_NAME=kb_travel`），Mongo 不可达时两个服务启动会失败；首次启动自动创建索引与默认管理员。
4. **`.env` 配置**（本文件不写任何真实密钥）：
   - 必须包含上述连接信息与模型配置；
   - 旅游项目使用独立 collection/DB：`CHUNKS_COLLECTION=kb_chunks_travel`、`MONGO_DB_NAME=kb_travel`；
   - v1.1 账号/观测相关：`ADMIN_USERNAME`（默认 `admin`）、`ADMIN_PASSWORD`（默认 `admin123456`）、`AUTH_TOKEN_DAYS`（默认 7）、`LANGFUSE_PUBLIC_KEY`、`LANGFUSE_SECRET_KEY`、`LANGFUSE_BASE_URL`、`LOCUST_REPORT_FILE`（可选）；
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

### 4.3 首次登录与账号（v1.1）

1. 先打开 <http://127.0.0.1:8001/login.html>：普通用户点“注册”创建账号（默认角色 `user`）；管理员用默认 `admin` / `admin123456` 登录（首次启动自动创建；正式演示前请通过 `.env` 的 `ADMIN_USERNAME`/`ADMIN_PASSWORD` 修改）。
2. 未登录访问 `chat.html`、`history.html`、`logs.html`、`import.html` 会自动跳到登录页；登录后 Cookie 为 `HttpOnly`，退出后失效。
3. 普通用户：问答、本人历史/日志；管理员：额外可打开 <http://127.0.0.1:8000/import.html> 上传资料，以及 `logs.html` 的“管理”页签（概览、用户管理、Langfuse/Locust 入口）。
4. 登录 Cookie 以 `127.0.0.1` 为域，两个端口共享；如用 `localhost` 打开页面，请两个服务保持同一主机名。

---

## 5. 导入旅游资料与重建向量库

### 5.1 首次导入

1. 启动两个服务（导入 8000、问答 8001），并用管理员账号登录 <http://127.0.0.1:8001/login.html>；普通用户登录后只能使用问答页，管理员可问答和导入；
2. 打开导入页 <http://127.0.0.1:8000/import.html>（管理员也可从问答页顶栏“资料导入”进入），将 `data/travel/delivery/` 下全部 13 份正式资料（10 篇官方 PDF + 2 篇自编合并 PDF + 1 篇自编 MD，覆盖旅游需求、交通、景点、线路、美食、酒店六类主题）一次或逐篇上传；早期演示资料 `data/travel/docs/`（9 MD + 1 PDF）也可用于回归；
3. 观察每个文件状态：`处理中 → 已完成/失败`；成功任务日志应包含“检查文件、Markdown图片处理、文档切分、资料主题识别、向量生成、导入向量库”，PDF 另有“PDF转Markdown”；

4. 也可用 curl（先登录获取 Cookie，再携带 Cookie 上传/查询；普通用户上传会返回 403）：

```bat
curl -c cookie.txt -H "Content-Type: application/json" -d "{\"username\":\"admin\",\"password\":\"admin123456\"}" http://127.0.0.1:8001/auth/login
curl -b cookie.txt -F "files=@data/travel/delivery/旅游资料整理_13份/自编资料合并/旅游知识库-旅游需求与美食推荐.md" http://127.0.0.1:8000/upload
curl -b cookie.txt http://127.0.0.1:8000/status/<task_id>
```

### 5.2 远程共享环境注意事项

- 本项目写入独立 collection（本机 `.env` 为 `kb_chunks_travel_v2`，默认示例名 `kb_chunks_travel`），与旧项目的 `kb_chunks` 隔离；历史库为 `kb_travel`。
- **2026-12-24 全局检索改造后无需重新导入**：查询已不再按 `item_name` 过滤，只要当前 `CHUNKS_COLLECTION`（本机 `.env` 为 `kb_chunks_travel_v2`）中已有导入的正文切片即可直接问答；`ITEM_NAME_COLLECTION` 仅保留为导入兼容元数据，不再参与召回。改造后需重启问答服务（8001）使新代码生效。
- 如果向量库被旧数据污染或需要重建：
  1. 确认 `.env` 中 `CHUNKS_COLLECTION` 为新的 collection 名（例如 `kb_chunks_travel_日期`）；
  2. 重启两个服务；
  3. 将 `data/travel/delivery/` 全部文件重新上传即可。
- 同名文档重传会自动覆盖（按 `file_title` 先删后插），无需手动清理。
- 可在 Milvus 中核对：`CHUNKS_COLLECTION`（本机 `.env` 为 `kb_chunks_travel_v2`）中每篇文档的 `file_title` 与 `title` 正确、切片非空；`ITEM_NAME_COLLECTION` 是否写入不影响问答。

### 5.3 失败文件处理

- 上传 `.txt`：前端直接提示“仅支持 PDF/Markdown（.pdf/.md）”；
- 空文件：提示“文件为空”；
- 损坏/加密/扫描版 PDF：任务失败并提示“PDF 解析失败，请确认文件未损坏、未加密且为可读文本 PDF 或 Markdown”或“PDF 未解析出可用文本…”，不影响其他文件与后续上传。

---

## 6. 接口速查

### 导入服务（8000）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查（公开） |
| GET | `/auth/me` | 当前登录用户 |
| POST | `/auth/logout` | 退出并清除 Cookie |
| POST | `/upload` | 上传文件（管理员），返回 `task_ids`、`failed_files`（含原因） |
| GET | `/status/{task_id}` | 任务状态（管理员），返回 `status`、`done_list`、`running_list`、`error` |

### 问答服务（8001）

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查 |
| POST | `/auth/register` | 注册（`username`、`password`，可选 `display_name`；默认 `user`） |
| POST | `/auth/login` | 登录（成功后设置 `kb_token` Cookie；禁用账号 403） |
| POST | `/auth/logout` | 退出 |
| GET | `/auth/me` | 当前用户（`id`、`username`、`role`、`display_name` 等） |
| POST | `/query` | 请求体 `{query, session_id, is_stream, enable_web_search}`（`enable_web_search` 可选，默认 `false`）；非流式直接返回 `answer/sources/knowledge_items/image_urls/error`，流式返回任务受理信息 |
| GET | `/stream/{session_id}` | SSE 事件流（`progress/delta/final` 等） |
| GET | `/history/{session_id}` | 返回 `{items:[{role,text,ts,image_urls,sources,knowledge_items}]}` |
| DELETE | `/history/{session_id}` | 清空该会话历史 |
| GET | `/api/history/sessions` | 历史会话列表（普通用户本人；管理员可带 `scope=all` 看全部）；查询参数 `scope`、`username`、`keyword`、`page`、`page_size` |
| GET | `/api/history/sessions/{session_id}` | 会话详情（含消息列表，返回 `session` + `items`） |
| GET | `/api/logs/queries` | 查询日志（普通用户仅本人，管理员全部；支持 `scope`、`username`、`status`、`knowledge_item`、`keyword`、`page`、`page_size`） |
| GET | `/api/logs/audit` | 审计日志（普通用户仅本人，管理员全部；支持筛选分页） |
| GET | `/api/admin/overview` | 管理概览（用户/查询/会话统计、`langfuse_url`、`locust_report_url`） |
| GET | `/api/admin/users` | 用户列表（管理员） |
| PATCH | `/api/admin/users/{user_id}/status` | 启停用户（管理员，body `{"status":"active"|"disabled"}`，不能操作自己） |
| GET | `/perf/{filename:path}` | 管理员访问 `docs/perf/` 下的压测报告文件（路径逃逸/目录请求拒绝） |

---

## 7. 验收结果（2026-12-21 ~ 12-22 实测）

> 修订说明：以下 v1.0~v1.2 实测与 RAGAS 评估结果是在 2026-12-21~23 的旧机制（固定 6 类知识项 → 主题对齐过滤）下记录的，作为历史验收记录保留。2026-12-24 问答已改为**全局检索**：不提取/限制资料主题、不按 `item_name` 过滤、不做主题澄清；旧的主题澄清类验收项不再适用，新机制下需重启 8001 后按“导入 → 人工试问来源 → RAGAS”重新验收。

### 7.1 v1.0 旅游知识库（AC-01 ~ AC-12）

| 编号 | 场景 | 结果 |
| --- | --- | --- |
| AC-01 | 上传旅游 MD 和旅游 PDF（早期演示资料 9 MD + 1 PDF；正式资料为 `data/travel/delivery/` 13 份） | ✅ 10 个任务全部 completed；Milvus 入库正常 |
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

说明：以上接口验收均已实测通过，对应页面截图见第 9 节。

### 7.2 v1.1 方案 B（账号/权限/日志/可观测，AC-13 ~ AC-20）

| 项目 | 结果 |
| --- | --- |
| 端到端回归脚本 | ✅ 47/47 通过（注册/登录/退出、401/403、越权访问、会话与日志隔离、管理员功能、上传校验、损坏 PDF、Langfuse trace、`/perf` 防护、流式问答、清空历史） |
| 账号与权限 | ✅ 开放注册默认 `user`；禁用账号登录返回 403；禁用账号旧 Cookie 返回 403；普通用户上传资料 403；普通用户访问管理接口 403；管理员不能禁用自己（400） |
| 会话与日志隔离 | ✅ 普通用户 B 无法查看/删除用户 A 的会话详情，不能向 A 的会话提问；即使传 `scope=all` 也只能看到本人数据；管理员可查看全部会话/日志并启停用户 |
| Langfuse | ✅ 真实 trace 生成，`query_logs.trace_url` 可跳转（例如 `https://jp.cloud.langfuse.com/project/.../traces/...`），管理概览显示“打开 Langfuse 控制台” |
| Locust | ✅ `practice/locustfile.py` 使用 v1.1 账号登录 + 旅游问题；`docs/perf/locust-report.html` 已生成（3 并发、12s、20 请求、0 失败、平均 17ms） |
| 示例数据 | ✅ 测试账号/测试会话/测试日志已清理，仅保留 `admin` 与管理员演示会话；正式资料 13 份已入库 `kb_chunks_travel_v2` |

> Locust 报告生成命令（先确保压测账号存在，或通过环境变量指定）：
> `uv tool run --from locust locust -f practice/locustfile.py --headless -u 3 -r 1 -t 12s --tags health read --html docs/perf/locust-report.html`

说明：`--tags` 多个标签需用空格分隔（写 `health,read` 会被当成单个标签导致 “No tasks defined”）。默认账号 `locust_demo` / `locust123456` 测试后已清理，重跑前请按 `practice/locustfile.py` 头部说明注册，或设置 `LOCUST_USERNAME` / `LOCUST_PASSWORD`。

### 7.3 RAGAS 评估（2026-12-24）

- 评估框架：RAGAS 0.4.4；判官 `qwen4-max` + `text-embedding-v4`；隔离环境 `output/ragas-venv`
- 数据集：**10 条核心样本**（覆盖三亚、成都、杭州、山东 4 个目的地与旅游需求/交通/景点/线路/美食/酒店 6 个知识项：旅游需求 1、交通 3、景点 2、线路 2、美食 1、酒店 1）+ **8 条边界/多轮用例**（B1–B8，人工判定纳入正式评测）；采集真实接口回答与 Milvus 上下文
- 模板对齐：`practice/eval/test.csv`（UTF-8-SIG，`question,ground_truth`）→ 评分后输出 `practice/eval/test_result.csv`（UTF-8-SIG，模板 9 列，contexts 为 JSON 字符串，None/NaN 指标统一记 0）与 `practice/eval/boundary_result.csv`（UTF-8-SIG，边界用例结果 + 人工判定 verdict/verdict_note）
- 全量核心样本（10 条）：F 0.9617、AR 0.9435、CP 1.0000、CR 1.0000、AC 0.7615、**RAGAS 综合 0.9333**（回答率 100%、文件命中率 100%、知识项命中率 100%）
- 边界用例（8 条）：严格通过 8/8（100%），无部分通过/未通过；澄清（B1/B2）、实时信息（B3/B7）、未收录（B4/B6）、多轮追问（B5/B8）均按预期处理
- 主要短板：AnswerCorrectness 仍最低（0.7615），与参考答案粒度/回答详略有关；Q10 车票退票回答较简略 AC 0.5345
- 非流式延迟（10 条）：平均 3.40s、中位 2.66s、P90 4.62s
- 上一版评测（2026-12-24 优化前：全量 0.9174、边界 5/8）及更早的 24 条 `qwen-flash` 结果保留在 Git 历史中
- 详细分析、逐题明细与复现方式见 `notes/1.1知识库项目实战_RAGAS评估报告.md`

---

## 8. 演示流程（约 5 分钟）

1. 打开登录页（`/login.html`）演示注册普通用户；再用管理员登录，打开日志页展示管理概览、用户管理、Langfuse/Locust 入口（AC-13~AC-20）。
2. 管理员打开导入页，展示已导入状态/上传一篇合法 MD，再上传一个损坏 PDF 展示失败原因（AC-11）。
3. 打开问答页，依次问：
   - `旅游知识库需求包含哪些资料类型？`（AC-02）
   - `三亚有哪些必去景点？`（AC-03）
   - `从北京到三亚怎么去？`（AC-04）
   - `三亚4日游怎么安排？`（AC-05）
   - `三亚有什么好吃的？`、`三亚住哪个区域比较方便？`（AC-06）
   - `三亚有哪些必去景点？` → 追问 `哪些适合带孩子？`（AC-07）
   - `今天天气怎么样？`（AC-08）
   - `退款怎么处理？` → `酒店`（AC-09）
   - `基金风险揭示包含哪些内容？`（AC-10）
4. 刷新页面展示历史回看（含来源），点击“清空对话”后再提问（AC-12）。
5. 打开“历史”和“日志”页，展示会话详情/来源、查询日志、审计日志；普通用户登录确认只看到本人数据与管理入口隐藏。
6. 更多演示问题见 `practice/eval/test.csv` 与 `practice/eval/ragas_dataset.jsonl`（10 条核心题 + 8 条边界用例）。

---

## 9. 截图索引

截图目录：`docs/screenshots/travel/`（共 17 张；接口级用例 AC-01/AC-11/AC-12/AC-20 由端到端脚本覆盖）。

**v1.0 旅游问答（9 张）**

| 文件名 | 内容 | 对应验收 |
| --- | --- | --- |
| `v10-02-chat-requirements.png` | 旅游需求资料类型问答 + 来源 | AC-02 |
| `v10-04-chat-transport.png` | 北京到三亚交通 + 来源 | AC-04 |
| `v10-05-chat-route.png` | 三亚 4 日游线路 + 多来源 | AC-05 |
| `v10-06-chat-food.png` | 三亚美食 + 来源 | AC-06 |
| `v10-07-chat-multiturn.png` | 多轮追问（带老人孩子 → 适合孩子的景点）+ 来源 | AC-07 |
| `v10-08-chat-out-of-scope.png` | 非旅游问题拒答、无来源 | AC-08 |
| `v10-09-chat-clarify.png` | “退款怎么处理？”澄清轮 | AC-09 |
| `v10-09-chat-clarify-followup.png` | 澄清后酒店退改回答 + 来源 | AC-09 |
| `v10-10-chat-out-of-scope-finance.png` | 基金问题拒答、无来源 | AC-10 |

**v1.1 方案 B（8 张）**

| 文件名 | 内容 | 对应验收 |
| --- | --- | --- |
| `v11-01-login.png` | 登录/注册页 | AC-13 |
| `v11-02-chat-qa.png` | 管理员问答：三亚必去景点 + 3 条来源 + 命中知识项 | AC-03、AC-14 |
| `v11-03-history.png` | 会话历史查询页 | AC-15 |
| `v11-04-logs-queries.png` | 查询日志页（含用户、范围、Trace 链接） | AC-16 |
| `v11-05-admin-overview.png` | 管理后台概览：统计、Langfuse 入口、Locust 报告入口、用户管理 | AC-17~AC-19 |
| `v11-06-admin-users.png` | 用户管理列表（角色/状态/启停操作） | AC-17 |
| `v11-07-import-admin.png` | 管理员导入页 | AC-14 |
| `v11-08-locust-report.png` | Locust HTML 压测报告 | AC-19 |

---

## 10. 常见问题

- **启动报 `ModuleNotFoundError: No module named 'config'` / `'processor'`**：请用 `.venv\Scripts\python.exe -m web.api.import_service` / `-m web.api.query_service`，并确认当前目录为 `knowledge_base_travel`。
- **问答页提示 API 未连接 / 请求失败**：确认 8001（问答）和 8000（导入）服务均已启动，端口未被占用。
- **导入任务失败 `PermissionError ... D:\file ... 拒绝访问`**：将 `.env` 中 `DATA_BASED_ROOT_DIR` 临时改为 `./output/uploads`（并创建目录）后重启导入服务。
- **PDF 失败**：确认 PDF 可正常打开、非加密/扫描件；MinerU 账号 token 与网络可用。演示时优先保留 MD 版本。
- **导入阶段资料主题识别失败**：e 节点仍会把文件名和前 3 个切片交给 LLM 识别兼容 `item_name`；若失败先检查模型服务是否可用、资料正文是否有可读内容（该字段已不参与问答检索）。
- **问答总是提示未找到资料**：确认 `.env` 指向的 `CHUNKS_COLLECTION`（本机为 `kb_chunks_travel_v2`）中已有导入切片，并重启问答服务（8001）加载全局检索代码；无需检查 `ITEM_NAME_COLLECTION`，也无需按主题重导。
- **MongoDB 连接失败**：确认 VPN/校园网可访问 `MONGO_URL` 对应地址与端口，再启动问答服务。
- **旧商品内容混入**：确认 `CHUNKS_COLLECTION` 为旅游专用 collection（本机为 `kb_chunks_travel_v2`），不要复用旧 `kb_chunks`；必要时新建 collection 并重新导入旅游资料。
- **接口返回 `知识库暂时不可用`**：检查 Milvus 地址/collection 是否存在并已导入资料、BGE-M3 模型路径是否可读。
- **流式模式无回答**：确认 `streamToggle` 勾选且浏览器可访问 `/stream/{session_id}`；可先切回非流式排查。
- **开启联网搜索没有网页来源**：确认问答页“联网搜索”复选框已勾选、`.env` 已配置 `MCP_DASHSCOPE_BASE_URL` 与 `OPENAI_API_KEY`、服务进程能访问外网；MCP 调用失败/超时会自动降级为空，不影响本地回答，可查看服务日志中的“联网搜索”告警。联网结果只作为补充来源，若与更相关的本地资料竞争，最多仍只取 Top 3 来源。
- **Locust 报 `No tasks defined`**：`--tags` 后多个标签用空格分隔（如 `--tags health read`），不要在标签之间加逗号。
- **Locust 登录失败**：默认压测账号 `locust_demo`/`locust123456` 已在校验后清理，请先注册该账号，或用 `LOCUST_USERNAME`/`LOCUST_PASSWORD` 指定已有账号。
- **`.uv-cache/` 体积大**：已加入 `.gitignore`，不要提交；可删除后由 uv 重新生成。

---

## 11. 交付与提交检查

- 交付目录建议命名：`组名_姓名_知识库_旅游`；包含源码（不含 `.venv/`、`.env`、`output/`、`__pycache__/`、`.git/`）、`data/travel/delivery/`、`README_TRAVEL_KB.md`、`docs/screenshots/travel/`、`notes/1.1知识库项目实战_PRD.md`、`notes/1.1知识库项目实战_SPEC.md`。
- `.gitignore` 已忽略 `.env`、`.venv`、`output` 等；提交前执行 `git status` 复核，确保无密钥与环境文件。
- v1.1 交付物包含 `docs/perf/locust-report.html`、`docs/perf/ragas-results.json`、`notes/1.1知识库项目实战_RAGAS评估报告.md`、`practice/eval/` 下评估脚本、`test.csv` / `test_result.csv` / `boundary_result.csv` 与数据集，以及 `docs/screenshots/travel/` 下 17 张截图；Mongo 测试数据已清理（仅保留 `admin` 与演示会话）。
