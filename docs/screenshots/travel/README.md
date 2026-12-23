# 验收截图目录

本目录保存 1.1 旅游知识库验收截图（2026-12-22），共 17 张，对应 `README_TRAVEL_KB.md` 第 9 节：

## v1.0 旅游问答（9 张）

- `v10-02-chat-requirements.png`：旅游需求资料类型问答（AC-02）
- `v10-04-chat-transport.png`：北京到三亚交通（AC-04）
- `v10-05-chat-route.png`：三亚 4 日游线路（AC-05）
- `v10-06-chat-food.png`：三亚美食（AC-06）
- `v10-07-chat-multiturn.png`：多轮追问（AC-07）
- `v10-08-chat-out-of-scope.png`：非旅游问题拒答（AC-08）
- `v10-09-chat-clarify.png`：退款问题澄清轮（AC-09）
- `v10-09-chat-clarify-followup.png`：澄清后酒店退改回答（AC-09）
- `v10-10-chat-out-of-scope-finance.png`：基金问题拒答（AC-10）

## v1.1 方案 B（8 张）

- `v11-01-login.png`：登录/注册页（AC-13）
- `v11-02-chat-qa.png`：管理员问答：三亚必去景点 + 3 条来源 + 命中知识项（AC-03、AC-14）
- `v11-03-history.png`：会话历史查询页（AC-15）
- `v11-04-logs-queries.png`：查询日志页（AC-16）
- `v11-05-admin-overview.png`：管理后台概览（AC-17~AC-19）
- `v11-06-admin-users.png`：用户管理（AC-17）
- `v11-07-import-admin.png`：管理员导入页（AC-14）
- `v11-08-locust-report.png`：Locust 压测报告（AC-19）

说明：AC-01（10 篇资料导入）、AC-11（非法/损坏文件）、AC-12（流式/历史/清空）、AC-20（回归与越权）已通过端到端接口脚本覆盖，未单独截图。截图为合并前（导入 8000、问答 8001）采集，登录账号为管理员演示账号；合并后统一通过 `http://127.0.0.1:8000` 访问，页面功能与权限不变。
