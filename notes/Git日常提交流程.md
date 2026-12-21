# Git 日常提交流程

> 仓库：`https://github.com/lilin1-2/knowledge_base.git`
> 分支：`master`（已跟踪 `origin/master`）
> 远程别名：`origin`

## 一、VS Code 界面操作（推荐）

1. 点左侧 **源代码管理** 图标（`Ctrl+Shift+G`）。
2. 在“更改”列表里检查本次改了哪些文件，确认没有 `.env`、大文件、临时数据。
3. 暂存文件：
   - 鼠标移到文件上点 **`+`**，只暂存该文件；
   - 点“更改”标题旁的 **`+`**，暂存全部改动。
4. 在上方输入框填写提交说明（写清楚改了什么），点 **✓ 提交**（或 `Ctrl+Enter`）。
5. 点 **同步更改 / Sync Changes**（或命令面板 `Git: Push`）推送到 GitHub。

## 二、终端命令操作

在 VS Code 终端（PowerShell）里，项目目录下执行：

```bash
# 1. 开始工作前先拉取最新（多人协作时）
git pull

# 2. 查看当前改动
git status

# 3. 暂存要提交的文件（把 <文件> 换成具体文件）
git add processor/query_processor/base.py web/api/query_service.py
# 暂存本次所有改动：
# git add .
# 暂存整个仓库（含删除）：
# git add -A

# 4. 提交并写说明
git commit -m "完善查询接口的异常处理"

# 5. 推送到 GitHub
git push
```

已经执行过 `git push -u origin master`，之后直接 `git push` 即可，不用再带 `-u origin master`。

## 三、注意事项

- **提交前先 `git status`**，确认 `.env`、大文件、临时数据没有被加进去；`.gitignore` 已忽略 `.env`、`.venv/`、`.vscode/`、`output/`。
- **提交说明要写清楚改了什么**，例如 `添加 Milvus 检索节点`、`修复查询接口报错`，不要都写“更新”。
- **撤销暂存**：`git restore --staged <文件>`；丢弃未暂存修改要慎用 `git restore <文件>`。
- **push 超时**：确认 iKuuuVPN 开着（本地代理端口 `7890`）；GitHub 代理已配置在全局 Git 配置中，关掉 VPN 后 push 会失败。
- **不要提交密码、API Key**：`.env` 保持不入库，笔记和代码里也不要写明文密钥。
- **拉取远程更新**：`git pull`；首次克隆仓库用 `git clone <仓库地址>`。
- 查看提交历史：`git log --oneline`。
