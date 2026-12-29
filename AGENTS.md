# MaaFgo 自维护分支约定

本仓库以 [官方 MaaFgo](https://github.com/xlxyvergil/MaaFgo) 为基线，只维护上游尚未满足的需求。优先考虑整体架构、实际执行效率、功能运行时的模型 Token 消耗和长期维护成本。

**Token 消耗只统计用户使用功能时产生的模型输入和输出**，覆盖从任务编排、执行监督到结果汇报的完整流程。开发与审查 Agent 在分析、编写代码、测试和复审时使用的 Token 不计入该指标。不得为节省开发阶段的 Token 而省略必要的分析、测试或审查。

## 分支与远端

- `upstream` 指向 `xlxyvergil/MaaFgo`，只拉取。`origin` 指向 `Superhuulk/MaaFgo`，是默认推送目标。
- 本地 `main` 跟踪 `upstream/main`，`origin/main` 镜像官方主线。只允许快进，不在 `main` 提交自研代码、文档或工作流。
- `custom` 跟踪 `origin/custom`，是日常开发、审查和自用构建的基线。本文件仅在此分支及其派生分支维护。新工作从 `custom` 开始，按功能拆成可独立审查、撤销的提交。
- 不强推共享分支，不批量推送标签。推送 `v*` 标签会涉及上游发布流程。保留用户已有改动和未跟踪文件，按路径暂存本次修改。

## 同步上游

1. 检查 `git status -sb` 和 `git remote -v`。在 `custom` 上执行 `git pull --ff-only origin custom`，先同步协作改动。遇到分叉或本地修改会被覆盖时，先检查差异。
2. 在 `custom` 上执行 `git sync-upstream`，只快进本地和 Fork 的 `main`。这是本地 Git 别名，新克隆可在配置好两个远端后依次执行以下等效命令。任何一步失败均停止同步。

   ```sh
   git fetch --no-tags upstream refs/heads/main:refs/heads/main
   git push --no-follow-tags origin refs/remotes/upstream/main:refs/heads/main
   ```

3. 用 `git log --oneline HEAD..main` 和 `git diff --stat HEAD...main` 检查上游改动，特别关注与自研功能重叠的任务、选项、识别和测试。确认后在 `custom` 执行 `git merge --no-edit main`。逐项解决冲突，不用整文件覆盖或强制重置。
4. 检查 `git diff --check main...HEAD` 和 `git diff --stat main...HEAD`，确认剩余差异都有必要。完成下方回归后再推送 `git push origin custom`。记录上游基线、自研差异、验证结果及未验项目。

## 复用与退出原则

- 先查官方任务、资源、Pipeline、Python Action、MCP 和 MXU。直接复用已有能力，缺口优先用小型独立模块补齐，尽量减少对高频变更文件的修改。
- 官方实现与自研功能重叠时，以官方为准。按同一组验收用例核对目标、风险、结果和性能。满足需求后在同一轮迁移调用方，删除重复实现、开关、兼容入口和过时文档，保留有价值的行为回归。部分覆盖时只维护剩余差异。
- 允许破坏性更新。禁止为了旧调用保留兼容接口、别名、双执行路径或长期降级分支。配套修改调用方、测试和说明。
- MaaFgo 负责本地识别和游戏动作，官方 MCP 与 MXU 负责预览、授权、调度、运行状态和停止。DSH 负责理解意图、消歧、监督和汇报。复用官方状态，不另建执行器、队列或平行状态机。
- 优先单账号。只传目标与必要摘要，按需查询候选。正常路径避免新增固定 MCP 往返、后台模型调用和图片上传。性能改动对照请求次数、模型可见字节和返回延迟，字节数与计费 Token 分开报告。

## 验收与部署

- 按 [README 回归验证](README.md#回归验证) 准备环境。每次同步代码或资源后运行 `python tools/run_tests.py`。任务、选项或 Pipeline 变化先跑 `python tools/run_tests.py --suite static`，再做 README 中含 `--require-tracked-imports` 的校验。纯文档改动检查链接、命令和 `git diff --cached --check`。
- 对会消耗素材的流程，先验证无消耗路径。指定对象必须在消费前核实，歧义、未命中、前提矛盾时停止。保留 MXU 本机确认，结果不明不自动重发。区分流程终态和游戏实际效果。实机写入按用户明确授权的范围执行。
- 自用构建与官方安装分目录，避免自动更新覆盖自研文件。增量部署先核对版本并备份，再校验变更文件，保留发行包版本信息。源码同步不连带打包、部署、重载或实机操作。
- 公开仓库只提交必要的源码、测试和脱敏资料。不要提交凭据、配对配置、账号数据、个人路径、原始日志或游戏截图。
