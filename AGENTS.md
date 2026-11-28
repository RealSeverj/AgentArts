# 视健康·项目开发协作规范（AGENTS.md）

本文件适用于本项目内所有协作开发者及编码智能体（Antigravity / Codex 等），提交代码前请务必遵守：

## 1. 默认本地化与零敏感信息入库
- **禁止硬编码个人配置**：不得在任何源码、Dify YAML 模板或文档默认值中写入真实个人域名、服务器 SSH 别名、私网 IP 或 API Key（如 `MAAS_API_KEY`、`RETINA_API_KEY`）。
- **个人配置走 `.env.local`**：本机差异化参数统一放在根目录 `.env.local`（基于 `.env.example` 复制，已被 `.gitignore` 忽略），由 `run.py` 自动加载。
- **默认本地启动**：`python run.py`（等价于 `python run.py local`）必须始终默认启动本机 `127.0.0.1:8000` 服务，不得把公网隧道作为默认前提；需要临时给华为云 AgentArts 联调时，使用 `cloudflared tunnel --url http://127.0.0.1:8000` 配合 `python run.py export --origin <临时域名>`。

## 2. 医患双端输出边界（核心体验红线）
- **医生端（临床严肃模式）**：保持 L1–L4（及 L0 待复核）标准化转诊分诊结构、触发依据、参考来源与病灶定位报告。
- **患者端（温暖亲切模式）**：修改 [inference/hospital_system.py](inference/hospital_system.py) 中的 `build_patient_reply` 和 `render_patient_report_html` 时，必须保持**安抚、口语化、患者看得懂**的表达风格，严禁退化成生硬的免责公文或术语堆砌；同时必须完整保留 L1–L4 对应的建议科室、复查时限和急诊警示 `safety_note`。

## 3. 仓库资产与分支约定
- `master` 分支保留 3 个最小开源演示素材（`examples/IDRiD_03.jpg`、`inference_runtime/local_gpu/retina_public_sample_proxy.jpg`、`inference/reference_cases/idrid_03/masks.png`），确保任何成员拉库后可直接跑通预置 3 位演示患者闭环；不要在 `master` 上删除这 3 个文件。
- 不恢复已清理的 `_archive/` 目录；如需制作不含任何图片与本地运行痕迹的纯源码发布包，请在独立的发布分支上处理。

## 4. 变更前校验
- 每次提交前须运行 `python run.py test`（基于 `conda py310` 环境）并确认全部单元测试通过，运行 `python run.py doctor` 检查基础环境状态。
- 仓库内文档与提示文案不使用 emoji 表情符号。
