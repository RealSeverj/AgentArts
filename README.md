# 视健康·眼底筛查与医患随访多智能体系统

面向眼底图像辅助筛查与医患双向随访的 FastAPI 项目，包含视觉模型推理路由（质控、糖网五级分级、视盘/视杯分割、十一标签研究模型、青光眼模型与四类病灶候选定位）、标准化 L1–L4 转诊决策、医患双端演示门户、医院拍片室模拟端、华为云 MaaS / 本地 Qwen 报告解读，以及 AgentArts（Dify 0.6.0）双应用工作流模板。

## 本地完整演示

推荐在 `conda py310` 环境下使用根目录一键脚本 [run.py](run.py)（在任意 Python 环境下执行也会自动切换至 `py310`）：

```powershell
# 1. 沿用现有 .env。首次使用且没有本机配置时可创建 .env.local
if (-not (Test-Path .env) -and -not (Test-Path .env.local)) { Copy-Item .env.example .env.local }

# 2. 一键检查 Python 环境、模型权重、演示样片与 LLM 配置
python run.py doctor

# 3. 一键启动本机后端 + 医患双端门户 + 拍片室（默认 127.0.0.1:8000）
python run.py
```

启动后直接访问以下本机入口（已内置 3 位预置演示患者档案，可直接体验）：

- **新版 Vue + Material You 工作台（构建后自动托管）**：`http://127.0.0.1:8000/`
- **经典本机患者端 / 医生端**：[http://127.0.0.1:8000/v1/demo](http://127.0.0.1:8000/v1/demo) 与 [http://127.0.0.1:8000/v1/demo?role=doctor](http://127.0.0.1:8000/v1/demo?role=doctor)
- **经典本机拍片室模拟端**：[http://127.0.0.1:8000/v1/imaging_room](http://127.0.0.1:8000/v1/imaging_room)
- **服务健康检查**：`http://127.0.0.1:8000/healthz` 与 `http://127.0.0.1:8000/readyz`

### Vue 3 + Vite + Tailwind CSS 前端工作台（`frontend/`）

前端位于 `frontend/` 目录，采用暖米白/杏色与鼠尾草绿的 Material You 风格，集成患者管家、医生会诊台、医院拍片室、多智能体轨迹与知识溯源展示、以及 A4 报告预览：

```powershell
# 开发热更新模式（需同时运行 python run.py）
cd frontend
npm install
npm run dev      # 访问 http://127.0.0.1:5173

# 生产构建（构建后由 python run.py 在 http://127.0.0.1:8000/ 自动托管）
npm run build
```

> 也支持通过 `portable/install.py`（Python 3.12 独立便携环境）与 `portable/run.py serve --device cpu --host 127.0.0.1 --port 8766` 启动。

## 本地 LangGraph 与 AgentArts 高代码演示

已有 `py310` 推理环境先执行 `python -m pip install -r requirements-agent.txt`，再运行 `python run.py`。在患者门户绑定预置档案 `13800138001`，然后输入「帮我看左眼最新报告」。LangGraph 会先检查急症信号，再调用本地报告工具。有待分析影像时会运行本地视觉推理，已有报告时直接读取 SQLite。配置 MaaS 后，DeepSeek 从程序提供的通俗说明中选择补充内容。报告和分诊建议由本地规则提供，模型调用失败时仍能打开报告。

要验证 AgentArts 的调用协议，在仓库根目录的 `py310` 环境运行：

```powershell
python -m pip install -r requirements-agentarts.txt
agentarts dev --host 127.0.0.1 --port 8080
```

在另一个 PowerShell 窗口发起同一会话的两次调用：

```powershell
$headers = @{'x-hw-agentarts-session-id' = 'retina-demo'}
$uri = 'http://127.0.0.1:8080/invocations'
$type = 'application/json; charset=utf-8'
Invoke-RestMethod -Uri $uri -Method Post -Headers $headers -ContentType $type -Body (@{message = '13800138001'} | ConvertTo-Json -Compress)
Invoke-RestMethod -Uri $uri -Method Post -Headers $headers -ContentType $type -Body (@{message = '帮我看左眼最新报告'} | ConvertTo-Json -Compress)
```

SDK 入口使用同一张 LangGraph 图和独立的演示 SQLite，预置左眼报告可用于验证 MaaS 解读。SDK 的演示接口返回文本，本地门户可以打开完整图文报告。开发模式和 `python run.py` 共用配置加载器，依次读取 `.env` 和可选的 `.env.local`，并优先采用已有的进程环境变量。

### 从本机工作台协同云端多智能体大脑

安装 `requirements-agentarts.txt` 后，在本机 `.env` 配置 `RETINA_AGENTARTS_ENDPOINT`（HTTPS 网关地址）、`RETINA_AGENTARTS_REGION`、`RETINA_AGENTARTS_RUNTIME`，以及 `RETINA_AGENTARTS_CREDENTIALS_FILE`（华为云访问密钥 CSV 的本机路径）。也可通过 `HUAWEICLOUD_SDK_AK` 和 `HUAWEICLOUD_SDK_SK` 提供 IAM 凭据。

重启 `python run.py` 后，医患双端默认以**“本地数据与视觉推理 + 云端 AgentArts 多智能体大脑”**协同运行：
- 本地后端负责读取本地 SQLite、在本地 GPU 执行新片六模型与四类病灶推理并生成 A4 图文报告；
- 发往华为云 AgentArts 的上下文**严格脱敏**（不发送患者真实姓名与手机号），云端容器内打包了 `knowledge_base/` 并运行双端四阶段 LangGraph（急症与意图守门 -> 知识库检索 -> 报告/症状/科普分支 -> 安全护栏）结合华为云 MaaS DeepSeek 生成回答，随后由本机合并报告链接返回前端展示；
- 也可在顶部引擎切换器随时切回「本地离线智能体（兜底）」。

云端入口实现在 [agent/runtime/app.py](agent/runtime/app.py)，双端协同图在 [inference/clinical_agent_graph.py](inference/clinical_agent_graph.py)，部署配置位于 [.agentarts_config.yaml](.agentarts_config.yaml) 与 [Dockerfile](Dockerfile)。在 `.env` 配置好 `RETINA_AGENTARTS_CREDENTIALS_FILE`（如根目录 `credentials.csv`，已被 `.gitignore` 忽略）或 `HUAWEICLOUD_SDK_AK` / `HUAWEICLOUD_SDK_SK` 及 `MAAS_API_KEY` 后，可直接一键完成构建、推流 SWR、更新云端 Runtime 并执行线上冒烟验收：

```powershell
python run.py deploy
```

（该命令会自动检测或拉起 Docker Desktop，构建 `linux/arm64` 镜像、推送到西南-贵阳 SWR、同步注入 `MAAS_API_KEY` 并验证云端响应；也可以通过 `--tag`、`--swr-org`、`--swr-repo` 覆盖默认参数。）部署和调用说明另见 [华为云运行时 SDK 文档](https://support.huaweicloud.com/highcode-agentarts/agentarts_10_030.html)。

## 启用医生端报告大模型解读

打开本机医生端报告页后，点击 **生成解读** 即可由大模型基于结构化报告证据生成临床复核辅助解读。默认 `--llm auto` 模式策略如下：

1. **华为云 MaaS DeepSeek（推荐，无需本地下载 GGUF）**
   在本机 `.env` 中配置 `MAAS_API_KEY`，运行 `python run.py` 会自动启用华为云 MaaS DeepSeek 解读（也可加 `--llm maas` 或 `--maas-llm`）。视觉推理全程在本机执行，仅结构化要点通过 HTTPS 发送至 MaaS。
2. **本地 Qwen2.5-1.5B（纯离线备选）**
   未配置 `MAAS_API_KEY` 时，若本机 `inference_runtime/local_llm/` 下存在 `llama.cpp/llama-server.exe` 与 `qwen2.5-1.5b-ollama.gguf`，将自动拉起本地推理（端口 `8091`）；若两者都未配置，服务会安静跳过该能力，主流程与医患门户不受影响。

## 公网 API 与原有低代码应用

| 使用场景 | 入口与网络依赖 |
| --- | --- |
| 本地医患门户、拍片室和视觉推理 | `python run.py` 启动本机 FastAPI。启用 DeepSeek 时由本机直接调用 MaaS。 |
| 云端高代码患者演示 | AgentArts Runtime 启动 SWR 镜像，容器内使用预置档案，直接调用 MaaS。 |
| 原有 JSONL / Dify 工作流调本机 FastAPI | 工作流引用的 API 需要云端可访问的 HTTPS 地址。可使用临时隧道，或沿用已有的固定域名反向代理。 |

1. **用临时地址联调**
   先启动本地 API，再另开终端启动临时 HTTPS 隧道：
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
   拿到输出的 `https://xxxx.trycloudflare.com` 地址后，导出工作流包并导入 AgentArts：
   ```powershell
   python run.py export --origin https://xxxx.trycloudflare.com
   ```
   导出文件位于 `agent/agent_ready_local/dify_workflows/`（已忽略，内含本机随机 `X-API-Key`）。
2. **沿用固定域名**
   在本机配置文件中设置 `RETINA_PUBLIC_ORIGIN` 和 `RETINA_SSH_HOST`，运行 `python run.py up`。该命令同时启动本机 API 和 SSH 反向隧道。固定域名的 HTTPS 反代需要转发到云主机的回环端口，默认 `18000`，可由 `RETINA_REMOTE_PORT` 调整。域名、SSH 别名和密钥均保存在本机配置中。

更多智能体编排与接口契约见 [agent/多智能体编排与受众扩展指南.md](agent/多智能体编排与受众扩展指南.md)。

## 模型权重与演示素材说明

- 核心权重由 [portable/models.json](portable/models.json) 与 [模型权重索引.json](模型权重索引.json) 索引，多病种/青光眼锁定配置位于 `02_模型训练与评估/`；四类病灶分割权重位于 `inference_runtime/lesion_localization/model.safetensors`。运行 `python run.py doctor` 可一键核对缺失项。
- 仓库 `master` 分支保留 3 个最小演示资源（`examples/IDRiD_03.jpg`、`inference_runtime/local_gpu/retina_public_sample_proxy.jpg`、`inference/reference_cases/idrid_03/masks.png`），确保拉取代码后零配置即可跑通预置 3 位患者的闭环演示；来源及许可见 [examples/IDRiD-LICENSE.txt](examples/IDRiD-LICENSE.txt)。

## 目录结构与测试

| 目录 / 文件 | 用途 |
| --- | --- |
| `run.py` / `.env.example` | 团队统一本地化一键入口、环境自检与配置模板 |
| `AGENTS.md` | 团队开发与编码智能体协作规范（含医患文案边界） |
| `inference/` | FastAPI、共享 LangGraph、视觉推理、L0–L4 转诊、医患门户和报告 |
| `portable/` | 便携入口、模型注册表、本地解读服务和可选 SSH 反向隧道 |
| `agent/runtime/` | AgentArts 高代码 SDK 适配和云端安装依赖 |
| `agent/`、`knowledge_base/` | 原有 Dify 0.6.0 模板、JSONL / 工作流导出以及眼科知识库 |
| `inference_runtime/` | 本机运行数据、数据库和模型资产 |
| `configs/`、`training/`、`scripts/` | 模型配置与保留脚本 |
| `tests/` | 单元测试（使用合成图像与模拟引擎，无需 GPU 或权重即可快速验证） |

运行全部单元测试：

```powershell
python run.py test
```

详细系统演进与接口说明见 [PROJECT_ROADMAP.md](PROJECT_ROADMAP.md)。
