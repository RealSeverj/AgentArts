# 视健康·眼底筛查与医患随访多智能体系统

面向眼底图像辅助筛查与医患双向随访的 FastAPI 项目，包含视觉模型推理路由（质控、糖网五级分级、视盘/视杯分割、十一标签研究模型、青光眼模型与四类病灶候选定位）、标准化 L1–L4 转诊决策、医患双端演示门户、医院拍片室模拟端、华为云 MaaS / 本地 Qwen 报告解读，以及 AgentArts（Dify 0.6.0）双应用工作流模板。

## 快速开始（双人本地化默认模式）

推荐在 `conda py310` 环境下使用根目录一键脚本 [run.py](run.py)（在任意 Python 环境下执行也会自动切换至 `py310`）：

```powershell
# 1. 首次拉取代码后，复制环境变量模板为个人本地配置（可选，已有默认值）
copy .env.example .env.local

# 2. 一键检查 Python 环境、模型权重、演示样片与 LLM 配置
python run.py doctor

# 3. 一键启动本机后端 + 医患双端门户 + 拍片室（默认 127.0.0.1:8000）
python run.py
```

启动后直接访问以下本机入口（已内置 3 位预置演示患者档案，可直接体验）：

- **本机患者端**：[http://127.0.0.1:8000/v1/demo](http://127.0.0.1:8000/v1/demo)
- **本机医生端**：[http://127.0.0.1:8000/v1/demo?role=doctor](http://127.0.0.1:8000/v1/demo?role=doctor)
- **本机拍片室模拟端**：[http://127.0.0.1:8000/v1/imaging_room](http://127.0.0.1:8000/v1/imaging_room)
- **服务健康检查**：`http://127.0.0.1:8000/healthz` 与 `http://127.0.0.1:8000/readyz`

> 也支持通过 `portable/install.py`（Python 3.12 独立便携环境）与 `portable/run.py serve --device cpu --host 127.0.0.1 --port 8766` 启动。

## 启用医生端报告大模型解读

打开本机医生端报告页后，点击 **生成解读** 即可由大模型基于结构化报告证据生成临床复核辅助解读。默认 `--llm auto` 模式策略如下：

1. **华为云 MaaS DeepSeek（推荐，无需本地下载 GGUF）**
   在 `.env.local` 中填入 `MAAS_API_KEY=你的密钥`（该文件已加入 `.gitignore`，不会入库），运行 `python run.py` 会自动检测并启用华为云 MaaS DeepSeek 解读（也可在运行命令后加 `--llm maas` 或 `--maas-llm` 强制开启）。视觉推理全程在本机执行，仅结构化要点通过 HTTPS 发送至 MaaS。
2. **本地 Qwen2.5-1.5B（纯离线备选）**
   未配置 `MAAS_API_KEY` 时，若本机 `inference_runtime/local_llm/` 下存在 `llama.cpp/llama-server.exe` 与 `qwen2.5-1.5b-ollama.gguf`，将自动拉起本地推理（端口 `8091`）；若两者都未配置，服务会安静跳过该能力，主流程与医患门户不受影响。

## 脱离个人服务器的 AgentArts 云端联调方案

日常 95% 开发在 `127.0.0.1:8000` 完成，无需任何公网服务器。当需要华为云 AgentArts 平台实际回调你的本机工作流时，按场景二选一：

1. **各自临时联调（零服务器依赖，推荐）**
   另开终端启动免配置临时 HTTPS 隧道（例如 Cloudflare Quick Tunnel）：
   ```powershell
   cloudflared tunnel --url http://127.0.0.1:8000
   ```
   拿到输出的 `https://xxxx.trycloudflare.com` 地址后，导出工作流包并导入 AgentArts：
   ```powershell
   python run.py export --origin https://xxxx.trycloudflare.com
   ```
   导出文件位于 `agent/agent_ready_local/dify_workflows/`（已忽略，内含本机随机 `X-API-Key`）。
2. **固定服务器反代（按需兼容）**
   如有共用云主机或个人反向代理服务器，在个人 `.env.local` 中设置 `RETINA_PUBLIC_ORIGIN` 和 `RETINA_SSH_HOST`，运行 `python run.py up` 即可；仓库内不保留任何个人域名或密钥。

更多智能体编排与接口契约见 [agent/多智能体编排与受众扩展指南.md](agent/多智能体编排与受众扩展指南.md)。

## 模型权重与演示素材说明

- 核心权重由 [portable/models.json](portable/models.json) 与 [模型权重索引.json](模型权重索引.json) 索引，多病种/青光眼锁定配置位于 `02_模型训练与评估/`；四类病灶分割权重位于 `inference_runtime/lesion_localization/model.safetensors`。运行 `python run.py doctor` 可一键核对缺失项。
- 仓库 `master` 分支保留 3 个最小演示资源（`examples/IDRiD_03.jpg`、`inference_runtime/local_gpu/retina_public_sample_proxy.jpg`、`inference/reference_cases/idrid_03/masks.png`），确保拉取代码后零配置即可跑通预置 3 位患者的闭环演示；来源及许可见 [examples/IDRiD-LICENSE.txt](examples/IDRiD-LICENSE.txt)。

## 目录结构与测试

| 目录 / 文件 | 用途 |
| --- | --- |
| `run.py` / `.env.example` | 团队统一本地化一键入口、环境自检与配置模板 |
| `AGENTS.md` | 团队开发与编码智能体协作规范（含医患文案边界） |
| `inference/` | FastAPI 后端、视觉推理、L1–L4 转诊决策、医患门户与双版报告 |
| `portable/` | 便携启动入口与本地 Qwen / MaaS 解读挂载 |
| `agent/`、`knowledge_base/` | Dify 0.6.0 工作流模板、导出脚本及眼科随访/科普知识库 |
| `configs/`、`training/`、`scripts/` | 模型配置与保留脚本 |
| `tests/` | 单元测试（使用合成图像与模拟引擎，无需 GPU 或权重即可快速验证） |

运行全部单元测试：

```powershell
python run.py test
```

详细系统演进与接口说明见 [PROJECT_ROADMAP.md](PROJECT_ROADMAP.md)。
