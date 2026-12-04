# 视健康 · 眼底筛查与医患随访多智能体系统

面向眼底图像辅助筛查与全流程医患随访的医疗 AI 系统，采用**“本地视觉推理与数据底座 + 华为云 AgentArts 多智能体大脑 + Material You 温暖三端前端”**协同架构：

- **本地数据与视觉推理（FastAPI + SQLite + GPU）**：封装六模型眼底推理（质控、糖网 0–4 级分级、五标签异常、视盘视杯分割、十一标签双分支集成、青光眼筛选）与四类糖网病灶定位（MA / HE / EX / SE）、确定性 L0–L4 转诊规则、同眼跨期对比以及双版本 A4/PDF 报告。
- **华为云 AgentArts 多智能体大脑（LangGraph + 知识库 + MaaS DeepSeek）**：容器内置 21 条结构化 `[SRC_*]` 医学与科普知识库，运行四阶段双端编排图（急症与意图守门 -> 知识库检索 -> 报告/症状/科普专业分支 -> 安全护栏），通过脱敏上下文协同生成临床与患者回复，并通过 SSE 实时推送阶段进度与流式输出。
- **三端独立前端（Vue 3 + Vite + Tailwind CSS）**：提供统一入口（`/`）、患者个人眼健康空间（`/patient`）、眼科医生原生阅片工作站（`/doctor`）与医院拍片室双目采集端（`/imaging`）。

---

## 一、快速启动（本地全栈）

推荐在 `conda py310` 环境下使用根目录统一启动器 [run.py](run.py)（在任意 Python 环境下执行也会自动切换至 `py310`）：

```powershell
# 1. 首次使用可从模板复制本机配置（.env / .env.local 均已被 .gitignore 忽略）
if (-not (Test-Path .env) -and -not (Test-Path .env.local)) { Copy-Item .env.example .env.local }

# 2. 检查 Python 环境、模型权重、演示样片与配置
python run.py doctor

# 3. 启动本地后端（127.0.0.1:8000，自动托管构建好的前端）
python run.py
```

启动后访问 `http://127.0.0.1:8000/`（已内置 3 位预置体验档案：`13800138001` 张建国、`13800138002` 林晓雯、`13800138003` 李秀英）：
- **三端入口**：`http://127.0.0.1:8000/`
- **患者个人空间**：`http://127.0.0.1:8000/patient`
- **医生临床阅片工作站**：`http://127.0.0.1:8000/doctor`
- **医院拍片室采集端**：`http://127.0.0.1:8000/imaging`
- **服务健康检查**：`http://127.0.0.1:8000/healthz`、`http://127.0.0.1:8000/readyz`

---

## 二、前端开发与构建（`frontend/`）

```powershell
cd frontend
npm install

# 开发热更新模式（需同时运行 python run.py）
npm run dev       # 访问 http://127.0.0.1:5173

# 生产构建（输出至 frontend/dist，由 python run.py 自动托管）
npm run build
```

---

## 三、华为云 AgentArts 高代码容器部署

1. 在本机 `.env` 中配置 `MAAS_API_KEY`、`RETINA_AGENTARTS_ENDPOINT`、`RETINA_AGENTARTS_REGION`、`RETINA_AGENTARTS_RUNTIME`，以及华为云访问密钥（将 `credentials.csv` 放于根目录，或配置 `HUAWEICLOUD_SDK_AK` / `HUAWEICLOUD_SDK_SK`）。
2. 执行一键部署与在线冒烟验收：

```powershell
python run.py deploy
```

该命令会自动检测或拉起 Docker Desktop，构建 `linux/arm64` 容器镜像（含 [agent/runtime/app.py](agent/runtime/app.py)、[clinical_agent_graph.py](inference/clinical_agent_graph.py) 与 `knowledge_base/`），推送至 SWR，更新云端 Runtime 并安全注入 `MAAS_API_KEY`，最后自动发起脱敏请求验证上线生效。

本地开发验证 SDK 协议也可运行：

```powershell
agentarts dev --host 127.0.0.1 --port 8080
```

---

## 四、目录结构

| 目录 / 文件 | 用途 |
| --- | --- |
| `run.py` / `.env.example` | 一键启动、自检、测试与上云部署入口及配置模板 |
| `frontend/` | Vue 3 + Vite + Tailwind CSS 三端前端工程 |
| `inference/` | FastAPI 服务、六模型视觉推理、四类病灶定位、L0–L4 分诊、SQLite 档案、SSE 流式与脱敏桥接 |
| `agent/runtime/` | 华为云 AgentArts 高代码 SDK 入口与容器依赖 |
| `knowledge_base/` | 5 份结构化眼科医学与患者通俗科普知识库（21 条 `[SRC_*]`） |
| `portable/` | 便携启动、模型注册表、本地 Qwen 备选解读与一键上云脚本 |
| `02_模型训练与评估/`、`cloud_upload/`、`configs/`、`scripts/`、`training/` | 锁定模型权重与 SHA-256 校验保护资产 |
| `tests/` | 单元测试集（使用合成图像与模拟引擎，无需 GPU 即可快速校验） |

---

## 五、测试与校验

```powershell
python run.py doctor
python run.py test
```

详细医学边界、标签字典与架构基线见 [PROJECT_ROADMAP.md](PROJECT_ROADMAP.md)，团队开发红线见 [AGENTS.md](AGENTS.md)。
