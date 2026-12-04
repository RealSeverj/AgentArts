# 视健康 · 眼底筛查与医患随访多智能体系统

基于“本地视觉推理与数据底座 + 华为云 AgentArts 多智能体大脑 + Vue 3 三端前端”的眼底筛查与随访系统。

---

## 一、目录结构

```text
AgentArts/
├── run.py                  # 统一入口（本地启动 / doctor / test / deploy）
├── Dockerfile              # 华为云 AgentArts ARM64 容器构建文件
├── .agentarts_config.yaml  # AgentArts Runtime 部署配置
├── cloud_agent/            # 云端 Agent 服务（SDK 入口、LangGraph 四阶段图、知识库、部署脚本）
├── backend/                # 本地后端（FastAPI、六模型+四类病灶视觉引擎、L0-L4 临床分诊、HIS/PACS、单测）
├── frontend/               # 本地前端（Vue 3 + Vite + Tailwind CSS，患者/医生/拍片室三端）
├── models/                 # 统一模型目录（权重文件 gitignore，models.json 与校验 JSON 受追踪）
├── runtime/                # 本地运行期数据（SQLite、上传影像、报告缓存，整目录 gitignore）
└── backup/                 # 历史训练配置与旧训练脚本归档
```

---

## 二、快速启动

推荐在 `conda py310` 环境运行（任意 Python 环境调用 `run.py` 也会自动切换至 `py310`）：

```powershell
# 1. 首次使用从模板创建本机配置
if (-not (Test-Path .env) -and -not (Test-Path .env.local)) { Copy-Item .env.example .env.local }

# 2. 环境与模型自检
python run.py doctor

# 3. 启动本地全栈服务（127.0.0.1:8000，自动托管 frontend/dist）
python run.py
```

访问入口（内置 3 位预置体验档案：`13800138001` 张建国、`13800138002` 林晓雯、`13800138003` 李秀英）：
- 三端总入口：`http://127.0.0.1:8000/`
- 患者空间：`http://127.0.0.1:8000/patient`
- 医生阅片台：`http://127.0.0.1:8000/doctor`
- 拍片室采集端：`http://127.0.0.1:8000/imaging`
- 健康检查：`http://127.0.0.1:8000/healthz`、`http://127.0.0.1:8000/readyz`

---

## 三、前端开发与构建

```powershell
cd frontend
npm install
npm run dev     # 本地热更新（http://127.0.0.1:5173，需同时运行 python run.py）
npm run build   # 构建生产产物到 frontend/dist/
```

---

## 四、云端部署与测试

```powershell
# 运行单元测试（backend/tests）
python run.py test

# 一键构建 ARM64 镜像、推送 SWR、更新 AgentArts Runtime 并在线冒烟验证
python run.py deploy
```

更多技术细节与医学规则见 [PROJECT_ROADMAP.md](PROJECT_ROADMAP.md)，协作约定见 [AGENTS.md](AGENTS.md)。
