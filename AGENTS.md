# 项目协作规范（AGENTS.md）

本文档只保留真正影响安全、体验与可维护性的核心约定，日常开发以务实高效为准。

## 1. 安全与凭据边界
- 不在源码、配置或文档中硬编码密钥、个人域名或服务器私网信息；本地凭据放 `.env` / `.env.local` 和 `credentials.csv`（均已被 `.gitignore` 忽略）。
- 本地后端向华为云 AgentArts 发送对话请求时，经 [backend/cloud_bridge.py](backend/cloud_bridge.py) 剥离患者姓名、手机号与本机路径，只传脱敏上下文。

## 2. 医患双端输出边界
- **医生端**：保持 L0–L4 分诊结构、触发依据、知识库引用 `[SRC_*]` 与病灶定位信息，不下最终临床确诊结论，不开具体处方。
- **患者端**：保持安抚、通俗易懂的表达风格，完整保留建议科室、复查时限与急诊警示 `safety_note`。

## 3. 模块职责
- `cloud_agent/`：云端多智能体编排、知识库（`cloud_agent/knowledge_base/`）与上云部署。
- `backend/`：本地 FastAPI 服务、视觉推理（`backend/vision/`）、临床分诊（`backend/clinical/`）、运维辅助（`backend/ops/`）、最小演示样片（`backend/samples/`）与单元测试（`backend/tests/`）。
- `frontend/`：Vue 3 三端前端。
- `models/`：全部视觉模型权重与 `models.json`；权重校验依赖文件内容 SHA-256，修改路径时同步更新 `models/models.json` 或加载器即可。
- `runtime/`：运行期 SQLite 数据库与影像存储，不入库。
- `backup/`：历史训练资产归档，日常开发无需改动。

## 4. 提交前检查
- 在 `conda py310` 环境执行 `python run.py doctor` 与 `python run.py test` 确认通过。
- 前端有改动时确认 `cd frontend; npm run build` 通过。
- 文档、提示词与界面文案不使用 emoji。
