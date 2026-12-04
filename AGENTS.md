# 视健康 · 项目开发协作规范（AGENTS.md）

本文件适用于本项目内所有协作开发者及编码智能体，提交代码前请务必遵守：

## 1. 默认本地化与零敏感信息入库
- **禁止硬编码个人配置**：不得在任何源码、配置文件或文档中写入真实个人域名、服务器 SSH 别名、私网 IP 或密钥（如 `MAAS_API_KEY`、`RETINA_API_KEY`、`HUAWEICLOUD_SDK_AK`、`HUAWEICLOUD_SDK_SK`）。
- **本机凭据隔离**：本机配置统一放在根目录 `.env` / `.env.local`（参考 `.env.example`），华为云访问密钥放于 `credentials.csv`，以上文件均已被 `.gitignore` 忽略，严禁强制 `git add`。
- **云端脱敏红线**：本地后端向华为云 AgentArts 发送请求时，必须经 [inference/cloud_bridge.py](inference/cloud_bridge.py) 剥离患者真实姓名、手机号与本机路径，仅传递脱敏后的结构化临床上下文。
- **默认本地启动**：`python run.py` 默认启动本机 `127.0.0.1:8000` 服务并托管 `frontend/dist/`；更新云端容器统一使用 `python run.py deploy`（自动注入 `MAAS_API_KEY`，不写入 `.agentarts_config.yaml`）。

## 2. 医患双端输出边界（核心体验红线）
- **医生端（临床严肃模式）**：保持 L0–L4 标准化转诊分诊结构、触发依据、参考来源 `[SRC_*]` 与四类病灶定位报告，严禁越界下确诊结论或开具具体药物/手术处方。
- **患者端（温暖亲切模式）**：修改 [inference/hospital_system.py](inference/hospital_system.py) 与 [inference/clinical_agent_graph.py](inference/clinical_agent_graph.py) 中的患者回复和报告模板时，必须保持**安抚、口语化、患者看得懂**的表达风格，同时完整保留建议科室、复查时限和急诊警示 `safety_note`。

## 3. 仓库资产保护约定
- `master` 分支保留 3 个最小开源演示素材（`examples/IDRiD_03.jpg`、`inference_runtime/local_gpu/retina_public_sample_proxy.jpg`、`inference/reference_cases/idrid_03/masks.png`），确保拉库后可直接跑通预置 3 位体验档案闭环。
- 不移动或破坏带 SHA-256 校验锁的运行时资产（`portable/models.json`、`02_模型训练与评估/`、`cloud_upload/pretrained/dinov2_vitb14_pretrain.pth`、`scripts/predict_model5_ensemble_original.py`、`scripts/prepare_screening_optic_disc_rois.py`、`training/screening_optimization.py`、`training/screening_training.py`）。
- 不恢复已清理的 `_archive/` 目录；`frontend/node_modules/` 与 `frontend/dist/` 由 `.gitignore` 忽略，提交前如有前端改动须确认 `npm run build` 通过。

## 4. 变更前校验与排版规范
- 每次提交前须在 `conda py310` 环境运行 `python run.py doctor` 与 `python run.py test` 确认全部单元测试通过。
- 仓库内文档、提示词、界面与报告文案一律不使用 emoji 表情符号。
