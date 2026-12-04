# 视健康 · 技术架构与医学基线文档（PROJECT_ROADMAP）

> 本文档为本项目唯一权威技术与医学基线文档，记录视觉底座、13 项标签边界、确定性 L0–L4 分诊规则、多智能体协同架构及核心接口契约。

---

## 一、系统总体架构（本地手脚 + 云端大脑）

```text
[Vue 3 + Vite + Tailwind CSS 三端前端：入口 / 患者空间 / 医生阅片台 / 拍片室]
                              │ HTTP / SSE (127.0.0.1:8000)
                              ▼
[本地 FastAPI 后端（数据底座与 GPU 视觉引擎）]
  1. SQLite 患者档案与院内 PACS 影像队列（inference/hospital_system.py）
  2. 本地六模型 + 四类病灶分割推理（inference/engine.py, lesion_segmenter.py）
  3. 确定性 L0–L4 转诊决策与同眼跨期对比（clinical_referral.py, clinical_workflow.py）
  4. 严格脱敏打包（剥离真实姓名与手机号），通过 IAM V11 签名调用云端 AgentArts
                              │ HTTPS POST (/runtimes/<name>/invocations)
                              ▼
[华为云 AgentArts ARM64 容器（双端多智能体大脑）]
  1. 四阶段 LangGraph：A1 急症与意图守门 -> K1 知识库检索 -> A1/A2/A3/A4 专业执行 -> S1 安全护栏
  2. 容器内置 knowledge_base/（21 条 [SRC_*] 医学与科普条款）
  3. 调用华为云 MaaS DeepSeek 生成符合医患边界的回复
                              │
                              ▼
[本地合并本机称呼与 A4/PDF 报告链接 -> SSE 实时进度 + 流式输出至前端]
```

**核心医学安全边界**：
- 本系统承担辅助筛查、结构化证据整合、分诊提醒与科普解读职责；**最终临床诊断与治疗方案由执业眼科医生决定**。
- 模型输出得分未经人群后验概率校准，严禁将模型得分表述为“患病百分比概率”，亦不将“未达筛查线”等同于“绝对排除一切眼病”。

---

## 二、视觉模型底座与不可移动保护资产

### 2.1 六模型专家与四类病灶分割清单（SHA-256 锁定）

| 模块名称 | 任务定位 | 模型标识 (`model_id`) | 权重路径（相对仓库根目录） |
| :--- | :--- | :--- | :--- |
| **模型 1：图像质控** | 评估眼底照可判读性（Good / Usable / Reject），不达标拦截下游 | `quality_eyeq_vitb14_392_best11_20261114` | `02_模型训练与评估/01_在用模型/02_眼底图像质控/quality_best.pt` |
| **模型 2：糖网五级分级** | 糖尿病视网膜病变 0–4 级专病分期 | `dr_ddr_vitl14_crop336_best24_20261114` | `02_模型训练与评估/01_在用模型/01_糖网五级分级/best.pt` |
| **模型 3：五标签多异常** | DR、AMD、MYOPIC_FUNDUS、OPTIC_DISC_CUPPING、ABNORMAL 快速筛查 | `multidisease_rfmid_vitb14_392_best21_20261114` | `02_模型训练与评估/01_在用模型/03_眼底多异常五标签/multidisease_best.pt` |
| **模型 4：视盘视杯分割** | 视盘/视杯解剖轮廓勾画，辅助模型 5 视盘 ROI 定位 | `disc_cup_refuge_unet32_512_best33_20261114` | `02_模型训练与评估/01_在用模型/04_视盘视杯分割/disc_refuge_best.pt` |
| **模型 5：十一标签集成** | 全局 ViT-L + 视盘 ROI 双分支 ViT-B 集成（带源码 SHA-256 校验锁） | `rfmid11_vitl_vitb_disc_mean_20261122` | `02_模型训练与评估/07_模型5云端优化结果_20261122/{large_full,base_disc}/best.pt` |
| **模型 6：青光眼专病筛选** | 青光眼单标签辅助研究筛选 | `glaucoma_historical_vitb392_selected_20261122` | `02_模型训练与评估/05_本轮训练结果_20261122/glaucoma_partial/best.pt` |
| **病灶分割器（四类）** | 糖网 4 类典型病灶热区叠加图（MA / HE / EX / SE） | `inference_runtime/lesion_localization` | `inference_runtime/lesion_localization/model.safetensors` |

> **运行时保护锁**：`portable/models.json`、`02_模型训练与评估/`、`cloud_upload/pretrained/dinov2_vitb14_pretrain.pth`、`scripts/predict_model5_ensemble_original.py`、`scripts/prepare_screening_optic_disc_rois.py`、`training/screening_optimization.py`、`training/screening_training.py` 为不可移动核心资产。

### 2.2 13 项标准化标签字典与概念边界

| 标签代码 | 中文名称 | 类别 | 冻结研究筛查线（0–1 原始分） | 核心解读边界 |
| :--- | :--- | :--- | :--- | :--- |
| `DR` | 糖尿病视网膜病变 | 疾病 | `0.043763` | 模型 2 负责 0–4 级分期，模型 3 提供补充筛查线 |
| `AMD` | 年龄相关性黄斑变性 | 疾病 | `0.005201` (M3) / `0.006724` (M5) | 需黄斑 OCT 确认，不与 `DN` 混同 |
| `RVO` | 视网膜静脉阻塞 | 疾病 | `0.011820` | 血管高危提示，建议 1–2 周内专科评估 |
| `CSR` | 中心性浆液性脉络膜视网膜病变 | 疾病 | `0.072070` | 需结合黄斑 OCT 核对视网膜下积液 |
| `glaucoma` | 青光眼 | 疾病 | `0.149283` | 研究辅助筛查，确诊需眼压、视野与 RNFL OCT |
| `DN` | 玻璃膜疣 | 影像表现 | `0.067511` | 早期黄斑沉着物，**不直接等同于湿性 AMD** |
| `OPTIC_DISC_CUPPING` | 视盘凹陷表型 | 影像表现 | `0.000013` (M3) / `0.000966` (M5) | 生理性大视杯亦可出现，**不直接等同于青光眼** |
| `ODE` | 视盘水肿 | 影像表现 | `0.030557` | 高优先提示，建议 24 小时内评估视神经与颅压因素 |
| `ODP` | 视盘苍白 | 影像表现 | `0.000934` | 可能受曝光影响或提示视神经萎缩，需原图复核 |
| `MYOPIC_FUNDUS` | 近视性眼底改变 | 影像表现 | `0.063370` (M3) / `0.073954` (M5) | 仅反映眼底结构表型，**不可反推近视屈光度** |
| `TSLN` | 豹纹状眼底 | 影像表现 | `0.055573` | 近视与中老年常见良性底色纹理，避免过度焦虑 |
| `LS` | 激光瘢痕 | 治疗痕迹 | `0.000993` | **代表既往光凝治疗斑痕，绝不能误判为新发眼病** |
| `ABNORMAL` | 总体异常 | 综合标签 | `0.841816` (M3) / `0.777078` (M5) | 独立总体异常判断头，不由单项相加得出 |

---

## 三、确定性 L0–L4 随访分诊规则

| 优先级 | 触发条件与建议时限 |
| :--- | :--- |
| **L4 · 立即眼科急诊** | 急症症状（突发飞蚊/闪光/幕帘遮挡/骤降眼痛）优先于一切图像质控与分级，立即就医（`urgent_ophthalmology`）。 |
| **L0 · 需核实图像质量** | 质控未完成或拒识时，建议重拍清晰眼底照或医生人工复核（`retake_image`）。 |
| **L4 · 优先转诊** | 视盘水肿线索建议 24 小时内评估；RVO、糖网 3–4 级或重度糖网升阶复核预警建议 1–2 周内转诊眼底病专科（`prompt_ophthalmology`）。 |
| **L3 · 限期专科复核** | 糖网 2 级、青光眼风险、视盘凹陷/苍白、AMD、CSR、近视性眼底改变，2 周至 1 个月内专科复核（`scheduled_ophthalmology`）。 |
| **L2 · 常规观察** | 激光瘢痕 3–6 个月，糖网 1 级或玻璃膜疣 6–12 个月，豹纹状眼底 12 个月（`routine_followup`）。 |
| **L1 · 低风险** | 质控合格、糖网 0 级且全部多病种筛查低于研究线，12 个月常规复查（`annual_screening`）。 |
| **L0 · 待专科复核** | 缺少有效分期/筛查结果或存在未分级线索时，人工复阅后定级。 |

---

## 四、医学知识库（`knowledge_base/`）

容器内打包 5 份结构化 Markdown 文档（共 21 条 `[SRC_*]` 条款），由 [knowledge_retriever.py](inference/knowledge_retriever.py) 按急症、标签与角色检索溯源：
- `01_标签字典与体征边界.md`（`SRC_DICT_*`）
- `02_糖网分期与专病随访依据.md`（`SRC_DR_GUIDELINE_2024`、`SRC_RVO_ODE_CONSENSUS`、`SRC_GLAUCOMA_SCREEN_2024`）
- `03_眼科急症警示症状与筛查边界.md`（`SRC_NEI_RD_URGENT`、`SRC_QC_RETAKE`、`SRC_SCREEN_SCOPE`）
- `04_大众体检与慢病护眼科普.md`（`SRC_EDU_*`）
- `05_常见眼病日常科普问答_患者亲切版.md`（`SRC_POP_*`）

---

## 五、核心接口一览

| 路由 | 方法 | 职责 |
| :--- | :--- | :--- |
| `/`、`/patient`、`/doctor`、`/imaging` | `GET` | 托管构建后的 Vue 3 Material You 三端前端 |
| `/v1/his/portal/config` | `GET` | 查询引擎就绪态与云端协同开关 |
| `/v1/his/patients`、`/v1/his/patients/{phone}` | `GET/POST` | 患者档案列表、检索与建档更新 |
| `/v1/his/images/upload` | `POST` | 拍片室上传真实照片或校准样片进入 PACS 待分析队列 |
| `/v1/his/reports/{report_id}` | `GET` | 获取已归档报告结构化 JSON（供前端原生阅片与档案展示） |
| `/v1/his/reports/{report_id}/{patient.html\|doctor.html\|original.jpg\|overlay.jpg}` | `GET` | 统一 Material You 风格的双版本 A4/PDF 打印报告与原图/病灶热区影像 |
| `/v1/his/portal/chat`、`/v1/his/portal/chat/stream` | `POST` | 医患双端脱敏桥接对话（后者为 SSE 实时 4 阶段进度 + 流式输出） |
| `/v1/screen_fundus`、`/v1/context`、`/v1/intake`、`/v1/care/evaluate`、`/v1/comparisons` | `GET/POST` | 标准推理与临床随访 API（需 `X-API-Key` 鉴权） |
