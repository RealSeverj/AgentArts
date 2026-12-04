# 视健康 · 技术架构与医学基线（PROJECT_ROADMAP）

## 一、总体架构

```text
[Vue 3 前端：frontend/（入口 / 患者 / 医生 / 拍片室）]
                      │ HTTP / SSE (127.0.0.1:8000)
                      ▼
[本地后端：backend/]
  - FastAPI 路由与 PACS/档案底座（app.py, hospital_system.py）
  - 六模型 + 四类病灶视觉引擎（backend/vision/）
  - 确定性 L0-L4 转诊与跨期对比（backend/clinical/）
  - 脱敏桥接与 IAM 签名调用（cloud_bridge.py, agentarts_client.py）
                      │ HTTPS POST (/runtimes/<name>/invocations)
                      ▼
[云端 Agent 服务：cloud_agent/（华为云 AgentArts ARM64 容器）]
  - 四阶段双端 LangGraph（急症守门 -> 知识库检索 -> 专业分支 -> 安全护栏）
  - 内置 5 份结构化知识库（cloud_agent/knowledge_base/，21 条 [SRC_*]）
  - 华为云 MaaS DeepSeek 生成回复
```

**医学边界**：系统仅承担辅助筛查、证据整合、分诊提醒与科普解读，最终诊断与治疗方案由执业眼科医生决定；模型原始分不表述为“患病百分比概率”。

---

## 二、视觉模型清单（`models/`）

| 模块 | 任务 | 模型标识 (`model_id`) | 权重路径 |
| :--- | :--- | :--- | :--- |
| 模型 1：图像质控 | Good / Usable / Reject 判读，拒识拦截下游 | `quality_eyeq_vitb14_392_best11_20261114` | `models/quality/quality_best.pt` |
| 模型 2：糖网分级 | 糖尿病视网膜病变 0–4 级分期 | `dr_ddr_vitl14_crop336_best24_20261114` | `models/dr_grading/best.pt` |
| 模型 3：五标签筛查 | DR、AMD、MYOPIC_FUNDUS、OPTIC_DISC_CUPPING、ABNORMAL | `multidisease_rfmid_vitb14_392_best21_20261114` | `models/multidisease/multidisease_best.pt` |
| 模型 4：视盘视杯分割 | 视盘/视杯轮廓分割，兼作模型 5 视盘 ROI 定位器 | `disc_cup_refuge_unet32_512_best33_20261114` | `models/disc_cup/disc_refuge_best.pt` |
| 模型 5：十一标签集成 | 全局 ViT-L + 视盘 ROI 双分支 ViT-B 集成 | `rfmid11_vitl_vitb_disc_mean_20261122` | `models/multilabel_11/{large_full,base_disc}/best.pt` |
| 模型 6：青光眼筛选 | 青光眼单标签辅助研究筛选 | `glaucoma_historical_vitb392_selected_20261122` | `models/glaucoma/best.pt` |
| 病灶分割器 | 糖网 4 类病灶热区叠加（MA / HE / EX / SE） | `lesion_localization` | `models/lesion_localization/model.safetensors` |
| 预训练骨干 | 模型 6 骨干权重 | `dinov2_vitb14` | `models/pretrained/dinov2_vitb14_pretrain.pth` |

---

## 三、13 项标签字典与解读边界

| 标签 | 中文名称 | 类别 | 冻结筛查线（0–1） | 核心边界 |
| :--- | :--- | :--- | :--- | :--- |
| `DR` | 糖尿病视网膜病变 | 疾病 | `0.043763` | 模型 2 负责 0–4 级分期，模型 3 补充筛查 |
| `AMD` | 年龄相关性黄斑变性 | 疾病 | `0.005201` (M3) / `0.006724` (M5) | 需黄斑 OCT 确认，不与 `DN` 混同 |
| `RVO` | 视网膜静脉阻塞 | 疾病 | `0.011820` | 血管高危提示，建议 1–2 周内专科评估 |
| `CSR` | 中心性浆液性脉络膜视网膜病变 | 疾病 | `0.072070` | 需结合黄斑 OCT 核对视网膜下积液 |
| `glaucoma` | 青光眼 | 疾病 | `0.149283` | 辅助筛查，确诊需眼压、视野与 RNFL OCT |
| `DN` | 玻璃膜疣 | 影像表现 | `0.067511` | 早期黄斑沉着物，不等同于湿性 AMD |
| `OPTIC_DISC_CUPPING` | 视盘凹陷表型 | 影像表现 | `0.000013` (M3) / `0.000966` (M5) | 生理性大视杯亦可出现，不等同于青光眼 |
| `ODE` | 视盘水肿 | 影像表现 | `0.030557` | 高优先提示，建议 24 小时内评估 |
| `ODP` | 视盘苍白 | 影像表现 | `0.000934` | 可能受曝光影响或提示视神经萎缩，需原图复核 |
| `MYOPIC_FUNDUS` | 近视性眼底改变 | 影像表现 | `0.063370` (M3) / `0.073954` (M5) | 仅反映眼底结构表型，不可反推屈光度 |
| `TSLN` | 豹纹状眼底 | 影像表现 | `0.055573` | 常见良性底色纹理，避免过度焦虑 |
| `LS` | 激光瘢痕 | 治疗痕迹 | `0.000993` | 既往光凝治疗痕迹，不误判为新发眼病 |
| `ABNORMAL` | 总体异常 | 综合标签 | `0.841816` (M3) / `0.777078` (M5) | 独立判断头，不由单项相加得出 |

---

## 四、确定性 L0–L4 分诊规则

| 优先级 | 触发条件与建议时限 |
| :--- | :--- |
| **L4 · 立即眼科急诊** | 急症症状（突发飞蚊/闪光/幕帘遮挡/骤降眼痛）优先于一切图像结果，立即就医（`urgent_ophthalmology`）。 |
| **L0 · 需核实图像质量** | 质控未完成或拒识，建议重拍或医生人工复核（`retake_image`）。 |
| **L4 · 优先转诊** | 视盘水肿建议 24 小时内评估；RVO、糖网 3–4 级或重度糖网升阶复核建议 1–2 周内转诊（`prompt_ophthalmology`）。 |
| **L3 · 限期专科复核** | 糖网 2 级、青光眼风险、视盘凹陷/苍白、AMD、CSR、近视性眼底改变，2 周至 1 个月内复核（`scheduled_ophthalmology`）。 |
| **L2 · 常规观察** | 激光瘢痕 3–6 个月，糖网 1 级或玻璃膜疣 6–12 个月，豹纹状眼底 12 个月（`routine_followup`）。 |
| **L1 · 低风险** | 质控合格、糖网 0 级且多病种均低于筛查线，12 个月常规复查（`annual_screening`）。 |
| **L0 · 待专科复核** | 缺少有效分期/筛查结果或存在未分级线索，人工复阅后定级。 |

---

## 五、核心接口

| 路由 | 方法 | 职责 |
| :--- | :--- | :--- |
| `/`、`/patient`、`/doctor`、`/imaging` | `GET` | 托管构建后的 Vue 3 三端前端 |
| `/v1/his/portal/config` | `GET` | 查询引擎就绪态与云端协同开关 |
| `/v1/his/patients`、`/v1/his/patients/{phone}` | `GET/POST` | 患者档案列表、检索与建档更新 |
| `/v1/his/images/upload` | `POST` | 拍片室上传眼底照进入 PACS 待分析队列 |
| `/v1/his/reports/{report_id}` | `GET` | 获取报告结构化 JSON |
| `/v1/his/reports/{report_id}/{patient.html\|doctor.html\|original.jpg\|overlay.jpg}` | `GET` | 双版本 A4/PDF 报告与原图/病灶叠加图 |
| `/v1/his/portal/chat`、`/v1/his/portal/chat/stream` | `POST` | 医患双端对话与 SSE 流式输出 |
| `/v1/screen_fundus`、`/v1/context`、`/v1/intake`、`/v1/care/evaluate`、`/v1/comparisons` | `GET/POST` | 标准推理与随访 API（`X-API-Key` 鉴权） |
