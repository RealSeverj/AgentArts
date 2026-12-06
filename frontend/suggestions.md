# 前端设计与审美修改意见（suggestions.md）

> 适用范围：`frontend/src` 下全部页面（views）、组件（components）与全局样式（style.css）。
> 本文只关注视觉设计、审美一致性、可读性与交互观感，不涉及业务逻辑与接口改动。
> 行号以本文撰写时的代码为准，执行时请以实际代码内容为准重新定位。

---

## 0. 执行须知（交付给执行模型）

1. **不改业务逻辑**：只调整模板结构、class、样式 token 与纯展示性组件拆分；不要改 API 调用、状态流转、路由参数。
2. **遵守项目规范（AGENTS.md）**：
   - 文档、界面文案不使用 emoji。
   - 医生端保持 L0–L4 分诊结构、触发依据、`[SRC_*]` 引用与病灶定位展示；患者端必须完整保留建议科室、复查时限与急诊警示 `safety_note`。精简文案时不能删除这些信息。
3. **建议执行顺序**：先做第 1 节（P0 显性缺陷），再做第 2 节（设计系统 token 化），最后做第 3、4 节的页面与组件级打磨。第 2 节完成后，第 3、4 节中大量"硬编码色值替换"会变成机械替换。
4. **验收**：`cd frontend; npm run build` 必须通过；在 1440px、1024px、768px、390px 四个宽度下逐页目视检查。

优先级定义：
- **P0**：肉眼可见的缺陷或错误（重复区块、无效 class、错位、文字不可见等），必须修。
- **P1**：设计系统层面的一致性问题，影响全局观感，强烈建议修。
- **P2**：页面级打磨，提升精致度。
- **P3**：可选增强。

---

## 1. P0：显性缺陷清单（优先修复）

| # | 位置 | 问题 | 修改建议 |
|---|------|------|----------|
| 1 | `src/views/PatientWorkspace.vue` L459-496 与 L641-677 | "居家视功能互动自测舱"区块**完整重复渲染了两次**（第一次夹在问候卡和左右眼卡之间，且上方残留了 `<!-- Left & Right Eye Cards -->` 错位注释） | 删除 L459-496 这一份，保留左右眼卡片之后的那一份；同时修正注释位置。整体顺序建议为：问候卡 → 左右眼卡 → 自测区 → 护眼提醒/急诊警示 |
| 2 | 多处 | 使用了**未定义的色阶**：`sage-200`、`sage-300`、`sage-400`。`@theme` 只定义了 `sage-500/600/700/800/soft/tint`，Tailwind v4 中这些 class 不生成任何样式，边框/描边直接消失 | 出现位置：`ThinkingCapsule.vue` L84、L101、L112；`RichMediaCards.vue` L63、L118；`KnowledgeHubView.vue` L282、L386、L389、L483。方案：在 `@theme` 中补齐 `--color-sage-200: #cde0d3; --color-sage-300: #b5cfbd; --color-sage-400: #8aac97;`（见第 2.1 节），或全部替换为已定义 token |
| 3 | `src/components/ui/ChatComposer.vue` L100 | `!min-block-size-[2rem]` 不是合法的 Tailwind 工具类，不生效 | 改为 `!min-h-8`，或写任意属性 `[min-block-size:2rem]` |
| 4 | `src/views/KnowledgeHubView.vue` L244 | 视角切换滑块宽度写成 `w-[calc(50%-2px)]`，容器 `p-1` 两侧共 8px，正确值是 `calc(50%-4px)`。当前滑块切到右侧时会顶到容器边缘并溢出 2px | 改为 `w-[calc(50%-4px)]`；更好的做法是统一抽成组件（见 2.6 节） |
| 5 | `src/views/PatientWorkspace.vue` L944 | 移动端底部导航用 `tab.label.slice(0, 2)` 截字，得到"健康 / 眼健 / 检查"，其中"眼健"语义残缺 | 在 `tabs` 数组中增加 `short` 字段：`总览 / 管家 / 档案`，底部导航使用 `short` |
| 6 | `src/views/PatientWorkspace.vue` L539 | 眼别状态胶囊无论等级都使用 `CheckCircle2`（对勾）图标，L4"建议尽快专科评估"配对勾，语义冲突 | 按等级切换图标：L4/L3 用 `AlertTriangle`，L2 用 `Eye` 或 `Clock`，L1 用 `CheckCircle2`，重拍用 `Camera`，待复核用 `Hourglass`。建议在 `friendlyLevelTone` 返回值中增加 `icon` 字段 |
| 7 | `src/views/ImagingWorkspace.vue` L289-323 | 取景框拖入文件时（`dragOver`）背景切到浅色 `bg-sage-tint/70`，但内部文字仍是 `text-stone-300` 与白色，拖拽时文字几乎不可见；同时非拖拽状态的虚线边框 `border-line-warm`（浅米色）配近黑底色，观感突兀 | 拖拽态保持深色底，改为 `border-sage-500 ring-4 ring-sage-500/25 bg-night-stage`，并把提示文案切换为"松开以载入照片"；非拖拽态虚线改为 `border-white/15` |
| 8 | `src/views/KnowledgeHubView.vue` L295-440 | 采集工坊折叠时用 `grid-rows-[0fr]` 隐藏，但外层仍在 `space-y-5` 流中，收起后页面上会多出一条 20px 空隙 | 收起时同时移除间距：外层加 `:class="curateOpen ? '' : '-mt-5'"`，或改为 `v-show` + 过渡；同时收起状态加 `inert` 防止键盘聚焦到隐藏输入框 |
| 9 | `src/components/ui/RichMediaCards.vue` L153 | 视频时长缺失时显示写死的 `"03:30"`，属于伪造数据 | 无时长时不显示时长，只显示"点击站内播放" |
| 10 | `src/views/ImagingWorkspace.vue` L216-244 | 建档表单 `lg:grid-cols-6`：手机号 2 列 + 姓名/年龄/性别各 1 列 = 5 列，首行右侧空出 1 列，参差不齐 | 姓名改 `lg:col-span-2`，即 2+2+1+1=6 |
| 11 | `src/components/ui/ThinkingCapsule.vue` L141-142 | 同一元素同时写了 `p-3` 与动态 `p-2.5 / p-3.5`，padding 冲突，结果不确定 | 删除静态 `p-3` |
| 12 | `src/components/ui/ThinkingCapsule.vue` L95 | 流式阶段的 5 个阶段胶囊加连接线没有 `flex-wrap`，在医生端 410px 抽屉里会横向溢出 | 加 `flex-wrap gap-y-1`，或在 `compact` 模式下只显示当前阶段名 + `2/5` 进度 |

---

## 2. P1：设计系统（全局一致性）

当前最大的审美问题不在某个页面，而在于**缺少统一的设计 token**：颜色散落着 20 多个硬编码十六进制值，圆角有 7 种，字号有 10 种以上（含 `10px / 10.5px / 11px / 11.5px / 14.5px` 等任意值），按钮有十余种临时写法。建议先在 `style.css` 收口，再回到各页面替换。

### 2.1 色彩 token 补全与语义化

**现状**：以下硬编码色值在多个文件中重复出现，且同一语义用了不同色值：

| 语义 | 当前散落的值 | 出现文件 |
|------|--------------|----------|
| 危险 / 急诊 底色 | `#FDECEB`、`#FFF9F8`、`#FDF4F3`、`bg-red-50` | Patient、Doctor、Knowledge、RichMedia、VisionSelfCheck、Imaging |
| 危险 边框 | `#F6C8C5`、`#F3D5D2`、`#E6B8B3`、`border-red-300` | 同上 |
| 危险 文字 / 实色 | `#9E2A2B`、`#7A3535`、`#B9382C`、`text-red-700`、`text-red-800` | 同上 |
| 警示（黄）| `#FBF6E2`、`#7D6014`、`#ECE0AE` | Patient、LevelBadge |
| L3 橙 | `#FDF1E6`、`#9A4B1C`、`#F3D1B3`（LevelBadge）与 `apricot-tint / apricot-700`（Patient）**两套不同值** | LevelBadge、PatientWorkspace |
| 绿色描边 | `#cde0d3`、`#C9DEC9`、`#c9dec9` | AppTopBar、Landing、Patient、LevelBadge、VisionSelfCheck、style.css |
| 深色影像舞台 | `#181715`、`#181A18` | FundusComparator、Doctor、Imaging、RichMedia、VisionSelfCheck |
| 输入框悬停边框 | `#cfc3b1`、`#c8bdae` | style.css、AppSelect、AppCheckbox |
| 视频占位渐变 | `#2B4335`、`#3B5C49`、`#597F69` | RichMediaCards |

**建议**：在 `@theme` 中补齐以下 token（色值已按现有色调延展），全局替换后禁止在模板中再出现十六进制色值：

```css
@theme {
  /* sage 补齐浅色阶 */
  --color-sage-200: #cde0d3;   /* 统一替代 #cde0d3 / #C9DEC9 */
  --color-sage-300: #b5cfbd;
  --color-sage-400: #8aac97;

  /* apricot 补齐：按钮实色需要更深一档（见 2.2 对比度） */
  --color-apricot-600: #a95a2c; /* 白字对比度 5.0:1 */

  /* 危险 rose */
  --color-rose-tint: #fdf4f3;
  --color-rose-soft: #fdeceb;
  --color-rose-line: #f3d0cc;
  --color-rose-600: #b9382c;
  --color-rose-700: #9e2a2b;

  /* 警示 ochre */
  --color-ochre-tint: #fbf6e2;
  --color-ochre-line: #ece0ae;
  --color-ochre-700: #7d6014;

  /* 中性补充 */
  --color-line-strong: #988b76; /* 输入框边框，对白底 3.3:1，满足非文本 3:1 */
  --color-ink-subtle: #70685d;  /* 由 #8b8378 加深，见 2.2 */
  --color-night-stage: #181715; /* 影像深色舞台 */
  --color-night-line: rgb(255 255 255 / 0.1);
}
```

**分诊等级语义色统一**：L0–L4 的配色目前在 `LevelBadge.vue` 与 `PatientWorkspace.vue#friendlyLevelTone` 中各维护一份且不一致。建议新建 `src/utils/levelTone.js`，导出唯一映射（底色 / 文字 / 边框 / 图标 / 患者端友好文案），`LevelBadge`、患者眼卡、档案列表、DR 分级条全部引用它：

| 等级 | 底色 | 文字 | 边框 | 图标 |
|------|------|------|------|------|
| L4 | `rose-soft` | `rose-700` | `rose-line` | AlertTriangle |
| L3 | `apricot-tint` | `apricot-700` | `apricot-soft` | AlertCircle |
| L2 | `ochre-tint` | `ochre-700` | `ochre-line` | Eye |
| L1 | `sage-tint` | `sage-700` | `sage-200` | CheckCircle2 |
| L0 / 待复核 | `oat-low` | `ink-muted` | `line-warm` | Hourglass |

### 2.2 对比度修正（已实测）

| 组合 | 实测对比度 | 结论 | 修改 |
|------|------------|------|------|
| `ink-subtle #8b8378` 于 `cream-canvas` | 3.53:1 | 小字不达标（AA 需 4.5:1），而它大量用于 11px 辅助文字 | 改为 `#70685d`（cream 上 5.18:1，oat-low 上 4.88:1） |
| `ink-subtle` 于 `oat-low` | 3.33:1 | 同上 | 同上 |
| 白字于 `apricot-500 #d6763f` | 3.22:1 | 所有杏色实底按钮（12px 粗体不算大字号）均不达标 | 实底按钮改用 `apricot-600 #a95a2c`（5.02:1），hover 用 `apricot-700`；`apricot-500` 仅用于图标、圆点、进度条等非文字元素 |
| `line-warm` 作为输入框边框于白底 | 约 1.3:1 | 输入框边界几乎不可辨（非文本 UI 需 3:1） | `.m3-field` 与 `AppSelect` 默认边框改用 `line-strong`，或保留浅边框但给输入框加 `bg-oat-low` 底色形成面差 |
| 待分析圆点 `apricot-500` 于激活的 `sage-600` 滑块上 | 1.95:1 | Doctor 眼别切换中，激活态下待分析小圆点几乎看不见 | 圆点加 `ring-2 ring-white` |

需全局替换的杏色实底按钮：Patient L606、L766；Doctor L445；Knowledge L269。

### 2.3 字号与字重体系

**现状问题**：
- 正文大量使用 `text-xs`（12px），包括患者端最关键的"复查安排"、急诊警示、报告详情。本系统患者画像是 60 岁以上的糖尿病/高血压人群（演示数据张建国 62 岁），12px 正文明显偏小。
- 任意字号泛滥：`text-[10px]`、`text-[10.5px]`、`text-[11px]`、`text-[11.5px]`、`text-[14.5px]`。
- `font-bold` 使用过度：标题、标签、胶囊、按钮、数值全部加粗，层级被拉平，"什么都重要等于什么都不重要"。

**建议字阶**（在 `@theme` 中定义，替换所有任意值）：

| token | 尺寸/行高 | 用途 |
|-------|-----------|------|
| `text-caption` | 12px / 1.5 | 时间戳、计数、图例、胶囊（最小字号，禁止再小） |
| `text-label` | 13px / 1.5 | 表单 label、次要说明、医生端密集信息 |
| `text-body` | 15px / 1.7 | 患者端正文、聊天气泡、报告详情 |
| `text-body-sm` | 14px / 1.65 | 医生端正文、卡片描述 |
| `text-title-sm` | 16px / 1.4 | 卡片标题 |
| `text-title` | 20px / 1.35 | 页面区块标题 |
| `text-display` | 30–36px / 1.2 | 首页主标题、问候语 |

字重约定：`700` 仅用于页面主标题与关键数值（如 vCDR、DR 分级）；卡片标题用 `600`；胶囊、按钮、label 用 `500–600`；正文 `400`。

**患者端专项**：患者端所有正文由 `text-xs` 提升到 `text-body-sm`/`text-body`；急诊警示与复查安排至少 `text-sm`，且复查时限数值加粗、可单独成行。

**字体栈**：当前 `"PingFang SC", "Microsoft YaHei", ...` 在 Windows 上会直接落到微软雅黑，数字与拉丁字母观感一般。建议拉丁字符优先走系统 UI 字体，再回落中文字体：

```css
font-family: system-ui, -apple-system, "Segoe UI", "PingFang SC", "HarmonyOS Sans SC", "MiSans", "Microsoft YaHei", "Noto Sans SC", sans-serif;
```

数值密集区域（vCDR、日期、手机号、分数）统一加 `tabular-nums`（已有工具类，覆盖不全，如 Landing 演示档案胶囊、Knowledge 计数）。

### 2.4 圆角体系

**现状**：`rounded-[32px]`、`[30px]`、`[28px]`、`rounded-3xl`(24)、`rounded-2xl`(16)、`rounded-xl`(12)、`rounded-md`、`rounded-full` 混用，同层级的卡片圆角都不一致（Landing 主卡 32、问候卡 30、眼卡 28、知识库横幅 28）。

**建议**：只保留 4 级，并写成 token：

| token | 值 | 用途 |
|-------|----|------|
| `--radius-card` | 24px | 页面一级卡片（`m3-surface`）、对话框 |
| `--radius-block` | 16px | 卡片内部的信息块、输入框、影像容器 |
| `--radius-chip` | 10px | 小型标签块、表格内按钮、复选框外框之外的小块 |
| `full` | 9999px | 胶囊、按钮、分段控件、头像 |

规则：**内层圆角 = 外层圆角 − 内边距**，避免嵌套圆角"外紧内松"。医生端如需更"工具化"的观感，可整体把 `--radius-card` 降为 20px（见 3.3）。

### 2.5 按钮体系

**现状**：同为页面主操作，Landing"进入个人空间"和 Imaging"采集并同步"用 `rounded-2xl`，其余用 `rounded-full`；高度在 `min-h-7 / 8 / 9 / 10 / 11` 之间随意取；同一操作行里常出现 3 种视觉权重相近的按钮（例如 Patient 眼卡底部：杏色实底 + 燕麦色底绿字 + 白底描边）。

**建议**：抽取 `src/components/ui/AppButton.vue`（或在 style.css 中定义 `.btn` 系列 class），固定 4 种变体 × 3 种尺寸：

| 变体 | 样式 | 使用场景 |
|------|------|----------|
| `primary` | `bg-sage-600 text-white hover:bg-sage-700` | 每个区域最多 1 个主操作 |
| `accent` | `bg-apricot-600 text-white hover:bg-apricot-700` | 只用于"AI 分析新片 / 解读新照片 / 启动采集"这类 AI 触发动作 |
| `secondary` | `border border-line-warm bg-white text-ink-main hover:bg-oat-low` | 次要操作 |
| `tonal` | `bg-sage-tint text-sage-800 hover:bg-sage-soft` | 上下文辅助操作（如顶栏的"去医生端阅片"） |
| `ghost` | 无底色，`text-ink-muted hover:bg-oat-low` | 工具栏、关闭按钮 |

尺寸：`sm` h-8 / px-3 / 12px；`md` h-10 / px-4 / 13px；`lg` h-11 / px-5 / 14px。形状统一 `rounded-full`。禁用态统一 `disabled:opacity-50 disabled:cursor-not-allowed`。触控目标最小 32px（Imaging 成功提示里的两个按钮 `py-1 text-[11px]` 只有约 24px 高，需修正）。

### 2.6 分段控件（滑动胶囊）组件化

同一种"滑动胶囊切换"在 6 处各自手写，宽度计算各不相同且有错误（见 P0 第 4 条）：

- `AppTopBar.vue` L77-97（5 项）
- `PatientWorkspace.vue` L393-410（3 项）
- `DoctorWorkspace.vue` L417-438（2 项）
- `KnowledgeHubView.vue` L241-265（2 项，宽度有误）
- `VisionSelfCheckModal.vue` L217-241（2 项）
- `VisionSelfCheckModal.vue` L249-266 左右眼切换（没有滑块，直接换底色，风格又不同）

**建议**：新建 `src/components/ui/SegmentedControl.vue`，props：`options[{value,label,icon,badge}]`、`modelValue`、`size(sm|md)`、`tone(sage|light)`。内部统一处理：
- 滑块宽度 `calc((100% - 8px) / n)` 与 `translateX(index * 100%)`；
- `role="tablist"` / `aria-selected`（或导航场景用 `aria-current="page"`）；
- 未激活项 hover 加浅底 `hover:bg-white/60`，目前只有文字变色，可点击感弱；
- 过渡包在 `prefers-reduced-motion: no-preference` 中。

可选的渐进增强：用 CSS anchor positioning 让指示器跟随激活项，并以 `@supports not (position-anchor: --x)` 回退为静态底色（anchor positioning 2026 年 1 月才进入 Baseline，必须保留回退）。

### 2.7 卡片与层次

**现状问题**：
- "卡中卡"过多：`m3-surface` 卡片内部再放 `rounded-2xl bg-oat-low` 块，块里再放白底胶囊，三层面色叠加，画面碎。医生端"转诊分诊决策"、"糖网分期"两卡尤为明显。
- 渐变背景被滥用：Landing 知识库横幅、问候卡、自测区、知识库横幅、自定义知识条目都用了 `bg-gradient-to-*`，渐变失去强调作用。
- `m3-card-interactive`（悬停上浮 + 加深阴影）被加在**不可点击**的 `<article>` 上（Patient 眼卡 L502），给出错误的可点击暗示。

**建议**：
- 卡片内部信息块优先用"分隔线 + 留白"而不是"再套一层底色"；需要底色时只用一级 `oat-low`，块内不再出现白底胶囊（改为纯文字或描边胶囊）。
- 渐变只保留两处：首页 Hero 背景光晕、患者端问候卡。其余改为纯色 `card-warm`。
- `m3-card-interactive` 只加在整卡可点击的元素上（Landing 的医生端/拍片室/知识库入口卡）。

### 2.8 图标规范

图标尺寸目前在 `h-2.5 / h-3 / h-3.5 / h-4 / h-5 / h-6 / h-9` 之间随意取。建议：
- 胶囊内 12px（`h-3 w-3`）；按钮内 16px（`h-4 w-4`）；卡片标题前 18–20px；入口卡图标容器内 20–24px。
- 卡片标题前的图标要么全加，要么全不加。医生端 4 张证据卡中只有 2 张带图标（L617、L711），需补齐（建议：分诊决策 `GitBranch` 或 `Route`；多病种筛查 `ScanEye`）。
- `ThinkingCapsule.vue` L162 用文本 `->` 作阶段箭头，替换为 `ChevronRight` 图标（`h-3 w-3 text-ink-subtle`）。

### 2.9 全局样式细节（style.css）

1. `* { scrollbar-width: thin; }`：细滚动条的拖动目标过小，建议去掉 `scrollbar-width`，只保留 `scrollbar-color`，并把滑块色加深到与轨道有 3:1 区分（如 `#b8ab97`）。
2. 新增 `::selection { background: var(--color-sage-soft); color: var(--color-sage-800); }`，替代浏览器默认蓝色选区，和暖色主题统一。
3. 在 `html` 上声明 `color-scheme: light;` 与 `accent-color: var(--color-sage-600);`，让原生控件（Knowledge 中的原生 select、textarea 滚动条、number 输入框）跟随主题色。
4. `.md-prose strong` 使用硬编码 `#1f2b24`，改为 `var(--color-sage-800)` 或 `ink-main`。
5. `.md-prose .src-tag` 边框 `#cde0d3` 改为 `var(--color-sage-200)`。
6. `text-rendering: optimizeLegibility` 在长文本上有性能代价，聊天流式输出场景建议去掉。
7. 新增 `.m3-field` 的 `textarea` 变体（`resize: vertical; min-height: 6rem; line-height: 1.65`），供 Knowledge 草稿编辑使用。

### 2.10 index.html

- 缺少 favicon 与 `theme-color`：建议补一个与顶栏品牌图标一致的 SVG favicon（圆角方块 + 眼睛线条，sage-600 底），并加 `<meta name="theme-color" content="#fbf8f3">`。
- `<title>` 与路由中首页标题不一致（"多智能体系统" vs "平台"），统一为路由中的版本。

---

## 3. P2：页面级修改意见

### 3.1 顶部导航 `AppTopBar.vue`

1. **导航未真正居中**：外层是 `justify-between` 三段式，左侧品牌宽度与右侧动作区宽度不等，导航胶囊随页面变化左右偏移。改为 `grid grid-cols-[1fr_auto_1fr]`，左段 `justify-self-start`、右段 `justify-self-end`。
2. **品牌副标题随路由变化**（L35、L72）与导航当前项重复表达，且切换时品牌区宽度跳变带动整行抖动。建议固定为一句产品标语（如"眼底筛查与随访"），或直接删除副标题。
3. **右侧上下文按钮三种风格**：医生端是 tonal + 硬编码边框 `#cde0d3`，拍片室是 tonal 悬停变实底，患者端是白底描边。统一为 2.5 节的 `tonal` 变体，尺寸 `sm`。
4. 顶栏 `bg-card-warm/95 backdrop-blur-md`：内容区是独立滚动容器，不会从顶栏下方滚过，毛玻璃无意义，改为实色 `bg-card-warm`，并把底边框换成更柔和的 `shadow-[0_1px_0_var(--color-line-subtle)]`。
5. 导航未激活项 hover 只有文字变色，补 `hover:bg-white/70`。
6. 窄屏（<640px）导航只剩图标，建议为每个按钮加 `title` / `aria-label`，并考虑 <640px 时把 5 个入口收为一个下拉菜单，避免和右侧状态按钮挤压。

### 3.2 首页 `LandingView.vue`

1. **Hero 缺少视觉锚点**：左侧只有文字，右侧空白，主视觉偏弱。建议在 Hero 右侧放一个抽象的"虹膜 / 眼底同心圆"SVG 插画（sage 与 apricot 两色线条、低饱和），或者把 Hero 改成左文右图两栏。不要使用写实眼球照片。
2. **Hero 文案**："支持顶部一键切换任意工作台"是操作说明而不是价值主张，删除。标签"温和守护每一双眼睛 · 医患协同随访平台"与主标题语义重复，保留一个即可。
3. **患者卡**：
   - 右上角"支持流式 AI 眼健康管家"是技术术语，对患者无意义，改为"家属也可代为查看"之类面向用户的说明，或删除。
   - 体验档案"双击直接进入"是隐藏交互，用户很难发现，观感上也像普通标签。建议每个档案胶囊右侧加一个小箭头按钮（单击直接进入），左侧点击仍为填入手机号。
   - 错误提示使用 Tailwind 默认 `text-red-700`，改为 `text-rose-700`，并在输入框上同步加错误态边框 `border-rose-600`。
4. **医生端 / 拍片室入口卡**：两张卡用 `flex-1` 撑高到与患者卡同高，但内容都堆在顶部，底部大片留白。建议底部增加一行能力标签（如"六模型阅片 / L0–L4 分诊 / 会诊助手"、"双目采集 / PACS 同步"），用描边小胶囊，并把右上角箭头移到底部右侧形成"进入"引导。
5. **知识库横幅**：标题"Agent 共管医患双视角眼科知识库"过长且术语化，建议"眼科知识库"+ 副标题说明。
6. 页脚免责声明加 `max-w-2xl mx-auto`，避免在宽屏上一行过长。
7. 两个背景光晕 `blur-3xl` 尺寸固定 420px，在 390px 手机上会盖住大半屏幕，建议用 `size-[min(420px,80vw)]`。

### 3.3 医生工作站 `DoctorWorkspace.vue`

总体：医生端是高密度专业工具，目前沿用了患者端的大圆角、大留白、暖色胶囊风格，显得偏"消费级"。建议医生端整体收紧：卡片圆角 20px、内边距 `p-4`、区块间距 `space-y-4`、正文 13–14px，并减少暖色胶囊数量，让影像与数据成为视觉主体。

1. **左侧接诊队列**
   - 每个患者条目只用"待阅 / 已归档"胶囊区分，缺少风险等级信息。建议条目左侧加 3px 竖色条，颜色取最近一次报告的 L0–L4 语义色（数据不足时为中性色），一眼可扫出高风险患者。
   - 完整手机号常驻显示，信息噪音大。建议展示为 `138 **** 8001` 格式（悬停 `title` 显示完整号），视觉更干净。
   - 选中态 `border-sage-600 bg-card-warm shadow-xs` 与未选中态 `bg-card-warm/60` 差异不够，建议选中态加左侧 sage 色条或 `ring-2 ring-sage-600/20`。
   - 搜索框用了多个 `!important` 覆盖（`!min-h-10 !pl-9 !text-xs`），建议给 `.m3-field` 增加 `.m3-field-sm` 尺寸变体。
2. **患者信息横幅**
   - 慢病史/眼科史之间的分隔符 `|` 用 `text-line-warm`（几乎不可见），改为 `text-ink-subtle`，或改为两行定义列表（`dl`）形式，更利于扫读。
   - 姓名 + 基本信息胶囊 + LevelBadge 横排，LevelBadge 在此处与下方"转诊分诊决策"卡中的 LevelBadge 重复。建议横幅中保留（作为一眼总览），下方卡片标题处改为只显示等级文字说明，不重复 badge。
3. **"AI 辅助分析待阅新片"按钮**（L441-450）：分析过程中按钮文字替换为动态的 `liveScanHint`，长度不断变化导致按钮宽度跳动、挤压右侧按钮。建议按钮固定文案"分析中…"+ 旋转图标，动态阶段文字放在按钮下方的一行 `text-caption` 中，或依赖右侧抽屉中的 ThinkingCapsule 展示。
4. **无报告空状态**（L479-486）：突然出现一块 380px 高的近黑色块，只有一行灰字，视觉很重。建议改为与阅片器同风格的深色舞台，但中间放一个大号 `ScanEye` 线性图标 + 标题 + 说明，并在有待分析新片时直接在空状态内放 `accent` 按钮（与顶部按钮二选一，避免重复）。
5. **DR 分期条**（L554-571）：未选中级别全部是白底灰字，看不出"严重度递进"。建议 5 格常驻浅色渐进底（0–1 `sage-tint`、2 `ochre-tint`、3–4 `rose-tint`），选中格用对应实色 + 白字 + `ring-2` 外描边，并在下方加一行"无 / 轻度 / 中度 / 重度 / 增殖期"的 caption 标签。
6. **vCDR 刻度条**（L657-674）：阈值只以文字"阈值参考 0.50 / 0.65"给出。建议在渐变条上 50% 与 65% 处画两条细刻度线（`w-px h-3 bg-ink-main/40`），两端标 `0` 与 `1.0`，当前值标记上方显示数值气泡。
7. **证据卡排版**：4 张证据卡两两并排高度不齐，右下"大眼科与全身慢病筛查窗口"三块白底卡结构一致，可以改为一张卡内三行分隔线列表，减少卡中卡。
8. **右侧会诊抽屉**
   - 消息正文 `text-xs`（12px）显示长段临床分析偏小，改为 13px（`text-label`）、行高 1.65。
   - 用户气泡圆角 `rounded-br-sm` 与患者端 `rounded-br-md` 不一致，统一为 `rounded-br-md`。
   - 抽屉头部缺少图标与状态，建议标题前加 `Stethoscope` 图标，副标题"已关联 xx · 左眼 OS"中的患者名和眼别做成两个小胶囊。
   - 小于 1024px 时抽屉 `w-full` 直接盖住阅片区且没有遮罩，建议此时加半透明遮罩并支持点击遮罩关闭；大于等于 1536px 时可考虑改为与主区并排停靠（主区加 `pr-[410px]`），宽屏下不遮挡影像。
9. **移动端/平板队列横向胶囊**（L376-391）：胶囊里 `(2待阅)` 用纯文本拼接，改为胶囊内嵌一个小号杏色计数徽标；横向滚动区两端加渐隐遮罩（`mask-image: linear-gradient(...)`）提示可滚动。

### 3.4 患者空间 `PatientWorkspace.vue`

1. **（P0）删除重复的自测区块**，见第 1 节第 1 条。
2. **问候卡**：目前只有问候语 + 一句说明 + 一个按钮，信息量偏低。建议在问候卡下半部分增加 2–3 个关键指标小块：`下次复查：x 月 x 日`、`待解读照片：n 张`、`最近检查：yyyy-mm-dd`，让首屏直接回答患者最关心的问题。
3. **左右眼卡片**
   - 有影像时标题前显示 44px 圆形缩略图，无影像时没有任何占位，导致左右两张卡标题不对齐。无影像时显示同尺寸占位圆（`bg-oat-low` + `Eye` 图标）。
   - "复查安排"是患者最重要的信息，当前与其他信息同为 12px 小字放在浅底块里。建议改为醒目的信息行：日历图标 + `text-body` 加粗时限 + 次要说明，可放在卡片顶部状态胶囊下方。
   - 扩展发现胶囊"视神经盘比例 0.42"对患者而言是生硬数字，患者端建议只显示通俗标签（如"视神经形态正常"），数值移到 `title` 或档案详情中（注意不要删除医生端的数值展示）。
   - 底部操作行三个按钮权重相近（杏色实底 / 燕麦底绿字 / 白底描边）。按 2.5 节：有新照片时"立即解读新照片"为 `accent`，其余为 `secondary`；无新照片时"问问管家"为 `primary`，"查看 / 打印 PDF"为 `secondary`。
   - 去掉卡片上的 `m3-card-interactive`（卡片本身不可点击）。
4. **护眼提醒卡**：在 `<ul>` 中手写"1. 2. 3."，改为 `<ol class="list-decimal">` 或用带序号圆点的列表样式；正文提升到 `text-sm`。
5. **急诊警示卡**：色值全部硬编码，替换为 `rose-*` token；正文由 12px 提升到 14px；建议在左侧加 4px `rose-600` 竖条强化警示属性。这是安全信息，视觉权重应高于普通提醒卡。
6. **聊天页**
   - 聊天容器是 `m3-surface`（近白），智能体消息卡也是白底 + 浅边框，两者几乎融为一体。建议聊天滚动区背景改为 `bg-oat-low/50`，智能体气泡保持白底，形成面差；或去掉外层卡片，让聊天区直接铺在页面底色上。
   - 智能体消息缺少头像，建议左侧加 28px 圆形头像（`bg-sage-soft` + `MessageCircleHeart` 图标），增加陪伴感；医生端抽屉同理可用小号头像。
   - 正文字号 `text-[14.5px]` 改为 15px token（`text-body`）。
   - 输入框 placeholder 过长（含"Enter 发送，Shift+Enter 换行"），在手机上会被截断。placeholder 只保留"想了解什么？例如检查结果、眼部感受…"，快捷键说明移到输入框下方右侧，用 `text-caption text-ink-subtle`，并在移动端隐藏。
   - 急诊消息的 `border-red-300 ring-2 ring-red-100` 改用 `rose-line / rose-soft` token。
7. **档案页**
   - 左侧历次检查列表每项只有文字等级说明，建议在左侧加等级色圆点（来自 2.1 的统一映射），提升扫读效率。
   - 详情页头部"编号 {report_id}"对患者是噪音，弱化为 `text-caption text-ink-subtle` 并放到页面底部，或折叠到"更多信息"中。
   - 三个扩展发现小卡标题与正文都是 12px，正文提升到 `text-sm`。
   - `safety_note` 当前是 11px 浅灰小字（L916-921），对患者而言是重要的安全提示，提升到 `text-label` 并使用 `ink-muted`，前置 `ShieldAlert` 图标。**不得删除该信息。**
8. **移动端底部导航**
   - 修正标签截字（P0 第 5 条）。
   - 激活态仅文字变绿，建议采用 Material 3 样式：图标外加 `h-8 w-14 rounded-full bg-sage-soft` 的激活指示胶囊。
   - 加 `pb-[env(safe-area-inset-bottom)]`，避免被 iOS Home 条遮挡。
   - 改为实色背景，去掉 `backdrop-blur-md`（与内容区之间有 `border-t`，毛玻璃效果几乎不可见，且滚动时增加重绘）。

### 3.5 拍片室 `ImagingWorkspace.vue`

1. **步骤编号不连贯**：只有"1. 受检者身份核验与建档"和"2. 当前患者 PACS 同步记录"，中间的双眼采集没有编号。建议统一为三步：① 身份核验与建档 → ② 双眼采集 → ③ 同步记录，并在页面顶部加一个横向步骤指示条（圆形序号 + 连接线，当前步骤 sage 实色），强化"采集流程"的工作台感。
2. **快速切换档案胶囊**与卡片标题挤在同一行（L195-214），档案多时会换行打乱标题区。建议移到表单上方单独一行，或收为一个"选择已有档案"下拉（可复用 AppSelect）。
3. **取景框**
   - 修正拖拽态对比度（P0 第 7 条）。
   - 圆形取景区 144px 偏小，在 `md:grid-cols-2` 下每张卡宽度约 500px，可放大到 `size-44 sm:size-52`。
   - 强化"取景器"隐喻：圆形内加十字准星细线（`bg-white/15`）与四角取景框角标，右上角显示 `OS` / `OD` 角标。
   - 选择"校准测试样片"时取景圆内只有文字，若后端可提供样片缩略图，建议直接显示缩略图。
4. **同步按钮**统一为 `rounded-full`，与全站一致。
5. **同步成功提示**中的两个跳转按钮（L392-407）缺少 `m3-pressable`，尺寸过小（约 24px 高），改为 2.5 节的 `sm` 尺寸（h-8）。
6. **同步记录表格**
   - `th` 上的 `rounded-tl-xl / rounded-tr-xl` 在 `border-collapse` 表格中不会生效。改为外层容器 `overflow-hidden rounded-2xl border border-line-subtle`，表头只设底色。
   - 行悬停色 `hover:bg-cream-canvas/60` 在 `card-warm` 底上几乎看不出，改为 `hover:bg-oat-low/60`。
   - "患者版 / 医生版"用两种颜色的下划线文字链接，和全站胶囊按钮风格不一致，改为两个 `sm` 尺寸 `secondary` 胶囊按钮（图标 `FileText`）。
   - 移动端表格横向滚动时，左侧"采集时间"列建议 `sticky left-0` 并加底色。
7. 表单 label 全部是 `text-xs font-semibold text-ink-muted`，与输入框文字层级拉开不够，可改为 `text-label font-medium text-ink-main`。

### 3.6 知识库 `KnowledgeHubView.vue`

1. **Hero 区**：标题"医患双视角循证眼科智库与富媒体科普中心"过长，副标题段落也偏长。建议主标题"眼科知识库"，副标题一句话说明；条目计数胶囊移到标题下方作为 meta 信息。
2. **视角切换**修正宽度（P0 第 4 条），并替换为 SegmentedControl 组件。
3. **采集工坊**
   - 修正折叠空隙（P0 第 8 条）。
   - 分类下拉用了原生 `<select class="m3-field">`，与全站自定义的 `AppSelect` 外观不一致（原生箭头、原生弹出层）。改用 `AppSelect`；如希望保留原生语义，可采用 `appearance: base-select` + `::picker(select)` 做渐进增强，不支持的浏览器回退为当前样式。
   - 两个草稿 `textarea` 使用了自己的 class，没有 `.m3-field` 的 focus 光环，聚焦反馈与其他输入框不一致。改用 2.9 节新增的 textarea 变体，并保留 `resize: vertical`。
   - 草稿区 label 缺少 `for` 关联，同时视觉上 `text-[11px] font-bold` 偏重，改为 `text-label font-medium`。
   - SSE 进度卡片（L370-379）只是平铺的白卡，看不出先后顺序。建议改为纵向时间线：左侧圆点 + 竖线，最新一步用 `sage-600` 实心圆点 + 脉冲动画，已完成用对勾。
4. **搜索与分类**：8 个分类胶囊与搜索框挤在一行，在 768–1280px 区间会折成参差的两三行。建议搜索框单独一行，分类胶囊在下一行，用横向滚动 + 两端渐隐遮罩，不换行。
5. **知识卡片**
   - 每张卡底部都重复"当前展示：患者通俗科普视角"，视角是全局状态，逐卡重复属于噪音，删除。
   - 自定义条目的 `border-sage-300`（未定义，P0 第 2 条）和渐变底同时使用，建议只保留左上角"Agent 自主整理"胶囊作为区分，底色统一为 `card-warm`。
   - 折叠态使用 `line-clamp-5` 截断包含段落和列表的 Markdown，截断位置不稳定。建议改为 `max-h-[8.5rem] overflow-hidden` + 底部渐隐遮罩（`mask-image: linear-gradient(to bottom, #000 60%, transparent)`），展开时去掉遮罩。
   - "展开完整内容"的判断依据是字符数 > 180，与实际是否溢出无关，可能出现短内容也显示"展开"。视觉上建议改为根据元素实际 `scrollHeight > clientHeight` 判断（这一项涉及少量脚本，可选）。
   - 删除按钮的二次确认态 `bg-[#B9382C]` 替换为 `bg-rose-600`。
6. **空状态**：纯文字居中，建议加一个大号线性图标（`BookOpen` 或 `SearchX`）+ 主文案 + 次文案 + "清除筛选"按钮。

---

## 4. P2：组件级修改意见

### 4.1 `FundusComparator.vue`（眼底阅片器）

1. 影像最大高度固定 `max-h-[380px]`，在 1440px 宽屏上阅片器显得很小，而它是医生端的视觉核心。改为 `max-h-[min(62vh,600px)]`，患者端档案页可保持较小尺寸（通过 prop `size` 区分）。
2. 放大只做中心 `scale`，放大后看不到边缘区域。视觉上建议放大时 `transform-origin` 跟随指针位置，或加入拖拽平移；最低限度在放大状态显示"拖动查看"提示。
3. 图例胶囊全部同为灰色（L254-260），无法与热区颜色对应。若 `legend` 数据中带有颜色字段，在胶囊前加 8px 色块；若没有，建议后端补充，或前端按病灶代码（EX/HE/MA/SE 等）维护一份固定配色。
4. 工具栏模式切换按钮未激活态只有文字，补 `hover:bg-white/10`；激活态"病灶热区"用杏色、其余用绿色，这一区分是好的，保留。
5. 幕帘模式下左右角标"原图 / 病灶热区"可以随滑块位置淡出（滑块靠近某侧时该侧角标透明度降低），避免遮挡。
6. 外框 `bg-[#181715]` 换成 `bg-night-stage` token，外层 `border-line-warm` 在深色块上是浅米色描边，观感割裂，改为 `border-transparent` 或 `ring-1 ring-black/5`。

### 4.2 `ReportPreviewDrawer.vue`（报告预览）

1. 组件名为 Drawer，实际是居中对话框。可保持对话框形态，但建议在桌面端改为右侧滑出的全高抽屉（宽 `min(960px, 92vw)`），更符合"边看报告边看工作台"的场景；移动端保持全屏。
2. iframe 加载期间是一整块白屏，加一个居中的 `OpticalLoader`（`translucent`），在 iframe `load` 事件后隐藏。
3. 头部三个按钮在窄屏会换行到标题下方，建议窄屏时"新窗口打开"收为图标按钮（`ExternalLink`，带 `aria-label`）。
4. 副标题"支持直接打印或导出标准化 A4 PDF 报告"与按钮文案重复，可删除。

### 4.3 `VisionSelfCheckModal.vue`（居家自测）

1. 标题"居家视功能互动自测舱"中"舱"字术语感强，建议"居家视力自测"，患者端入口区块同步改名。
2. 关闭时直接 `dlg.close()`，没有像 `ReportPreviewDrawer` 那样处理退出动画回退，两个对话框的关闭观感不一致。建议抽取一个 `useDialogAnimation` 组合式函数，两个对话框共用。
3. 左右眼切换（L249-266）没有滑块、按钮也没有 `m3-pressable`，与顶部工具切换风格不一致，改用 SegmentedControl（`size="sm"`）。
4. 阿姆斯勒方格：
   - 标准阿姆斯勒方格为 20×20，当前为 16×16。如以临床规范为准可改为 20×20（注意格子会更小，需保证移动端单格不小于约 14px，必要时放宽最大宽度到 360px）。
   - 已标记格子 `bg-apricot-500/65` 在暗室模式下对比偏弱，暗室模式改用 `bg-apricot-500/85`。
   - "切换暗室亮线"按钮建议改为带图标的开关样式（`Moon` / `Sun`）。
5. 干眼自评：选项按钮选中态为 sage 实底，结果卡颜色随分数变化，这一设计合理。结果卡色值改用 token；分数建议用一个 15 格的小进度条可视化，而不只是"x / 15 分"文字。

### 4.4 `ThinkingCapsule.vue`（多智能体推理胶囊）

1. 修正未定义色阶、padding 冲突、窄宽度溢出（P0 第 2、11、12 条）。
2. 文本箭头 `->` 换成 `ChevronRight` 图标。
3. 折叠按钮文案"多智能体协同完成（4 步 · 引用 3 条医学知识）"过长，在医生端抽屉中会换行。建议主文案"推理过程与依据"，右侧附两个小计数胶囊（`4 步`、`3 条引用`）。
4. 链路列表中每条前的小圆点建议改为带序号的 16px 圆形，并在条目之间画竖向连接线，形成时间线。
5. 引用条款胶囊可点击跳转到知识库对应条目（`/knowledge?q=SRC_xxx`），视觉上加悬停态；如不改交互，至少保持现状不加悬停，避免误导。

### 4.5 `RichMediaCards.vue`（富媒体卡片）

1. 删除伪造的默认时长（P0 第 9 条）。
2. `hover:border-sage-400` 依赖新增 token（P0 第 2 条）。
3. 视频占位渐变的三个十六进制色改为 `from-sage-800 via-sage-700 to-sage-500`。
4. 检查清单卡紧急态的硬编码色改为 `rose-*` token。
5. 文章卡片底色 `bg-oat-low/65` 与视频卡白底不一致，统一为白底 + `line-warm` 边框。
6. 区块标题"关联眼科科普视频（点击可站内播放）"中括号说明多余，删除。

### 4.6 `ChatComposer.vue`（输入框）

1. 修正非法 class（P0 第 3 条）。
2. 快捷提问胶囊横向滚动时没有任何可滚动提示，加两端渐隐遮罩。
3. 发送按钮紧凑模式为 36px 圆形图标按钮、常规模式为 40px 胶囊带文字，两种尺寸差异合理；但禁用态 `opacity-45` 与全站不一致，统一为 `opacity-50`。
4. 外层 `bg-card-warm/95` 的半透明没有意义（下方无内容透出），改为实色。

### 4.7 `AppSelect.vue`

1. 默认边框随 2.2 节改为 `line-strong`；打开态 `ring-3 ring-sage-600/15` 与 `.m3-field:focus` 的 `0 0 0 3px rgba(68,104,83,0.14)` 基本一致，保留。
2. 选中项同时有 `bg-sage-tint` 和对勾，键盘高亮项为 `bg-oat-low`；当选中项也是键盘高亮项时没有区分，建议高亮项额外加 `ring-1 ring-inset ring-sage-600/30`。
3. 下拉层 `shadow-lg` 改用全局 `--shadow-elevated`，与其他浮层统一。

### 4.8 `SystemStatusPopover.vue`

1. 状态只靠圆点颜色区分（sage / apricot），色觉障碍用户难以区分。离线态圆点改为空心圆环（`ring-2 ring-apricot-500 bg-transparent`），在线态实心并带轻微呼吸动画。
2. 浮层 `rounded-3xl shadow-xl` 改为统一的 `--radius-card` 与 `--shadow-elevated`。
3. 云端/本地切换建议复用 SegmentedControl。

### 4.9 `LevelBadge.vue`

1. 改为从 2.1 节的统一 `levelTone` 映射取色，并在等级文字前加 12px 图标。
2. `L0` 目前与"待复核"同为灰色，含义模糊；建议 L0 显示为"L0 · 待复核"并使用中性色描边样式（无底色），与 L1–L4 的实底胶囊在形式上区分。

### 4.10 `OpticalLoader.vue`

1. 设计完成度较高，保留。仅建议：`bg-cream-canvas/94` 改为 token 化写法；快速加载（<200ms）时会出现一闪而过的遮罩，可在显示前加 150ms 延迟（纯展示层优化）。

### 4.11 `AppCheckbox.vue`

1. 未选中边框 `#c8bdae` 改为 `line-strong` token。
2. 选中动画已有，保留。整体可用 `appearance: none` 的原生 checkbox 实现以减少结构，但不是必须。

---

## 5. P3：可选增强

1. **医生端暗色阅片模式**：眼科阅片场景普遍偏好暗色环境。可为医生工作站提供一个"阅片暗色"切换，只作用于 `/doctor` 路由（`data-theme="night"`），利用第 2 节 token 一次性切换。需注意分诊语义色在暗底下的对比度重新校验。
2. **空状态插画体系**：为"无报告 / 无档案 / 无搜索结果 / 未登录"设计一套统一风格的线性插画（sage 单色线稿），替换目前的纯文字空状态。
3. **骨架屏**：报告切换时目前用半透明 `OpticalLoader` 遮罩，可改为阅片器与证据卡的骨架屏，视觉更平滑。
4. **打印样式**：患者端档案详情页可增加 `@media print` 样式，隐藏导航与按钮，便于直接打印网页版本。
5. **品牌图形**：顶栏品牌图标目前是 lucide 的 `Eye` 通用图标，建议设计一个专属的线性 logo（如眼底同心圆 + 叶片，呼应 sage 绿与"温和守护"的定位）。

---

## 6. 执行检查清单

- [x] 第 1 节 12 条 P0 全部修复
- [x] `style.css` 补齐 2.1 节 token，2.2 节对比度修正完成
- [x] 全局搜索 `#[0-9a-fA-F]{3,6}`，模板中不再残留硬编码色值（style.css 的 token 定义除外）
- [x] 全局搜索 `text-\[1[0-4](\.5)?px\]`，任意字号全部替换为字阶 token
- [x] 全局搜索 `rounded-\[`，圆角全部收敛到 4 级
- [x] 新增 `SegmentedControl.vue`、`AppButton.vue`（或 `.btn` class）、`utils/levelTone.js`，并完成替换
- [x] 患者端 `safety_note`、建议科室、复查时限、急诊警示均完整保留且字号不小于 13px
- [x] 医生端 L0–L4、触发依据、`[SRC_*]` 引用、病灶图例均完整保留
- [x] 文案与界面中无 emoji
- [x] `npm run build` 通过，四个断点目视检查通过
