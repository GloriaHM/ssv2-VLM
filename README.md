# Qwen3-VL-8B 短视频细粒度动作理解：多任务 QLoRA 微调与评测优化闭环

<p align="center">
  <img alt="Model" src="https://img.shields.io/badge/Base%20Model-Qwen3--VL--8B--Instruct-blue" />
  <img alt="Method" src="https://img.shields.io/badge/Fine--Tuning-4--bit%20NF4%20QLoRA-green" />
  <img alt="Framework" src="https://img.shields.io/badge/Framework-ms--swift%20%7C%20PEFT-orange" />
  <img alt="Dataset" src="https://img.shields.io/badge/Dataset-SSv2%20(50%20Contrast%20Classes)-purple" />
  <img alt="Hardware" src="https://img.shields.io/badge/Hardware-Single%2024GB%20GPU-informational" />
  <img alt="Best Deployable" src="https://img.shields.io/badge/570--Eval%20Deployable-64.91%25%20(+45.44pp)-brightgreen" />
</p>

<p align="center">
  <strong>简体中文</strong> | <a href="README.en.md">English</a>
</p>

---

基于 `Qwen3-VL-8B-Instruct` 与 Something-Something V2（SSv2），围绕**细粒度人手-物体交互与时空动态理解**，完成了一套从**对称多任务数据构建 → 分阶段 QLoRA 微调 → 无泄漏评测与口径排查 → 误差分析与训练/推理双侧优化 → 可复现推理基线**的完整闭环。

在单张 24GB 显存 GPU 上，仅微调 **0.82% 参数（43.65M LoRA 参数）**，将自建 570 条多任务扩展评测集上的零样本准确率从 **19.47%** 提升至 **60.35%（+40.88 pp）**；随后通过分析短视频抽帧瓶颈，在**不重训权重**的前提下将推理采样调整为 `4 FPS / 16 帧上限`，最终在无任何标签依赖的常规推理口径下达到 **64.91%（370/570，+45.44 pp）**，6 组任务宏平均达到 **72.02%**，单条平均推理耗时保持在 **1.08s**。

> [!IMPORTANT]
> **评测口径说明**：主表数据均来自自建的 **570 条扩展多任务评测集**（与 SSv2 官方 174 类分类榜单口径不同）。文中将**可部署常规推理成绩（64.91%）**、**带标签路由的离线诊断结果（65.26%）**以及**受候选列表 Prompt 偏移影响的历史探索版本（v5–v7）**分开呈现，避免口径混用。

---

## 目录

- [核心亮点](#核心亮点)
- [整体闭环流程](#整体闭环流程)
- [1. 问题定义与多任务数据构建](#1-问题定义与多任务数据构建)
- [2. 分阶段 QLoRA 微调与训练实践](#2-分阶段-qlora-微调与训练实践)
- [3. 无泄漏评测体系与问题排查](#3-无泄漏评测体系与问题排查)
- [4. 误差分析与多轮优化迭代](#4-误差分析与多轮优化迭代)
  - [4.1 主线端到端结果对比](#41-主线端到端结果对比)
  - [4.2 训练-验证双侧误差分析](#42-训练-验证双侧误差分析)
  - [4.3 训练侧迭代：数据配比、视觉冻结与训练帧率（v3 → v9）](#43-训练侧迭代数据配比视觉冻结与训练帧率v3--v9)
  - [4.4 推理侧零重训优化：时序抽样密度分析（1 FPS → 4 FPS）](#44-推理侧零重训优化时序抽样密度分析1-fps--4-fps)
  - [4.5 水平推拉（Push/Pull）四象限正交诊断](#45-水平推拉pushpull四象限正交诊断)
- [5. 推荐配置与复现步骤](#5-推荐配置与复现步骤)
- [仓库结构](#仓库结构)
- [下一步计划](#下一步计划)
- [许可与参考](#许可与参考)

---

## 核心亮点

| 维度 | 核心问题 | 解决思路与实现 | 实测结果 |
| :--- | :--- | :--- | :--- |
| **对称多任务数据** | 普通动作分类容易依赖静态物体外观，难以检验方向、时序和跨视频对比能力 | 从 SSv2 挑选 **25 组对立/相近动作模板（50 类）**，派生动作识别、三族方向/空间关系、物理倒放帧序、双视频对比 4 类任务（v3 训练集 **3,405 条**） | 统一 JSON 输出格式，拆分相机/物体/空间三套独立方向词表，解决跨类方向歧义 |
| **低显存微调工程** | 单卡 24GB 微调 8B 视频模型显存吃紧，且 SSv2 WebM 在多进程解码中容易报错 | 采用 2B Smoke → 4B Medium → 8B Formal **三阶段递进训练**；4-bit NF4 双重量化 + BF16 + 冻结 ViT/Aligner + LLM LoRA（r=16）；编写单线程 Decord + PyAV 自动回退读取器 | 仅训练 **43.65M 参数（0.82%）**，峰值显存 **23.04 GiB**，**1h 06m** 跑完 3 Epoch（639 步），`eval_loss` 降至 **0.1104** |
| **评测严谨性与排查** | 生成式 VLM 评测容易踩坑：答案泄漏、只学格式没学理解、Prompt 偏移、Oracle 路由混报 | 构建 570 条 0 视频重叠评测集；先后完成**去泄漏重评**、**盲审 LLM 语义复核**、**候选列表 Prompt 偏移排查**与 **Oracle 路由隔离** | 盲审语义准确率同步达 **62.11%**（Base 22.63%），排除纯格式刷分；定位 `--uniform-answer-space` 会造成 **-14~20 pp** 的 OOD 掉分 |
| **零重训推理提效** | 1 FPS 名义采样在中位 3.83s 的短片上实际只采到 **4 帧**，容易跳过 0.3–0.5s 接触瞬间 | 结合 `qwen-vl-utils` 的 `smart_nframes` 规则定位抽帧瓶颈，不改权重将推理采样提到 `4 FPS / 16 帧上限`（实测 12–16 帧） | 准确率 **60.35% → 64.91%（+4.56 pp）**，6 组宏平均 **66.88% → 72.02%（+5.14 pp）**，平均延迟基本持平（**1.09s → 1.08s**） |
| **难例定位与反事实沉淀** | 水平拉（`horizontal_pull`）在验证集 0/12，且在训练集上也只有 16.25% | 结合训练/验证双侧误差分析、v4–v9 迭代和四象限 Contact Prompt 消融，定位“语义上位词偏置 + 接触特征未对齐”原因 | 厘清单视频补数据与定向提示的局限，整理出 0 泄漏**同向推拉反事实对比数据池（1,000 对 / 358 类物体）**用于下一轮训练 |

---

## 整体闭环流程

整个工作按**“数据构建 → 分阶段微调 → 无泄漏评测与排查 → 误差归因与优化 → 下一轮数据回流”**循环推进：

```mermaid
flowchart TD
    S1["1. 数据构建<br/>SSv2 25组/50类对称模板 → 4类多任务 (3,405条)<br/>ShareGPT → ms-swift v3 方向三族规范化"]
    S2["2. 分阶段 QLoRA 微调<br/>Smoke 2B (100条) → Medium 4B (500条) → Formal 8B (3,405条)<br/>单线程 Decord+PyAV 兜底 | 冻结 ViT/Aligner | 23.04 GiB"]
    S3["3. 无泄漏评测与问题排查<br/>570条扩展基准 (348源视频 0重叠) | 6组微/宏平均<br/>去答案泄漏 + 盲审语义复核 + Prompt OOD排查 + Oracle隔离"]
    S4["4. 误差分析与双侧优化<br/>训练/验证误差定位 → v4~v9数据配比/冻结/帧率迭代<br/>推理端 1FPS→4FPS 零重训提效 (+4.56pp) + 四象限接触提示诊断"]
    S5["5. 基线落地与后续演进<br/>可部署基线: v3 + 4FPS Native (64.91%, 1.08s/条)<br/>反事实同向推拉对比训练 + 工具增强 Agent 探索"]

    S1 --> S2 --> S3 --> S4 --> S5
    S4 -- "误差画像反馈数据配比与Prompt调整 (v4~v9)" --> S1
    S5 -- "反事实推拉对比数据回流下一轮训练" --> S1
```

---

## 1. 问题定义与多任务数据构建

### 1.1 为什么用 SSv2 做对称多任务？

常规动作识别数据集往往能靠场景或物体外观猜出答案。SSv2（Something-Something V2，共 220,847 段日常人手-物体交互短视频，240p / 12 fps，中位时长 3.83s）更强调**运动方向、因果结果和物理交互**，适合检验视频大模型的时空理解能力。

这里没有把 174 个类别直接做成闭集分类器，而是从中筛选了 **25 组语义相近或方向相反的动作模板（共 50 类，完整列表见 [`docs/training-action-classes.md`](docs/training-action-classes.md)）**，围绕同一批视频派生出四类互补的生成式问答任务：

| 任务类型 | 构造方式 | 输出格式（JSON） | v3 训练集 | 570 扩展评测 |
| :--- | :--- | :--- | ---: | ---: |
| **动作识别 (`action_recognition`)** | 输入单段视频，输出规范化英文动作模板（50 类均衡采样） | `{"answer":"<canonical template>"}` | 2,000 | 293 |
| **方向与空间关系 (`direction_judgment`)** | 从 22 个动作模板按规则映射到三组独立封闭词表：<br/>• `object_motion`（10 标签）<br/>• `camera_motion`（4 标签）<br/>• `spatial_relation`（2 标签） | `{"answer":"left_to_right"}`<br/>`{"answer":"pan_left"}`<br/>`{"answer":"front"}` | 880<br/>*(480 / 160 / 240)* | 180<br/>*(72 / 72 / 36)* |
| **帧序判断 (`frame_order_identification`)** | 用 FFmpeg 对原视频做**真实帧倒序并重新编码为 WebM**，正放与倒放成对生成 | `{"answer":"original order"}` 或<br/>`{"answer":"reversed order"}` | 400<br/>*(200 源片×2)* | 72<br/>*(36 源片×2)* |
| **双视频对比 (`symmetric_pair_comparison`)** | 从同一对立组中各取一段视频拼成双 `<video>` 输入，按 A/B 顺序识别动作并标明关系 | `{"answer":"A: <act>; B: <act>; relation: contrast"}` | 125 | 25 |
| **合计** | 固定随机种子（`seed=42`）采样、ID 去重校验后打乱 | 严格单字段 JSON | **3,405** | **570** |

### 1.2 数据处理流程与指令格式迭代（v1 → v3）

```text
SSv2 官方视频与标注
  ├─► build_symmetric_instructions.py   # 筛选25组50类模板，均衡采样，FFmpeg生成真实倒序视频，构建4类任务
  ├─► merge_multitask_instructions.py   # 合并四任务 ShareGPT JSONL，检查重复 ID，固定种子打乱
  └─► prepare_ms_swift_data.py --task-specific-v3
                                        # 转为 ms-swift messages/videos 格式，应用 v3 方向三族 Prompt
```

正式 8B 训练前，指令格式经历了三轮调整：
1. **Legacy 混合语种格式**：中英混杂且输出自由度过高，字面评分不稳定；
2. **Unified English JSON（v1）**：统一英文 Prompt 和单字段 JSON，但所有方向标签混在同一个 Prompt 里，验证集选模时微调版没有超过基座；
3. **Direction-Family Task-Specific（v3，当前主线）**：保留顶层 `direction_judgment` 任务的同时，按 `direction_family` 拆成**物体运动 / 相机运动 / 空间关系**三套独立 Prompt 和词表，避免“相机移动”与“物体移动”混淆。

> [!NOTE]
> **数据边界说明**：方向与空间关系标签由官方动作模板按规则映射生成，属于一致性派生监督，不等同于人工逐帧重标；倒序样本均为真实重编码的倒放视频。仓库内 [`data/ssv2_v3_splits/`](data/ssv2_v3_splits/) 已附带完整的 v3 文本切分文件（train `3,405` / validation `508` / test `554`，不含视频文件）。

---

## 2. 分阶段 QLoRA 微调与训练实践

### 2.1 三阶段递进验证

单卡 24GB 显存下直接跑全量 8B 试错成本高，因此通过 `prepare_staged_experiments.py` 拆成三步递进验证：

| 阶段 | 基座模型 | 数据规模（Train / Val） | 优化步数 | 峰值显存 | 验证集收敛表现 | 验证目标 |
| :--- | :--- | :---: | ---: | ---: | :---: | :--- |
| **Stage 1: Smoke** | `Qwen2-VL-2B-Instruct` | 100 / 50 | 25 steps | 9.40 GiB | `eval_loss = 1.869` | 跑通 WebM 解码、ms-swift 双视频绑定，验证原生视频与显式抽帧对齐 |
| **Stage 2: Medium** | `Qwen3-VL-4B-Instruct` | 500 / 250 | 126 steps | 14.67 GiB | `eval_loss = 0.234` | 验证 4 任务混合 loss 收敛趋势与配比稳定性 |
| **Stage 3: Formal (v3)** | `Qwen3-VL-8B-Instruct` | 3,405 / 508 | 639 steps | **23.04 GiB** | `eval_loss = 0.1104`<br/>`token_acc = 95.80%` | 正式 8B QLoRA 微调，总耗时 **1h 06m 47s**（6.27 s/step） |

### 2.2 训练配置与解码容错细节

完整模板见 [`configs/qwen3vl_8b_qlora_v3.example.json`](configs/qwen3vl_8b_qlora_v3.example.json)：

- **量化与 LoRA 设置**：4-bit NF4 双重量化（`bnb_4bit_use_double_quant=true`）+ BF16 计算 + SDPA + Gradient Checkpointing。主线**冻结视觉编码器（ViT）与对齐层（Aligner）**，仅在语言模型线性层挂 LoRA（`rank=16, alpha=32, dropout=0.05`），可训练参数 **43.65M（0.82%）**。
- **训练超参**：有效批大小 `16`（`micro_batch=2 × grad_accum=8`），`lr=2e-5`，`warmup_ratio=0.03`，`3 epochs`，`max_length=4096`，每 50 步评估并按 `eval_loss` 保存检查点；训练端采样设置为 `FPS=1, FPS_MAX_FRAMES=8, VIDEO_MAX_PIXELS=200704`。
- **WebM 解码容错**：SSv2 的 WebM 视频在多线程 Decord + DataLoader worker 组合下容易出现解码报错或卡死。[`run_ms_swift_sft.py`](run_ms_swift_sft.py) 在启动 `ms-swift` 前替换了默认视频读取函数——优先用**单线程 Decord**，遇到异常片段自动回退到 **PyAV** 逐帧解码，整个训练与评测过程 **0 解码失败**。

---

## 3. 无泄漏评测体系与问题排查

为了让每一步优化结论立得住，评测阶段重点做了基准扩展与四项关键排查：

1. **570 条零重叠扩展基准**：在 v3 原有 `508` 条验证题基础上，从未参与训练/验证/测试的视频池中补充 `48` 条相机运动题（4 类各 12 条）和 `14` 条帧序判断题（7 段原片正倒序配对），组成 **570 条多任务评测集**（涉及 348 段源视频，按视频 ID 核对与 v3 训练集 **0 重叠**）。主结果同时报 **整体微平均（Micro Acc）** 与 **6 组等权宏平均（Macro Acc）**。
2. **排查 #1 —— 修复早期评测脚本的答案泄漏**：
   - 复查代码时发现，早期版本的 `compare_video_vs_frames.py` 在构造生成输入时没有裁掉末尾的 `assistant` 参考答案，导致旧版成绩虚高（87%–94%）。
   - 修复脚本后直接作废所有旧分数，在剥离参考答案的无泄漏口径下重跑全部基座与微调对比。
3. **排查 #2 —— 盲审 LLM 语义复核，排除“只是学会了输出 JSON 格式”**：
   - 零样本基座在动作识别和双视频对比上经常输出自然语言短句而非标准模板，严格字面匹配（Exact Match）天然偏吃亏。
   - 额外用本地独立的 `Qwen3-VL-4B-Instruct` 对所有字面未命中样本做了**盲审语义判断**（隐藏模型身份、样本 ID 与视频，只比对预测文本和真值的语义是否一致）：

   | 模型配置（1 FPS，Native Prompt） | 精确匹配 Micro Acc | 盲审语义 Micro Acc | 精确匹配 6 组 Macro | 盲审语义 6 组 Macro |
   | :--- | ---: | ---: | ---: | ---: |
   | `Qwen3-VL-8B-Instruct` 零样本基座 | 19.47% (111/570) | 22.63% (129/570) | 29.86% | 33.32% |
   | `v3 QLoRA (checkpoint-600)` | **60.35% (344/570)** | **62.11% (354/570)** | **66.88%** | **69.28%** |

   - 即使放宽到语义等价，零样本基座也仅从 19.47% 升到 22.63%，微调版则达到 62.11%（+39.48 pp），说明提升主要来自任务理解本身，而不只是格式对齐。
4. **排查 #3 & #4 —— Prompt 分布偏移定位与 Oracle 路由隔离**：
   - **Prompt 偏移**：验证发现开启 `--uniform-answer-space`（在推理 Prompt 中拼接 50 类候选列表）会让在简洁原生 Prompt 上训练的 LoRA 出现明显的分布外（OOD）退化：**v3 从 60.35% 跌至 40.70%（-19.65 pp），v8 从 60.18% 跌至 41.40%（-18.78 pp），v9 从 57.89% 跌至 44.04%（-13.85 pp）**。因此后续严格区分 Native Prompt 与候选列表 Prompt，避免误判。
   - **Oracle 路由隔离**：复核历史接触提示脚本时发现，`--scope push_pull` 会读取样本的 `pair_id` 或参考答案文本来决定是否加提示。因此不把带该路由的 65.26% 当作常规推理成绩，仅单独列为离线诊断参考。

---

## 4. 误差分析与多轮优化迭代

### 4.1 主线端到端结果对比（570 条基准，Native Prompt，常规可部署口径）

以下三组均采用相同的基座模型、无泄漏自由生成与精确匹配评分，**不依赖任何标签路由**：

| 模型与推理配置 | 推理采样 | 整体 Micro Acc | 6 组 Macro Acc | 动作识别<br/>(n=293) | 相机运动<br/>(n=72) | 物体运动<br/>(n=72) | 空间关系<br/>(n=36) | 帧序判断<br/>(n=72) | 双视频对比<br/>(n=25) | 平均延迟 |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Base 零样本基线** | 1 FPS / 8帧 | 19.47% *(111/570)* | 29.86% | 0.00% | 61.11% | 15.28% | 50.00% | 52.78% | 0.00% | 0.43s |
| **v3 QLoRA 微调基线** | 1 FPS / 8帧 | 60.35% *(344/570)* | 66.88% | 51.19% | 80.56% | 66.67% | 77.78% | **61.11%** | 64.00% | 1.09s |
| **v3 QLoRA + 4 FPS 推理优化** | **4 FPS / 16帧** | **64.91%** *(370/570)* | **72.02%** | **55.97%** | **87.50%** | **73.61%** | **86.11%** | 56.94% | **72.00%** | **1.08s** |
| *相对零样本累计提升* | — | **+45.44 pp** | **+42.16 pp** | +55.97 pp | +26.39 pp | +58.33 pp | +36.11 pp | +4.16 pp | +72.00 pp | — |
| *4 FPS 相对 1 FPS 净增* | 零重训 | **+4.56 pp** *(+26题)* | **+5.14 pp** | +4.78 pp | +6.94 pp | +6.94 pp | +8.33 pp | -4.17 pp | +8.00 pp | -0.01s |

### 4.2 训练-验证双侧误差分析：为什么“水平拉（Pull）”卡在 0%？

为避免盲目调参，先对 `v3 checkpoint-600` 同时做了 **570 验证集**和 **3,405 全量训练集**的分组误差统计：
- **误差定位**：在 25 组动作中，相机水平平移（`80.0%`）、倾倒（`81.25%`）等类别表现稳定，但**水平拉（`horizontal_pull`）在验证集上命中 `0/12`（0%），在训练集本身也只有 `16.25%（13/80）`**（对比 `horizontal_push` 训练集 `43.75%（35/80）`、验证集 `8/12`）。
- **错例拆解**：1 FPS 原生提示下，12 条水平拉样本中有 **6 条被判为推类动作**（5 条水平推、1 条推落桌面），其余 **6 条落到其他移动或相机模板**；切到 4 FPS 原生提示后，仍有 **4 条判为推类**（2 条水平推、2 条推至桌边），其余 **8 条退化为更宽泛的移动上位词**（如 `moving something away from the camera`、`moving something across a surface...`）。
- **根因判断**：这说明问题不是过拟合，而是 **(1) 低采样率丢失了手部接触与施力瞬态** 和 **(2) 预训练语言先验对“物体水平移动 → moving / pushing”的偏好** 叠加所致。

围绕这两个原因，分别从**训练侧（v4 → v9）**和**推理侧（4 FPS + Contact Prompt 消融）**做了系统迭代。

### 4.3 训练侧迭代：数据配比、视觉冻结与训练帧率（v3 → v9）

> 下列版本均从 **v3（3,405 条）** 独立出发增补数据，**不是累计叠加**。

#### A. 同口径对照（Native Prompt，1 FPS 推理）

| 版本 | 视觉模块设置 | 训练数据调整（相对 v3） | 训练采样 | 570 Micro Acc | 6 组 Macro Acc | 动作识别 (293) | 帧序判断 (72) | 双视频对比 (25) | 水平推 (12) | 水平拉 (12) | 小结 |
| :--- | :---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **v3** | 冻结 ViT/Aligner | 3,405（基线多任务） | 1 FPS / 8帧 | **60.35%** | 66.88% | **51.19%** | 61.11% | 64.00% | 8/12 | 0/12 | 整体最均衡的基础权重 |
| **v4** | 冻结 ViT/Aligner | 3,565（+80 推拉均衡单视频 +80 对比） | 1 FPS / 8帧 | 60.00% | 66.07% | 50.17% | **65.28%** | 56.00% | **9/12** | **1/12** | 大盘稳定，帧序提升，拉动作仍极弱 |
| **v8** | 冻结 ViT/Aligner | 3,685（+100 推 +100 拉 +80 对比） | 1 FPS / 8帧 | 60.18% | **68.22%** | 49.83% | 62.50% | **72.00%** | 7/12 | 0/12 | 均衡增补稳住大盘，双视频对比升至 72% |
| **v9** | 冻结 ViT/Aligner | 3,405（同 v3 纯净数据） | **2 FPS / 12帧** | 57.89% | 64.72% | 47.78% | 58.33% | 60.00% | 6/12 | 0/12 | 仅提高训练帧率而推理仍用 1 FPS，未见正收益 |

**训练侧核心发现**：
1. **少量常规单视频增补扭转不了开集词频先验**：v4、v8 在均衡增补 160–280 条样本后保住了整体准确率（60.0%–60.2%），v8 还把双视频对比拉升到了 **72.00%**、6 组宏平均升至 **68.22%**；但单视频 `horizontal_pull` 依然停在 `0–1/12`。这说明单纯增加单视频正样本对细粒度力方向区分作用有限，需要更有针对性的**同向推拉反事实对比监督**。
2. **训练端提帧率 ≠ 推理端提帧率**：v9 把训练采样率提到 2 FPS（上限 12 帧），但 1 FPS 推理下整体反而下降 2.46 pp（仅物体运动微升到 68.06%），在当前数据量下提高训练帧率并没有带来泛化收益。

<details>
<summary><strong>展开查看：中期探索版本（v5 / v6 / v7）与 Prompt 偏移记录</strong></summary>

在测试“单边猛加拉动作样本（v5）”和“解冻 ViT Top-4 + Aligner（v6 / v7，差异化学习率 `vit_lr=3e-6, aligner_lr=1e-5, llm_lr=2e-5`）”时，历史 570 评测脚本开启了 `--uniform-answer-space`（向 Prompt 注入 50 类候选列表），成绩受到 **Prompt OOD 偏移**干扰，**不能与上表 Native Prompt 直接横向比较**：

| 版本 | 架构与数据变动 | 评测 Prompt 口径 | 570 Micro Acc | 6 组 Macro Acc | 双视频对比 (25) | 24 难例独立诊断<br/>（1 FPS Native: 推 / 拉） |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: |
| *v3（同口径对照）* | *冻结，3,405* | `Uniform-Cand` | *40.70%* | *45.18%* | *16.00%* | *8/12 vs 0/12* |
| *v8（同口径对照）* | *冻结，3,685 均衡* | `Uniform-Cand` | *41.40%* | *45.58%* | *16.00%* | *6/12 vs 0/12* |
| **v5** | 冻结，+400 纯拉单视频（3,805） | `Uniform-Cand` | 42.11% | 46.68% | 16.00% | 5/12 vs 5/12 |
| **v6** | 解冻 ViT Top-4 + Aligner，+400 纯拉，2 FPS | `Uniform-Cand` | 42.81% | 46.12% | 12.00% | 3/12 vs 4/12 |
| **v7** | 解冻 ViT Top-4 + Aligner，1:1 均衡（3,685），2 FPS | `Uniform-Cand` | 41.05% | 46.60% | 20.00% | 6/12 vs 0/12 |

**分析结论**：
- 570 基准上从 60% 掉到 41% 的主因是 `--uniform-answer-space` 引发的 Prompt 分布偏移（冻结的 v3、v8 在该参数下同样掉到 40.7%–41.4%）。
- 但在**原生提示 24 难例诊断**中可以看到：v5 单边灌入 400 条拉动作把拉提到了 5/12，却把推压低到 5/12；v6 解冻视觉后推拉合计降到 7/24；v7 解冻并配平后拉又回落到 0/12。因此现有结果不足以单独归因给解冻视觉或单边数据配比，跨版本结论以主表的 Native Prompt 对照为准。

</details>

### 4.4 推理侧零重训优化：时序抽样密度分析（1 FPS → 4 FPS）

固定 `v3 checkpoint-600` 权重不变，仅把推理采样调到 `4 FPS / 16 帧上限`，整体准确率从 **60.35% 提升到 64.91%（+4.56 pp，净多对 26 题）**，6 组宏平均从 **66.88% 升到 72.02%（+5.14 pp）**。

对 SSv2 本地 3,000 段随机视频和 24 条推拉难例做底层解码统计后，定位到该增益的物理原因：

| 维度 | 训练 / 基线推理 (`FPS=1, max=8`) | 加密推理 (`FPS=4, max=16`) | 实际影响 |
| :--- | :---: | :---: | :--- |
| **SSv2 源视频规格** | 240p / 12 fps WebM，中位时长 **3.83s**（p10=2.4s, p90=5.25s） | 同左 | 绝大多数视频不足 5 秒 |
| **实际采样帧数 (`smart_nframes`)** | **实测仅 4 帧/视频**（24/24 难例均为 4 帧；8 帧上限几乎用不到） | **实测 12–16 帧/视频**（16帧×14、14帧×8、12帧×2） | 实际输入帧数翻了 **3–4 倍** |
| **平均帧间间隔** | ~1.0–1.4 秒 | **~0.25–0.35 秒** | 更容易覆盖手部接触与启动瞬态 |
| **视觉 Token 数** | ~288 tokens（240p 自动上采样至约 512×288 满足最小 token 下限） | ~860–1,150 tokens | 空间分辨率未变，纯时序密度提升 |
| **单条推理平均耗时** | 1.09 s/条 | **1.08 s/条** | 推理速度基本无损，性价比较高 |

**分任务表现与权衡**：
- **主要提升项**：动作识别 `+4.78 pp`（51.19% → 55.97%，+14 题）、相机运动 `+6.94 pp`（80.56% → 87.50%）、物体运动 `+6.94 pp`（66.67% → 73.61%）、空间关系 `+8.33 pp`（77.78% → 86.11%）、双视频对比 `+8.00 pp`（64.00% → 72.00%）。
- **需注意的权衡**：帧序判断（`frame_order_identification`）从 61.11%（44/72）小幅降到 56.94%（41/72）；另外，由于 `fps` 与 `max_frames` 同时调整，两者的独立贡献尚未拆分。

### 4.5 水平推拉（Push/Pull）四象限正交诊断

4 FPS 显著提升了整体动作与方向感知，但 `horizontal_pull` 依然是 `0/12`。为了验证模型到底是**看不见**，还是**看得见但缺乏语义引导**，在 `v3 checkpoint-600` 上做了 **采样率（1 FPS vs 4 FPS）× 接触提示（Native vs Contact Prompt）** 四象限诊断：

> [!WARNING]
> **离线诊断说明**：下表带 `*` 的两行使用了 `scope=push_pull`（依赖样本 `pair_id` 或参考答案决定是否注入接触提示），仅用于定位错误原因，不作为常规线上推理准确率汇报。

| 诊断象限（v3 checkpoint-600） | 采样配置 | Prompt 策略 | 口径属性 | 570 Micro Acc | 动作识别 (293) | 水平推 (n=12) | 水平拉 (n=12) | 现象与结论 |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **Q1. 原始基线** | 1 FPS / 8帧 | Native | ✅ 可部署 | 60.35% *(344/570)* | 51.19% | **8/12** | 0/12 | 推强拉弱，拉完全被上位词或推吞噬 |
| **Q2. 仅加密采样** | **4 FPS / 16帧** | Native | ✅ **可部署最优** | **64.91%** *(370/570)* | 55.97% | 5/12 | 0/12 | 全局时序感知大幅上升，但不会主动输出 `pull` |
| **Q3. 仅接触提示** | 1 FPS / 8帧 | Contact* | 🔬 离线诊断 | 62.11%* *(354/570)* | 53.92% | 4/12 | **8/12** | 引导关注手-物接触后立刻打破 `pull` 零命中 |
| **Q4. 采样 + 提示** | 4 FPS / 16帧 | Contact* | 🔬 离线诊断 | 65.26%* *(372/570)* | 57.00% | 2/12 | **9/12** | `pull` 升至 75%，但 `push` 掉到 2/12，出现反向偏置 |

**诊断结论**：
- **“看清轨迹”与“破除语言偏置”作用正交**：`4 FPS` 补齐的是视觉时序信息（大盘 +4.56 pp）；`Contact Prompt` 起到的是注意力引导和词汇唤醒作用（`pull` 从 0/12 升到 9/12）。
- **单靠提示词存在此消彼长**：加入接触提示唤醒 `pull` 后，`push` 反而从 5/12 掉到 2/12（在 `v8` 平衡版上的同口径诊断为 6/12 vs 6/12）。这说明单靠提示词很难同时兼顾推和拉，更根本的解法还是在训练侧引入**同运动方向、同物体的 Push/Pull 反事实成对对比监督**。

---

## 5. 推荐配置与复现步骤

### 5.1 推荐可部署配置

| 使用场景 | 推荐权重 | 推理采样配置 | Prompt 策略 | 570 常规推理准确率 |
| :--- | :--- | :---: | :---: | ---: |
| **综合最优（默认推荐）** | `v3 QLoRA (checkpoint-600)` | `FPS=4, max_frames=16` | Native Prompt | **64.91%**（Macro **72.02%**） |
| **侧重双视频对比（1 FPS 预算）** | `v8 Frozen Balanced (checkpoint-600)` | `FPS=1, max_frames=8` | Native Prompt | **60.18%**（Pair Compare **72.00%**） |

### 5.2 环境与数据准备

1. **环境要求**：Linux + CUDA GPU（单卡 24GB 显存可跑通完整 8B QLoRA 微调），Python ≥ 3.10，安装与 `Qwen3-VL-8B-Instruct` 兼容版本的 `PyTorch`、`Transformers`、`ms-swift`、`PEFT`、`bitsandbytes`、`qwen-vl-utils`、`Decord`、`PyAV` 及系统 `ffmpeg`。
2. **数据与基座权重**：
   - 按许可下载 SSv2 视频和标注，将 `labels/` 与 `20bn-something-something-v2/` 放在同一目录 `/path/to/SSv2`。
   - 下载 `Qwen/Qwen3-VL-8B-Instruct` 到本地路径 `/path/to/Qwen3-VL-8B-Instruct`。
   - 如直接复用仓库里 [`data/ssv2_v3_splits/`](data/ssv2_v3_splits/) 的 v3 切分文件，需把 JSONL 中 `videos` 字段的路径前缀改为本机 SSv2 路径。

### 5.3 复现命令

以下命令均从仓库根目录（`ssv2-qwen3-vl/`）执行：

#### Step 1：生成多任务数据并转换为 ms-swift v3 格式

```bash
# 1. 筛选 25 组 (50 类) 模板并构建动作 / 方向 / 倒放 / 双视频对比四任务
python build_symmetric_instructions.py \
  --data-root /path/to/SSv2 \
  --output-dir ./symmetric_instructions_agentic \
  --train-size 2000 \
  --seed 42

# 2. 合并四任务并校验 ID 唯一性
python merge_multitask_instructions.py \
  --source-dir ./symmetric_instructions_agentic \
  --output-dir ./symmetric_instructions_multitask \
  --seed 42

# 3. 转为 ms-swift messages/videos 格式并应用 v3 方向三族 Prompt
python prepare_ms_swift_data.py \
  --task-specific-v3 \
  --output-dir ./qwen_staged_experiments/ms_swift_task_specific_v3
```

> 可选：如需先跑 Smoke（100 条）/ Medium（500 条）分层冒烟测试，可运行 `python prepare_staged_experiments.py`。

#### Step 2：启动 QLoRA 微调

复制 [`configs/qwen3vl_8b_qlora_v3.example.json`](configs/qwen3vl_8b_qlora_v3.example.json) 为本地配置文件（例如 `configs/local_v3.json`），修改 `model`、`dataset`、`val_dataset` 与 `output_dir` 后运行：

```bash
python run_ms_swift_sft.py configs/local_v3.json
```

#### Step 3：无泄漏全量评测

```bash
# 1) 评测 v3 微调权重（4 FPS / 16 帧可部署最优配置，Native Prompt）
python compare_video_vs_frames.py \
  --model /path/to/Qwen3-VL-8B-Instruct \
  --adapter /path/to/checkpoint-600 \
  --data /path/to/benchmark.jsonl \
  --output ./outputs/qwen3vl_v3_4fps_native.json \
  --mode video \
  --all-validation \
  --load-in-4bit \
  --fps 4 \
  --max-frames 16 \
  --require-complete

# 2) 1 FPS 基线对照：将 --fps 4 --max-frames 16 改为 --fps 1 --max-frames 8
# 3) 零样本基座对照：将 --adapter /path/to/checkpoint-600 替换为 --baseline
```

> [!NOTE]
> 复现主线 Native Prompt 成绩时不要加 `--uniform-answer-space`（该参数用于测试拼接 50 类候选列表时的 Prompt 敏感度，不属于训练分布）。

---

## 仓库结构

```text
ssv2-qwen3-vl/
├── README.md                                  # 中文说明（本文件）
├── README.en.md                               # English README
├── build_symmetric_instructions.py            # 25组/50类筛选、均衡采样、FFmpeg倒放与四任务构建
├── merge_multitask_instructions.py            # 多任务合并、重复ID检查与固定种子打乱
├── prepare_ms_swift_data.py                   # ShareGPT → ms-swift 格式转换（含 v3 方向三族 Prompt）
├── prepare_staged_experiments.py              # Smoke-100 / Medium-500 分层冒烟子集生成
├── run_ms_swift_sft.py                        # ms-swift 训练入口（单线程 Decord + PyAV 兜底读取器）
├── compare_video_vs_frames.py                 # 无泄漏评测脚本（支持原生视频/抽帧、4bit、自定义 FPS/帧数）
├── configs/
│   └── qwen3vl_8b_qlora_v3.example.json       # 去敏后的 v3 8B QLoRA 训练配置模板
├── data/
│   └── ssv2_v3_splits/                        # v3 文本切分文件（train 3,405 / val 508 / test 554 + manifest）
└── docs/
    ├── training-action-classes.md             # 全部 25 组对称动作模板（50 类 SSv2 类别）清单
    └── experiment-results.md                  # 评测汇总与解释边界说明
```

---

## 下一步计划

- [ ] **反事实同向推拉对比微调验证**：已完成 0 泄漏反事实数据池构建（从 SSv2 未用视频池中匹配**相同运动方向 + 相同物体类别**的推/拉对，共计 **1,000 对 / 2,000 段独立视频 / 358 类物体**，与全部训练/验证/测试集 0 重叠，并配套 80 对人工审阅 HTML 工具）。下一步将在受控训练预算下对比“单视频加入”与“交换 A/B 顺序的成对对比加入”，检验成对监督能否有效迁移到单视频水平拉识别。
- [ ] **工具增强型多模态 Agent 扩展**：在离线单模型基线之外，将微调后的本地 `Qwen3-VL-8B` LoRA 封装为视觉专家工具，结合外部 ReAct Planner、Farneback 光流方向估计与局部倒放仲裁工具处理复杂长尾样本（结果与单模型主评测严格分开统计）。

---

## 许可与参考

本仓库不包含 Qwen3-VL 模型权重。模型使用条款请参阅 [Qwen3-VL-8B-Instruct 模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)。

- **参考文献**：
  - Goyal et al., *The "Something Something" Video Database for Learning and Evaluating Visual Common Sense*, ICCV 2017 ([arXiv:1706.04261](https://arxiv.org/abs/1706.04261))
  - Qwen Team, *Qwen3-VL Technical Report* ([arXiv:2511.21631](https://arxiv.org/abs/2511.21631))
  - Dettmers et al., *QLoRA: Efficient Finetuning of Quantized LLMs*, NeurIPS 2023 ([arXiv:2305.14314](https://arxiv.org/abs/2305.14314))

### 数据集许可声明（Dataset License & Attribution）

本项目使用 **Something-Something V2（SSv2）** 开展短视频动作理解研究。数据集的所有权及相关知识产权归原权利人所有。本仓库不提供 SSv2 原始视频或官方标注包的下载，也不授予数据集的再分发权限。

如需复现实验，请前往 [Qualcomm 官方数据集页面](https://www.qualcomm.com/developer/software/something-something-v-2-dataset)，阅读并接受 [研究用途数据许可协议（PDF）](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/jester_something_something_exercise_research_license_final_qti_28jul2022.pdf) 后自行获取数据。该协议将使用范围限定为内部非营利研究，并禁止向第三方公开或分发全部或部分许可数据。

本项目的实验统计与分析仅供研究和技术交流。数据集原始论文见上方 Goyal 等人（ICCV 2017）的文献。
