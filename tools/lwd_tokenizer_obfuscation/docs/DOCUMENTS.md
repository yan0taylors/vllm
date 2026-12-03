# 项目设计与验证资料索引

最新方案3.1泛化修复：[设计](scheme31/GENERALITY_FIXES_DESIGN.md)、[验证报告](scheme31/GENERALITY_FIXES_REPORT.md)、[测试结果](scheme31/GENERALITY_FIXES_RESULTS.json)、[部署](scheme31/GENERALITY_FIXES_DEPLOYMENT.md)。下列五模型阶段文字保留审阅时状态；精确版本以 PAIRINGS.json 为准。

五模型阶段历史资料：[设计与一致性论证](scheme31/FIVE_MODEL_DESIGN.md)、[原生算子边界](scheme31/FIVE_MODEL_NATIVE_OPERATORS.md)、[验证报告](scheme31/FIVE_MODEL_REPORT.md)、[Word评审报告](scheme31/混淆字节约束解码_方案3.1_五模型算子适配与验证报告.docx)、[完整词表操作指南](scheme31/FIVE_MODEL_DEPLOYMENT.md)、[结果](scheme31/FIVE_MODEL_RESULTS.json)。保持132字节；四个HF模型双后端、Kimi仅原生XGrammar，不新增原生不支持的能力。本轮没有修改vLLM与后端核心。当前发布状态以 PAIRINGS.json 为准，历史报告保留原审阅结论。

2026年11月20日已确认并发布模型普适性与DeepSeek增量：prototype `25492aa47826febd4d9e8f659cb0812b7e8ea4ea`，vLLM `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1`。精确配对见[PAIRINGS](scheme31/PAIRINGS.json)。下方“待检查/未提交/本地未推送”与原报告为历史审阅快照，以此发布记录为准。

2026年11月20日新增模型普适性工作树，待检查、未commit：[两后端通用设计](scheme31/MODEL_BACKEND_GENERALITY.md)、[DeepSeek完整词表验证](scheme31/DEEPSEEK_FLASH_REPORT.md)、[复现部署指南](scheme31/DEEPSEEK_FLASH_DEPLOYMENT.md)、[结果与边界](scheme31/DEEPSEEK_FLASH_RESULTS.json)。沿用132字节子集，两个后端核心及vLLM本轮无新增修改；已提交配对仍如下。

当前本地版本：**Guidance 132字节配对已commit，未推送远端**。功能commit为 prototype `9eb7aa61f53e`、vLLM `ec26b7bb691f`；见[打结记录](scheme31/GUIDANCE132_LOCAL_CHECKPOINT.md)与[精确配对](scheme31/PAIRINGS.json)。下文分阶段文字及原报告保留审阅时口径；最近已发布版本仍为T05f。

- [Guidance正确性增补设计](scheme31/GUIDANCE_CORRECTNESS_DESIGN.md)
- [有限一致性证明](scheme31/GUIDANCE_CORRECTNESS_PROOF.md)
- [本轮实施与时延报告](scheme31/GUIDANCE_CORRECTNESS_REPORT.md)
- [本轮部署补充](scheme31/GUIDANCE_CORRECTNESS_DEPLOYMENT.md)

此前后端生命周期增量（已纳入本地Guidance配对）：[实现与验证报告](scheme31/BACKEND_LIFECYCLE_IMPLEMENTATION_REPORT.md)、[公共制品复用与运行生命周期设计及测试规格](scheme31/BACKEND_LIFECYCLE_DESIGN.md)、[部署操作补充](scheme31/BACKEND_LIFECYCLE_DEPLOYMENT.md)。覆盖显式加载、可信原schema首次auto选择、云侧同backend绑定、单backend复用及冲突边界；不扩大Guidance一致性结论。

本轮[最终结果](scheme31/BACKEND_LIFECYCLE_RESULTS.json)为583方法0失败/0错误、2个依赖子用例跳过，以及40项CPU HTTP检查通过；性能与正式硬件未重新验收。

Guidance 1.7.6实验增量（未commit，待检查）：[设计与验证报告](scheme31/GUIDANCE_IMPLEMENTATION_REPORT.md)、[有限一致性论证](scheme31/GUIDANCE_S1_S2_DESIGN.md)、[测试规格](scheme31/S3_GUIDANCE_TEST_SPEC.md)、[54类覆盖与反例](scheme31/GUIDANCE_COVERAGE.md)、[实验操作](scheme31/GUIDANCE_DEPLOYMENT.md)、[机器可读结果](scheme31/GUIDANCE_RESULTS.json)。XGrammar已发布版本按[打结记录](scheme31/XGRAMMAR_CHECKPOINT.json)保留。

最近已发布版本为 **T05f**：[精确功能配对](scheme31/PAIRINGS.json)、[设计](scheme31/T05F_MINIMAL_VALIDATION_DESIGN.md)、[部署指南](scheme31/DEPLOYMENT_GUIDE.md)、[项目记忆](scheme31/PROJECT_MEMORY.md)。功能提交为 prototype `16915930346912368359caa8d15c471b0d37f23e` 与 vLLM `45f5d321c3c576599f0e2cade9168c40531d4a00`。默认关闭A/B及全量TI诊断，调试不影响制品身份；混淆输出和可信chat模板均在启动预建。本地组件时延已测低于300ms，正式部署待验。Word与原结果保留审阅时状态，当前发布状态以配对记录为准。

历史T05e版本：[完整部署操作指南](scheme31/DEPLOYMENT_GUIDE.md)、[可信在线加载设计](scheme31/T05E_TRUSTED_ONLINE_DESIGN.md)、[回归规格](scheme31/S3_T05E_TRUSTED_ONLINE_TEST_SPEC.md)、[实际结果](scheme31/T05E_RESULTS.json)。按部署清单自动选择可信π，Session启动核对各组件；私有索引不进入云包。本轮T05d/T05e已确认并提交，精确功能配对见PAIRINGS.json；原结果和Word保留审阅时状态。

本轮同时提交T05d：[99行配置来源与覆盖清单](scheme31/STARTUP_CONFIGURATION_REFERENCE.md)、[重制诊断与可信命令行设计](scheme31/T05D_STARTUP_DESIGN.md)、[测试结果](scheme31/T05D_RESULTS.json)。修订报告将原T05c概括表细化为具体文件、字段、默认值和vLLM覆盖参数；原T05c Word归档保留已发布验收状态。

此前方案3.1已分阶段提交发布的T05c增量，阅读[统一启动与最小制品依赖设计](scheme31/T05C_STARTUP_DESIGN.md)、[测试规格](scheme31/S3_T05C_STARTUP_TEST_SPEC.md)、[结果](scheme31/T05C_RESULTS.json)。本轮按模型共享制品，只验证制品依赖。T05b先独立提交发布，T05c随后提交发布；精确版本见[PAIRINGS.json](scheme31/PAIRINGS.json)，发布前完整回归见[T05c检查结果](scheme31/results/t05c-release-check.json)。

此前已发布的T05b包含通用reasoner接口、原生chat接入和多模态处理后输入。阅读[设计](scheme31/T05B_DESIGN.md)、[测试规格](scheme31/S3_T05B_TEST_SPEC.md)、[结果](scheme31/T05B_RESULTS.json)及[第三优先级设计](scheme31/THIRD_PRIORITY_DESIGN.md)。每阶段精确功能版本记录于[PAIRINGS.json](scheme31/PAIRINGS.json)，遵循[配对规则](scheme31/PAIRING_POLICY.md)。

已提交基线为134字节策略与多规则产物准入增量。其`runtime_proof=false`产物对应证据、300ms未达标性能及限制见[PRODUCT_ADMISSION_RESULTS.json](scheme31/PRODUCT_ADMISSION_RESULTS.json)，不能用本轮接口与媒体功能测试替代性能验收。

## 当前阅读顺序

1. [方案3.1运行入口](scheme31/README.md)、[增补设计](scheme31/PRODUCT_ADMISSION_DESIGN.md)和[实现说明](scheme31/IMPLEMENTATION_REVIEW.md)：查看新旧证据区分、模块接口与生命周期。
2. [S3产物准入增补](scheme31/S3_PRODUCT_ADMISSION_TEST_SPEC.md)：查看P01–P22及正反例、长度截断、原生缺陷的判定边界。
3. 下表第15份为本轮T05f已确认报告；第14份为T05e已提交报告，第13份为此前T05d已提交报告，第12份为T05c报告，第11份为T05b报告，第10份为随T05b发布的T05前置报告；第9份是已提交基线，第8份是134选择的隔离实验依据，第7份说明旧生产范围。不能混用统计口径。
4. 旧六份设计按原文保留；T01/T02和原方案3文档是复用基础及历史背景，不意味着原方案3内部Grammar转译已在本分支实现。

## 方案3.1Word文档

| 顺序与状态 | 文档 | 用途 |
|---|---|---|
| 模型通用性待检查 | [模型普适性与DeepSeek验证](scheme31/混淆字节约束解码_方案3.1_模型普适性与DeepSeek验证报告.docx) | 原生接口复用、配置驱动算子范围、双后端完整词表验证；[5页排版验收](scheme31/DEEPSEEK_FLASH_DOCUMENT_QA.json) |
| 16 Guidance实验待检查 | [Guidance 1.7.6适配设计与验证](scheme31/混淆字节约束解码_方案3.1_Guidance1.7.6适配设计与验证报告.docx) | 有限证明、270例实际位图、已知反例、集中式HTTP验证与最小后续适配；[6页排版验收](scheme31/GUIDANCE_DOCUMENT_QA.json) |
| 15 T05f已提交 | [最小运行校验与时延验证](scheme31/混淆字节约束解码_方案3.1_T05f最小运行校验与时延验证报告.docx) | 默认最小校验、本地调试、混淆启动预建、回归与实测时延；[6页排版验收](scheme31/T05F_DOCUMENT_QA.json) |
| 14 T05e已提交 | [可信在线加载与装配校验](scheme31/混淆字节约束解码_方案3.1_T05e可信在线加载与装配校验报告.docx) | 自动π定位、Session启动绑定、实际验证与完整操作指南；[6页排版验收](scheme31/T05E_DOCUMENT_QA.json) |
| 13 T05d已提交 | [配置输入明细与重制诊断](scheme31/混淆字节约束解码_方案3.1_T05d配置输入明细与重制诊断报告.docx) | 具体来源文件/字段/默认值/原生覆盖参数、可信CLI子集、错配定位与重制闭环；[22页排版验收](scheme31/T05D_DOCUMENT_QA.json) |
| 12 T05c已发布 | [统一启动与最小制品配置](scheme31/混淆字节约束解码_方案3.1_T05c统一启动与最小制品配置报告.docx) | 最小配置依赖、模型共享目录、独立准备、云侧自动绑定及最终回归 |
| 11 T05b已发布 | [通用解析与多模态适配](scheme31/混淆字节约束解码_方案3.1_T05b通用解析与多模态适配报告.docx) | 通用接口、原生控制论证、真实媒体前向、第三优先级设计及支持边界 |
| 10 T05随T05b发布 | [集中式适配与验证](scheme31/混淆字节约束解码_方案3.1_T05集中式适配与验证报告.docx) | 六项需求、投机控制路径、文本stop、已执行与待验范围 |
| 9 当前集成 | [134字节映射与多规则约束集成设计及验证](scheme31/方案3.1_134字节映射与多规则约束集成设计及验证.docx) | 当前模块、两类证据边界、生命周期、集成测试和性能结论 |
| 8 实验依据 | [字符映射增强与实际编译产物评估](scheme31/方案3.1_字符映射增强与实际编译产物评估.docx) | 149/135/134共480对隔离产物实验；主134为159对应加1待定，中文补测单列，不代表当时已集成 |
| 7 历史范围诊断 | [原生约束未覆盖类别实测报告](scheme31/方案3.1_原生约束未覆盖类别实测报告.docx) | 旧生产入口4/160通过、其余改写或单根范围拒绝；拒绝不等于实际不一致 |
| 6 旧T03 | [入口AB验收与运行时简化](scheme31/混淆字节约束解码_方案3.1_入口AB验收与运行时简化.docx) | 旧单根完整验收与默认取消B/C；192项、旧性能结果仅属于当时版本 |
| 1 理论基础 | [受限置换路径S1/S2](scheme31/混淆字节约束解码_受限置换路径_S1方案与S2一致性论证.docx) | J0/JF、UTF-8/中文、语义改写与一般FSM证明基础 |
| 2 初始规格 | [S3一致性测试规格](scheme31/混淆字节约束解码_方案3.1_S3一致性测试规格.docx) | 初始57项，后续D/M/I/P增补分别扩展 |
| 3 历史实现 | [集中式实现与验证报告](scheme31/混淆字节约束解码_方案3.1_集中式实现与验证报告.docx) | 静态registry，后续已改为动态 |
| 4 历史修订 | [在线验证与原生缓存](scheme31/混淆字节约束解码_方案3.1_集中式在线验证与原生缓存修订.docx) | 在线按需验证、原生多线程和缓存 |
| 5 历史优化 | [最小在线校验与时延优化](scheme31/混淆字节约束解码_方案3.1_最小在线校验与时延优化.docx) | TI复用与不可变产物缓存；旧默认B/C要求已取消 |


历史文件不修改正文、日期或旧状态。当前集成报告与原始实验结果分开归档。受限路径最初S1/S2原档为61,090bytes，SHA-256 `4bcdf41204303ac62e4ff996443e9eee4466eea7c2ebc73af3ee363dd686c3d7`；仅复制时沿用既有渲染QA。当前版本提交后由独立配对记录注明实际hash。

## 原方案3历史设计与 T01/T02 复用基础

| 文件 | 用途 | 大小（bytes） |
|---|---|---:|
| [S1 设计](design/混淆字节约束解码_方案3_S1序列化Grammar与一般FSM修订.docx) | 原方案3架构背景：原生语义前端、序列化混淆 Grammar、原生缓存重建；不是方案3.1的实现路线。 | 380,773 |
| [S2 论证](design/混淆字节约束解码_方案3_S2一般FSM一致性论证修订.docx) | 一般 FSM 的构造性一致性证明、原生缺陷反例、适用域和门禁；不等同于 Grammar 实现已验证。 | 49,559 |
| [S3 规格](design/混淆字节约束解码_方案3_S3一般FSM与编译适配测试规格.docx) | 一般 FSM、四处编译适配、原生缺陷回归、兼容性与语义正确性分别判定的测试规格。 | 74,094 |
| [S3 用例目录](design/混淆字节约束解码_方案3_S3测试用例目录.json) | 可机器读取的规格目录；其中 NOT_RUN 是规格交付时状态，不是本次 T01/T02 执行报告。 | 96,140 |
| [T01 代码增补](design/混淆字节约束解码_方案3_S1子任务1代码实现与验证增补.docx) | 离线双射、词表/merge、bytes BPE、制品校验及 29 项验证；输入输出与集成验收约定。 | 49,470 |
| [T02 代码增补](design/混淆字节约束解码_方案3_S1子任务2vLLM集成与验证增补.docx) | 真实 vLLM 插件接入、离线部署、可信输入输出、最小模型、CPU 修补与分段/端到端验证。 | 50,092 |
| [S4–S8 阶段计划](design/混淆字节约束解码_方案3_S4至S8集中式验证与边云选型计划.docx) | 集中式验证、制品与成本实测、边云拆分设计、理论性能评估；S4/S5 子任务划分以最新六子任务为准。 | 50,948 |

本节原方案3历史归档文件合计：751,076 bytes；无模型权重、原始模型 tokenizer 资产、真实字节置换表或运行时混淆制品。文档中的字节示例属于设计说明。

## 代码说明与验证证据

| 文件 | 用途 |
|---|---|
| [T02 实现说明](task02_design.md) | 模块、接口、数据边界、vLLM 接入和修改理由。 |
| [T02 审阅摘要](task02_review.md) | 已验证结论、限制、代码审阅入口。 |
| [T02 环境说明](task02_environment.md) | 实际 CPU 环境与 vLLM 基线；不能替代 910B 的环境验收。 |
| [分段验证结果](task02_segmented_results.json) | T01 回归及 T02 分段验证：66 项通过。 |
| [真实端到端结果](task02_e2e_results.json) | 原生/混淆真实 vLLM 冷启动及 12 组端到端验证。 |
| [CPU 修补回归](task02_cpu_platform_results.json) | vLLM CPU slot-mapping 原生缺陷修补的验证；该补丁不应直接应用于 910B 运行栈。 |
| [环境证据](task02_environment_results.json) | 已验证环境的机器可读记录。 |
| [T02 审阅快照](task02_review_manifest.json) | 当次验证对应的源码与证据摘要；它是历史验证快照，不会自动覆盖后续交付补充文件。 |

T02历史证据验证的是完整目标tokenizer资产与固定随机权重小模型的集中式无约束链路。后续约束、thinking控制和多模态结论来自上方单列证据，不从T02推导。27B正式权重、910B3和真实MTP仍未验证；T05b媒体及reasoner的实际范围见新报告。

## 原方案3历史归档 SHA-256

以下摘要用于确认归档内容与已交付原文件完全相同：

- `混淆字节约束解码_方案3_S1序列化Grammar与一般FSM修订.docx`
  - SHA-256：`81c25feed0b144f4423470ca45d452bead48fa37634f8b6758c4a67e78c50201`
- `混淆字节约束解码_方案3_S2一般FSM一致性论证修订.docx`
  - SHA-256：`a2c981274c07f489e9f194e1dbdb52aae3b90bfb2ebac99776f35f88635f9f88`
- `混淆字节约束解码_方案3_S3一般FSM与编译适配测试规格.docx`
  - SHA-256：`65b26b7c0487c7af4e430434c36f415523f9cd79e5cbea5f4fc8cb5f25b6dc93`
- `混淆字节约束解码_方案3_S3测试用例目录.json`
  - SHA-256：`d04d19a6c77e1d0d0dc1d6d4ea55a4a0fd65ec9fd486dec73a46342b4cda1efb`
- `混淆字节约束解码_方案3_S1子任务1代码实现与验证增补.docx`
  - SHA-256：`81e6ccb10b5cd2019dfbb82479bedc471647af274bf225e3c3d809d1fc490e7f`
- `混淆字节约束解码_方案3_S1子任务2vLLM集成与验证增补.docx`
  - SHA-256：`9359eb1a51c8054a55863f222fb54cdb0399c9ed22a29d46bcbe7333a51b5131`
- `混淆字节约束解码_方案3_S4至S8集中式验证与边云选型计划.docx`
  - SHA-256：`b6968e725efd2699411256a559864a54f21abde793648f0750e0625af469068e`

文件从本项目 `report/output` 复制，未修改 DOCX 或 JSON 内容。敏感内容检查未发现私钥、常见访问凭据或完整 256 项运行时置换数组；DOCX 未含嵌入的二进制文件。

## T01/T02 历史协作交付

- [完整运行 README](../README.md)
- [CPU 复现环境](CPU_REPRODUCTION.md)
- [交付审阅摘要](HANDOFF.md)
- [固定原资产归档摘要](source_archive_manifest.json)
- [新随机映射真实 E2E 复验](handoff_e2e_results.json)
- [标准 API 示例实测](handoff_api_results.json)
