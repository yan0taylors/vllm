# 方案3.1集中式Demo与统一启动

最新增量：[泛化修复设计](GENERALITY_FIXES_DESIGN.md)、[报告](GENERALITY_FIXES_REPORT.md)、[结果](GENERALITY_FIXES_RESULTS.json)、[部署](GENERALITY_FIXES_DEPLOYMENT.md)。九模型随机小网络验证完成；原生限制及旧入口限制分别记录。下方五模型待审文字属于历史快照，当前版本以 [PAIRINGS.json](PAIRINGS.json) 为准。

五模型阶段历史资料：[设计与一致性论证](FIVE_MODEL_DESIGN.md)、[原生算子边界](FIVE_MODEL_NATIVE_OPERATORS.md)、[验证报告](FIVE_MODEL_REPORT.md)、[Word评审报告](混淆字节约束解码_方案3.1_五模型算子适配与验证报告.docx)、[完整词表操作指南](FIVE_MODEL_DEPLOYMENT.md)、[结果](FIVE_MODEL_RESULTS.json)。保持132字节；四个HF模型双后端、Kimi仅原生XGrammar，不新增原生不支持的能力。本轮没有修改vLLM与后端核心。当前发布状态以 PAIRINGS.json 为准，历史报告保留原审阅结论。

2026年11月20日已确认并发布模型普适性与DeepSeek增量：prototype `25492aa47826febd4d9e8f659cb0812b7e8ea4ea`，vLLM `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1`。精确配对见[PAIRINGS](PAIRINGS.json)。下方“待检查/未提交/本地未推送”与原报告为历史审阅快照，以此发布记录为准。

2026年11月20日新增模型普适性工作树，待检查、未commit：[Word报告](混淆字节约束解码_方案3.1_模型普适性与DeepSeek验证报告.docx)、[两后端通用设计](MODEL_BACKEND_GENERALITY.md)、[DeepSeek完整词表验证](DEEPSEEK_FLASH_REPORT.md)、[复现部署指南](DEEPSEEK_FLASH_DEPLOYMENT.md)、[结果与边界](DEEPSEEK_FLASH_RESULTS.json)。沿用132字节子集，两个后端核心及vLLM本轮无新增修改；已提交配对仍如下。

当前本地版本：**Guidance 132字节配对已commit，未推送远端**。功能commit为 prototype `9eb7aa61f53e`、vLLM `ec26b7bb691f`；见[打结记录](GUIDANCE132_LOCAL_CHECKPOINT.md)与[精确配对](PAIRINGS.json)。下文分阶段文字及原报告保留审阅时口径；最近已发布版本仍为T05f。

最新正确性结果（已确认并保存为本地commit）：[报告](GUIDANCE_CORRECTNESS_REPORT.md)、[结果JSON](GUIDANCE_CORRECTNESS_RESULTS.json)。606项单元测试通过（2项既有依赖子用例跳过）、60项HTTP检查通过；270例覆盖中的位图差异由20降至0，另有27项原生拒绝及2项原生运行错误。format最大观测增量17.049ms，保留132字节子集；时延为本地组件数据。

本轮 Guidance 正确性增补见[最新设计或操作说明](GUIDANCE_CORRECTNESS_DESIGN.md)。当前采用保留 `<`、`>` 的132字节可动子集，新增独立分词规则制品及Unicode/format语义改写；保持两后端公共制品与原生单后端生命周期，不改后端核心；本轮已本地commit，未推送。下文旧实验结果保留其历史口径。

此前后端生命周期增量（已纳入本地Guidance配对）：[实现验证报告](BACKEND_LIFECYCLE_IMPLEMENTATION_REPORT.md)、[设计与S3规格](BACKEND_LIFECYCLE_DESIGN.md)、[带命令行操作指南](BACKEND_LIFECYCLE_DEPLOYMENT.md)。公共制品跨后端复用；显式模式启动加载选中小配置，auto首次在可信原schema上选择并绑定云侧同一后端。单EngineCore生命周期仍只有一个后端；后续沿用原生实例、编译缓存和失败处理，不新增未证明范围门禁。该阶段仅处理生命周期；随后正确性修复见上方最新报告。

本轮最终[验证结果](BACKEND_LIFECYCLE_RESULTS.json)：583个测试方法，0失败、0错误，2个Cohere依赖子用例跳过；6个CPU服务生命周期的40项HTTP检查全部通过，源码冻结一致。未重新评估300ms或整机TTFT/吞吐。

2026年11月19日新增 **Guidance 1.7.6实验工作树，待检查、未commit**：[实现与验证报告](GUIDANCE_IMPLEMENTATION_REPORT.md)、[有限证明](GUIDANCE_S1_S2_DESIGN.md)、[S3规格](S3_GUIDANCE_TEST_SPEC.md)、[覆盖与反例](GUIDANCE_COVERAGE.md)、[操作补充](GUIDANCE_DEPLOYMENT.md)、[结果JSON](GUIDANCE_RESULTS.json)。原生默认forcing存在真实ID不一致，未作为生产等价版本验收；已发布XGrammar节点见[XGRAMMAR_CHECKPOINT.json](XGRAMMAR_CHECKPOINT.json)。

最近已发布版本为 **T05f**：[精确功能配对](PAIRINGS.json)、[设计](T05F_MINIMAL_VALIDATION_DESIGN.md)、[部署指南](DEPLOYMENT_GUIDE.md)、[项目记忆](PROJECT_MEMORY.md)。功能提交为 prototype `16915930346912368359caa8d15c471b0d37f23e` 与 vLLM `45f5d321c3c576599f0e2cade9168c40531d4a00`。默认关闭A/B及全量TI诊断，调试不影响制品身份；混淆输出和可信chat模板均在启动预建。本地组件时延已测低于300ms，正式部署待验。Word与原结果保留审阅时状态，当前发布状态以配对记录为准。

历史T05e版本：[完整部署操作指南](DEPLOYMENT_GUIDE.md)、[可信在线加载设计](T05E_TRUSTED_ONLINE_DESIGN.md)、[回归规格](S3_T05E_TRUSTED_ONLINE_TEST_SPEC.md)、[实际结果](T05E_RESULTS.json)。按部署清单自动选择可信π，Session启动核对各组件；私有索引不进入云包。本轮T05d/T05e已确认并提交，精确功能配对见PAIRINGS.json；原结果和Word保留审阅时状态。

本轮同时提交T05d：[配置来源逐项对照](STARTUP_CONFIGURATION_REFERENCE.md)、[诊断与可信CLI设计](T05D_STARTUP_DESIGN.md)、[测试规格](S3_T05D_STARTUP_TEST_SPEC.md)、[结果](T05D_RESULTS.json)。新增具体错配制品/字段及可信重制命令，支持服务YAML、dotenv与原生参数覆盖子集；vLLM和XGrammar无新增改动。该增量随T05e一并提交，PAIRINGS记录当前功能配对。

此前T05c增量已分阶段提交发布：[统一启动与最小制品依赖设计](T05C_STARTUP_DESIGN.md)、[回归规格](S3_T05C_STARTUP_TEST_SPEC.md)、[实际结果](T05C_RESULTS.json)。可信独立程序按需生成或复用制品，人工复制整个模型目录，云侧vLLM启动时自动加载与绑定。只校验影响制品内容或解释的配置；普通文本的并发、调度和上下文长度变化不导致重新生成tokenizer。同模型多配置以小型startup清单引用共享组件。本次作为第二阶段发布；精确功能配对已记录于[PAIRINGS.json](PAIRINGS.json)。发布前完整回归见[检查结果](results/t05c-release-check.json)。

此前T05b已单独提交发布：[通用parser与多模态设计](T05B_DESIGN.md)、[测试规格](S3_T05B_TEST_SPEC.md)、[第三优先级适配设计](THIRD_PRIORITY_DESIGN.md)、[实际结果](T05B_RESULTS.json)。通用入口复用原生OnlineRenderer，云侧消费完整Processed EngineInput；ID reasoner复用原生控制方法，文本reasoner使用混淆协议匹配。多模态真实CPU验证覆盖图像、视频、两类媒体embedding及image_url chat。所有模型权重、所有decoder和全部HF regex配置并未因此得到验证或支持，边界以T05b报告为准。

T05b保留原有T05文本HTTP入口，新增Python `TrustedNativeSession` 接入；没有把原有文本HTTP路径直接放开为任意多模态端点。原生tools注册路由与混淆约束节点支持是两个维度，尚未支持的结构节点本轮仅设计。logprobs、echo、多候选和完整返回协议仍按用户要求不新增编码。

T05b与T05c按两个阶段分别提交并配对发布。T05c新增vLLM参数解析、API启动入口及轻量加载桥接；此前T05b的多模态factory、T05 detokenizer和T03 backend hook继续保留。配套patch已同步。XGrammar核心无修改。历史Word与结果文件保留验收时状态，实际发布状态和精确commit以[PAIRINGS.json](PAIRINGS.json)为准。

## T05前置增量（已随T05b提交）

T05前置修改已随T05b提交到既有配对分支。新增设计见[T05_DESIGN.md](T05_DESIGN.md)，规格见[S3_T05_TEST_SPEC.md](S3_T05_TEST_SPEC.md)，实际结果见[T05_RESULTS.json](T05_RESULTS.json)。T05增补thinking、工具请求、文本stop与原生投机路径；真实MTP和910B3验证仍须单列。

T05新制品固定尖括号，采用134策略的132可动字节子群；thinking使用6个控制ID，文本输出通过额外σ坐标层复用原生DecodeStream。输入BPE和XGrammar TI继续使用原π，默认A/B产物准入及ingress_only边界不变。下文134集成统计和性能数字属于已提交基线，不能当作T05重新验证或性能通过结论。

## 已提交134基线

本次增量把134字节策略、JSON/regex/EBNF/Lark/tag语义改写和多规则产物对应检查接入集中式Demo。新默认policy为`jf_casefold_cjk134`；旧policy仍保留原前端与单根FSM证书。功能验证通过，300ms新增时延门槛未通过（first_use最大478.134ms、cold最大471.842ms）。详细数字以[PRODUCT_ADMISSION_RESULTS.json](PRODUCT_ADMISSION_RESULTS.json)为准。

新路径的成功证据是`scheme31-product-equivalence-v1`，明确`runtime_proof=false`。它检查真实A/B产物的已覆盖执行字段与全部ID缓存分类，不能写成任意token前缀完整证明。默认EngineCore继续不比较B/C；同编译器、有效schema、混淆TI和语义配置的约定仍是运行边界。旧单根证明结论仅适用于旧证据。

## 134基线阅读入口与配对版本

- 当前设计：[PRODUCT_ADMISSION_DESIGN.md](PRODUCT_ADMISSION_DESIGN.md)、[IMPLEMENTATION_REVIEW.md](IMPLEMENTATION_REVIEW.md)。
- 当前增补规格：[S3_PRODUCT_ADMISSION_TEST_SPEC.md](S3_PRODUCT_ADMISSION_TEST_SPEC.md)，P01–P22；旧S3/D/M/I组仍为回归基础。
- 当前结果：[PRODUCT_ADMISSION_RESULTS.json](PRODUCT_ADMISSION_RESULTS.json)。机器可读结果与Word报告只描述实际执行范围。
- 版本与远端：[PAIRINGS.json](PAIRINGS.json)、[PAIRING_POLICY.md](PAIRING_POLICY.md)。功能提交后由独立文档提交记录实际hash，按同一配对检出。

134基线当时沿用`a426579da9cefcded8e90794cbbd280bfdf95b47`，未新增vLLM或XGrammar核心修改；prototype旧T03为`5125edcd182fe340f12dea04a7d7d1d083e4d67b`。prototype与vLLM远端分别为`Catherine-Chu/vllm-mixed-tokenizer-demo`的`demo/scheme3.1`及`Catherine-Chu/vllm`的`demo/scheme3.1-structured-output`；不要将任意两个HEAD视为已测试配对。vLLM上游v0.32.0基线为`5df63a7203cdb9328d824a27b682e77c7b9928be`。

## Word文档的演进关系

| 顺序与状态 | 文档 | 用途 |
|---|---|---|
| 15 T05f已提交 | [最小运行校验与时延验证](混淆字节约束解码_方案3.1_T05f最小运行校验与时延验证报告.docx) | 默认最小校验、本地调试、混淆启动预建、回归与实测时延；[6页排版验收](T05F_DOCUMENT_QA.json) |
| 14 T05e已提交 | [可信在线加载与装配校验](混淆字节约束解码_方案3.1_T05e可信在线加载与装配校验报告.docx) | 自动π定位、Session启动绑定、实际验证与完整操作指南；[6页排版验收](T05E_DOCUMENT_QA.json) |
| 13 T05d已提交 | [配置输入明细与重制诊断](混淆字节约束解码_方案3.1_T05d配置输入明细与重制诊断报告.docx) | 具体来源文件/字段/默认值/原生覆盖参数、可信CLI子集、错配定位与重制闭环；[22页排版验收](T05D_DOCUMENT_QA.json) |
| 12 T05c已发布 | [统一启动与最小制品配置](混淆字节约束解码_方案3.1_T05c统一启动与最小制品配置报告.docx) | 独立可信准备、人工迁移、原生启动自动绑定、完整参数分类、同模型共享及实测结果 |
| 11 T05b已发布 | [T05b通用parser与多模态适配](混淆字节约束解码_方案3.1_T05b通用解析与多模态适配报告.docx) | 通用接口、原生控制等价、媒体实际前向、第三优先级设计与明确限制 |
| 10 T05随T05b发布 | [T05集中式适配与验证](混淆字节约束解码_方案3.1_T05集中式适配与验证报告.docx) | 六项需求、最小修改、输出stop一致性、实际验证和待验范围 |
| 9 已提交基线 | [134字节映射与多规则约束集成设计及验证](方案3.1_134字节映射与多规则约束集成设计及验证.docx) | 基线模块、两类证据边界、生命周期、集成测试和性能结论 |
| 8 实验依据 | [字符映射增强与实际编译产物评估](方案3.1_字符映射增强与实际编译产物评估.docx) | 149/135/134共480对隔离产物实验；主134为159对应加1待定，中文补测单列，不代表当时已集成 |
| 7 历史范围诊断 | [原生约束未覆盖类别实测报告](方案3.1_原生约束未覆盖类别实测报告.docx) | 旧生产入口4/160通过、其余改写或单根范围拒绝；拒绝不等于实际不一致 |
| 6 旧T03 | [入口AB验收与运行时简化](混淆字节约束解码_方案3.1_入口AB验收与运行时简化.docx) | 旧单根完整验收与默认取消B/C；192项、旧性能结果仅属于当时版本 |
| 1 理论基础 | [受限置换路径S1/S2](混淆字节约束解码_受限置换路径_S1方案与S2一致性论证.docx) | J0/JF、UTF-8/中文、语义改写与一般FSM证明基础 |
| 2 初始规格 | [S3一致性测试规格](混淆字节约束解码_方案3.1_S3一致性测试规格.docx) | 初始57项，后续D/M/I/P增补分别扩展 |
| 3 历史实现 | [集中式实现与验证报告](混淆字节约束解码_方案3.1_集中式实现与验证报告.docx) | 静态registry，后续已改为动态 |
| 4 历史修订 | [在线验证与原生缓存](混淆字节约束解码_方案3.1_集中式在线验证与原生缓存修订.docx) | 在线按需验证、原生多线程和缓存 |
| 5 历史优化 | [最小在线校验与时延优化](混淆字节约束解码_方案3.1_最小在线校验与时延优化.docx) | TI复用与不可变产物缓存；旧默认B/C要求已取消 |

历史Word原样归档，正文里的“当前”“待提交”和旧统计只指当时版本。`docs/design`是原方案3 Grammar内部转译路线及T01/T02历史基础，不是当前134语义改写实现。原始T03结果仍保留在[INGRESS_ONLY_RESULTS.json](INGRESS_ONLY_RESULTS.json)，不覆盖或冒充当前结果。

## 当前默认请求流程与接口

1. 离线生成并绑定π、tokenizer和配置。启动时核对制品、profile、映射承诺、相关配置和软件版本；可信客户端预建chat模板tokenizer，混淆云侧tokenizer预建输出视图。
2. 普通请求只进行可信明文混淆、云侧分词与原生推理、可信输出还原，不创建约束改写器或编译器。
3. 约束请求由 `TrustedConstraintRewriter` 改写schema；默认不进行A/B验收，不生成证书或SQLite记录。
4. EngineCore首次需要约束后端时构造混淆RAW TI，每生命周期只核对四个小字段一次；随后按原生方式编译或复用CompiledGrammar，并为每请求创建独立Matcher。
5. 可信本地 `--debug-ab-validation` 可恢复实际A/B产物诊断；云侧本地 `--tokenizer-obfuscation-debug-ti-validation` 可开启全量TI诊断。两者均默认关闭，不影响制品唯一性，不要求跨域交换在线验收结果。

已确定不能正确改写的语义仍拒绝；关闭诊断不等于任意schema已证明一致。历史证据API保留用于实验复现，不由在线自动装配调用。具体模块、反例、四字段校验和默认性能见[T05f设计](T05F_MINIMAL_VALIDATION_DESIGN.md)及[结果](T05F_RESULTS.json)。

## 当前部署与历史复现

当前版本按[完整部署操作指南](DEPLOYMENT_GUIDE.md)操作。原生compiler仍使用8线程和512MiB缓存；请求结束只释放独立Matcher。不要每请求新建可信客户端，否则启动成本会重新进入请求路径。

下方为历史134产物准入实验的复现命令，显式证明工具可以执行A/B及本地证据持久化；这不是T05f默认服务流程。

## 历史134实验复现

在已准备T02环境的工作区运行；路径使用当前项目布局。输出目录必须不存在。正常部署不传`--test-cycle`，生成器采用操作系统随机源；该开关仅固定测试夹具。

```sh
source artifacts/scheme31-env/activate.sh
"$SCHEME31_PY" -B scripts/prepare_scheme31_demo.py \
  --source-dir ../../report/work/obfuscated_s1/evidence \
  --native-model ../../prototype/artifacts/task02-tiny-model \
  --output artifacts/scheme31-134-review \
  --policy jf_casefold_cjk134 --test-cycle \
  --compiler-threads 8 --compiler-cache-mb 512

"$SCHEME31_PY" -B scripts/run_scheme31_product_coverage.py \
  --source-dir ../../report/work/obfuscated_s1/evidence \
  --demo artifacts/scheme31-134-review \
  --output artifacts/scheme31-134-coverage

"$SCHEME31_PY" -B scripts/run_scheme31_e2e.py \
  --source-dir ../../report/work/obfuscated_s1/evidence \
  --native-model ../../prototype/artifacts/task02-tiny-model \
  --demo artifacts/scheme31-134-review \
  --logs artifacts/scheme31-134-e2e-logs \
  --report artifacts/scheme31-134-e2e.json
```

不要使用Python `-O`跳过验收断言。134不能与`--legacy-static`组合；旧静态格式仅供显式旧policy复现。`--disable-compiler-cache`关闭原生跨规则缓存，不会关闭CompiledGrammar内部mask预计算。配套vLLM分支已含业务与T02 CPU补丁，不要重复应用仓库patch；CPU补丁不代表910B适配。

## 服务与可信业务入口

```sh
"$SCHEME31_PY" -B -m mixed_tokenizer.service serve \
  --deployment artifacts/scheme31-134-review/service \
  --scheme31-config artifacts/scheme31-134-review/service/scheme31-config.json \
  --port 8127

"$SCHEME31_PY" -B scripts/warmup_scheme31.py \
  --source-dir ../../report/work/obfuscated_s1/evidence \
  --artifact artifacts/scheme31-134-review/service/tokenizer/mixed_tokenizer.json \
  --trusted-map artifacts/scheme31-134-review/tokenizer-build/trusted/byte_permutation.json \
  --scheme31-config artifacts/scheme31-134-review/service/scheme31-config.json \
  --base-url http://127.0.0.1:8127
```

健康检查成功不代表结构化输出后端已初始化。预热确认`regex="0"`的一个token还原为`0`后返回READY，部署方再开放业务。每实例/profile重启后重做。长期可信服务应复用同一`ConstraintRegistrar`和`TrustedInferenceClient`，在该对象上调用`warmup(existing_client)`；独立CLI退出后不会保留自己的registrar缓存。

业务调用`generate(structured_outputs={"json": schema}, ...)`；regex/grammar/choice等按其原生请求字段传入。schema输出数据操作数由可信入口改写，但注解、定义符号和部分固定文本仍可能可读；不能把整个schema每个字段都称作已混淆。

## 性能口径和限制

当前性能结果只取[PRODUCT_ADMISSION_RESULTS.json](PRODUCT_ADMISSION_RESULTS.json)：包括真实首次遇到schema的first_use，及cold/hot/validation_miss/engine_miss场景。300ms门槛使用first_use和cold各样本的新增时延最大值；启动/profile初始化单列，不能用未计时schema预热隐藏首次成本。计时不包含HTTP/IPC、模型Prefill、调度排队和采样，不能直接推导目标系统TTFT或吞吐。

多规则结构不再因SINGLE_ROOT或U集合非空直接拒绝；仍须所有覆盖字段对应。未知结构、前端限制、资源超限与无法对齐的产物仍拒绝。Token宏原生缓存缺陷在两侧共同发生时可能仍对应，当前没有修改XGrammar修复它。新产物证据与有限回放不构成任意递归栈及所有token前缀的完整证明。

正式27B、910B3、多模态、thinking、MTP、异步调度与边云拆分仍未因此验证。固定字节、注解和公开ID可泄露信息；受限置换不是加密。后续应按Agent实际需求选择扩展范围与目标环境验证，不把本160个定向场景视作生产覆盖率。
