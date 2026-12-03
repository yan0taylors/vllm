# 方案3.1后端制品复用与生命周期实现验证报告

本轮已实现公共制品跨后端复用、显式后端启动加载，以及auto首次在可信原schema上选择后端后将同一选择传到云侧。补齐可信handler首次软件/选项绑定后，最终冻结版本的583个测试方法执行完成，0失败、0错误，2个Cohere依赖子用例跳过；CPU真实HTTP的40项检查全部通过。两类验证期间源码均未变化。

本轮没有修复Guidance默认forcing、Unicode类别/大小写或URI格式的语义反例。它解决的是制品与实际后端装配，不能据此宣布Guidance成为原生的全面等价替代。两仓库仍在方案3.1独立配对工作树，未commit、未推送；已发布功能配对仍是[XGrammar阶段节点](XGRAMMAR_CHECKPOINT.json)。

## 一 最终运行行为

| 模式 | 服务启动 | 首个约束请求 | 后续约束请求 |
|---|---|---|---|
| 未启用混淆 | 原生tokenizer与服务流程 | 原生选择及编译 | 原生处理 |
| 显式XGrammar或Guidance | 公共制品及所选后端小配置/软件绑定加载；不创建原生文法运行对象 | 原生后端首次初始化、编译与Matcher创建 | 复用同一原生实例和缓存，每请求独立Matcher |
| auto混淆服务 | 仅公共制品和候选索引；不打开候选配置、不检查候选后端软件 | 可信侧对原schema执行原生选择，再按选中后端改写；云侧加载同一后端并核对绑定 | 已选后端原生校验与编译；不重新auto切换 |

普通请求不论服务具备哪种候选能力，都不执行schema选择、文法改写、编译或Matcher处理。新版离线准备默认auto会生成两个候选的小配置，属于制品可用能力，不改变“原生默认auto本身不强制启用混淆”的规则。

保留单EngineCore后端生命周期。固定版本原生请求校验层会执行auto回退，但EngineCore的manager只首次构造一个后端实例；本轮补上必要的绑定检查，不实现多后端池。原生auto若选中Outlines，明确报告没有对应混淆适配器，不静默替换为Guidance。

## 二 为什么需要新的选择边界

可信侧必须先依据原schema选择后端，再调用该后端的语义改写器。云侧只验证已选后端和公共绑定，不对混淆schema重新auto。

具体反例是业务属性名`patternProperties`。原schema该属性具有整数`multipleOf: 2`，使XGrammar走不支持分支；Guidance回退检查递归搜索任意字典键，将业务属性名也当成关键字。合法`i↔g`置换把业务名称改为`patternPropertges`后，该检查由True变False，候选路径会变化。因此“原关键字没有改写”不足以保证原生选择结果不变。

请求使用四个平面`vllm_xargs`字段：`scheme31_backend`、`scheme31_profile_id`、`scheme31_artifact_digest`、`scheme31_permutation_commitment`。它们只绑定改写后端和公共制品身份，不包含π或A/B证书；无需修改OpenAI协议字段类型。

可信会话在原生验证、候选加载、改写及可选debug全部成功后固定选择，失败不会把未选会话变为已选。API进程在原生请求校验成功后固定；校验失败恢复原环境绑定。EngineCore在原生后端构造成功后固定；之后schema编译失败继续按原生机制失败该请求，保留后端。多个客户端候选冲突时，以EngineCore首个有效绑定为准，其余拒绝，不切换。

## 三 实现修改

| 位置 | 本轮功能与修改目的 |
|---|---|
| `scheme31_backend_artifacts.py` | 公共内容之外准备候选小配置，分别记录摘要、原生选项及软件依赖；避免每种后端复制同一个tokenizer |
| `scheme31_prepare_startup.py`、`scheme31_startup_catalog.py` | 保留auto并生成候选索引；将后端配置按内容地址保存；不把候选配置列入启动必须扫描的公共文件集合 |
| `scheme31_startup.py`、`scheme31_startup_identity.py` | 公共身份与后端身份分开；显式模式仅激活所选候选，auto延迟加载；只校验影响制品内容或解释的配置 |
| `scheme31_backend_router.py` | 原schema原生选择与后续固定后端验证；首次handler加载核对文件摘要、后端软件/选项后缓存；同会话互斥；成功后发布路由，失败不固定选择 |
| `client.py`、`scheme31_native_session.py`、`scheme31_requests.py` | 文本HTTP与原生模板/工具入口统一使用router并保留路由；原生tokenizer加载参数绑定，NativeSession复用renderer的原tokenizer |
| `scheme31_backend_route.py`、`service_guard.py` | 云侧路由与公共身份检查、按需加载、API及EngineCore绑定；不建立schema能力白名单，不接管原生编译缓存 |
| `scheme31_startup_diagnostics.py` | 延续具体制品/字段/可信重制命令诊断；区别显式启动失败与auto请求失败，不误报服务终止 |
| vLLM三个轻量接入点 | 在原生验证和后端初始化周围增加必要hook，原生校验函数体、实例/缓存及编译失败路径继续使用 |

vLLM生命周期补丁为[补丁文件](../../patches/vllm-0.32.0-scheme31-backend-lifecycle.patch)，基于T05f `45f5d321c3c576599f0e2cade9168c40531d4a00`：`sampling_params.py`增加20行，`utils/tokenizer_obfuscation.py`增加38行，`v1/structured_output/__init__.py`增加14行，共72行、零删除。上一轮Guidance hook补丁另有`backend_guidance.py`的6行，两份补丁不改同一文件，可以叠加；反向检查均通过。XGrammar及llguidance核心未修改。

已对原HEAD的结构化输出验证函数体与新`_validate_structured_outputs_native`函数体进行AST比较，结果相同。改动在外层提供已绑定backend配置，没有改写原生校验逻辑。EngineCore编译和请求预处理异常也继续使用原生处理边界，没有增加另一套编译Future或缓存。

真实启动验证还发现并修复了一个仅用直接函数单测不易暴露的问题：Namespace转EngineArgs时临时属性会丢失。现在从manifest重新识别`constraint_backends`，不依赖临时marker继续存在。否则离线制品准备成功后，真实服务仍可能被错误识别为旧启动格式。

独立审查还发现，可信handler首次加载如果只校验配置摘要，无法发现可信侧改写代码独立升级。必须将所选后端的软件及选项也与索引核对；云侧检查自己的版本不能替代这个检查。该核对只在首次成功加载handler时执行，后续缓存复用，不增加每请求重复扫描。

## 四 制品实测

同一个模型catalog分别生成显式XGrammar、显式Guidance和auto清单，三个清单引用同一个tokenizer文件。π仍只保存在可信域；云包不包含私有映射。

| 对象 | 本次实测大小 |
|---|---:|
| 三模式共享混淆tokenizer | 21,852,519 bytes，约21.85 MB |
| XGrammar小配置 | 680 bytes |
| Guidance小配置 | 477 bytes |
| 显式XGrammar清单 | 4,632 bytes |
| 显式Guidance清单 | 4,442 bytes |
| auto清单 | 6,203 bytes |

这是本次固定模型、profile和选项的样例，不是理论上限或压缩后传输大小。公共文件共享不等于所有模型/processor组合均已重新实测。制品由独立可信程序生成，跨机器仍手工复制；在线处理请求不重写制品，也不生成需要云侧导入的验收证书。

## 五 最终验证结果

以下HTTP及全量单元结果均来自可信侧绑定补强后的最终冻结代码。绑定补强前的通过记录保留为历史，不替代最终验收。

真实HTTP使用CPU随机权重小模型和完整248320词表，启动6个服务生命周期：2个原生基线、4个混淆服务。四种混淆路径分别为显式XGrammar、显式Guidance、auto选XGrammar、auto选Guidance，每条路径10项检查。

| 检查组成 | 数量 | 结果与含义 |
|---|---:|---|
| 普通、首次约束、重复schema、新schema、拒绝后再发合法请求 | 20 | 全部通过；分别核对prompt ID、生成ID、解混淆文本及finish reason |
| 首次非法schema、缺路由、错误profile、后端冲突 | 16 | 全部按预期拒绝；拒绝后服务继续接受合法同后端请求 |
| 后端初始化审计 | 4 | 每个服务仅初始化所选后端一次；没有初始化另一后端 |
| 合计 | 40 | 全部通过，测试前后源码摘要一致 |

HTTP证据为[本轮在线结果](results/backend-lifecycle-online.json)。这些样本用于生命周期验收，不是重跑上轮270例Guidance全面覆盖，也没有消除已知位图反例。针对非法输入的“通过”表示正确拒绝，不表示该约束能够生成输出。

补强后的[最终回归](results/backend-lifecycle-units.json)执行583个测试方法，0失败、0错误，用时266.413秒；2个Cohere parser子用例因缺少`cohere_melody`跳过，测试前后源码摘要无变化。[静态检查](results/backend-lifecycle-static.json)记录格式、lint、补丁及原生验证函数体比较，汇总见[机器可读结果](BACKEND_LIFECYCLE_RESULTS.json)。

初次运行中出现的源码变更守卫错误保留为preflight历史，不把该运行标为通过，也不从历史记录删除。HTTP启动初次受本地端口权限限制、随后发现Namespace临时标记丢失，以及绑定补强前的577方法/40项HTTP通过记录，也都与最终验证分开保存。最终结果来自修复后的重新冻结与完整复跑。

## 六 一致性结论与限制

本轮在明确条件下保持“后端改写对应同一实际后端”：公共身份一致，可信选择发生在原schema上，路由带同一后端与身份，云侧验证后不再auto改选，EngineCore生命周期不切换。原生编译缓存按既有机制复用，每请求Matcher独立。完整装配论证与S3要求见[设计文档](BACKEND_LIFECYCLE_DESIGN.md)。

本轮不会因新schema、缓存未命中或尚未证明而新增拒绝门禁。请求仍可能因原生语法/能力限制、实际改写失败、显式debug发现差异、未提供适配器或后端绑定冲突被拒绝，这些原因必须区分记录。

沿用原profile、受限字节置换及“常规服务链路不呈现明文”的隐私目标。后端索引和路由不引入新profile，也不将混淆升级为密码学保密；π仍仅由可信域保存。

当前限制如下：

- Outlines与LM Format Enforcer未接入；不能把双候选auto说成覆盖原生全部后端回退。
- 单EngineCore后端生命周期不能切换。多客户端选择不同后端时只有一个实际后端，冲突拒绝；没有跨进程多后端调度或共识服务。
- Guidance既有forcing、Unicode和URI反例保留；有限样本通过不扩大其证明范围。
- 本轮没有新增正式27B、910B3、真实MTP前向或多模态模型前向验证；原有thinking、tools和媒体控制证据仍有各自边界。
- 没有重新评估300ms新增时延或边云TTFT/吞吐。可信首次原生选择可能加载原tokenizer及LLTokenizer，按需配置和软件检查也有成本；把加载推迟到首次约束不等于成本消失，旧T05f数字不能替代本轮首次选择测量。

## 七 检查与复现

部署按[带命令行操作指南](BACKEND_LIFECYCLE_DEPLOYMENT.md)。复核顺序为：共享制品与候选索引、可信原schema选择、四字段路由、API/EngineCore失败锁定边界、40项HTTP明细、全量回归及源码摘要。

当前未commit、未推送，也未修改PAIRINGS已发布功能节点。用户确认本轮实现与结果后，再按配对规则记录可复现的两个功能commit。
