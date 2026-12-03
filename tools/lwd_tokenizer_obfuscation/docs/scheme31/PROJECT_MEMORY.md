# 方案3.1项目记忆

更新于2026年11月20日。记录用户已确认的约定与经验；新指令优先。发布状态和精确功能commit以PAIRINGS.json为准，具体测试口径以相应结果文件为准。


- 用户要求中文结论先行、简洁直接、概念明确；不能用“自由thinking”“推理文本”等混淆thinking与正文。设计必须给出模块/接口、离线/在线流程、改动原因及不改时的具体反例。每阶段提交结果供确认，未经授权不进入下一阶段或commit；获准发布时同步代码、设计、部署命令和测试证据。
- Demo首先保证Token ID数值完全不变；词表/模型权重扰动独立处理。隐私目标是“常规服务链路不呈现明文”，不宣称密码学保密。方案3.1当前使用固定尖括号的132字节可动子集及schema语义改写，工程已接入XGrammar和Guidance；其他后端、模型和能力须分别说明已证、已测、未验证范围。
- 保持独立模块和最小vLLM侵入；未启用混淆的原生加载/推理流程不变。默认backend=auto不等于显式使用约束。普通请求不触发文法处理。模板、特殊ID、thinking区间、stop及多模态控制语义须按实际路径适配，不能仅按字节是否“特殊”判断。
- 调试开关不是制品身份。制品只绑定影响其唯一性的配置、profile、映射承诺和必要软件版本；不逐项绑定完整服务配置。可信端和云端各自按需开启调试，不因此重制制品。π仅保存在可信域，通过制品绑定信息定位；错配在会话启动时拒绝。
- A/B实际产物验收是开发诊断，不能默认变成每个生产请求的双路编译、证书、SQLite或跨进程交接。可信进程可本地诊断并拒绝不一致；云侧正常执行原生编译。边云拆分不可依赖可信侧在线生产验收制品、再要求云侧同步导入。
- TI每生命周期复用：默认构造后仅核对vocab_type、vocab_size、add_prefix_space、stop_token_ids一次。全词表/排序/trie快照只在本进程debug开启；无离线摘要时，用云侧本地独立RAW TI重构比对。仅检查trie长度或decoded词表不能称为完整trie一致性检查。
- 性能比较必须对齐原生阶段、词表、缓存和请求条件；启动、后端初始化、首次schema、缓存命中、调度、TTFT分开计量。计时禁止测试并行干扰，冻结源码并记录hash；最终测量使用真实实现。
- 输出视图放到云侧tokenizer启动时预建；聊天模板tokenizer放到可信客户端会话启动时预建并复用。只是移动一次性成本；每请求新建客户端仍会重复付费。保留原生模板行为，不用dummy请求预热掩盖差异。
- 维护prototype的demo/scheme3.1与vLLM的demo/scheme3.1-structured-output精确功能commit配对，以PAIRINGS.json记录，不能仅凭分支名判断兼容。工作树测试通过不等于已commit/推送；禁止提交私有π、模型权重、生成词表和缓存。
- 理论一致性、有限样本通过、真实模型/硬件验收是不同结论。覆盖测试应进入实际编译，不能用“尚未证明”门禁拒绝来冒充不一致反例。T05f本地14类schema测得最大新增约4.752ms，不是任意schema、所有模型或910B3的上界。
- 待验：正式Qwen3.8-27B、910B3、真实MTP前向，以及未覆盖的模型/parser/多模态组合；先集中式验证，再根据实际待传对象大小与在线依赖设计边云拆分。方案3.1改写schema，不要把原方案3的Grammar内部转译当成3.1已实现功能。部署门槛：2Gbps、RTT 5ms、输入3.5K/输出1K、1.4请求/s、最大并发105、云侧910B3四卡及边侧额外一卡、开启MTP；平均TTFT<3s，分布式吞吐较原集中式劣化<5%。请求ready前新增300ms门槛须单独评估，不能替代上述整机验收。

阅读入口：[当前配对](PAIRINGS.json)、[部署指南](DEPLOYMENT_GUIDE.md)、[T05f设计](T05F_MINIMAL_VALIDATION_DESIGN.md)、[T05f结果](T05F_RESULTS.json)。历史报告原样保存；不要为了更新发布状态改写旧证据。

2026年11月19日阶段记录：用户指定T05f当前配对为XGrammar适配打结点，精确记录见[XGRAMMAR_CHECKPOINT.json](XGRAMMAR_CHECKPOINT.json)。之后的Guidance使用llguidance 1.7.6，按用户要求先完成有限证明、设计与编码验证，不新增“未证明”输入门禁，待检查前不commit。Guidance实验已发现默认forcing会重新分词，单段混淆BPE不能替代完整原HF预分词/归一化/特殊标记识别；还原文本相同不足以满足ID不变。Unicode类别、Unicode大小写和URI隐含规则须按Guidance实际语义核对。具体结论以本轮[结果](GUIDANCE_RESULTS.json)为准，不把工作树能力倒写进已发布XGrammar配对。

2026年11月19日后端装配增量（未commit，待用户检查）：公共tokenizer/text按内容复用，后端小配置独立绑定；新版auto制品预先包含XGrammar/Guidance候选，云启动只加载公共内容和索引。可信侧先对原schema调用原生选择，再按选中后端改写，以四个平面`vllm_xargs`字段传递后端与公共身份；云侧不对混淆schema重新auto。保留原生单EngineCore后端实例、缓存和单请求错误边界，后续使用已选后端的原生校验，不扩展逐请求切换，不新增证明范围门禁。可信及云侧各自首次加载所选后端时核对配置/软件绑定，已检查对象复用；不能用云侧软件检查代替可信改写代码检查。Namespace到EngineArgs的临时marker会丢失，必须从传递的manifest恢复制品格式。最终583方法0失败/0错误、2个原有Cohere依赖子用例跳过；6个CPU服务生命周期的40项HTTP检查通过，其中20组生成ID与原生相同。证据见[后端生命周期结果](BACKEND_LIFECYCLE_RESULTS.json)，操作见[部署增量指南](BACKEND_LIFECYCLE_DEPLOYMENT.md)。Guidance既有反例、Outlines/LMFE缺口、真实模型硬件及300ms/TTFT性能未因本轮装配验证而消除；PAIRINGS仍记录已发布T05f，不把待检查工作树标为新发布配对。


## Guidance 正确性增补审阅记录 2026年11月19日（历史状态）

- 用户要求不采用修改 XGrammar/llguidance 核心的方案，优先独立模块、公开接口和离线规则导出；继续保持两后端公共制品及原生单后端生命周期。
- 策略族名 jf_casefold_cjk134 不等于当前可动范围：T05固定尖括号后为132字节；实际随机改变数量还可更少。报告不得再混用这三个数字。
- Guidance forcing需要完整canonical分词共轭。语义oracle应来自实际llguidance内嵌tokenizer，不能因Python tokenizers或unicodedata样本相同就视作同一Unicode/正则实现。
- 原生拒绝、两侧相同原生运行失败、单侧错误、位图差异必须分别统计；finite-mask通过不宣称全schema/all-prefix证明；不得用未证明范围门禁掩盖实际覆盖结果。
- format阈值是适配引入的组件增量20ms。本轮最大17.049ms，仍保留132，不修改π。Unicode规则冷加载需单列并计入首用成本；热集合缓存不是Guidance CompiledGrammar缓存。
- 当前设计、证据与部署入口为GUIDANCE_CORRECTNESS_*。606项测试、60项HTTP检查通过；真实27B/910B3/MTP及整机性能仍待验。源代码冻结后发现问题应先统一停止或作废受影响测试，禁止一边修改一边生成最终验收结果。
- 当前未commit/push，PAIRINGS.json不变；不得将本轮未提交结果写成已发布配对版本。

## 2026年11月20日本地打结

用户确认保留132字节方案，批准当前版本本地commit，明确不推送。累计Guidance设计、两后端生命周期和正确性增补已保存为 `scheme31-guidance132`；完整功能hash见PAIRINGS.json，最后已发布配对仍为T05f。本次未更改π或缩小到16字节备选。前文“待审/未commit”及原Word/JSON均为审阅时快照，当前状态以本段和配对记录为准；后续push仍需用户授权。

## 2026年11月20日模型通用性增量 待检查未提交

- 用户要求模型普适性同时覆盖XGrammar和Guidance，优先复用vLLM原生tokenizer装配，不逐模型复制后端逻辑。分词配置应从原生加载后的有效snapshot读取，不能只读tokenizer.json并漏掉HF配置覆盖。
- 原生通过tokenizer引擎及统一后端接口解耦；新模型使用已支持算子时通常无需新代码，特殊loader/算法仍有边界。混淆适配按算子能力扩展；当前是受限Sequence生成器，不是任意算子组合registry。
- 普通可信输入可直接复用原生normalizer/预分词；Guidance云端forcing要求完整等价回调，词表字节一致不足以保证ID一致。added的两次匹配顺序、重叠BPE ID、有效tokenizer EOS/BOS/PAD和generation角色须分别保留。
- DeepSeek验证使用官方固定revision、完整129280-ID词表与随机小模型。635方法全量后13方法闭环覆盖637个去重方法，2个原有Cohere依赖子用例跳过；35项HTTP、两后端抽样完整位图均无新增差异。原生编译/序列化/运行错误单列，不等同于全部用例成功。
- 本轮未改vLLM与后端核心，未commit/push。正式DeepSeek权重、全部parser/MM/MTP组合、目标NPU及性能仍未验收。见MODEL_BACKEND_GENERALITY.md、DEEPSEEK_FLASH_REPORT.md及DEEPSEEK_FLASH_RESULTS.json；PAIRINGS仍指已保存的Guidance132配对。

## 2026年11月20日模型通用性发布

用户确认本轮并授权commit/push，发布为scheme31-model-generality-deepseek。prototype功能commit为25492aa47826febd4d9e8f659cb0812b7e8ea4ea，vLLM沿用ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1。两者均已推送并核对远端ref；本段和PAIRINGS覆盖前文历史待审状态。下一轮针对原生算子范围和五个指定模型的设计/实现/验证另行开展，未包含在此已发布结果中。

## 2026年11月20日五模型最小适配 待检查未提交

- 原生不支持的组合不新增支持：Kimi-K3只适配原生XGrammar，Guidance类型门禁拒绝单列；库公开构造器不等于vLLM原生已接入。
- 按有效算子与绑定rank kind选择适配，不能只凭辅助tiktoken.model文件存在判断算法。HF使用原生预处理，Kimi复用可信完整encode和tokenized-chat权限，再逐普通token混淆分段复算ID。
- Kimi的输入special256、输出added16、skip-special13与两种EOS角色需分别保留；按原生Fast/Slow选择复用状态机。新配置字段须同步所有生产/消费入口；本轮用共享parse_text_config修复输出模块已接受而HTTP入口拒绝的问题。
- 组件通过后优先运行新增模型完整服务，再开展全矩阵；来源、制品、源码冻结与测试证据必须配套，旧制品不能混作新结果。最终691方法通过、2个既有依赖跳过；167项HTTP/151组生成对照，1984约束实例无新增A/B差异，原生错误单列。
- 已记录原生XGrammar Token缓存反例；保持原生默认缓存和核心，不把同缺陷的一致当成功生成。五模型与年内静态样本不代表全部算子、正式权重、MTP、多模态或性能已验收。本轮未commit，PAIRINGS仍指前轮已发布配对。

## 2026年11月20日泛化缺口修复

- 官方快照缺 generation_config.json 不等于原生不支持。只在缺文件时复用同版本 vLLM 有效模型配置与 generation 回退，保留 tokenizer/model/generation 各自角色，不能只读原始 text_config。已有文件来源保持旧解释，避免额外引入加载依赖。
- 可选文件的“原本不存在”也是源绑定的一部分；构建后新增未绑定文件、删除或修改已绑定文件均须拒绝。绑定在对象装配时检查，不增加逐请求全量 TI 扫描。
- 原生聊天结果可为 list 或 Mapping/BatchEncoding。共享 ID 边界按协议提取 input_ids，比逐模型分支或假定 return_dict=False 始终有效更易扩展；保留 tokenize=True 的特殊 token 权限。批次/tensor 须有显式合同，不能静默压平。
- 本轮710方法无失败、2个既有依赖跳过；九模型加两项auto共299项HTTP、269组生成对照、36个服务生命周期。628约束实例中595通过、33原生错误单列。旧便捷入口5个DeepSeek扩展参数仍拒绝，统一NativeSession用官方原样来源通过41例。不能把已知限制写成全面支持。
- 差分lint和HEAD比较，不批量重排历史代码。全量测试冻结后仅整理两个测试工具，再复跑12个Guidance方法和Kimi auto；生产代码未变。
- 部署清单由READY.startup_manifest指定，catalog文件名为startup-<摘要>.json；不能假定输出根目录存在startup.json。代码和证据包含此前五模型未提交增量，精确发布commit见PAIRINGS.json。

本轮已按授权发布为 `scheme31-model-generality-native-boundaries`：prototype功能commit `0b9d7ae538b2c88a287c19ddc9b55bac442d5b1e`，vLLM沿用 `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1`；两个远端功能ref已回读核对。本次文档提交仅记录配对，不改变运行代码。前文五模型待审状态属于历史记录。

## 2026年12月1日网关打样回退，转向边云明文入口

- 用户评估：集中式新增网关层架构改动量过大，当前不需要集中式裸curl，优先边云curl与bench。31c1dda（可信OpenAI网关 gateway.py+14项封闭测试，+750行，vLLM/后端零改动）已从dev/vllm-obf-scheme3.1回退并force-push，PR#1恢复8提交（head=1fd7d6d）；代码保留在本地及myfork分支 `feat/scheme31-trusted-chat-gateway`，后续可恢复。
- 网关恢复要点备忘：TrustedInferenceClient常驻+OpenAI协议外壳（/v1/chat/completions非流式+SSE、/health），--host/--port/--backend-url可配，边云可直接--backend-url指向云端复用；已知待办：后端连接复用（当前逐请求新建TCP，跨WAN+TLS多2-3RTT）、突发并发尾延迟实测。
- 新方向：边为可信端，明文curl（prompt+schema）终止于边侧，边完成模板渲染、π混淆与schema改写后上云，云侧仍无明文。LWD线已有edge/cloud骨架（lwd_config role、LwdGateway、b4dff24边进程内改写明文约束），优先在该骨架上打通边侧明文chat入口，不新增独立网关进程。

## 2026年12月1日边侧明文chat入口 待检查未提交

- 按上一节方向完成实现：新增scheme31_edge_chat（环境三元组门控、TrustedFrontend进程级缓存与预建、chat渲染→信封、明文stop→carrier、输出carrier→明文还原），vllm_renderer/vllm_tokenizer各一处薄接线（render_messages与init_incremental_detokenizer先走edge入口，非边部署保持原行为）；vLLM/ascend零改动。本地20项封闭测试、ruff通过；设计见EDGE_PLAINTEXT_CHAT_DESIGN.md，部署入口为部署指南第12节。
- 关键机制：仅设BINDING（集中式/云侧）或仅设SOURCE_DIR（测试运行器）不是边；导出TRUSTED_ROOT即声明边意图，残缺三元组启动即报错。边渲染经make_async挪出事件循环。输出还原挂在detokenizer钩子，明文在进入vLLM parser之前恢复，reasoning/tool解析原生工作。stage 1不支持auto tool choice文法；logprobs以carrier拼写返回不拦截。
- rig待验：curl场景S1–S5、信封路径与明文路径生成ID逐一致、全量套件回归、边云bench对照原生。未commit，PAIRINGS仍指scheme31-model-generality-native-boundaries。
