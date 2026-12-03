# 方案3.1 T05c 统一启动回归测试规格

本规格验证可信准备、人工迁移、云侧原生启动以及普通请求分流。只校验影响制品的配置，不要求完整服务配置逐项相同。源码继续位于方案3.1配对分支，不修改 XGrammar 核心。测试结果以最终冻结版本的结果报告为准；本文件规定验收条件，不提前填写通过数量。

## 1. 分层和共同条件

| 层级 | 要回答的问题 | 不能据此宣称 |
|---|---|---|
| 小词表单元测试 | 制品选取、绑定、复用、拒绝与缓存逻辑是否正确 | 实际模型 forward 或完整模型覆盖 |
| 真实原生配置测试 | 原生 CLI、EngineArgs 和最终 VllmConfig 是否与导出配置对应 | 模型已经启动并生成 token |
| 实际服务回归 | native/mixed 是否使用同一模型和输入 ID，普通或约束输出是否一致 | 目标 910B3、正式模型和真实 MTP 已验证 |

固定原生版本、两仓库分支/HEAD和未提交 diff；记录使用的 tokenizer、模型配置、制品、映射 fixture 与参与测试的代码摘要。新的实际配置矩阵不得混入早期缺少 `present` 字段等中间格式制品。普通请求与约束请求分别计数，有限序列测试不得升级为所有前缀证明。

## 2. 启用和原生回退矩阵

| 编号 | 输入 | 必须断言 |
|---|---|---|
| ST01 | 未配置开关，仅默认 backend=auto | 不加载独立混淆包；原生 tokenizer_mode、路径和行为保留 |
| ST02 | 显式关闭，无相关配置 | 同 ST01，不要求混淆制品 |
| ST03 | 显式开启，完整匹配 bundle | 加载混淆 tokenizer、配置绑定成功 |
| ST04 | 关闭或未设置，但显式 XGrammar/约束选项 | 产生告警并强制启用；不允许原生 tokenizer 回退 |
| ST05 | 关闭或未设置，但 CLI reasoner、structured reasoner、ReasoningConfig 控制字符串、工具配置或制品路径存在 | 每种配置路径均能触发强制启用 |
| ST06 | 强制或显式启用，缺制品或错误路径 | 在启动阶段失败，不等待首请求才发现 |
| ST07 | 已启用且显式非 XGrammar 后端 | 明确拒绝未适配后端 |
| ST08 | 工具约束 + backend=auto | 两侧实际配置均固定为 XGrammar，配置对照通过 |

对照原生路径使用可信准备标志或隔离的原生参考构造时，报告必须注明该标志只用于内部可信解析，不是公开的生产 CLI 绕过开关。不得为了让参考进程启动而删除生产强制规则。

## 3. 可信准备与制品复用

1. 普通配置生成 tokenizer 和输出文本配置；将 GrammarCompiler、registrar、reasoner/MM 导出函数设置为禁止调用，确认普通准备成功且没有文法计算。
2. 约束配置只生成空 admission store 和固定配置，不提前编译 schema；编译线程与缓存设置保留已有配置，实际 whitespace 选项来自最终生效配置。
3. 原 tokenizer 文件摘要不匹配时，在导出前拒绝。tokenizer 部署目录内另放一个原始备份，验证复制白名单不会带出该文件。
4. 同一身份与实际配置重复准备，复用不可变文件，mtime 不变，不重新生成私有映射或控制制品。仅变更端口或本地模型路径不应改变语义快照。
5. 改变词表宽度、profile、MM 产物依赖、reasoner 默认 context 参数或实际编译制品选项时，旧配置清单不得被误复用。默认 catalog 自动创建新清单；低层单 bundle helper 拒绝把不同制品依赖写入同一固定输出目录。普通文本改变 dtype/max_model_len、调度或资源参数仍应复用；MM dtype/max_model_len 影响 dummy，必须更新对应 MM 制品。
6. 不可变文件被修改、摘要缺失、引用逃逸出 bundle、缺失组件时拒绝；不能通过删除 `files_sha256` 条目绕过文件校验。
7. 任何可选导出失败后，不存在可用的完整 startup manifest；已存在的正确部署不得被覆盖。

同模型 catalog 还必须验证：不同配置清单各自保留；相同 tokenizer/text/dummy 对象按内容摘要只存一份；变更 profile 或模型配置不能误命中旧配置；已有 admission DB 中的在线记录不被新配置的空 DB 覆盖；多进程并发构建不会生成半文件或重复互相覆盖的清单。对相同配置的完整复用，禁止重新调用 reasoner 或 MM 导出函数。

最小依赖专门覆盖：普通服务不同 scheduler、dtype、maxlen 等运行参数复用同一制品；普通配置计算身份时不导入 XGrammar；约束组件记录实际 recursion、序列化版本及原生编译小配置；单独改变 enable_in_reasoning 或已启用 grammar 后的工具模式不重造基础制品；MTP/K 等运行选择不进入基础字节制品 key。

MM manifest v3 必须验证 cache_gb、cache_type、shm 容量、tensor IPC、encoder 放置与 skip profiling 变化仍可加载同一 dummy；完整 image/video limits、processor size/media kwargs、启用 pruning 或 hash 算法变化不能误用旧 dummy。pruning 未启用时改变方法名不产生不同身份。actual dtype 改变必须更新 MM 制品。legacy v2 仍按原 full-MM hash 校验；同一测试应验证旧 v2 匹配时可读、资源变化时仍按其旧合同拒绝，不能把 v3 解释套在 v2 上。

模型目录身份、tokenizer、profile 和相关解释版本一致是复用条件。测试不能仅用“CLI 文本相同”代替这些条件。所用组件的解释源码改变必须使身份变化；scheduler/模型 forward 等无关源码修改不应使普通 tokenizer 制品失效。任意自定义插件的支持边界另行记录，不新增全服务配置快照作为替代。

## 4. 人工迁移和启动绑定

把完整模型 catalog 目录复制到一个不同绝对路径，原可信路径不可访问。云侧指定准备程序返回的具体配置清单，通过原生服务参数加载，验证 tokenizer、reasoner context、admission DB、text 配置和 MM manifest 都指向新目录。不能只复制清单而漏掉共享对象。

分别覆盖原生 API 参数复制、程序化 EngineArgs 和多进程 worker 可见性。插件注册必须发生在 tokenizer/reasoner 初始化前；不能要求人工再补多个环境变量。制品依赖校验需使用原生最终值，不能仅比较用户传入的字符串或 JSON；同时断言不把无关运行参数也加入比较。

真实配置矩阵至少包含：普通文本、XGrammar、CLI qwen3 reasoner、仅 structured_outputs_config reasoner、仅 ReasoningConfig start/end、自动工具配置、MM 图像/视频及预计算 embedding 选项。记录每项是否只构造 VllmConfig，是否还实际启动模型。

制品错配负例包括 MM max_model_len/dtype/item limit/processor 选项、默认 reasoner 模式、错误词表或 profile；普通服务的 maxlen/dtype 变化作为复用正例。调度窗口不进入制品身份，但已导出 dummy 放不进真实 profiling 窗口时仍要由局部检查拒绝，不能截断张量。平台默认值变化仅在影响制品时要求统一；不测试“自动猜测并修复差异”。

## 5. ReasoningConfig 与 request-level context

`reasoning-ids.json` 必须保留原生配置对象是否存在、enabled 状态以及 start/end/natural_end 三组 ID。至少测试：

- CLI reasoner 原生创建并初始化 ReasoningConfig，混淆侧三组 ID 完全一致。
- 只配置 structural reasoner 时，原生没有 ReasoningConfig，混淆侧也不新增；默认 context 仍可用于文法区间识别。
- 显式 start/end 字符串但没有 parser，导出 ID 后能初始化原生控制；不制造不需要的 context。
- 部分配置使原生 enabled=false 时保持该状态，不强行启用 budget 控制。
- 输出制品不含原始 start/end 字符串，越界、未分配或错误绑定的 ID 拒绝。

每请求 publisher 继续执行既有并发合并和 LRU 测试：同模式首次只构建一次；新模式按需构建；错误模式不缓存；profile/tokenizer 变化拒绝。默认启动 context 和请求 context 不得互相覆盖。

跨目录模拟人工安装：在可信目录发布新 context，安装前云侧按 context_id 查找失败；复制到对应云侧目录后读取成功，控制判定与原生一致。本项是 Python/引擎接口，不计为 HTTP 动态 context 上传。不同机器上的 DB 或控制查询同样要求安装先于请求，本轮不验证未实现的自动网络同步。

## 6. 普通请求零文法路径

启用混淆且请求没有有效 structured_outputs 时，必须验证：可信端发送混淆 envelope；云侧 `MixedVllmTokenizer.encode` 实际执行分词；所得 prompt ID 与原生一致；输出 ID 和可信还原文本与参考一致。

在没有 grammar bundle 的服务和同时具备 grammar 能力的服务上分别执行普通请求，断言该请求没有 schema 改写、A/B 编译/产物验收、GrammarCompiler/Matcher 创建或约束编译。普通带文字 stop 请求可以运行已有 detokenizer/stop 适配，不能误记为文法调用。

普通专用混淆服务收到约束请求应返回明确拒绝，不能偷偷使用 native auto 解释混淆 schema。完全未启用混淆的服务收到普通文本则走原生 tokenizer，不读取混淆制品或要求 envelope。

## 7. 约束、工具与多模态回归

已配置约束的服务接受在线 A/B 验证通过的混淆 schema；未验收或实际不一致的 schema 仍拒绝。默认不重新增加 B/C 展开验证。沿用 T05/T05b 的 max_tokens、stop、thinking 区间、特殊 ID 和工具结构节点回归，不因自动启动重新扩大已支持范围。

多模态验证分开记录配置绑定、原生 processor dummy、真实输入处理、encoder 前向和 embedding 旁路。云侧自动绑定 MM 工厂后不得重新执行原媒体 processor。对原生本身失败的配置，记录原生失败，不把双方失败计为混淆功能成功。

## 8. 结果报告要求

最终只汇总冻结源码上的完整有效运行；早期失败和修复分别保留，不把多个局部重跑累加成测试总数。列出：新增单元测试、原生配置矩阵、人工迁移检查、实际 HTTP/引擎推理、旧回归、静态检查与未验证项。

本阶段必须明确仍未验证的真实 MTP、正式模型、目标 910B3、音频实际 forward、不同模型 parser/processor、跨机器网络同步及部署性能。制品自动加载成功、注册名覆盖、合成词表通过都不能替代这些验证。
