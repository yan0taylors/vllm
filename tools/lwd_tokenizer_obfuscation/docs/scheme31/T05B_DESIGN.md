# 方案3.1 T05b 多模态和原生推理控制通用接口设计

本增量把模型选择交回vLLM原生renderer、processor和parser registry，减少此前Qwen专用接入逻辑。云侧只保留会影响输入ID、文法区间、采样或停止的必要适配；原始消息、工具定义、模板、媒体预处理及输出解析位于可信侧。注册类可以接入、局部方法对照通过和真实模型执行通过是三个不同结论，最终证据见本轮结果摘要，不以名称覆盖率替代模型验证。

本轮继续使用demo/scheme3.1及配对的demo/scheme3.1-structured-output分支，当前修改等待检查，未commit或push。本文是T05增补，保留原T05设计与评审报告。第三优先级的logprobs、echo、多候选、beam及额外结构节点仅完成设计分析，没有开放其新能力。

## 统一边界

数值Token ID保持原值。涉及文字的操作须分清作用：若改变prompt ID、文法mask、最终保留的生成ID或stop位置，云侧必须与原生行为对应；如果只形成返回文字和字段，可以在可信端还原后运行原生处理。

例如skip_special_tokens隐藏文本时不会删除生成ID，但隐藏后的文本参与文字stop时会改变实际停止位置，因此继续使用T05原生增量解码适配。请求include_reasoning=false也不只是隐藏返回：原生ChatCompletionRequest.resolve_reasoning_ended直接返回True，使正文约束从首生成ID生效；可信接入保留这一结果。工具响应的finish_reason重命名则发生在返回层，不能当作提前abort指令。

## 整体数据流程

| 阶段 | 可信侧 | 云侧 |
|---|---|---|
| 离线部署 | 生成混淆tokenizer；导出原生reasoner所需控制配置；为多模态导出原生预算和dummy输入；必要时导出文本gate字节码 | 加载混淆tokenizer、绑定配置和原生处理输入适配器；不加载原prompt或完整逆映射 |
| 请求处理 | 原生OnlineRenderer执行工具请求调整、聊天模板及媒体processor；生成最终EngineInput；对最终有效schema做A/B准入 | 验证输入制品身份和资源界限，接收最终ID、张量及布局；不重复媒体processor |
| Prefill与Decode | 保留原始请求供返回语义使用 | 原生encoder、输入embedding合并、模型forward、scheduler及sampler；Matcher保持既有混淆约束；reasoner控制文法区间 |
| 返回 | 原始tokenizer或T05还原器恢复可见文本，再执行原生输出parser | 返回ID、必要的终止信息及混淆输出；纯展示处理不新增云侧明文依赖 |

无媒体的旧文本envelope和混淆BPE入口继续保留。新增处理输入入口允许可信原生processor输出最终普通ID和特殊ID，不能描述为“云侧对这条输入再次用混淆BPE分词”。这两条入口在最终模型输入ID处汇合。

## 原生模型请求接入

TrustedNativeSession.prepare_chat使用原生ChatCompletionRequest与OnlineRenderer.render_chat，并关闭跨实例媒体缓存引用。工具parser和reasoner由原生配置选择，模板参数按原生effective_chat_template_kwargs合并；不在独立模块内按模型名称选择六个Qwen标记。

处理后的decoder prompt ID用于原生resolve_reasoning_ended。若存在reasoner，可信回调发布不可变控制context，云侧只获得context_id。输出长度通过原生get_max_tokens结合模型上下文、请求上限和generation配置计算；不沿用旧demo固定50的fallback，以免意外提前结束本应继续的生成。

最终SamplingParams中的唯一有效structured_outputs才进入ConstraintRegistrar。原tools、原response_format和已调整的schema不能分别在云侧再编译一份。文字stop只有启用绑定输出适配器时才允许，并转为混淆carrier；不需要文字停止时，返回文字可完全留给可信消费者。

原生54个工具parser名称的路由能力与structural-tag节点覆盖是两维。原生parser可能生成当前前端尚不支持的节点或XML风格；该请求仍须安全拒绝，不能因parser构造成功便放开整个约束。native Session本轮明确拒绝n不等于1、beam、echo、logprobs及未经适配的bad_words和自由extra参数。

## 多模态处理输入

ProcessedInputBinding绑定profile、混淆制品、模型配置、processor摘要、词表大小、最大输入长度和载荷上限。ProcessedInputCodec使用固定版本的vLLM Msgpack多buffer张量格式，仅接收已知字段和类型，拒绝pickle扩展、任意类工厂、原文字段、损坏buffer及缺失缓存项。

处理输入支持token、multimodal和enc_dec结构。encoder与decoder结构分别保留；单体输入内的prompt或encoder_prompt原文由可信导出器删除，云侧导入器拒绝。主prompt为embeds的独立入口不在当前合同内；多模态字段中的预计算embedding可作为已有MM字段传递，必须与实际encoder运行分开记录。

导入前后必须保持最终prompt ID、张量元素和dtype、批处理字段策略、placeholder offset/length/is_embed、项目顺序及cache身份。原生InputProcessor已接受带type的EngineInput，因此直接进入LLMEngine或AsyncLLM，不再进行第二次占位展开。若重复processor，一张图片对应的占位ID和位置可能被再次扩展，破坏embedding合并；直接消费相同处理结果避免这一变化。

图像、视频张量仍是云侧模型执行所需的媒体内容；文本字节置换不会为这些张量提供内容隐藏。本轮多模态适配验证传输和推理语义一致，不新增媒体隐私保证。

模态名称由原生processor能力决定，传输层不硬编码图像、视频、音频白名单。结构通用不代表任一模型均支持所有模态；未运行对应音频模型时，不得把音频字段往返称为真实音频推理通过。

## 云侧预算和启动profiling

原生多模态预算依赖processor提供支持模态、数量上限、每项最大token数及dummy输入。可信侧export_processor_manifest调用真实原生processor，导出每模态单项最大dummy；存在多模态共同warm-up时，另导出原生一次生成的组合dummy，不能拼凑单项张量猜测位置。

云侧通过MIXED_TOKENIZER_MM_MANIFEST加载预算和dummy。原生registry的统一工厂选择处使用可选tokenizer hook；没有hook的原生流程保持原状。适配器保留原生encoder profiling和encoder执行，但禁止在线get_hf_processor/apply原媒体预处理。

模型上下文上限、MM选项或processor配置变化需重新导出manifest。请求未经导出的dummy组合、单项数量或更小profiling窗口容不下完整placeholder时拒绝，不能任意截断张量或制造替代dummy。离线dummy验证用于预算和初始化，不能替代真实用户媒体的运行验证。

## 模型内部控制字符串查询

有些模型worker在encoder筛选视频帧后会重新生成时间戳或分隔符ID。虽然原媒体processor已经在可信端运行，这一步仍影响输入embedding，必须适配。仅传递最终处理包不能自动覆盖所有worker内部tokenizer调用。

scheme31_control_queries由可信侧显式导出已知协议encode或token_to_id查询。键包含方法、公开协议文本及add_special_tokens选项的摘要，结果保留原数值ID；云侧facade只重放完全相同的已登记查询。未知文本没有明文tokenizer或逆映射fallback。get_vocab的普通枚举仍是混淆词表，有限协议查找是独立通道。

配置绑定profile和artifact，可原子追加新查询；已有查询不能改变ID，已加载查询不能被删除。同一配置最多4096条，单条文本和ID长度有界。集中式demo通过受控共享文件安装；未来边云拆分必须先安装该请求需要的控制制品，再提交处理输入。摘要不具备加密作用，不能承诺抵抗对公开时间戳或分隔符的猜测。

## 原生reasoner分类

固定registry的38个名称分为36个ID控制入口和2个文本gate。分类范围是固定源码注册名，不是38个模型权重或部署环境。输出解析仍使用可信端原生parser；云侧仅处理影响文法起点和区间的控制。

| 路径 | 可信导出 | 云侧处理 | 主要限制 |
|---|---|---|---|
| 36个ID控制名称 | 原生构造及控制方法实际查询的词项、encode/convert结果和必要元数据 | 重放有限查询，初始化相同原生类，保留ParserEngineReasoningAdapter类型与控制算法 | 未登记查询拒绝；保留原生某些模式限制；合成控制词表测试不代表各模型tokenizer实测 |
| MuseGlimmer | 三个转译后regex、映射后的assistant/function/invoke/self/user协议串 | 使用μ坐标文本，沿用原生回合与工具区间判断顺序 | 当前ByteLevel解码合同；不在云侧实现返回文本解析 |
| HF 模板 | 原生模板最终字段的regex字节码、literal与控制元数据、原结束ID | 重建原生ResponseTemplate，复用原生reasoning gate | 不支持所有原生合法regex配置；内容解析仅作gate投影，不能用于返回对象 |

ID路径记录构造和实际控制查询，不导出完整原词表。HYv4需要词表迭代时，只保留原词表顺序中的尖括号结构标记，供原生后缀筛选；GLM模板判定仅导出被查询的contains布尔结果。多ID控制字符串由可信端验证envelope编码与原始encode完全相同。启动start/end属性返回这些已绑定envelope，普通原文encode不被开放。

控制context按摘要存入不可变目录，绑定profile、词表制品、原生源码和配置。启动默认context与每请求context_id使用同一机制；每请求创建独立原生reasoner实例。native ID context保持原256KiB上限，文本字节码context有独立16MiB上限，不能因为文本扩展而无限放宽普通配置。

TrustedNativeReasoningPublisher固定原tokenizer和部署绑定，按请求模式摘要复用context_id；默认32项LRU和锁合并相同模式的并发首次构建。配置发布完成后才向引擎返回引用，淘汰只导致后续重新构建同一不可变制品，不改已有文件。缓存计数不回显请求模式文本。

## 文本gate的字节到字符对应

T05输出视图已定义μ等于σπ：输入和grammar仍使用π，输出专用σ只修正UTF-8替换字符坐标。μ保持字符边界、字符个数和U+FFFD，云侧可用原生ByteLevel decoder得到对应Unicode；本轮复用同一不可变输出词表缓存，不额外引入原始词表。

ProtocolRegexCompiler仅在可信侧接受原π。它一次扫描完整Python字符串码点域，包括surrogatepass域，记录真正变化的码点。字面量直接映射；Property/Range用原集合减去迁出成员、加上映射迁入成员，避免每个pattern完整展开Unicode。集合操作、分组、量词、lookaround、backreference和递归控制结构保留，再走固定regex 2026.11.9原生优化和字节码生成。云侧只加载版本绑定JSON字节码，不接收原pattern、完整映射或pickle。

设Unicode字符双射为f。每个原谓词P的转译满足P′(f(c))等于P(c)；f保持字符序列长度和切片位置，因此串接、分支、重复、捕获跨度、lookaround和严格相等的backreference保持对应。递归组引用保留原组ID并绑定转译后的组体。普通word边界需改为映射后Word集合上的前后检查，不能继续使用原Word属性。

严格大小写敏感的字符等同性、捕获位置、分支顺序和重复计数在字符双射下保持。IGNORECASE涉及完整Unicode折叠，不能从134的ASCII同步大小写推导，故全局或scoped IGNORECASE均拒绝。LOCALE、WORD/UAX边界、grapheme、fuzzy、named lists及未知AST/flags也拒绝。V1默认FULLCASE但未开启IGNORECASE时不执行折叠，保留其原生语义。

初版曾省略原生firstset优化，发现带lookbehind的空/短输入partial结果不同；现已保留原生firstset步骤并加入回归。原生隐式VERSION0也不能人为变成显式VERSION0，否则合法inline VERSION1会冲突；现保留原生Info及重新解析流程，不修改regex全局编译器或缓存。

## 两类文本gate的最小适配

Muse按原生顺序截取最后assistant回合，删除闭合thinking，删除在下一个channel前结束的未闭合thinking，再寻找第一个非self/user的工具channel，最后检查function_calls或invoke。不能在整个历史或thinking中找到invoke就直接切换grammar。映射后的三个regex和协议串保持该顺序、跨度和切片操作。

HF先在可信端实例化原生ResponseTemplateReasoningParser，保留原生校验、隐式content、literal长度优先级、can_extend及结束ID计算。云侧重建相同控制字段，直接运行原生is_reasoning_end和is_reasoning_end_streaming。thinking.repeats、禁用thinking的模式和多ID结束标记保持原值，原生NUL边界探针在μ下固定。

HF只为gate把body解析投影为text，并去掉transform/join和输出默认值。理由是原生_reasoning_has_ended只看字段名、region_open、region_close或region_malformed及边界；close与malformed都会复位到相同implicit状态，watchlist不读已解析body值，gate不调用finalize。因此非法工具JSON可由malformed变成close但gate结论仍相同；返回对象绝不使用该投影，必须回到可信端原parser。

## 代码修改与反例

| 模块 | 增量功能 | 不修改的风险与对应理由 |
|---|---|---|
| scheme31_native_session | 原生renderer、请求优先级、reasoning_ended、长度计算与处理输入接入 | 手工模板或固定50会改变prompt或结束ID；复用原生处理得到同一输入与控制结果 |
| scheme31_multimodal | 绑定EngineInput的非pickle序列化与导入 | 只传文本ID会丢失媒体展开和位置；保留张量、布局、项目顺序及最终ID |
| scheme31_mm_processor | 原生预算、单项及组合dummy导出加载 | 云侧原processor会再读原控制文本；离线产物供预算，在线仅消费处理输入 |
| scheme31_control_queries与facade | 有限协议查找重放、原子追加 | 视频帧处理后重建时间戳ID仍会调用tokenizer；只准入已验证的精确查询 |
| scheme31_native_reasoning | 相同原生ID类与有限tokenizer依赖重放 | 六个固定Qwen标记不能覆盖其他类；构造查询和原生类型一起保留 |
| scheme31_protocol_regex | μ字符谓词转译和原生最终字节码 | 云侧用原Unicode属性匹配μ文本会改变判定；映射集合后保留谓词真值 |
| scheme31_text_reasoning | Muse顺序适配、HF原生gate重建 | 映射文本不能直接匹配原标记；协议配置转译并保留控制结构 |
| prepare_scheme31_native_reasoner | 模型选择的部署构建入口 | 只在测试代码手工构造实例无法指导部署；输出context目录、环境及启动参数 |
| vLLM multimodal registry | 可选processor工厂hook | 保留无hook原流程，使用hook时不在云侧重做媒体预处理 |

本轮vLLM registry增量为14行新增、3行删除；T05已有detokenizer工厂新增8行属于前一增量。既有backend_xgrammar和CPU改动属于历史T03。XGrammar核心未修改。最终源码与统计以冻结diff和结果摘要为准。

## 部署构建示例

在已激活方案3.1环境中运行可信构建器，使用新的输出目录：

```sh
python scripts/prepare_scheme31_native_reasoner.py \
  --demo /path/to/mixed-demo \
  --source-tokenizer /path/to/original-tokenizer \
  --reasoning-parser qwen3 \
  --output /path/to/new-control-config
```

构建器输出context_id、环境变量和完整server_args。云侧按输出配置MIXED_TOKENIZER_NATIVE_REASONING_CONFIG，并选择scheme31_native插件；文本gate另需绑定MIXED_TOKENIZER_TEXT_CONFIG。这里的python指方案3.1激活环境，不是系统Python。多模态额外配置MIXED_TOKENIZER_MM_MANIFEST；模型worker需要协议查询时配置MIXED_TOKENIZER_CONTROL_CONFIG。

处理输入接口是可信Python/引擎接入，不是开放匿名原始EngineInput或bytecode上传的HTTP接口。未来边云拆分需要设计制品和输入包的安装顺序、缓存与传输；本轮集中式验证不代替该设计。

## 一致性与验收边界

当原生处理后的ID、模态张量与布局、模型权重/配置一致时，encoder和输入embedding合并收到相同实参。ID控制类保留原算法；文本gate在已支持regex及ByteLevel条件下保持控制判定；既有约束和停止适配继续作用于同一ID序列。此链条的条件论证与有限实测都不升级为任意模型、任意schema、任意缓存历史和全部前缀的一般定理。

默认仍为ingress_only：可信入口检查A/B实际产物，云侧C依赖已确认的原生编译信任边界，B/C完整检查仅供debug。原生Token/ExcludeToken跨规则热缓存缺陷仍保留限制；相同程序与参数不保证不同实例拥有相同缓存历史。

最终报告应分别列出原生注册名分类、合成控制回放、真实Qwen词表文本gate、媒体processor、encoder或embedding旁路、模型forward、HTTP及目标硬件的实际证据。本轮不新增300ms、平均TTFT或吞吐门槛达标结论；真实MTP、异步模式、全部模型和未执行媒体模态仍独立待验。
