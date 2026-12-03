# 方案3.1 T05集中式适配增补设计

本轮在已配对的134字节策略Demo上增加thinking、工具调用、文本stop和原生投机路径适配，保留Token ID和原生采样逻辑。实现继续位于`demo/scheme3.1`及配对的`demo/scheme3.1-structured-output`；当前修改等待用户检查，不生成新的commit或远端配对记录。实际验证结论以`T05_RESULTS.json`和本轮Word报告为准。

## 六项需求的处理方式

| 需求 | 接入方式 | 必须保留的边界 |
|---|---|---|
| MTP投机 | 显式启用原生speculative structured-output路径，沿用原生逐候选位置位图、接受、拒绝与回滚 | 本地投机路径及ngram模型执行不能替代正式Qwen MTP和910B3验证 |
| thinking与正文约束切换 | 用绑定的6个控制ID构造Qwen reasoner的最小控制词表视图 | thinking是否应用schema由原生reasoner和enable_in_reasoning共同决定 |
| tools与tool_choice | 可信侧调用原生Qwen工具请求调整，取得最终有效约束，再走A/B准入 | 原生auto且工具未要求strict时可没有结构化约束；不能额外宣称参数已强制校验 |
| content内特殊标记 | 保留可信tokenizer的added-token识别和原ID | `<\|im_start\|>`与不带尖括号的`\|im_start\|`不同；不把所有特殊ID都豁免于grammar |
| max_tokens等于50 | 原值传递给原生scheduler，按新生成ID计数 | 到达长度上限可以结束在合法但未完成的JSON前缀；不能要求所有请求都输出完整JSON |
| stop_sequences | 仅在可信接入作为stop别名，混淆后传递原生stop | 云侧仍只接受混淆carrier列表；原生stop字符串匹配、缓冲、ID裁剪由原生detokenizer执行 |

## 集中式数据流程

可信接入接收原始messages、tools、schema和stop。它先用原生ChatCompletionRequest及Qwen parser完成tool_choice、strict和格式优先级处理，再用原始聊天模板生成prompt。原始prompt经预处理和字节映射进入混淆tokenizer；有效约束经前端改写，原生A与混淆B完成产物对应检查。检查通过后，云侧完成服务接收混淆prompt envelope、已准入约束、数值采样参数和混淆stop，沿用原生编译C、Matcher、scheduler、采样器及OutputProcessor。

云侧输出经过专用输出视图产生carrier。可信客户端先还原原始Unicode文本，再调用请求独享的原生parser获得content、reasoning与tool_calls。普通`generate`路径仍返回文本；新Python `client.chat`和CLI `--request-file`是可信接入功能，没有新增云侧原文`/v1/chat/completions`接口。工具调用只解析为返回结果，不执行外部工具。

## 新部署固定XML分隔符

本轮新建制品固定`<`和`>`，其余可动组保留原`jf_casefold_cjk134`策略。因此可动字节集合由134收窄到132，策略名称及其合法性条件不变；新制品具有新的profile_id，重新构建混淆词表、TokenizerInfo和缓存，不热改旧制品。

原因是XGrammar的qwen_xml语义前端会自行产生`<parameter=...>`及闭合标签，部分分隔符没有对应的可改写schema字段。若交换尖括号，仅改写显式标签不能保证内部生成的标签字节同步变化。固定该二元组后，原生隐式分隔符与混淆输出一致；名称、参数值及允许改写的文本仍按同一映射处理。132是134的子群，原UTF-8、ASCII大小写和JSON格式规则闭合条件继续成立。thinking适配依赖控制ID，单独使用thinking不要求固定尖括号。

## thinking状态切换

可信构建阶段从已验证原词表取得think开始、think结束、tool开始、tool结束、turn开始和turn结束6个ID。导出文件只携带角色名、ID、混淆字节及profile和制品绑定。云侧`MixedQwenReasoningParser`继承原生`ParserEngineReasoningAdapter`，只向Qwen gate提供6个标记到ID的控制视图；普通tokenizer的get_vocab、encode和decode不被替换。

| 原生配置 | thinking内容 | 正文内容 |
|---|---|---|
| 配置匹配的reasoner且enable_in_reasoning为false | 不应用正文schema | 应用正文schema |
| 配置匹配的reasoner且enable_in_reasoning为true | 应用正文schema | 应用正文schema |
| 未配置reasoner | 从第一个新生成token应用schema，不能区分thinking区间 | 同样应用schema |

在已配置reasoner且enable_in_reasoning为false时，显式think结束ID只负责区间转换，不作为正文内容交给正文grammar；原生Qwen将tool开始ID视为隐式thinking结束时，该ID同时属于工具正文，必须进入grammar。若只重写is_reasoning_end而不保留原生adapter类型，Manager可能丢失这个差别，使第一个工具标记被遗漏或重复接受。请求中的template kwargs必须与同请求reasoner一致；各请求保留独立状态，不能跨请求复用Matcher或parser状态。

原生服务启动还有独立的ReasoningConfig.initialize_token_ids入口，会读取reasoner的开始和结束字符串，再调用tokenizer.encode。直接返回原标记会被混淆facade的envelope输入契约拒绝。插件因此为这两个启动属性返回仅含一个已绑定added ID的合法envelope；它仍由正常envelope解析得到相同原ID。Qwen内部控制视图与原生标记判断保持不变，普通字符串encode没有被开放。单独的Manager测试不足以覆盖此入口，必须加入真实配置初始化和服务启动回归。

## 工具请求的有效约束

`adjust_tool_request`在可信侧使用原始tokenizer构造原生parser，调用其adjust_request。工具选择none、required、指定函数和auto，以及parallel_tool_calls、strict等级、response_format/structured_outputs的优先级，均先遵循固定版本的原生行为。只对调整后唯一有效的约束执行混淆与准入，禁止云侧再用原始tools生成另一份约束。

例如，required加参数级strict会得到要求输出工具标签和合法参数的结构约束；auto且未要求strict则可能没有结构约束，模型仍可输出普通正文。二者不能统一宣称工具参数都被grammar限制。工具名称的声明、选择引用及相关标签必须使用相同映射；参数JSON Schema走现有语义前端。恢复后的流式/非流式文本再进入原生Qwen解析器，因此返回tool_calls的名称和参数使用原始语义。

## 原生文本输出与stop适配

此前Fuse输出路径将每个混淆字节立即变成一个PUA carrier字符。该路径保留字节，但与原生ByteLevel DecodeStream的Unicode输出时机不同。例如真实Qwen ID1624代表字节`20 c3`，即空格后跟未完成的UTF-8首字节。原生DecodeStream暂不输出这两个字节，等待后续token；直接对carrier搜索空格会提前触发stop，并改变停止时的ID数量。长度50也可能截在半个Unicode字符；旧可信decoder的最终flush会补替换字符，而原生HTTP输出不会补。

本轮保留输入与grammar的字节映射π，额外构造只用于输出的双射σ。可信侧只导出π作用于UTF-8替换字符三个字节EF BF BD后的像。云侧按组内交换构造σ，使σπ分别固定EF、BF和BD；所有交换仍留在同一UTF-8合法性组。σ的逆仅用于撤销这层输出坐标变换，不能还原完整π。

| 字节或文本表示 | 所在位置 | 用途 |
|---|---|---|
| 原始字节b及原始Unicode | 可信接入和还原端 | 原模板、原schema、原stop和原生输出解析 |
| π字节及其PUA carrier | 混淆输入、grammar TI、传输 | 保留同一Token ID的原方案混淆语义 |
| σπ字节及对应Unicode | 云侧专用输出视图内部 | 复用原生Unicode解码、stop及字符计数；输出后撤销σ |

专用WordLevel输出词表使用σπ字节的ByteLevel字母表示，配原生Rust ByteLevel decoder。记π′为σπ。由于π′保留UTF-8分段、合法性、字符边界和替换字符，原生逐步解码在此坐标下与原始解码对应，包括无效字节替换和末尾替换字符导致的延迟。此词表不参与输入分词或XGrammar的TokenizerInfo。

具体地，合法字符经π′得到一一对应的合法字符；无效序列的原生替换边界不变，且替换字符本身固定。因此原生解码前后的字符串前缀关系、字符个数及“末尾是否为替换字符”均保持，DecodeStream的延迟和前缀恢复条件相同。原生stop匹配的字符位置与token边界位置由此保持，使用同一原生裁剪算法可得到相同保留ID。本模型added标记的ByteLevel显示拼写等于其可见ASCII文本；若未来模型含不满足该条件的added标记，适配器会拒绝，需另行论证。

每个请求创建独立原生FastIncrementalDetokenizer。内部stop先由π carrier撤销carrier，再应用σ并严格解码成π′字符；原生实现按Unicode字符计算stop缓冲、min_tokens范围、最早完成匹配及多ID批次裁剪。输出可见文本再经σ逆变回π字节，并转换为PUA carrier。可信端按既有π逆还原。原生未输出的半字符不会被额外flush，因此长度截止、文本stop、流式输出时机和输出ID保留规则都沿用原生语义。

例如单个hello token遇stop为ll时，原生输出he但保留该token ID；不能把stop改为独立stop_token_ids，否则会删去整个token文本。多stop按原列表顺序保持同完成位置的优先级。文本stop可以结束在未完成的JSON前缀，这属于原生停止条件，不代表grammar校验错误。

## 配置和生命周期

`MIXED_TOKENIZER_TEXT_CONFIG`未配置时保留旧Fuse路径；启用时中间件要求已绑定的scheme31 registry，并检查policy、profile和artifact。每请求只接收混淆carrier形式的stop列表，同时校验prompt属于相同profile。输出适配器首次构建时还与实际MixedTokenizer的commitment绑定，缓存不可变输出词表；每请求新建DecodeStream。初始化后改变或删除配置路径要求重启。配置只有3个replacement image字节及绑定元数据，没有原词表或完整逆映射。

这3个像会公开对应的3条字节映射关系，属于本轮新增的小量部署元数据。方案仍是混淆而非加密，不承诺抵抗利用公开Token ID或其他知识还原文本。输出专用词表目前在首个启用请求时懒构建一次；首次成本及预热方式需在性能阶段单列，不能据此宣称300ms门槛改善。

`MIXED_TOKENIZER_REASONING_PROFILE`指定6个控制ID配置；启动参数选择`scheme31_qwen3`插件。`MIXED_TOKENIZER_ALLOW_SPECULATIVE`默认0，仅明确设1才允许K大于0；非法值及非法K直接拒绝。开启投机不会改变schema、TokenizerInfo、产物证书或编译缓存key。新部署脚本一次导出与同一profile绑定的文本、reasoner和registry配置。

## 投机一致性的条件

投机接受过程由原生实现逐位置生成位图、校验草稿、拒绝采样并提交实际接受ID。只要A/B当前状态的全ID mask一致，双方对相同候选前缀就有相同合法ID集合；相同已提交ID使Matcher状态同步。临时草稿接受之后必须回滚，不能把拒绝的草稿当成正式输出推进Matcher。max_tokens、EOS和stop截断后，只有实际保留的ID进入后续状态。

vLLM仍向Matcher传递原生rollback参数，但XGrammar0.2.8已弃用max_rollback_tokens的硬上限含义；本轮不将K描述为后端可回滚深度的安全限额。K仍决定原生候选调度及逐位置位图数量。

这一归纳结论需要起点状态和所有访问前缀的mask对应。当前新产物证据是规范化执行数据对应，不是任意schema、任意缓存历史、任意token前缀的完整运行时定理。默认仍沿用用户确认的ingress_only边界：入口检查A/B，C使用同编译程序、TI、schema与配置，默认不独立比较B/C；debug开关保留诊断。原生Token/ExcludeToken跨规则热缓存缺陷仍需单列，同一程序和配置不代表独立缓存历史相同。

## 模块修改和一致性目的

| 模块或接口 | 本轮修改 | 不修改的具体风险 |
|---|---|---|
| scheme31_speculative与runtime | 校验K和显式启动开关，允许原生投机路径 | 旧实现直接拒绝K大于0，无法进入原生候选位图路径 |
| scheme31_reasoning | 导出6个绑定ID，保留原生Qwen adapter控制转换 | 混淆完整词表查不到原标记，或错误处理隐式tool开始ID |
| scheme31_tools与requests | 原生工具请求调整，可信stop别名，混淆最终有效约束 | 原tools与云侧实际约束不对应，或未strict的auto被错误宣称有参数约束 |
| frontend与client | 原生工具聊天模板、可信请求文件、输出还原后解析 | 模板控制ID改变，或在混淆文本上直接解析原始标签失败 |
| scheme31_extended_grammar | 补齐原生工具结构标签的受支持节点及语义字段 | 只替换显式begin/end而遗漏隐式语法字节 |
| scheme31_detokenizer | 输出专用σ坐标层，调用原生FastIncrementalDetokenizer | ID1624空格stop提前触发，长度截断半字符被额外替换 |
| service_guard | 启动绑定及混淆stop列表校验 | 原文stop误入混淆输出链路，或不同profile配置混用 |
| MixedVllmTokenizer | 独立输出视图缓存和可选工厂接口 | 若直接改公共词表，会破坏输入BPE与grammar的同ID字节关系 |
| vLLM detokenizer工厂 | 先调用可选tokenizer输出hook，无hook走原路径 | mixed facade只能走旧Fuse，无法复用原生Unicode stop时序 |
| prepare_scheme31_demo与T05构建脚本 | 新建固定尖括号的132子群制品并导出小配置 | 在已有制品中热改π会使TI、缓存和证书失配 |

本轮vLLM仅在detokenizer工厂新增8行可选hook，XGrammar核心修改为0行。vLLM既有backend_xgrammar及CPU补丁属于历史T03增量，不计作本轮新增。采样器、scheduler、Matcher以及模型forward均不因本轮新增适配而改写；输出hook不改变普通原生tokenizer路径。旧数据、旧profile和既有证据保留，不将未测试的实际MTP、多模态或其他模型能力标记为已通过。

## 后续优先验证范围

优先在目标Qwen27B、云侧910B3四卡和既定请求配置上验证真实MTP，包括异步调度、候选接受率、thinking区间切换、工具约束及长度/stop混合终止。第二优先级是完整多模态模板、processor与特殊ID路径，和其他模型reasoning/tool parser；编码器与逐token约束没有原理冲突，但当前文本接入主动拒绝图像、视频、音频和预计算embedding。第三优先级是尚未覆盖的原生工具结构节点、logprobs文本、echo、多候选输出和各类parser流式边界。

本轮功能证据不构成新增编译时延300ms、平均TTFT小于3秒或分布式吞吐劣化小于5%的性能验收。边云拆分、目标硬件性能及正式MTP仍分别评估。
