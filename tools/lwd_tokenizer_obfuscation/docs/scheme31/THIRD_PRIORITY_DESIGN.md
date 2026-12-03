# 方案3.1 第三优先级功能职责与增补设计

日期：2026-11-18。范围：工具结构节点、logprobs、echo、n/best_of/beam，以及工具与 thinking parser 的流式返回边界。本文件依据固定版本源码分析，未新增实现或运行这些特性的新测试。

## 1. 结论

**不需要把每一处 ID→文本转换都适配成云侧混淆转换。应按该转换是否参与采样、保留哪些生成 ID、停止或后续文法状态来划分。**

- 约束编译、thinking 区间切换、文字 stop 及其投机批次截尾需要在云侧保持原生行为。数值 ID 本身不做字节置换。
- logprobs 的文字、UTF-8 bytes、text_offset，echo 文本，以及工具/思考输出的返回格式，原则上可在可信边侧还原后执行原生处理。云侧传递 ID、数值和必要的终止/分片元数据即可。
- `skip_special_tokens` 本身只是不呈现特殊 token 文本，**不会从生成 ID 序列删除该 ID**；但它影响文字 stop 所见的文本，与 stop 组合后会改变实际停止位置。不能把整项简单归为“只影响展示”。
- `n` 的新增工作主要是多路状态与返回编排；beam 的候选排序使用 ID、数值 logprob 和 token 个数，不需要额外的字节映射算法。固定版本 beam 路径没有传递普通请求的全部约束与 stop 参数，须先限定原生有效组合。
- 固定 vLLM 主请求路径没有可执行的 `best_of` 选优实现。某个协议类接受同名字段，不代表其生效。
- 工具 parser 返回的 `finish_reason="tool_calls"`、`finalize_generation()`、过滤多余工具调用，均不能直接等同于停止模型。请求阶段生成 structural tag 的分支则会改变采样。

当前 T05 已经把原生工具请求处理放在可信接入端，把输出 parser 放在还原后的可信端；文字 stop 由云侧原生增量解码器负责。第三优先级扩展应沿用这一职责划分，不引入第二套明文云侧解析链路。

## 2. 核对范围与术语

源码基线：prototype HEAD `452468385408e03bf9d41fbfcb36e5c50b9e1021`、vLLM HEAD `a426579da9cefcded8e90794cbbd280bfdf95b47`，加当前待审 T05 与 T05b 改动；XGrammar 0.2.8。以下“当前已适配”指当前工作树，不意味着这些待审改动已 commit 或全部组合已实测。

为简化引用：

- `V/` = `worktrees/scheme31-vllm/vllm/`。
- `P/` = `worktrees/scheme31-prototype/src/mixed_tokenizer/`。
- `X/structural_tag.py` = 固定运行环境 `prototype/.venv/lib/python3.12/site-packages/xgrammar/structural_tag.py`。

必须区分三类结果：

1. **采样/验收 ID**：模型采样、文法 bitmap 和投机验收使用的数值序列。
2. **最终保留的生成 ID**：发生停止时，批次中 stop 之后的多余 ID 可能被原生逻辑截掉；这与文字显示过滤不同。
3. **呈现内容**：文本、工具对象、thinking 字段、logprobs 文本、响应中是否附带 ID。只隐藏某个字段不等于改变前两类结果。

“可以移到边侧”只表示不必在云侧复现原始文本解析；仍须保留原生终止元数据、顺序和必要的逐路状态，不能用边侧解析结果倒过来提前取消云侧请求，否则会改变原生计算行为。

## 3. 主分类矩阵

| 特性与子模式 | 原生函数、依赖 | 是否影响生成 ID/停止 | 当前状态 | 最小方案 |
|---|---|---|---|---|
| 工具请求转文法：required、named、strict auto、parallel=false | `V/parser/abstract_parser.py:486` 的 `adjust_request()`、`:496` `_apply_structural_tag()`；工具定义、tool_choice、strict、parallel 标志 | **是**。生成/替换 structured_outputs，约束下一 token；会影响 stop_after_first 等控制 | `P/scheme31_tools.py:10` 已在可信端调用原生请求处理，再对最终约束做 A/B 准入 | 继续复用原生请求优先级。新增结构节点时扩展语义前端与产物比较覆盖，不能只在返回层过滤 |
| 工具输出 parser：名称、参数、流式 delta | `V/parser/abstract_parser.py:849` `parse_delta()`、`:833` `parse()`；原始文本、生成 ID、prompt ID、请求局部状态 | 通常只影响返回对象/缓冲；不自行修改 sampler 或 abort EngineCore | `P/client.py:63` 在还原后调用原生 parser；当前只处理单 choice | 在边侧复用原生 parser，并保持每 choice 独立状态；不能将一次网络 chunk 当成完整工具对象 |
| 工具响应 finish_reason 重命名 | `V/.../chat_completion/serving.py:752`、`:1098`，依据 EngineCore finish_reason 和已解析 tool_calls | **不决定停止**。只是响应标签 | 当前可信 chat 客户端返回底层 completion finish_reason，不是完整 OpenAI chat 协议模拟 | 如要求 chat API 完全一致，在边侧复现流式/非流式的不同规则，不把 tool_calls 当 abort 指令 |
| `parallel_tool_calls=false` 返回过滤 | `V/entrypoints/serve/utils/tool_calls_utils.py:23`，截取首个工具对象/保留 index=0 | 只过滤返回工具对象，不删除生成 ID | 原生 parser 已复用；客户端尚非完整 serving 封装 | 边侧复现返回过滤；**请求阶段**的单工具 grammar 限制仍必须保留，不能用返回过滤替代 |
| thinking 起止控制与 grammar 生效区间 | 原生 StructuredOutputManager/reasoner 使用控制 ID；T05 `P/scheme31_reasoning.py:141` | **是**。决定哪些 ID 进入正文 grammar、何时应用 mask | 既有Qwen插件保留；T05b新增36个ID名称及2个受限文本gate接口，范围见T05B_DESIGN.md；完整thinking HTTP跨区间仍未验证 | 云侧保留按 ID 的区间控制；thinking/content 字段划分和隐藏在边侧执行。其他模型需先核对其控制机制 |
| 请求 `include_reasoning=false` | `V/entrypoints/openai/chat_completion/protocol.py:602` 的 `resolve_reasoning_ended()`直接返回True | **是**。原生请求阶段将reasoning标为已结束，使正文约束从首生成ID生效；不能只移返回隐藏 | TrustedNativeSession保留原生返回值，接口回归已通过；不代表全部模型实机验证 | 在可信请求处理时保留原生reasoning_ended结果并送云；不得仅删去返回reasoning字段 |
| 纯返回隐藏 reasoning 字段、parser 返回 None及metadata隐藏 | `V/parser/abstract_parser.py:989` 及 chat serving 流式隐藏分支 | 此处仅隐藏/缓冲返回；已生成的 ID 不会因此消失。与上行请求设置是不同操作 | 原生输出parser已有可信调用，但完整chat协议尚未封装 | 边侧复现content、reasoning、logprobs、ID字段的原生隐藏规则；不得因没有delta提前停止 |
| logprobs：采样 ID、top-k、rank、累计分数 | `V/v1/engine/logprobs.py:73`；`cumulative_logprob += logprobs[0]` | 数值统计；普通 logprobs 返回本身不依据字节改变 token 选择。beam 会使用数值分数选优 | guard 当前拒绝 logprobs | 云侧保留 ID→数值记录，边侧建立文字字段。top-k/指定 ID 的接口能力与资源开销仍需单独开放 |
| logprobs：decoded_token、bytes、text_offset | 同文件 `:259`、`:323`；completion serving `:654`；chat serving `:1242`、`:1269` | 只影响返回内容；Unicode 上下文修正不修改 token ID/logprob | 尚未开放 | 用原 tokenizer 和真实采样上下文在边侧复现；不要直接对单 token 的 carrier 字符串做文本长度计算 |
| bad_words | `V/sampling_params.py:802` `update_from_tokenizer()`；`V/v1/engine/input_processor.py:494`；`V/v1/sample/ops/bad_words.py:9` | **直接影响采样**。原生先为词语生成有/无前导空格的ID序列，再按历史后缀匹配把最后ID的logit置负无穷；投机路径逐位置应用 | 新入口明确拒绝 | 未来可信侧复用原生lstrip、前导空格和去重规则计算ID序列，云侧仅沿用ID匹配；不能仅过滤最终文本，也不能把原词转发给云facade再次普通encode。需单独验证参数传输/重建不会清空或重复改写这些ID |
| completion echo，正常生成 | completion serving 流式 `:335`、非流式 `:535`，prepend prompt 文本/ID/logprobs | 不新增生成 ID；响应中的 prompt ID 不能计入 generated IDs | 当前 guard 拒绝 echo | 云侧 echo=false，可信端保留原 prompt 并按原生规则拼接；含 logprobs 时同步处理 prompt logprobs 与 offset |
| completion echo，max_tokens=0 | `CompletionRequest.to_sampling_params()` `V/.../completion/protocol.py:377` | 原生内部设置 max_tokens=1，再在响应层仅返回 prompt。**不能假定引擎完全不运行** | 当前客户端要求正数 token 限制，未支持此组合 | 专门设计与原生相同的隐藏生成/usage/stop 处理；若另做纯本地 echo，应明确不是该原生执行路径 |
| chat echo | chat serving `:591`、`:1132`，只回显与输出 role 相同的末条消息内容 | 只影响返回文本；不同于 completion 回显整个 prompt | 未开放 | 边侧按原生末条消息/role 条件拼接，不回显模板完整 prompt 或云侧 envelope |
| `n>1` 普通并行采样 | `V/v1/engine/parallel_sampling.py:12`，每 child n=1，seed+index，结果按 index 聚合 | 产生多条独立序列；无需新增字节置换规则 | cloud guard 字段表有 n，但 trusted chat 拒绝 n≠1，client 只取 choices[0]，故**不视为已支持** | 接通 choice index 多路返回；每 child 独立 Matcher、DecodeStream、stop、parser、增量 logprob 上下文；共享的只能是不可变编译制品 |
| best_of | 全部 `V/` 搜索仅 BatchChatCompletionRequest 有字段定义（`:1151`）；无选优执行分支 | 当前固定版本没有可依赖的原生 best_of 语义 | 未支持，不能通过放开 guard 宣称支持 | 明确拒绝/说明版本限制。若未来实现，在应用层使用数值累计 logprob 排序属于新增功能设计 |
| 普通 beam，原生实际支持的参数 | `V/entrypoints/generate/beam_search/online.py:28`，`:61` detokenize=False；`utils.py:137` 数值评分 | **选/舍候选由 ID、EOS、数值分数、token 个数决定，不依赖字节** | 未开放 | 保留原生迭代 beam 调度与 ID-only 中间结果；最终文本边侧 decode。补请求隔离、取消、ID 提交及最终候选返回测试 |
| beam+structured_outputs/文字 stop/其他 stop ID | `to_beam_search_params()` completion `:313`、chat `:688` 不携带这些参数；online 新建单步 SamplingParams 也未携带 | 不能把普通采样路径的约束能力自动归给 beam | 没有已证明支持 | 保持原生有效范围；如要求 beam+grammar，需要额外设计每候选文法状态/前缀重放，属于功能扩展，不能归因于混淆字节适配 |
| `skip_special_tokens`、特殊 token 间空格，无文字 stop | `V/v1/engine/detokenizer.py:104` 每个 ID 仍 append；`:187` FastIncrementalDetokenizer 决定展示字符串 | 一般只改变文本显示；数字 EOS/stop ID 判断另行保留 | T05 输出视图复用原生实现，Qwen 特殊 token 条件已检查 | 可以边侧显示，但保持云端现有统一输出视图最省改动；不要在传输 ID 列表中删除显示上被跳过的 ID |
| 同上，与文字 stop 组合 | 同文件 `:137` 起 check_stop_strings；`V/v1/engine/output_processor.py:768`、`:837` | **是**。被跳过的特殊文本不参与 stop 匹配；命中后截尾并可能 abort 云侧请求 | T05 σ 输出视图+原生 stop 已适配 | 继续在云侧原生解码坐标执行。不能只在边侧隐藏/找 stop，否则会多算 token 或截错投机批次 |

## 4. 原生 structural tag 节点不能统称为“工具返回格式”

下面节点来自 XGrammar 0.2.8 的 `structural_tag.py`。它们进入 Grammar/CompiledGrammar，影响允许的 token 集和可完成条件；它们与边侧“把已有文本解析成 tool_calls”不是同一过程。

“前端已覆盖”仅表示当前改写器有相应分支；每个动态请求仍须通过原生 A/B 实际产物准入，不表示任意嵌套组合已独立实测。现行产物对应证据也不是所有前缀的一般运行时定理。

| 原生节点/字段 | 字节与控制字段分工 | 当前改写器 | 需要补的最小范围 |
|---|---|---|---|
| const_string、regex、grammar、json_schema(style=json) | 文本字面量/模式内容需映射；类型名、语法操作符与 schema 控制信息保留 | 已有分支 | 沿用现有子前端及 A/B 检查；不在后处理阶段模拟约束 |
| tag | begin/end 的字符串是**生成内容**，需要映射；content 递归 | 字符串 begin；字符串或字符串列表 end 已覆盖 | 原生还允许 TokenFormat 作为 begin/end，当前尚未覆盖，不能对该对象调用 map_text |
| sequence、or、optional | 递归改写子节点，结构控制不变 | 已覆盖 | 继续检查嵌套预算及实际产物 |
| triggered_tags | triggers/begin/end/excludes 映射；at_least_one、stop_after_first 保持布尔语义 | T05 已覆盖 | 用跨 token trigger、多个共同前缀、尾标记和 EOS 的 bitmap 测试补组合；stop_after_first 会改变 grammar，不是仅响应过滤 |
| any_text | excludes 映射；max_tokens 按 token 数，max_chars 按 Unicode 码点数 | T05 已覆盖 | token 预算必须用真实 accept_token/mask 检验，不能只用 accept_string；UTF-8 组内映射保持码点个数，但仍需验证原生产物控制状态 |
| token、exclude_token、any_tokens | 整数 ID 原值保留；字符串形式是 token 词表表示，不一定等于 decode 后文本；预算值不变 | 节点未覆盖（EBNF Token/ExcludeToken 是另一已覆盖入口） | 可信侧使用原生同一 token-string→ID 规则解析，再用整数 ID 传递；保留特殊 ID 分类。补 token 集、排除集、预算与已知热缓存缺陷回归 |
| token_triggered_tags、token_dispatch | trigger/exclude 的 ID 保留；child format 递归；loop/at_least_one/stop_after_first 保持 | 未覆盖 | 增加 typed 节点改写；优先整数 ID 子集。云端仍执行原生 token 控制，无需将 ID 还原成明文 |
| tags_with_separator | separator 与各 tag 字符串映射；调用次数布尔控制保留 | 未覆盖 | 小型前端分支+产物验收；测试分隔符跨 token、零次/一次/多次与首个调用完成边界 |
| plus、star、repeat | 子节点递归；min/max 原值保留，原生 max=-1 表示无上限 | 未覆盖 | 小型结构分支；不能直接沿用当前只接受非负控制整数的通用检查；测试空串/循环/预算与结束状态 |
| dispatch | rules 的字符串 pattern 与 excludes 映射，children 递归；loop 保持 | 未覆盖 | 小型 typed 改写+实际编译/运行回归，检查多个触发串和空串/终止边界 |
| json_schema(style=qwen_xml) | 原生编译器自行插入 `<parameter=...></parameter>`；仅改 schema 数据不够 | T05 用固定 `<`、`>` 的 132 可动字节子映射，并校验隐式 wrapper 字节全部固定 | 继续保持该 profile 条件。thinking 的 ID 控制不依赖固定这两个字符 |
| 其他原生 XML styles | 原生还声明 minimax_xml、minimax_m3_xml、deepseek_xml、glm_xml、cohere_xml、kimi_k3_xml、deepseek_v4_1_xml；各自隐式标记、转义语义不同 | 明确拒绝 | 逐 style 审计隐式字节和数据转义，求合法映射子群或独立最小适配；不能从 qwen_xml 的结果推出全部 XML 风格可用 |
| 旧 qwen_xml_parameter 节点 | 原生保留的 deprecated 格式 | 未覆盖 | 可设计为原生明确等价的 style=qwen_xml 归一化，但须先核对原生生成行为及产物；不是直接透传 |
| 旧 structures/triggers envelope | begin/end/triggers 映射，schema 子前端处理 | 已覆盖 | 不同于新 format 节点全集；不能因旧入口通过便宣称新节点全支持 |

原生 JSONSchemaFormat 的可选字段也有语义差异：`any_order=true` 不只是输出顺序变化，原生说明它弱化必需键/唯一性要求；`excludes` 检查的是 unescape 前的输出字符串，且会对 pattern/format、const/enum、长度限制产生不同效果。必须原值保留这些控制，按原生实际行为比较，不能按标准 JSON Schema 的直觉重写。

## 5. 返回层移到边侧时必须保留的细节

### 5.1 logprobs 文字需要上下文重建

原生 `_correct_decoded_token()` 会利用最近真实采样 ID 修复不完整 Unicode token 的显示，候选 top-k 的修复使用相同位置的实际历史，而不是把每个候选追加成新的历史。按单 token 原始字节独立 decode，可能得到不同数量的 U+FFFD 或空字符串，进而改变 `bytes` 和 `text_offset`。

建议 transport 保存：位置、真实采样 ID、候选 ID→数值 logprob/rank、prompt ID 和必要的 prompt logprobs。可信端调用与固定版本相同的渲染规则。保持云端 stop 所需的增量解码器；**不能为了跳过 logprobs 文本而全局设置 detokenize=False**，因为 `RequestState.from_new_request()` 同时把文字 stop 使用的 tokenizer 置空。

`return_tokens_as_token_ids=true` 可作为 ID 传输的一部分，但不等于完整适配：completion 的 text_offset 会按 placeholder 长度计算；chat 的 sampled `bytes` 在存在 step_decoded 时仍取 decoded_token。边侧必须重建这些字段，或只把原响应作为数值容器，不向最终用户透传这些文字派生值。

### 5.2 流式 parser 的空结果、flush 和完成标签

- `parse_delta(..., finished=...)` 的 finished 来自已经得到的引擎 finish_reason；原生 `finalize_generation()` 只是补出未发送参数、处理未结束 thinking 的返回 fallback。
- engine-based parser 会保留标记前缀、在 thinking→正文/工具切换时 flush；legacy parser 在不完整工具标记时可能保留原始文本，而 engine-based parser 可能隐藏该标记。这是 parser 类型相关的返回语义，不能统一用正则裁剪。
- 先还原混淆字节为原始 Unicode，再把同批 token IDs、prompt IDs 和 finished 交给原生 parser。需要按 choice 保留文本恢复、parser、tool index、历史调用计数状态，不能在每个 chunk 重建 parser。
- 若任意重切网络 chunk，只有在验证该 parser 的分片稳定性后才能声称“逐 delta 返回完全一致”。至少应保留顺序及原引擎输出分片边界，覆盖同一批中 thinking 结束和工具开头同时出现的情况。
- `finish_reason="tool_calls"` 仅是返回标签。流式路径只在底层已 stop 时重命名；非流式 auto 路径若发现 tool_calls，可重命名其他底层 finish_reason。不能用标签推断完整工具参数已生成，更不能据此提前发 abort。
- `maybe_filter_parallel_tool_calls()` 只裁剪返回对象；单工具生成限制若需要生效，必须由请求阶段的 structural tag 完成。
- 请求级`include_reasoning=false`还会经原生`resolve_reasoning_ended()`直接把reasoning置为结束，改变正文grammar起点。以上“隐藏只影响返回”仅指返回层过滤操作，不能用于概括这个请求字段的全部效果。

当前 `client.chat()` 是可信 Python 接入器，不是完整 OpenAI chat 网关。它保留底层 completion finish_reason，并未重做完整 chat serving 的 finish_reason、echo、logprobs、所有 metadata 隐藏与 parallel 返回封装。扩展时需明确目标是完整协议对齐，还是仅输出原生解析对象。

### 5.3 多候选与 beam 的状态隔离

`n` 的 seed+index 规则、choice index、完成顺序及独立停止必须复用原生机制。一个 child 先停止，不得清空其他 child 的 matcher/parser/decoder；不可变 CompiledGrammar 可共享，Matcher 与 stop 状态不可共享。

Beam 每步以历史候选 ID 前缀发起新的单 token 请求，以数值分数选优。最终 decode 可移到边侧，但不能把“只改返回层”理解为当前单请求客户端天然支持 beam：还需要引擎调用、prefix 接口、取消和结果聚合的接入。长度罚分使用 **token 列表长度**，不是中文字符数或 UTF-8 字节数；原生列表中包括 prompt，并对末尾 EOS 作单独处理。

原生 beam 的 EOS 分支会根据 include_stop_str_in_output 决定候选返回列表是否附 EOS。这是原生 beam 构造返回 ID 序列的行为，应原样保留，不要与普通 sampling detokenizer 的“隐藏 EOS 文字但保留其生成 ID”混为一谈。

## 6. 建议测试矩阵（尚未执行）

所有测试以固定原生分支为 A、混淆分支为 C，对照 prompt ID、每个 child 的生成/保留 ID、stop_reason、底层 finish_reason、数值 logprobs、最终/流式返回；只验证返回层的测试不必增加云侧编译校验。涉及约束节点的测试继续保留入口 A/B 产物验收。

| 组 | 必测组合/反例 | 验收重点 |
|---|---|---|
| logprobs | sample/top-k/指定 ID；中文跨 token；无效 UTF-8；候选 token 与真实历史不同；prompt_logprobs；流式/非流式 | ID→数值及 rank 精确一致；在可信端恢复原生 decoded_token、bytes、text_offset；同文不同 ID 不被文字字典提前合并 |
| echo | completion echo+生成、echo+max_tokens=0、echo+logprobs；chat 末条 role 相同/不同；空内容；流式首 chunk | prompt IDs 不计成生成 IDs；内部隐藏生成与 usage 口径一致；不回显云侧 envelope；保留原生不支持组合的拒绝行为 |
| n | n=2/3、固定 seed、无 seed、流/非流；各路不同 stop/max_tokens；一个 child error/取消；约束产物共享 | 每路独立状态，seed 与 index 一致；先完成路不影响其他路；不只消费 choices[0] |
| beam | 普通文本 width=1/2/4、长度罚分、EOS/ignore_eos、include_stop、特殊 ID、无 text decode 中间步骤 | 按数值和 token 数得到相同候选与分数；末尾 EOS 返回 ID 行为一致；不承诺未传递的 schema/stop 参数生效 |
| bad_words | 首词/中间词、前导空格、中文、多token禁词、同后缀多个词、min_tokens及draft位置组合 | 可信原生tokenizer得到的完整禁词ID列表一致；每位置logit mask一致；云侧不接收原词、不重新普通encode；未实现前持续拒绝 |
| parser 分片 | 每个标记字符边界；跨 token 中文；同批 </think>+正文+<tool_call>；多工具；参数 JSON 转义；纯空白；length/stop 截断；最后一个空 delta | parser 状态及 flush 等价；只隐藏返回，不少算/多算 ID；完整与未完成结果分开记录 |
| parser 子模式 | engine-based/legacy；auto strict/非 strict、required/named、parallel false；include_reasoning false | 请求生成文法与输出格式分别对照；不把 auto 非 strict 当参数必受约束；不以 tool_calls 标签替代真实完成判断 |
| 特殊 token 与 stop | skip true/false × spaces_between true/false × 有/无文字 stop；stop 含特殊标记；数字 stop ID；多 ID 投机批中途命中 | 显示跳过仍保留生成 ID；只有原生规则截去多余尾部；abort 时机、min_tokens 和返回 stop 文本一致 |
| 新结构节点 | token/exclude/token trigger/dispatch；plus/star/repeat 的0/1/-1；tags_with_separator；max_tokens/max_chars；跨 token trigger；共享编译器冷热缓存 | 实际完整词表 bitmap、accept_token/EOS/rollback；未知产物安全拒绝。字符串 token 先用原生词表解析，不把它当普通文本 |
| 其他 XML 风格 | 每风格独立固定隐式字节/转义例；中文属性值；excludes/any_order/长度组合 | 原生生成结构不被错误改写；不得仅凭表面 XML 合法即准入；未完成映射闭合分析前保持拒绝 |

## 7. 与多模态和通用 reasoner 接口的关系

多模态的共同契约应是：可信侧完成原生模板、processor 和 token-string→ID 转换，向云侧提供已处理的 EngineInput；云侧保留相同的最终 prompt ID、媒体占位区间、模态数据与模型计算所需元数据。多模态 encoder 不需要理解混淆文本，但 processor 可能插入、展开或替换占位 ID，因此不能只验证用户文字部分分词相等，就认为完整 EngineInput 已对齐。

本轮拟增加的预算 dummy 离线包服务于初始化和容量估计，不是用户请求输出，更不能用 dummy 路径通过推导真实图像/视频/音频推理已通过。对下游第三优先级接口，媒体 placeholder ID 仍属于 prompt ID：echo、prompt logprobs、parser 的 prompt priming 与多候选前缀复制必须使用处理后的同一序列；原始消息内容的 echo 在可信端按原生消息规则构造，不能从模态特征或 placeholder 反推。

通用 reasoner 的职责应继续拆开：云侧复用原生 class 对控制 ID/文本边界所做的采样相关判断；可信边侧使用原生 tokenizer 解析 content、reasoning 和工具结果。原生 parser 若存在文本 gate，该 gate 影响 grammar 区间就必须有云侧等价适配；若仅返回文本字段则可以边侧处理。不同 parser 的构造参数、get_vocab、encode 或 decode 依赖必须逐项绑定，不能用一个原始控制字符串白名单代表所有模型。

当前正在设计的全量原生 reasoner 配置重放，以及 Muse/HF 文本 gate 的专门处理，必须分别记录构造/方法重放、Manager 接入、真实模型 HTTP 跨区间的证据层级。“38 个注册类均可配置”若成立，也不等于“38 个模型的所有输出解析、工具组合和多模态推理已实测”。第三优先级功能本轮只设计，不因通用接口落地而自动开放 logprobs、echo、n、beam 或新的结构节点。

## 8. 实施边界与优先建议

1. 优先补返回层的多 choice 和 logprobs ID 数值通道，再在可信端复用原生文本渲染；这些不要求改变字节置换或 XGrammar 核心。
2. 在已有 T05 路线上增补 typed structural-tag 节点，逐类做原生合法性、实际产物和前缀 bitmap 回归。不能仅放开白名单而绕过产物待定/差异拒绝。
3. echo 应拆成普通回显与 max_tokens=0 特殊执行路径，后者单独验证。
4. beam 与 best_of 不并入“纯文字返回适配”一揽子承诺：beam 需要额外调度接入，并保留原生参数范围；best_of 当前没有可复用的原生执行语义。
5. 已知 XGrammar Token/ExcludeToken 跨规则热缓存缺陷仍存在。同一程序和配置不代表不同编译器实例的历史相同；本轮保持用户已确认的 ingress_only 边界，不因此声称 A/B 准入能证明任意历史下 C 的所有前缀一致。新增 token 节点应把该缺陷作为明确限制和回归项。

本文没有执行新功能测试、没有改变当前准入范围，也不提供新的性能达标结论。其他模型 tokenizer/added-token 表示、全部模型 parser、真实 MTP/异步推理和目标 NPU 的结果不能由这些源码分析推出。
