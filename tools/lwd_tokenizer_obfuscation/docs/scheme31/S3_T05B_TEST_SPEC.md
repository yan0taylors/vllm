# 方案3.1 T05b 增补测试规格

本规格把接口逻辑、原生类回放和实际模型执行分开验收。固定vLLM0.32源码与依赖版本；记录两仓库HEAD、当前diff、模型/词表/processor制品摘要及映射fixture。不得将原生注册类数量作为模型通过数量。

## 通用可信接入

1. 使用原生OnlineRenderer处理文本、工具和媒体消息，验证最终prompt ID和有效schema与原生请求一致；原生工具选择/strict/parallel/response_format优先级不能由独立模块重写。
2. 验证include_reasoning=false经resolve_reasoning_ended成为True，正文grammar从首生成ID生效；与返回隐藏字段分开断言。
3. 验证模型上下文和generation设置下的默认max_tokens，避免固定demo上限造成提前停止。
4. 原生54个工具parser的名称路由与当前schema前端能力分开记录；不要求尚未覆盖的节点通过准入。
5. n、beam、echo、logprobs和其他第三优先级扩展保持拒绝；bad_words或自由extra参数不能把原文带入云侧。

## 处理输入及多模态预算

| 对照 | 必须断言 | 证据边界 |
|---|---|---|
| token/MM/enc_dec往返 | 最终ID、项目顺序、tensor值/dtype/shape、flat/shared/batched字段、placeholder offset/length/is_embed及cache身份不变 | 手工tensor仅证明载荷接口 |
| 可信原生processor导出 | 最终EngineInput来自原生processor；云侧不再次展开placeholder | 不能据此宣称模型encoder已运行 |
| 单模态与组合dummy | 原生支持/允许数量、每项最大token、skip_prompt_length_check、原生dummy内容与摘要 | 用于启动预算及profiling，不是用户请求结果 |
| 独立实际引擎 | 相同模型权重与输入，原生/混淆两侧实际处理、生成ID及约束输出一致 | 明确是否执行视觉encoder，预计算embedding则标旁路 |
| 视频 | 时间戳、帧顺序、原生位置计算、筛帧后控制ID重建 | zero retained-frame控制测试不能单独代表完整视频encoder通过 |
| 音频 | 原生模型支持的真实音频processor和模型执行 | 没有对应模型时只报告传输结构覆盖 |

处理包负例必须包含身份/摘要错误、原文字段、越界ID、placeholder重叠或越界、数量不一致、tensor维度/dtype错误、损坏buffer、pickle扩展、未知字段工厂和缺失缓存项。reasoner及控制查询配置另校验未分配ID；处理包codec本身仅检查ID是否在词表数值范围内。预算配置变更、未导出dummy组合、越过profiling窗口时必须拒绝，不能静默截断。

## 有限协议查询

验证encode与token_to_id的方法、文本摘要、add_special_tokens选项均参与key，输出ID与原tokenizer一致。未知文本拒绝；同query不能改ID或删除；并发原子追加不覆盖既有项；配置跨profile/制品拒绝。真实模型get_video_repl等函数的控制ID对照独立于合成查询测试。

## 原生ID reasoner

38个注册名先分类，36个ID路径执行原生类构造、控制query、参数模式和返回值对照，另两类走文本测试。保留原类类型与ParserEngineReasoningAdapter判定。覆盖多ID标记、隐式工具开始、普通内容、历史回合、空输入、不同delta宽度和重复回滚式查询。

构造查询词表可以使用明确标记的合成控制词表，但必须另测真实Qwen tokenizer启动encode、ReasoningConfig初始化和真实Manager。原生Granite、HunyuanA13B、MiniMaxM3模式限制单列，不将其原生结果差异“修复”为新的语义。

目录发布、默认context与每请求context_id必须绑定profile、artifact及源码指纹。验证未知查询、上下文篡改、超限、错误格式、跨部署、缺失配置、不可变文件冲突。native256KiB与text16MiB上限分别测试。

## 通用regex和文本gate

ProtocolRegexCompiler输入原π，测试μ=σπ后的regex匹配等价。每文本前缀执行search、match、fullmatch及partial，比较是否匹配、partial状态、所有组跨度/名称/内容、重复captures。覆盖literal、Range、Unicode Property、ASCII属性、Unicode空白、集合差交并、量词、lookaround、backreference、递归、条件、反向匹配、字边界、U+FFFD及代理项。firstset和inline版本解析的已发现差异保留回归。

拒绝全局/scoped IGNORECASE、LOCALE、WORD/UAX、grapheme、fuzzy、named lists、未知节点/flags、非文本pattern和版本不符；导出JSON不含原pattern或映射；检查篡改和无全局编译器/缓存mutation。正例不应升级为任意HF合法regex配置通过。

Muse按实际token前缀对照空白、中文、thinking中的工具引用、闭合/未闭合thinking、user与tool channel、最后assistant回合；不得在旧回合或思考引用中误启用正文grammar。HF对照literal列表、前缀重叠、多ID结束、regex/Unicode属性、重复thinking、禁用thinking和非法tool JSON。

对非法tool JSON要同时记录原生region_malformed和投影region_close，验证gate结论对应，不能把事件或返回内容称为完全相同。输出解析接口在云侧拒绝，可信侧原生返回解析不变。部分UTF-8、非法字节、startup envelope ID、文本配置缓存和嵌套元数据错误单列。

## 结果汇总规则

只统计最终冻结的完整重跑；局部子集不能重复累加进全量数量。记录源hash是否一致，历史失败的原因和修正后的重跑范围保留。模型随机权重、CPU、小配置、有限序列和embedding旁路均明确标注；不推导已验证目标27B、910B3、真实MTP、异步或性能门槛。

第三优先级设计测试矩阵见THIRD_PRIORITY_DESIGN.md。本轮没有为这些设计项开放运行能力。
