# 方案三点一 泛化缺口修复设计与验证

本轮已补齐 DeepSeek-V4.1-Flash 官方来源缺少 generation_config.json 的装配缺口，并修复旧便捷聊天入口不能接收原生 BatchEncoding 的问题。实现均位于独立模块和测试工具，未改动 vLLM、XGrammar 或 llguidance 核心；继续使用固定尖括号的132字节可动子集。

发布包含此前已验证但未提交的五模型通用化增量。本报告重点解释此次两处修复，累计改动仍可从 FIVE_MODEL_DESIGN.md 和 FIVE_MODEL_CHANGES.md 回溯。精确功能配对以 PAIRINGS.json 为准。

## 1 方案选择

缺失生成配置时，复用固定 vLLM 的 get_config、get_hf_text_config、try_get_generation_config。独立模块不重新实现模型配置合并，也不为 DeepSeek 写特判。有 generation 文件的已支持来源保留原有处理，避免为旧来源额外引入 AutoConfig 或远程代码依赖。

聊天容器使用一个共享提取函数：接受平铺整数 ID 列表，或读取 Mapping 的 input_ids。BatchEncoding、dict、UserDict 由同一协议处理，不逐模型判断类型，也不改变原生调用参数。这比只强制 return_dict=False 更易扩展，因为自定义 tokenizer 可能忽略或不支持该参数。

这两处改变都属于装配边界。原始词表、BPE、特殊 token 识别权限和文法改写算法未因此改变；普通请求仍不触发文法后端，约束请求继续使用对应原生编译器。

## 2 DeepSeek 生成配置与控制角色

官方固定快照原本没有 generation_config.json。旧程序要求该文件必需存在，原生 vLLM 可加载的来源因此在离线阶段被拒绝。只把缺文件改成空字典也不正确：DeepSeek 的 EOS 在 config.json 顶层，原始 text_config 内没有该字段，直接读取嵌套对象会丢失停止 ID。

新路径先由原生配置类完成合并，再导出控制角色。有效配置和 tokenizer 的角色必须分别保留，不能合成一张默认特殊 ID 表。

| 角色来源 | BOS | EOS | PAD |
|---|---|---|---|
| 官方 tokenizer | 0 | 1 | 1 |
| 原生有效模型配置 | 0 | 1 | 2 |
| 原生有效 generation 配置 | 0 | 1 | 2 |

官方来源所有文件摘要在测试前后保持一致，没有补写 generation 文件。微型模型仅在自己的输出目录写派生 generation 配置，并记录 native_model_config_fallback；原生服务与混淆服务使用同一组随机权重、完整129280-ID词表及相同有效停止配置。

源文件身份沿用现有摘要字典，不升级制品格式。没有 generation 文件键表示生成时该文件不存在；后来新增、删除已绑定文件或修改内容均拒绝。校验位于对象装配生命周期，不增加逐请求全量 TI 或词表扫描。

## 3 聊天容器与 ID 一致性

旧入口收到 BatchEncoding 时会把字段名当成 ID，因而失败。新的 _single_native_token_ids 只读取 input_ids。例如原生返回 input_ids=[4,1,4]、attention_mask=[1,1,1]，运输的序列仍为 [4,1,4]，顺序和重复 ID 均保留。

该函数放在 _prepare_native_ids 公共边界，由两个旧聊天入口和普通 native-ID 运输路径共用。它保持 tokenize=True 的原生结果，不先还原为文本再重新分词，避免破坏模板结构标记与正文同形字符串的不同特殊 token 权限。

当前入口合同是单输入、无 tensor。缺少 input_ids、嵌套批次、tensor、布尔值、负数和非整数均明确拒绝，不静默压平或强制转换。将来若增加批量接口，应在调用层明确批次维度，再扩展这一处共享适配器。

一致性依据是：容器提取只改变承载形式，不改变原生已选 ID 序列。后续仍由既有混淆运输和分词路径重建该序列。本次论证不扩大 tokenizer 算子或任意 schema 的证明范围。

## 4 修改模块与调用流程

以下为本次修复范围，区别于同时提交的五模型累计修改。详细函数位置和逐项反例见 GENERALITY_FIXES_DESIGN.md。

| 模块 | 主要接口 | 作用 |
|---|---|---|
| reference.py | source_control_documents 和 load_native_generation_defaults | 共享原生有效配置回退，保留已有来源行为 |
| reference.py | validate_generation_file_binding | 绑定可选文件的存在性与内容 |
| scheme31_tiktoken_source.py | load_tiktoken_reference | tiktoken 来源共用回退及绑定逻辑 |
| scheme31_rewriter.py | validate_source_tokenizer | 直接 handler 装配也检测 generation 来源错配 |
| frontend.py | _single_native_token_ids 和 _prepare_native_ids | 在公共入口接收原生列表或 Mapping |
| validate_scheme31_tokenizer_matrix.py | build_tiny | 测试模型复用同一原生回退，不修改官方来源 |

离线可信侧按固定 revision 加载原生 tokenizer 和有效配置，生成公共混淆制品及后端小配置。可信在线侧从制品绑定定位源文件和 π，在会话初始化时校验并复用模板 tokenizer；请求得到原生 ID 后，按既有混淆传输协议发往云侧。云侧仍使用已有混淆 tokenizer 和原生后端，不因此新增原始 tokenizer 或 π。

## 5 验证结果

| 验证层次 | 实测结果 | 判定 |
|---|---|---|
| 全量回归 | 710个方法，0失败、0错误；2个既有依赖子用例跳过 | 必需修复及已有功能通过 |
| 工具整理后补验 | 12个Guidance方法通过；Kimi auto单独复跑 | 未改变运行时代码；补验通过 |
| 九模型显式服务加两项auto | 299项HTTP检查，269组生成对照，36个服务生命周期 | ID、文本、结束原因一致 |
| 四模型输入及预设ID输出 | 443例通过；旧入口5例参数拒绝保留 | BatchEncoding原有9例失败消除 |
| 原生renderer与统一会话 | 41例全部通过，含DeepSeek五类扩展参数样例 | 官方原样来源prompt ID一致 |
| DeepSeek输入与Guidance forcing | 2682个输入样例和2815个canonical样例 | ID全部一致 |
| DeepSeek与Kimi约束位图 | 628实例，10584个全词表前缀；595例通过、33例原生错误 | 无新增位图差异或混淆侧单独失败 |
| 来源及静态检查 | 九模型来源逐文件校验；差分lint新增0项 | 官方来源未改，未新增运行时修改 |


全量测试冻结源码后执行。随后仅整理两个测试工具的导入及等价with结构，再完成对应补验；生产代码与710方法回归时一致。2个Cohere依赖跳过项和12项历史lint均保留，不计为本轮新增异常。

所有服务测试均使用完整官方词表和随机小网络。对照项目包括 prompt IDs、生成 IDs、还原文本和结束原因；原生不支持的模型后端组合不计为通过，也不额外建设桥接。

<!-- pagebreak -->

## 6 已知限制与部署

旧便捷入口仍仅接受布尔 enable_thinking 模板参数。DeepSeek 的 reasoning_effort（low、xhigh、75）、drop_thinking=false、thinking=false 五例仍被其历史白名单拒绝。本轮不把这些拒绝算作通过；统一 TrustedNativeSession 已用官方原样来源复测并通过，应优先使用该入口，避免继续逐模型维护旧白名单。

Kimi-K2.6 和 Kimi-K3 的 Guidance 仍被固定 vLLM 原生类型检查拒绝，仅支持原生可用的 XGrammar。本轮没有新增桥接。抽样位图一致不代表任意 schema、任意前缀的完整证明；正式权重、真实 MTP、多模态、910B3 和部署性能未在本轮验收。

部署命令见 GENERALITY_FIXES_DEPLOYMENT.md。DeepSeek 使用官方原始目录和 tokenizer-mode=deepseek_v41，不手工补 generation 文件。升级时按软件身份检查重新生成必要的启动配置，按 READY.startup_manifest 选择实际清单；π 及原始 tokenizer 始终保留在可信域。

无新增功能异常后按本次授权提交并推送。prototype 分支为 demo/scheme3.1；vLLM 配对继续使用 demo/scheme3.1-structured-output 的 ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1，不制造空提交。测试证据和源码摘要随设计文档归档。
