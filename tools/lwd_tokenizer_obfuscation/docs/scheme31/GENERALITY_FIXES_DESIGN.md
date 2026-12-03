# 方案3.1：DeepSeek-V4.1-Flash 来源装配与原生聊天返回容器修复

本设计记录 DeepSeek-V4.1-Flash 官方来源装配和旧便捷聊天入口的通用修复。测试结果见 GENERALITY_FIXES_RESULTS.json，精确功能版本见 PAIRINGS.json。行号按本轮功能源码记录。

## 结论与交付边界

本轮采用两处通用修复：缺少 `generation_config.json` 时直接复用 vLLM 的原生配置回退；原生聊天分词结果使用共享函数从平铺 ID 列表或 `Mapping["input_ids"]` 读取。两项都不按模型名称写分支，不修改 vLLM、XGrammar 或 llguidance 核心，不改变132字节可动子集及两后端装配方式。

本轮提交基于上一轮五模型已实现、已测试但尚未提交的增量。上一轮已加入 tiktoken rank BPE、有效 tokenizer 角色区分、原生 tokenized-chat 权限保留、相关输出视图及入口配置适配；不能把这些累计修改误写成此次仅新增的两个修复。此次直接补齐四模型泛化测试暴露的官方来源装配与旧聊天入口容器问题。原有五模型设计和测试证据保留，本轮只追加修复设计、针对性回归和受影响流程复验。

## 一、原生 generation 配置回退

### 问题与最小选择

DeepSeek-V4.1-Flash 官方指定快照没有 `generation_config.json`，但原生 vLLM 允许此情况：`vllm/transformers_utils/config.py:1212` 的 `try_get_generation_config` 先尝试独立 generation 配置，文件不可用时从原生模型配置构造有效 `GenerationConfig`。旧独立模块把该文件列为必需项并直接索引，导致原生可加载的官方快照在制品生成前被拒绝。

只把缺失文件替换成空字典仍不够。该模型的 BOS/EOS/PAD 位于 `config.json` 顶层，词表和网络字段位于 `text_config`；旧代码直接选择原始 `text_config` 会丢失模型 EOS。新实现复用 `get_config` 和 `get_hf_text_config`，让固定原生配置类决定合并与文本配置选择，再使用原生 generation 回退结果。原生无法加载的配置仍失败，不依据原始 JSON 自行发明兜底规则。

已有 generation 文件的来源继续使用原有解释。新增原生配置加载只在确实缺文件时触发，避免为已支持的全部来源增加模型专用 AutoConfig、多模态配置类或远程代码依赖。这保证的是本次修改不改变既有来源的控制 ID 解释；不等于整个累计版本的所有服务制品都能无条件复用。原有软件身份检查若要求新版本重制配置，仍按既定部署流程执行。

### 文件与接口

以下路径相对于 prototype 仓库；行号为本轮源码位置。

| 文件与函数 | 修改目的 | 不修改时的反例 | 修改后的一致性依据 |
|---|---|---|---|
| `src/mixed_tokenizer/reference.py:190`，`_source_binding` | generation 文件改为可选；其他来源必需项仍检查 | 官方 DeepSeek 快照缺文件，在任何后端编译前直接失败 | 有文件绑定文件摘要，无文件使用原生有效默认值；不改官方源 |
| `src/mixed_tokenizer/reference.py:252`，`load_native_generation_defaults` | 原生加载模型、文本配置及 generation 默认值，加载前后检查源绑定 | 直接读嵌套 JSON 会把原生 model EOS=1 读成空列表 | 模型和 generation 角色来自同版本原生加载结果 |
| `src/mixed_tokenizer/reference.py:283`，`source_control_documents` | HF 与 tiktoken 共用“有文件保持旧逻辑、无文件走原生回退” | 两条来源路径各自补默认值会形成不同 EOS 解释 | 同一来源选择规则，不增加模型名判断 |
| `src/mixed_tokenizer/reference.py:380` 与 `src/mixed_tokenizer/scheme31_tiktoken_source.py:173` | 两条导入路径调用上述接口 | 只修 HF 会留下同类 tiktoken 缺失文件缺口 | 两条路径都保留 tokenizer、model、generation 各自角色 |
| `src/mixed_tokenizer/reference.py:58`，`validate_generation_file_binding` | 小文件的存在性及内容绑定 | 构建时没有该文件，运行前有人新增后原生默认值悄然变化 | 无 key 表示构建时不存在；新出现、已绑定文件消失或修改均拒绝 |
| `src/mixed_tokenizer/reference.py:79`、`src/mixed_tokenizer/scheme31_tiktoken_source.py:33`、`src/mixed_tokenizer/scheme31_rewriter.py:206` | 公共源加载、独立 tiktoken 加载和直接 handler 装配都调用小文件检查 | 只修离线入口，直接可信在线装配可能漏检新增文件 | 在对象装配生命周期核对；不增加逐请求词表/TI 扫描 |
| `scripts/validate_scheme31_tokenizer_matrix.py:124`，`build_tiny` | 测试微型模型复用相同原生回退；只在测试输出目录写派生 generation 文件 | 测试脚本仍直接读取缺失文件，或测试端补文件后被误记为官方原样通过 | 官方快照不修改；记录 `generation_origin` 和派生文件摘要，原生/混淆服务共享相同微型模型 |

### 有效角色与微型模拟模型

官方 DeepSeek 来源原生探针中的角色为 tokenizer BOS=0、EOS=1、PAD=1；有效 generation BOS=0、EOS=1、PAD=2。这些差异合法，不能强行合并成一个“特殊 ID 表”。原生配置合并后 model EOS=1，必须和独立模块记录及微型模型的 EOS 对齐。

微型模型维持完整129280-ID词表宽度，只缩小网络，不替换官方 tokenizer。其模型 BOS/EOS 来自有效文本配置；测试模型的 padding 槽按既有测试设计使用 tokenizer PAD，独立 generation 文件保留原生 generation PAD=2及其他有效默认值。模型结构、tokenizer PAD 与 generation PAD 各有用途，不用“全部相同”作为验收标准。测试应核对实际 token、停止行为和 finish_reason，不能只看输出字符串。

来源及角色一致性可表述为：对于绑定快照 S，如果原生有效配置为 M(S)、G(S)，独立模块无文件路径读取同一固定加载器的 M(S)、G(S)，因此本次新增的 model/generation 控制 ID 不再来自另一个 JSON 合并规则。该论证不代替所有模型、所有加载配置或全服务行为的实测。

## 二、原生聊天返回容器

### 问题与方案选择

Kimi-K2.6 的原生 `apply_chat_template(tokenize=True)` 返回 `BatchEncoding`，其内包含 `input_ids` 和 `attention_mask`；Kimi-K3 的相应原生入口返回平铺 ID 列表。旧代码把整个对象交给字节分段函数，遍历到了 `input_ids` 这个字段名，因而报“必须是整数 ID”。错误发生在可信输入装配，不是字节映射、BPE 或约束文法不一致。

本轮选择在公共 `_prepare_native_ids` 入口调用 `_single_native_token_ids`：如果返回值是 Mapping，只读取 `input_ids`；然后要求为当前单会话的非负整数平铺列表。接受 `dict`、`UserDict` 和真实 `BatchEncoding`，保留顺序、重复 ID及合法空列表。缺键、嵌套批次、tensor、布尔值和非整数明确失败，不静默压平、类型强转或拼接多个请求。

与单纯强制 `return_dict=False` 相比，这个方案维护成本更低：自定义 tokenizer 可能忽略或不支持该参数，而 Mapping 协议描述的是已经返回的结果，不要求模型实现额外选项。它也不改变原生调用产生的 ID。固定 vLLM 原生 `renderers/hf.py:817` 已说明 transformers v5 返回容器变化并设置 `return_dict=False`，`renderers/params.py:140` 也有相同处理；本轮复用的是其“结果应为单会话 token IDs”的接口语义，并兼容两种实际返回形态。没有搬入整个 renderer，以免旧入口额外改变 developer role 等原有语义。

| 文件与函数 | 修改目的 | 反例及一致性解释 |
|---|---|---|
| `src/mixed_tokenizer/frontend.py:41`，`_single_native_token_ids` | 统一结果容器，不改变分词结果 | `BatchEncoding({"input_ids":[4,1,4],"attention_mask":[1,1,1]})` 提取后仍为 `[4,1,4]`，不会发送字段名或 attention mask |
| `src/mixed_tokenizer/frontend.py:311`，`_prepare_native_ids` | 在普通 native IDs 运输与两个聊天调用共享的边界调用适配器 | 两个旧聊天入口不会重复实现容器判断，也不会先转字符串再 encode |
| `src/mixed_tokenizer/frontend.py:421`、`:489`，`prepare_chat`、`prepare_native_chat` | 沿用既有 `tokenize=True` 调用，经共享入口处理 | Kimi 的模板结构特殊 token 和正文同形字符串具有不同识别权限；先转文本再 encode 会破坏该区别，本轮保留原生已选 ID |

若原生输出 ID 序列为 I，容器提取函数只返回 I，不改变元素。因此新的输入运输与原本列表路径相同：普通 token 字节按 π 转换，原生结构/特殊 ID按原权限保留，云侧既有运输与分词路径重建 I。本轮证明的是容器边界不改变 ID，不是增加一种新的 tokenizer 算法证明。

## 三、装配、调用链与部署

离线可信侧：固定官方 revision → 绑定源 manifest及实际文件 → 原生 tokenizer / 模型配置解释 → 公共混淆 tokenizer 与 control IDs → 根据 XGrammar/Guidance 原生支持情况生成后端小配置。π 仍只在可信域。缺失 generation 文件不需要手工补文件，现有生成命令及参数不变。

可信在线启动：依据制品找到绑定原始来源及 π → `TrustedFrontend` / `TrustedNativeSession` / constraint handler 各自按生命周期核对依赖 → 创建并复用原生模板 tokenizer。公共源验证覆盖 `TrustedNativeSession` 的 `scheme31_native_session.py:95` 装配检查；tiktoken 使用其已有独立原生加载入口。文件绑定及原生回退不变成每个请求的新工作。

可信请求处理有两条路径：完整请求优先使用 `TrustedNativeSession.prepare_chat`（`scheme31_native_session.py:299`），其调用原生 renderer（`:336`）并使用有效模板参数（`:349`）；旧便捷入口保留原有消息及参数范围，其中 tokenized-chat 结果经过此次容器修复。两条路径最终发送已有混淆 envelope，云侧加载混淆制品、按原生选择的后端编译与采样，可信侧按绑定 π 解混淆。云侧不因此新增原始 tokenizer、官方 generation 源文件或 π。

制品源身份不升级格式：来源 hash 字典是否含 generation 文件键就能区分缺失与存在，制品继续绑定源 manifest摘要和有效 control IDs。配置文件变化后应重新准备对应制品；不能在在线程序临时补写文件来绕过绑定。服务软件版本绑定、模型文件组织及手工边云传输流程沿用现有部署指南。

## 四、已知旧入口参数范围

旧 `render_native_chat` 的参数检查仍位于 `frontend.py:476`，只接受布尔 `enable_thinking`。以下五个 DeepSeek 原生有效样例仍由旧便捷入口拒绝：

```json
{"reasoning_effort":"low"}
{"reasoning_effort":"xhigh"}
{"reasoning_effort":75}
{"drop_thinking":false}
{"thinking":false}
```

这些参数会影响原生 prompt ID，不只是响应格式。本轮没有扩展该白名单，不能把旧入口五例拒绝写成已修复或全功能通过。统一 `TrustedNativeSession` 已绕开该历史白名单、沿用原生 renderer/有效参数，上一轮条件性来源测试中覆盖了这五例；本轮已用官方未补文件来源复测统一入口，这五个参数样例均与原生 prompt ID 一致。未来若需要旧入口达到同等参数范围，优先将调用迁移到统一入口，不持续维护逐模型参数白名单。

## 五、验证要求与剩余边界

本轮结果报告应分别记录：源码静态检查、可选文件及控制角色单元回归、真实 tokenizer 的 list/BatchEncoding 输入对照、DeepSeek 官方原样来源制备、完整词表双后端 mask 对照、微型模型原生/混淆 HTTP ID/终止行为，以及已知旧入口参数拒绝。测试计数和结论从实际结果汇总，不把原生拒绝、同样原生编译/运行错误或历史条件性测试并入成功生成数。

Kimi 的 Guidance 组合若仍被固定 vLLM 原生 tokenizer 支持检查拒绝，应继续单列原生不支持，不额外建设桥接。当前容器合同只支持单输入无 tensor 的调用；未来需要批量/tensor时应在调用者明确约定批次维度后单独适配。此次不宣称正式模型权重、目标910B3、真实MTP、多模态或部署性能完成验收。
