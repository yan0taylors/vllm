# 原生 tokenizer 算子和后端实际可达范围审计

审计日期：2026-11-20。此文件是本轮工作记录，不是已完成兼容性声明。没有修改或重跑产品长测试。

## 结论

**可以按算子建立离线适配器，明显减少逐模型开发；不能把“tokenizers 库有这个算子”直接等同于“vLLM 的两个约束后端已正确支持它”。** 原生输入分词、后端词表导入、Guidance forcing 再分词、增量输出是四个不同入口。XGrammar 主要使用每个 ID 的输出字节；Guidance 还会执行 canonical 分词。后者的适配范围更大。

离线阶段导出混淆后的规则、词表和控制 ID，云侧执行这些规则，目标只覆盖固定 vLLM 后端原生实际接纳、且原生文本语义有效的配置组合。下面 HF 库全集是核对用目录，不是本项目追加支持范围。仅生成一个混淆词表，不实现云侧对应算子，则不能覆盖所有 tokenizer。任意 remote-code / vLLM plugin 是开放扩展点，不能事先通过一张有限算子表自动覆盖。

**Kimi-K3 是实际反例：** 固定 vLLM 能通过 `kimi_k3` 模式及可信官方 slow tokenizer 加载，XGrammar 有原生 tiktoken 导入路径；Guidance 的 vLLM 入口拒绝该 slow 类型。llguidance 库有公开 `from_tiktoken`，但 vLLM 当前不会为 Kimi 自动调用它。本轮按用户要求保持原生支持范围，不新增该桥接；不能把转换后的 HF tokenizer 当作原生 Guidance 基线。

## 固定版本和证据层级

| 项目 | 本次审计值 | 含义 |
|---|---|---|
| vLLM 上游基线 | `5df63a7203cdb9328d824a27b682e77c7b9928be` | 本项目 v0.32.0 开发起点 |
| 当前配对 vLLM | `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1` | 已有混淆 hooks；描述“原生”时排除这些 hooks |
| XGrammar | 0.2.8 / `97787376faee5ed8466cfad57c99855e4ce2f6aa` | 本地 `sources/xgrammar` |
| llguidance | 1.7.6 / `0384f3f6aab6cebe8abf9b74db0079b96f5837ef` | 本地 `sources/llguidance-v1.7.6` |
| llguidance 内嵌 Rust tokenizers | **0.21.2** | Cargo.lock 固定，`fancy-regex` feature |
| 本机 Python tokenizers / transformers | 0.23.2 / 5.19.0 | 不等同于 llguidance 内嵌实现 |

`vendor/tokenizers-0.21.2.crate` 来自官方 crates.io，184673 字节，SHA256 `4c3846d8588abed0daba25a0e47edd58ea15e450a6088b2575f5116fdb0b27ca`，与 llguidance Cargo.lock 相同。解包源码只保存在工作目录。API 反射结果见 `python_tokenizer_api.json`。以下“支持”首先表示源码入口存在，不自动表示所有组合经过功能验证。

官方来源：[vLLM 基线 registry](https://github.com/vllm-project/vllm/blob/5df63a7203cdb9328d824a27b682e77c7b9928be/vllm/tokenizers/registry.py)、[XGrammar 0.2.8 TokenizerInfo](https://github.com/mlc-ai/xgrammar/blob/v0.2.8/python/xgrammar/tokenizer_info.py)、[llguidance 1.7.6 HF 桥接](https://github.com/guidance-ai/llguidance/blob/v1.7.6/toktrie_hf_tokenizers/src/lib.rs)、[tokenizers 0.21.2 官方 crate](https://crates.io/api/v1/crates/tokenizers/0.21.2/download)。其余结论引用本地固定源，避免用当前 main 替代固定版本。

## 原生 vLLM 真正执行的入口

1. `vllm/tokenizers/registry.py:44` 注册 hf、cohere、deepseek_v32/v4/v41、kimi_audio、kimi_k3、mistral、inkling。`kimi_k3`、cohere、inkling 最终使用 CachedHfTokenizer，但选择不同 renderer。mode 名称不代表另一种分词算法。
2. `registry.py:196` 最终调用所选类的 `from_pretrained`；HF 路径在 `vllm/tokenizers/hf.py:169` 调用 AutoTokenizer。`trust_remote_code`、tokenizer revision、HF 配置覆盖都会影响真正加载的对象。原生支持自定义 registry 和 remote code，集合开放。`VLLM_USE_FASTOKENS` 还可替换 fast BPE 实现，不能只绑定 tokenizer.json 而忽略运行实现。
3. `vllm/config/model.py:735` 按架构选择 DeepSeek、Kimi 等 mode。`skip_tokenizer_init` 允许应用提交 ID，并不自动为约束后端补上 TI / LLTokenizer。
4. XGrammar：`vllm/v1/structured_output/backend_xgrammar.py:36`，Mistral 使用 RAW（Tekken）或 BYTE_FALLBACK；Plamo3 有专门入口；其余使用 `TokenizerInfo.from_huggingface`。不执行整条 HF 分词流水线。
5. Guidance：`backend_guidance.py:133` 只接受 TokenizersBackend（fast）或 Mistral Tekken；`159` 的原生分支对 HF 调用 `llguidance.hf.from_tokenizer`，对 Mistral 调用 `tokenizer.llg_tokenizer`。本项目新增的 `init_guidance_tokenizer` 不算原生能力。

### 按模型算法判断后端入口

| 算法 / tokenizer 外观 | 原生输入分词 | 原生 XGrammar | 原生 Guidance | 当前已发布 3.1 的真实边界 |
|---|---|---|---|---|
| HF byte BPE，ByteLevel decoder | 可加载有效 fast 配置 | 支持 BYTE_LEVEL 导入 | 可达，执行内嵌 HF canonical pipeline | 已覆盖 Qwen / DeepSeek 的具体配置，非所有 BPE 参数 |
| HF BPE + ByteFallback | 可加载有效配置 | 支持 BYTE_FALLBACK 导入 | decoder 可识别；其余语义仍需核对 | 尚未实现通用 BYTE_FALLBACK 输入 / forcing / 输出适配 |
| HF Unigram / SentencePiece | 库支持；取决于 fast / slow loader | slow SentencePiece 有独立入口；fast 由 vocab/decoder 推断 | 只有 fast 且 decoder 包含 ByteFallback/ByteLevel 才能通过当前 HF bridge；典型仅 Metaspace 不通过 | 当前独立 runtime 不是 Unigram 算法 |
| HF WordPiece | 库支持 | 可能导入 RAW；`##` 的上下文拼接和空格行为没有被 RAW 自动表达 | 典型 WordPiece decoder 被 HF bridge 拒绝 | 尚未适配；不能把“TI 构造成功”说成最终文本语义正确 |
| HF WordLevel | 库支持 | 可能导入 RAW；原 decoder 的词间分隔需另核对 | 无 ByteFallback/ByteLevel 的常见配置拒绝 | 尚未适配 |
| tiktoken slow wrapper，例如 Kimi-K3 | 官方 wrapper + trust_remote_code 可达 | 原生检测 vocab_files_names 中的 tiktoken；支持 BYTE_LEVEL / RAW | **vLLM 类型门禁拒绝 Kimi-K3**；库公开 from_tiktoken 不等于 vLLM 已使用 | 本轮仅适配原生可达 XGrammar；Guidance 原生不支持，保持不支持 |
| Mistral Tekken | 原生专门 mode | RAW | 专门 `from_mistral_tokenizer` | 未按此专门入口验收 |
| Mistral 非 Tekken | 原生专门 mode | BYTE_FALLBACK | 当前 vLLM 显式不支持 | 不能承诺两个后端均支持 |
| 任意 custom remote tokenizer / plugin | 类满足 protocol 即可能可达 | 需满足其导入识别条件或自有 hook | 需满足明确类型 / 专门接口 | 开放代码，必须做能力审计或适配，不可能自动兜底 |

### XGrammar 的“识别”不是完整 decoder 解释器

`sources/xgrammar/python/xgrammar/tokenizer_info.py:293` 按 ID 填充词表，保留词表空洞和模型 padding。fast 分支 `315` 从有效 backend JSON 检测，再在 `342` 用实际词表纠正 BYTE_LEVEL/BYTE_FALLBACK 检测。tiktoken 分支 `362`、SentencePiece 分支 `388` 分开处理。

`sources/xgrammar/cpp/tokenizer_info.cc:138` 只识别顶层 decoder 或一层 Sequence 中的 ByteLevel/ByteFallback；未识别则 RAW。它不执行 WordPiece cleanup、CTC 重复折叠、任意 Replace / Strip / Fuse。`190` 检测顶层或一层 normalizer Sequence 的 `Prepend("▁")`，`235` 检测顶层 Metaspace 的 prepend_scheme。任意嵌套 / 上下文 decoder 不能据此自动承诺正确。Python 的词表纠偏解决一部分实际模型，不是所有状态机语义的替代品。

### Guidance 的 canonical 基线有自己的变换

`sources/llguidance-v1.7.6/python/llguidance/hf.py:29` 复制实际 HF backend，关闭 padding/truncation，再序列化。不是只读磁盘原 tokenizer.json。

`toktrie_hf_tokenizers/src/lib.rs:75` 导入 Rust tokenizer 后：

- `81` 递归移除 **所有 Prepend normalizer**（注释写 prepend space，但实现没有只限空格）；
- `108` 递归将 Metaspace prepend_scheme 改成 Never；
- `132` 递归寻找 decoder 内 ByteFallback / ByteLevel；Replace 的单字符→空格仅用于识别词表空格载体；没有二者即报 `can't determine decoder type`；
- `186` added special 或尖括号包围的 token 使用 `0xff + token spelling` 的特殊表示；不能把 0xff 当普通混淆字节；
- `348` 对有效 UTF-8 调用内嵌 tokenizer encode(false)，无效 UTF-8 和 special 分段有额外路径；
- 内嵌版本与 Python 版本不同。不能用 Python Unicode 表替代 Rust 规则而直接宣称精确共轭。

因此 Guidance 证明对象应是**后端实际 canonical tokenizer**。对 Prepend / Metaspace 的云侧实现若照搬输入分词而不照搬上述原生变换，反而会不一致。显式 `no_forcing=true` 只能作为用户配置的有限证明条件，不能作为默认修复。

## 固定库的算子目录与关键可配置项

以下为 llguidance 实际内嵌 tokenizers 0.21.2 的 wrapper 目录。位置均相对 `report/work/scheme31_five_models/vendor/tokenizers-0.21.2/src`。Sequence 是组合器；允许无该步骤。参数只是会影响语义的主要项，offset-only 参数单列。

| 类别与源位置 | 算子 | 关键配置 / 一致性注意点 |
|---|---|---|
| models/mod.rs:63 | BPE | vocab、merges、dropout、unk_token、continuing_subword_prefix、end_of_word_suffix、fuse_unk、byte_fallback、ignore_merges。缓存容量只影响性能；dropout 是随机语义，必须另定义 RNG 耦合 |
| 同上 | WordPiece | vocab、unk_token、max_input_chars_per_word、continuing_subword_prefix；最长匹配和字符计数不能用字节数替代 |
| 同上 | WordLevel | vocab、unk_token；分词边界完全由前级决定 |
| 同上 | Unigram | vocab 中的 piece/score、unk_id、byte_fallback；最优路径、tie-break、未知串合并。0.21.2 序列化仅这些字段；本机 0.23.2 API 另有 alpha/nbest_size，不可自动认为内嵌版支持同语义 |
| normalizers/mod.rs:24 | BertNormalizer | clean_text、handle_chinese_chars、strip_accents、lowercase，含 Unicode 类别语义 |
| 同上 | Strip、StripAccents、Lowercase、Nmt | Strip left/right；Unicode 空白、音调去除、大小写可能改变长度 |
| 同上 | NFC、NFD、NFKC、NFKD | 分解、组合、重排，不能逐字符独立替换完成全部归一化 |
| 同上 | Precompiled | precompiled_charsmap；需要指定格式解析 / 转译，并保留字符串规则优先级 |
| 同上 | Replace、Prepend、ByteLevel、Sequence | Replace String/Regex 与 content；Prepend 字符串；ByteLevel 载体转换；顺序不可交换 |
| pre_tokenizers/mod.rs:30 | BertPreTokenizer、Whitespace、WhitespaceSplit、UnicodeScripts | 字符类别和词边界；UnicodeScripts 不是简单 ASCII 字母判断 |
| 同上 | ByteLevel | add_prefix_space、use_regex、trim_offsets（后者主要偏移）；载体字母表与原始 bytes 不同 |
| 同上 | CharDelimiterSplit、Punctuation、Digits、FixedLength | delimiter、分隔行为、individual_digits、length（原生计数单位） |
| 同上 | Metaspace | replacement、prepend_scheme(always/first/never)、split；首片上下文状态 |
| 同上 | Split、Sequence | String/Regex、invert、Removed/Isolated/MergedWithPrevious/MergedWithNext/Contiguous；regex 引擎/版本与 inline flags 都要保留 |
| decoders/mod.rs:29 | BPEDecoder、ByteLevel、ByteFallback | suffix / ByteLevel carrier / `<0xHH>` 合并；fallback 跨 token 无效 UTF-8 行为 |
| 同上 | WordPiece、Metaspace、CTC | prefix/cleanup；replacement/prepend_scheme；pad_token、word_delimiter_token、cleanup，含上下文状态 |
| 同上 | Replace、Fuse、Strip、Sequence | 字符串替换和组合、Strip 左右次数；部分依赖整个 token 列表，非每 ID 固定 bytes 可表达 |
| processors/mod.rs:20 | BertProcessing、RobertaProcessing | cls/sep 对应拼写和 ID、trim_offsets、add_prefix_space；pair 输入与单输入不同 |
| 同上 | ByteLevel、TemplateProcessing、Sequence | offset trim；single/pair 模板、special ID。调用 encode(false) 并不等于所有 postprocessor 逻辑不存在 |
| tokenizer/added_vocabulary.rs:16 | AddedToken | content、single_word、lstrip、rstrip、normalized、special；原文匹配→归一化→normalized 匹配的两阶段顺序，最长匹配、重叠及跳过 special 的配置 |

其他应绑定的有效设置：encode_special_tokens、有效 BOS/EOS/PAD/UNK 角色、additional special IDs、词表洞和 lm_head padding、有效 loaded added flags、truncation/padding、是否 add_special_tokens、pair 输入、decoder cleanup、skip_special_tokens、spaces_between_special_tokens，以及 chat renderer 产生的是文本还是带权限的 token/segment。训练器参数不直接属于部署算子。

## 方案3.1 当前能力与最小扩展方案

当前发布版仍是“受限算子组合实现”，不是通用 registry：`reference.py:34` 固定普通 BPE options（ignore_merges=false）；`frontend.py:158` 可信侧复用原生 normalizer/pretokenizer，但 added 只支持 single_word/lstrip/rstrip=false，normalized=true 仅在 identity normalizer 下；`scheme31_guidance_tokenization.py:328` 只导出 NFC/identity、若干 Split(Isolated,invert=false)+ByteLevel 和简单 added。GLM ignore_merges、MiniMax Removed/invert=true、Kimi tiktoken 均是本轮要补的真实缺口。

最小架构应保留四层，而不是逐模型复制：

1. **SourceAdapter**：调用原生 loader，绑定全部生效源文件，输出 effective snapshot / algorithm / control roles。HF、tiktoken、SentencePiece、Tekken 各自一个入口；remote code 需固定 hash，未知算法明确报部署能力缺口。
2. **OperatorRegistry**：按算子 type+参数识别，不按模型名识别。每个导出器产生混淆域 IR 与能力记录；组合器按原生先后顺序组织。部署拒绝未实现的 tokenizer 算子，与按未证明 schema 提前拒绝是不同事项；后者仍不新增门禁。
3. **CloudRuntime**：执行混淆域规则，不加载私有 π、不先解混淆再调用原 tokenizer。词表 ID、merge rank、Unigram score、控制 ID 保持；分类表、规则常量、字符串变换结果经离线转译。Guidance callback 必须覆盖实际 forcing；XGrammar 不需要重复执行 callback。
4. **NativeAdapter / evidence**：用原生有效 encode、后端 canonical、实际全位图和原生增量输出分别对照。按组合测试，不能用单算子通过代替所有组合通过。

| 适配组 | 最小实现 | 不能省略的检查 |
|---|---|---|
| BPE 参数 | 保留 ignore_merges 的 whole-piece lookup；prefix/suffix/unknown/fallback 分支独立；merge ranks 不变 | 两个不同 token 序列可解出同样文本，所以必须比较 ID；dropout 不能靠固定 seed 之外的假定证明 |
| tiktoken | 直接导入 ranks/regex/special 配置，保留 tiktoken pair 合并和完整 piece shortcut；可信 chat 使用官方 tokenize=True 权限分段；可信端直接执行原生 encode，再让云端对混淆 token bytes 片段复算 ID | Python wrapper encode kwargs、allowed_special、长文本切片；Guidance 原生不可达，不在本轮增补 |
| 字符分类预分词 | 用同版本原生引擎导出混淆后 Unicode 集合，按原生 split 行为组合 | 不能只交换 regex 字面量；casefold、Han、否定类、边界、inline flags 均可能受影响 |
| Replace / Unicode 归一化 | 导出混淆字符串 transducer；分解、重排、组合规则一起变换 | NFKC/NFKD 一对多；Lowercase 上下文/扩展；不能把 Python unicodedata 当 Rust 版本 |
| Precompiled | 解析固定格式的归一化表/机，并在输出和判别上做共轭 | 不可枚举有限测试字符串冒充完整规则导出；格式变更需版本绑定 |
| added flags | 导出 raw/normalized 两阶段匹配器、单词边界和空白谓词，保留优先级 | normalized token 本身的归一化，lstrip/rstrip 消耗输入，特殊 ID 与输出跳过标记分离 |
| 原生可达的 SentencePiece / Unigram | 仅对实际被目标后端正确接纳的配置实现加权格路径，保持 score/tie-break | fallback、unknown 融合、字符计数；原生拒绝的 WordPiece/Metaspace 等不补支持 |
| 原生已支持的 decoder / postprocessor | 保留原生实际使用的状态与模板 ID/顺序 | WordPiece/CTC 等若仅被导入RAW而文本语义错误，列为原生缺口，不把修复它们列入本项目 |

有限证明可统一写为每层存在状态关系 R，使混淆输入下得到相同 ID/控制结果、状态保持 R，文本产出是原产出的 π 像；组合后由归纳得到等价。这里归一化本身不必可逆，但对应混淆算子必须与原算子共轭。输出历史、RNG、Unicode/regex版本、特殊权限都属于状态或配置，不能从证明中删除。

## 工程量估算

以下为设计+实现+单元/差分验证的人日估算，假定已有当前基础，单名熟悉该代码的工程师；不是性能承诺，也不含正式模型/NPU、多模态全流程或任意 custom code。组间共享基础，不能机械相加。

| 工作包 | 增量人日 | 置信度 / 边界 |
|---|---:|---|
| 能力 registry、版本绑定、组合 IR 与测试基架 | 5–8 | 中；必须先统一 effective snapshot |
| 当前五模型需要的 BPE ignore_merges、Split 行为、tiktoken adapter | 8–15 | 中；Kimi只适配原生XGrammar；Guidance不可达不扩展 |
| 全 added flags、两阶段归一化匹配 | 4–7 | 中；Unicode边界/空白与重叠为主要风险 |
| 常见 normalizer（完整四种 Unicode、Lowercase/Strip/Replace/Bert/Nmt） | 8–15 | 中低；需同版本原生规则导出 |
| 原生可达 Split / UnicodeScripts / regex flags 组合 | 8–15 | 中低；任意回溯/反向引用不应强称有限FSM |
| 原生已接纳的 Precompiled / SentencePiece / fallback 组合 | 8–15 | 中低；排除原生拒绝的仅Metaspace decoder组合 |
| 原生有效 Unigram / 专门loader及已支持postprocessor组合 | 8–15 | 低；先核实原生语义，不补原生不支持的算法/decoder |
| 组合 fuzz、错误路径、增量输出/forcing 全链路 | 8–15 | 中；不能只测词表表项 |

若只覆盖本次五个实际 tokenizer 在两个后端的原生支持范围（Kimi仅XGrammar），预计 2–4 周级增量可形成可审查版本。若扩展至固定vLLM两后端实际接纳且语义有效的全部内置组合，初步估计约 8–14 工程周，仍需先建立逐组合原生判定样本再收敛预算；不包括原生拒绝的 WordPiece/Metaspace 等，也不包括 Kimi Guidance 新增桥接。任意 vLLM plugin/remote tokenizer 没有有限“全自动覆盖”的工作量上界；这项不是本轮承诺。任何“部署新增小于300ms”结论仍须冻结实现后实测，不能从算子数或制品尺寸推导。

## Kimi-K3 专项证据

资产 `kimi-k3/source/tokenization_kimi.py:22` 继承 PreTrainedTokenizer；`:19` 指定 tiktoken.model；`:54` 包含 Han 与字符类交集、inline casefold 的 regex；`:107` 构造 `self.model=tiktoken.Encoding`；`:129` 将原始 token bytes 编成 ByteLevel carrier；`:318` 返回该词表。官方 tokenizer_config 的 auto_map 为 `[tokenization_kimi.TikTokenTokenizer, null]`，没有 fast 类；无 tokenizer.json。

XGrammar `tokenizer_info.py:127` 根据 vocab_files_names 中 tiktoken 字样识别，不要求对象属性必须叫 tokenizer；`:375` 通过空格编码判 BYTE_LEVEL。Guidance `backend_guidance.py:153` 的门禁会拒绝该 slow 类。llguidance 公开 `python_ext/src/py.rs:107` 的 `from_tiktoken(encoder,special_tokens,pattern,eos_token,n_vocab)` 只是库能力；本轮不扩展该入口。Mistral原生专门入口不能自动套到Kimi。

官方 chat `tokenize=True` 保留 segment 的 allowed-special 权限；`tokenize=False` 后拼接再统一分词会丢失权限边界。这是聊天渲染适配问题，与 ByteLevel carrier 表达无关；要继续复用原生 renderer/官方分段接口，不能只让普通文本样本通过就声称完整 chat 兼容。

实际固定官方代码加载探针已完成，见 kimi_native_loader_probe.json：slow TikTokenTokenizer，163840 个 ID，XGrammar BYTE_LEVEL、add_prefix_space=false、EOS=163585；BOS=163584、PAD=163839。原生 HF all_special_ids 为13个，而 tiktoken Encoding special map有256个；输入允许识别的特殊标记与输出 skip_special_tokens 角色不能混为一谈。Guidance 原生类型门禁拒绝；本轮不增加桥接。加载探针中的库 from_tiktoken 尝试仅说明公开库构造可用，不能计作原生 vLLM 支持或新增范围的测试通过。


## 本轮 tiktoken 依赖绑定闭环

可信 source 新增 `scheme31-native-dependencies.json`，严格内容为 `{"format":"scheme31-native-dependencies-v1","versions":{"tiktoken":"0.14.0"}}`，文件摘要纳入 source manifest。loader 在执行官方 Python loader 前检查文件绑定、格式和本机实际版本；加载后复核。该文件是可信中间制品，不改官方文件。云侧只保存其摘要，继续执行独立 byte BPE，不要求安装或检查 tiktoken。HF 源不增加这项检查。

source 模块10项单元通过，实际最新 probe 为 `kimi_tiktoken_dependency_probe.json`：XGrammar 163584普通ID输出字节全量零差异；256个输入special、13个输出special；模拟运行库版本改变能明确拒绝。Guidance仍为原生不支持。本段是定向功能证据，不是整轮冻结测试或性能验收。
