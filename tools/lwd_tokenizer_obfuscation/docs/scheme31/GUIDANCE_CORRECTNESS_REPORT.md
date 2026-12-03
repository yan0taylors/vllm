# 方案3.1 Guidance 正确性适配与验证报告

本轮已完成独立模块适配、有限一致性论证、编码和回归。保持两后端公共制品复用、显式及auto选择、原生单后端生命周期；没有修改XGrammar或llguidance核心。修改仍在方案3.1配对分支，未commit、未push，等待检查。

## 1 六项审阅意见的结论

**当前使用132字节可动子集。** 原报告把历史策略族名 `jf_casefold_cjk134` 简写为当前134字节方案，表述错误。T05已经固定 `<`、`>`，可移动集合为132字节；当前随机实例实际改变115字节。本文修正名称，π和基础tokenizer不变。

**分词回调只是部分反例的原因。** XGrammar的本项目路径读取ID对应的bytes；Guidance还会在forcing中对必然输出的字节重新分词，因此需要完整归一化、预分词、BPE和added token识别。过去只有单段BPE回调，导致还原文本相同、ID不同。另有URI字面v、Unicode属性和Unicode casefold三类独立语义问题，不能归因于分词回调。

**format路线满足本轮20ms门槛。** 七类代表schema共133次A/B组件测量中，在线改写、序列化和原生LLMatcher构造的最大增量为17.049ms；没有触发缩小置换范围的条件，继续保留132字节方案。该结果不代表任意schema或任意硬件的最坏上限。

**Unicode字符展开已实测。** 公共规则冷加载12.847ms；单次word集合映射3.329ms、Letter集合2.519ms，集合缓存命中降至约0.002–0.003ms。完整“改写＋编译”的增量另见第4节，不能用纯集合映射时间替代整个请求成本。

**casefold展开开销较小，并有更小置换的备选。** Kelvin轨道映射0.013ms；三类casefold请求的完整组件增量中位数约0.055–0.883ms，首次还需公共规则加载。另给出16字节子群设计，可避免常用Unicode类和i语义展开，但混淆覆盖明显缩小，尚未集成，不替换本轮132字节方案。

**不采用修改核心的方案。** 规则导出、语义改写和forcing回调均用独立模块及公开接口实现。相较本轮开始前的两后端工作树，vLLM新增修改为0行。

<!-- pagebreak -->

## 2 实现流程与边界

离线可信程序沿用同一π和混淆词表，为Guidance增加独立分词规则制品。制品保存混淆坐标下的NFC分解、排序、组合、预分词字符类和added token拼写/ID；不含π或原词表。公共Unicode规则包无π，可跨模型复用。

```text
可信离线：原tokenizer + π
          → Guidance公开原生接口查询规则
          → 混淆分词附加制品

可信在线：原schema → 原生选择后端 → 对应语义改写
          → 混淆schema + 绑定的后端字段

云侧：公共混淆tokenizer + 选中后端的附加制品
      → 原生LLTokenizer与LLMatcher → 原生位图与采样
```

显式Guidance在启动接入中验证并绑定对应制品；auto启动只加载公共制品和候选索引，首个约束请求确定后端后增量加载。原生后端构造仍按既有生命周期触发。普通请求不触发文法或Unicode改写，也不加载Guidance分词附加制品。

新增分词制品737,990字节；公共Unicode压缩包126,736字节。清单通过独立tokenization描述项引用分词制品，在模型目录按内容摘要共享，显式Guidance与auto不重复保存它。缺少附加制品直接拒绝加载，不能退回旧单段BPE回调。错误profile、基础制品或π承诺在绑定检查中拒绝。

可信侧默认不做A/B，也不为改写普通约束读取这份大文件；仅开发debug加载它构造本地对照。调试开关不参与制品唯一性，不产生证书或跨域在线制品。云侧只读公开制品，π仍只保留在可信域。混淆语义表可以被分析，不构成密码学保密承诺，隐私目标仍是常规服务链路不呈现原始prompt和输出明文。

### 完整分词回调为何能保持ID

两个空格加hello，原生先按预分词规则分段；旧回调直接整段BPE会选出不同空格ID。本轮按added token边界、共轭NFC、共轭预分词、原merge排名的混淆BPE顺序执行。各阶段保持对应关系后，输出数值ID序列一致。

Guidance1.7.6内嵌tokenizers与当前Python tokenizers并非同一版本。因此规则导出调用实际Guidance公开LLTokenizer，而非Python unicodedata或另一版本的隐含属性表。当前部署适配器覆盖已检查的Qwen Split/ByteLevel、NFC或无归一化及简单added token配置；其他模型的tokenizer流水线仍需独立适配。

<!-- pagebreak -->

## 3 约束改写与有限一致性论证

**URI。** 官方1.7.6规则中，IPvFuture隐含字面v在当前π下不闭合。本轮取完整原生URI regex，仅将该字面改为π(v)，其余闭合ASCII集合和固定结构不变。输出锚定pattern；若原schema已有pattern，则追加allOf保持交集，保留原引用索引。π(v)=v时直接沿用format。当前实例π(v)=k；不把URI近似成通用URL正则。

**Unicode和casefold。** 原生字符集合S应替换成完整π像，不能保留类名，也不能只改区间端点。对i模式，先用固定原生规则求完整casefold轨道，再映射，生成的原子局部关闭i以防二次折叠。JSON pattern的d/w按原生ASCII入口处理，独立regex及Lark使用其实际Unicode语义。跨代理码点空洞的表区间按原生规则排除代理码点。

**一般FSM可以作结构归纳。** 双射与串接、并、重复、交集及同一全集下的补集交换。对完整解析的字符原子取精确像并保留算子，就得到L′=π(L)，不局限于有限枚举。递归CFG可按推导树对应；Guidance数字边界、multipleOf、pattern与length及合法allOf等按其实际原生节点语义组合。

**语言等价还不足以独自证明实际位图。** 还要求完整分词回调共轭、EOS和特殊ID一致、原生控制动作对应，且两边不发生单侧资源耗尽或后端优化缺陷。对这些前提成立的族，任一共同ID前缀后的可行ID集合一致；固定实现再以真实全位图、消费、停止和回滚回归验证。

| 范围 | 本轮结论 |
|---|---|
| 完整解析的字面量、字符集合、选择、连接、重复 | 有限族结构证明；覆盖一般FSM，不是仅枚举 |
| 已适配Unicode类、casefold、集合运算和flag作用域 | 使用固定原生语义转译；专项及完整词表回归通过 |
| 数字bounds、multipleOf、合法allOf、pattern与length | 保留原生组合；有限论证与实际覆盖 |
| URI与已有pattern、length、allOf、nullable | 精确原生规则改写；实际位图及HTTP回归 |
| 未完整解析的扩展语法、控制参数、任意imports组合 | 继续进入原生流程测试，未声明全范围证明，不新增范围门禁 |
| 任意schema、任意前缀、任意限额与并发历史 | 本轮不作普遍一致性承诺 |

更小的16字节备选保留517个已导出的原生类并与2938个casefold轨道相容；13个生成元检验支持组内组合闭合。其中文可动范围仅U+5000至U+8FFF，共16,384字，U+4E2D“中”等不变。它仍需要原词表、callback及原生优化验证，当前仅提供设计与生成元证据。

<!-- pagebreak -->

## 4 实测时延与20ms门槛

本机CPU环境、完整248,320词表，所有功能测试结束后串行计时。两侧使用相同原生选项；保留默认forcing与slicer。组件范围是改写、请求/文法序列化、原生LLMatcher构造；不含路由、原生请求预校验、词表初始化、首张位图、模型、网络。Guidance每次创建Matcher，重复schema不是XGrammar式CompiledGrammar缓存命中。

| format场景 | 首次增量ms | 重复中位数ms | 重复最大ms |
|---|---:|---:|---:|
| 单一URI | 1.128 | 0.041 | 0.062 |
| URI加pattern及length | 17.049 | 0.058 | 0.097 |
| URI加既有allOf | 0.067 | 0.064 | 0.117 |
| nullable URI | 0.023 | 0.046 | 0.102 |
| Agent工具参数含URI及引用 | 0.019 | 0.075 | 0.163 |

另测email/uuid控制组。每类1次首次、9次新schema、9次重复schema，共133组；全体最大增量17.049ms，小于20ms。只有第一组是进程全冷；URI加pattern首次包含公共Unicode规则首次加载，其余行是该场景首次。**本轮不改π，不重制130字节子群。**

| Unicode或casefold场景 | 集合冷缓存增量中位数ms | 集合热缓存增量中位数ms | 冷缓存最大ms |
|---|---:|---:|---:|
| Unicode word | 5.515 | 2.828 | 5.822 |
| Unicode Letter | 5.053 | 2.521 | 5.324 |
| Unicode负Letter | 5.255 | 2.605 | 5.335 |
| Kelvin casefold | 0.055 | 0.046 | 0.177 |
| 拉丁casefold及集合运算 | 0.883 | 0.857 | 0.934 |
| scoped casefold | 0.111 | 0.054 | 0.147 |
| Agent Unicode标识符pattern | 14.076 | 8.861 | 14.239 |

此表已包含后续原生编译，公共规则冷加载12.847ms另列；首次请求不能忽略它。以本轮最慢标识符场景的最大增量加冷加载，合计估算27.086ms。这是两组件之和，不是一次端到端请求实测。仅字符集合映射：word为3.329ms、Letter为2.519ms、Greek为0.045ms、Kelvin轨道为0.013ms。

分词规则离线导出一次约7.526s。读文件、摘要、JSON解析和callback构造，9次中位数16.717ms、最大66.829ms；属于后端加载成本，不是逐请求或逐token重复成本。未将这些数据当作新请求小于300ms、平均TTFT小于3s或吞吐劣化小于5%的整机验收。

<!-- pagebreak -->

## 5 功能结果与仍有的限制

最终冻结源码上，606个测试方法通过，0失败、0错误；2个既有Cohere依赖子用例跳过。Guidance修复HTTP检查20项、两后端生命周期检查40项全部通过，共8个CPU服务生命周期。输入ID、输出ID、还原文本及finish reason均按对应场景核对；显式及auto制品共用、未选中后端不加载、原生冲突和失败处理均通过。

| 完整词表覆盖结果 | 修复前 | 本轮 |
|---|---:|---:|
| 采样前缀一致通过 | 223 | 241 |
| 实际位图差异 | 20 | 0 |
| 原生编译拒绝 | 12 | 12 |
| 原生序列化拒绝 | 15 | 15 |
| 两侧一致触发原生运行错误 | 0 | 2 |
| 总用例 | 270 | 270 |

本轮覆盖54类、4,129个ID前缀，比较每个前缀的完整248,320-ID位图；没有因“尚未证明”提前拒绝。相同profile下，原20个差异中18个成为采样一致正例，2个修复了ID差异后显露原生运行错误。不能把这些错误计入成功生成。

**原生错误例一：普通regex中写入think特殊标记。** 原生forcing选中真实特殊ID248068，普通字面规则随后拒绝该特殊token。本轮混淆侧也选中相同ID并发生相同消费失败；保留原生行为，不关闭forcing来掩盖问题。

**原生错误例二：非NFC的cafe加组合重音字面量。** 原生完整分词器先规范化成café，其选中token与文法保留的未规范化字面量不一致，导致消费失败。本轮两侧选中ID、错误状态及消费返回一致。错误文字包含各自字节，不要求原错误字符串逐字相同。

另外补回归：无效UTF-8字节类不得在fallback中被改写成合法Unicode；部分扩展模式换行仍由原生拒绝；固定版本属性表达式中的已确认原生缺陷按其实际行为对应。原生拒绝、单侧拒绝和位图差异分别记账。

仍待验证：任意复杂扩展语法和资源上限组合、全部模型tokenizer流水线、全部reasoner/tool parser真实模型、完整多模态前向、正式27B模型和910B3真实MTP前向。已有thinking、stop、max_tokens、工具装配、投机验证和回滚单测保留通过；不据此宣称正式MTP和所有多模态模型已验收。

第一次测试期间发生源码修正，软件绑定拒绝和源码快照失效正确触发；该轮未作为验收。最终报告只引用重新冻结后通过的测试与独立计时。

<!-- pagebreak -->

## 6 修改位置与复现入口

| 独立模块或文件 | 本轮作用 |
|---|---|
| scheme31_guidance_tokenization.py | 467行，离线规则导出、绑定检查、完整混淆forcing回调 |
| scheme31_guidance_unicode.py | 558行，固定Unicode语义、集合运算及casefold转译 |
| scheme31_guidance_formats.py | 108行，官方URI规则快照、精确字面转译 |
| scheme31_guidance_frontend.py | 将新语义模块接入六类入口，保留原生判断边界 |
| backend artifacts及route/router | Guidance独立附加文件、延迟加载、环境清理与失败回退 |
| startup及catalog/identity | 模型目录去重、制品完整性和选中后端的软件绑定 |
| guidance debug及测试脚本 | 全位图/错误状态诊断、270例覆盖、HTTP及隔离计时 |

vLLM相较本轮开始前无新增修改。累计待提交接入为sampling_params.py增加20行、tokenizer_obfuscation.py增加38行、structured_output/__init__.py增加14行、backend_guidance.py增加6行；前三项是既有两后端生命周期接入，最后一项是公开tokenizer hook。XGrammar和llguidance核心均为0行修改。

部署沿用统一可信生成程序，示例CPU小模型命令如下；真实模型替换已有模型和硬件参数。输出公开模型目录需要人工搬运，π目录留在可信域。

```sh
"$SCHEME31_PY" -m mixed_tokenizer.scheme31_prepare_startup \
  --demo "$SCHEME31_BASE" \
  --source-tokenizer "$SCHEME31_SOURCE" \
  --output "$SCHEME31_RUN/guidance-catalog" \
  --model "$SCHEME31_NATIVE_MODEL" \
  --dtype float32 --max-model-len 512 \
  --structured-outputs-config '{"backend":"auto"}'
```

完整带命令行步骤见GUIDANCE_CORRECTNESS_DEPLOYMENT.md；模块与逻辑流程见GUIDANCE_CORRECTNESS_DESIGN.md；证明见GUIDANCE_CORRECTNESS_PROOF.md；16字节备选见GUIDANCE_UNICODE_ALTERNATIVE.md；原始结果与全部源码摘要见GUIDANCE_CORRECTNESS_RESULTS.json及其evidence文件。

本轮仍基于prototype文档HEAD `5f7d4ba415e5747536fd16d86876187a80ccd4fe`、vLLM功能HEAD `45f5d321c3c576599f0e2cade9168c40531d4a00`；分别位于demo/scheme3.1和demo/scheme3.1-structured-output。未改PAIRINGS.json，不产生新功能配对点，待用户检查后再提交。

固定版本依据：[Guidance1.7.6源码](https://github.com/guidance-ai/llguidance/tree/v1.7.6)、[原生格式规则](https://github.com/guidance-ai/llguidance/blob/v1.7.6/parser/src/json/formats.rs)、[Tokenizer公开接口](https://github.com/guidance-ai/llguidance/blob/v1.7.6/python/llguidance/_tokenizer.py)。规则包按Cargo.lock中的regex-syntax0.8.5摘要导出；实际实现和测试证据绑定本轮源码快照。
