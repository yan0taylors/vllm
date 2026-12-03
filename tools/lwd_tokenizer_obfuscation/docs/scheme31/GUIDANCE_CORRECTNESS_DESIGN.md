# 方案3.1 Guidance 正确性增补设计

2026年11月19日，待用户检查，暂不提交。本文接续两后端公共制品与原生单后端生命周期设计；历史实验的失败数字保留在原结果文件中，本轮结果另存。

## 1 本轮决策

沿用 T05 的 **132 字节可动子集**，固定 `<`、`>`。`jf_casefold_cjk134` 是历史策略族名称，134 不是当前制品实际改变的字节数。当前测试制品 profile 为 `22a4652f-fb3f-4dda-bfb3-22d90348e7fe`，允许移动132字节，实际随机置换改变115字节；这些数量含义不同。π未改变，原XGrammar制品的基础tokenizer可以复用。

新增实现全部位于独立Python模块及离线规则文件，不修改 XGrammar 或 llguidance Rust 核心。保留 Guidance 默认 forcing、默认 slicer、原生 Matcher、回滚、编译任务线程池和单后端生命周期。没有把“尚未证明”变成在线输入白名单。

## 2 为什么需要 Guidance 专用适配

XGrammar 的本项目适配通过 TokenizerInfo 获得各ID的字节表示；Guidance 除了读取词表，还会对可强制输出的字节重新分词。原桥接回调只对整段执行BPE，遗漏原生归一化、预分词、added token识别，所以文本还原相同仍可能产生不同ID。例如两个空格加 `hello` 曾选出不同的空格token，不能以最终显示文本相同判定一致。

本轮先补足这个回调，但这不能解决所有反例：URI IPvFuture 的字面 `v`、Unicode 属性集合及 Unicode 大小写轨道属于**约束语义差异**，必须另行改写。中文可以继续混淆；保持UTF-8合法及基本CJK区间，不等于保持所有Unicode属性。

## 3 模块与接口

| 模块 | 接口或产物 | 修改目的 |
|---|---|---|
| `scheme31_guidance_tokenization.py` | `build_guidance_tokenization(source_dir, runtime, permutation)`；`GuidanceTokenization(document, runtime)` | 可信侧导出完整分词所需的混淆坐标规则；云侧forcing回调按规则得到原数值ID |
| `scheme31_guidance_runtime.py` | `build_guidance_tokenizer(..., tokenization_document=None)` | 将混淆词表和完整回调交给公开LLTokenizer接口；保留原生forcing和slicer |
| `scheme31_guidance_formats.py` | `rewrite_guidance_format(name, permutation)` | 固定1.7.6原生URI规则，仅映射不闭合的IPvFuture字面v；不近似重写URL语义 |
| `scheme31_guidance_unicode.py` | `rewrite_unicode_regex`、有界集合缓存 | 用固定版本原生属性集合、大小写轨道和集合运算得到精确π像，再压缩为字符区间 |
| `scripts/export_guidance_unicode_rules.py` | 公共 `guidance_unicode_0_8_5.json.gz` | 从固定官方regex-syntax源码导出规则，核对Cargo.lock摘要；无π、可跨模型复用 |
| `scheme31_guidance_frontend.py` | 既有六类约束入口 | 接入格式和regex语义转译；JSON pattern按其原生入口语义处理，保留结构、引用和组合 |
| backend artifacts、route、router、startup、catalog、identity | Guidance独立 `tokenization` 描述项 | 按模型共享基础制品；仅选中Guidance后校验并绑定该附加文件，不改变原生后端选择 |
| `scheme31_guidance_debug.py` | 实际全位图、消费、终止和错误状态比较 | 保留默认关闭的可信域诊断；原生失败与单侧失败分开记录，不输出跨域证书 |

相较本轮开始前的两后端工作树，vLLM没有新增核心修改。累计未提交的vLLM接入仍为4个文件、78行增加：Guidance后端6行tokenizer hook，其余72行是已完成的路由生命周期接入。两核心源码及版本不变。

## 4 离线与在线流程

离线可信程序先复用公共π、混淆词表和输出视图，然后按实际部署配置准备候选后端。XGrammar沿用原小配置。Guidance新增 `guidance-tokenization.json`，内容为混淆坐标下的归一化表、预分词字符类和added token拼写/ID，绑定profile、基础制品摘要、π承诺、原tokenizer摘要及解释软件版本。

原生Guidance内嵌tokenizers与Python tokenizers不是同一版本。离线语义查询必须来自固定Guidance公开LLTokenizer接口中的原生实现，不能用Python `unicodedata`或不同版本Unicode表代替。Python侧仅利用显式字符区间执行混淆预分词，不让其自行选择原始Unicode属性语义。

生成结果按模型组织：`tokenizers/<digest>/`和`text/`共享；`grammar/configs/<digest>.json`保存后端小配置；`grammar/tokenization/<digest>.json`保存Guidance专用分词附加制品。不同显式/auto清单引用同一内容地址，不重复存公共大词表或相同附加制品。π及可信索引不进入云侧目录。

云侧显式指定Guidance时绑定对应配置和附加文件；auto启动只加载公共制品和候选索引。首个约束请求由可信侧用**原schema**执行原生选择、进行对应改写、发送绑定的后端字段；云侧选中同一后端后才增量加载该后端的附加制品。原生后端构造仍按原生命周期触发。后续请求复用原生后端，独立创建Matcher，不增加逐请求后端切换。

普通请求不加载或执行约束改写、Unicode展开、Guidance分词附加制品或Matcher。未使能混淆时保持原生tokenizer及推理路径。

## 5 各项修改为何必要

**空格、NFC和特殊标记。** 单段BPE把两个空格和后续文本作为错误的分词片段；完整回调先按原added token边界处理，再做共轭归一化、共轭预分词和原排名的混淆BPE。因每个阶段都对应原阶段，其输出ID序列相同。当前部署适配器针对已检查的Qwen NFC或identity、Split/ByteLevel BPE及简单added token配置；其他模型tokenizer流水线需要独立部署适配，不能声称所有模型已天然支持。

**URI。** 原格式隐含IPvFuture前缀 `v`，直接保留format会在混淆域仍接受v而非π(v)。独立模块取官方完整URI regex，只替换该不闭合字面量；其他ASCII字符类已经在当前π下闭合。输出带首尾锚定的pattern；已有pattern时追加allOf保持交集，不覆盖原pattern或移动已有引用节点。若π(v)=v则保留原format。本轮按用户20ms门槛评估该路线；若必须固定v/V，须创建新的130字节子群profile并重制制品，不能修改现有π文件。

**Unicode属性和大小写。** 例如 `\p{L}` 不能原样留在混淆schema；把完整原生字符集合取π像才等价。`(?i:k)`必须先得到包含Kelvin符号等成员的完整原生轨道，再映射；只改字面k或保留i会再次按混淆字符的原生轨道扩大集合。实现先完成原集合语义及大小写闭包，再映射，生成的原子局部关闭i，保留其他标志的作用域。JSON `\d/\w`与独立regex的同名类按各自入口处理。

**原生缺陷与不支持语法。** 比较目标是固定1.7.6实际行为，不是替后端修正规范。原生拒绝的无效UTF-8字节类不得经fallback改成合法Unicode语言；Unicode边界断言、扩展标志、属性别名等按实际原生编译结果记录。两个方向都要检查错误状态，不能用“原生失败”掩盖混淆侧单独成功。

## 6 一致性结论的边界

一般FSM在字面量、精确字符集合、串接、选择、重复等运算上的π同态结论成立，不局限于有限枚举。JSON数字边界、multipleOf、精确改写的pattern与length、合法allOf等可在原生实际语义条件下作组合证明。递归CFG本身不阻碍终结符映射。

实际逐token位图还要求完整分词回调共轭、特殊ID及EOS对应、默认slicer不改变接受集合、原生控制状态和资源限制对应。有限用例不构成任意schema/任意前缀/任意并发历史的完整证明。详细论证见 `GUIDANCE_CORRECTNESS_PROOF.md`；已发现反例、原生错误和专项回归均进入本轮结果。

thinking、工具约束、多模态装配、stop和MTP继续复用既有ID/混淆字节控制路径。本轮回归不等于已验证所有模型reasoner、所有工具结构节点、真实27B多模态或910B3 MTP前向。对影响采样ID、终止或回滚的功能仍必须验证；只影响返回排版的处理可留可信侧。

## 7 性能评估口径

格式门槛比较同一已初始化词表下，在线改写、请求序列化、原生LLMatcher构造三项之和相对原生的增量；首个规则加载、新schema及重复schema分别记录。Guidance没有XGrammar式CompiledGrammar缓存，重复schema不应标成该类缓存命中。

Unicode字符类和casefold单列公共规则冷加载、字符集合首次映射及命中缓存后的改写、原生编译增量和生成regex体积。离线导出及分词附加制品加载另列，不能把它们混入每请求开销。组件测试不代表整机TTFT、吞吐或新请求小于300ms的完整部署验收。

备选方案包括：离线预生成当前profile常用类别的π像、可信会话启动时预热公共规则、按profile有界缓存重复集合、或进一步固定大小写异常轨道关联字节。最后一种会牺牲混淆范围；为了保持全部Unicode属性，简单固定v/V远远不够，不能当通用替代。
