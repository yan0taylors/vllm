# Guidance 1.7.6 实际位图覆盖记录

结论：当前增量已能让已证明及未证明范围进入真实原生编译和逐token位图比较；默认配置仍存在实际不一致，不能作为XGrammar版本的等价替换。测试没有新增“尚未证明就拒绝”的门禁。

## 测试口径

- 基线A：原始HF tokenizer经`llguidance.hf.from_tokenizer`建立真实原生LLTokenizer；不是原始RAW包装器。B：混淆完整词表、原ID与公开LLTokenizer包装接口。词表宽度248320。
- 原生vLLM `serialize_guidance_grammar`生成两侧语法，实际LLMatcher首次编译；按相同Token ID前缀比较完整位图，并比较consume结果、accepting、stopped与stop_reason。计算位图/consume后的原生错误单独记录，不能作为“两侧一样所以通过”。
- 共54类，每类5例，共270例；沿用XGrammar阶段32类160例，加Guidance补充22类110例。不是270种唯一schema，更不是所有输入前缀穷举。每例包含预选合法候选路径和反向探针；JSON转义探针有原生会拒绝的拼写，结果保留拒绝位置。
- `PASS_SAMPLED`只表示实际走到的前缀位图与状态一致。路径两侧同拒绝只计为一致拒绝，不宣称该候选输出符合原生文法。每例上限512前缀，本次未触发预算截断。
- A/B开发诊断默认不开启，无在线证书或跨端验收制品。未知schema关键字保留给原生编译器裁决，native错误与混淆差异分栏。
- 辅助控制实验在两侧都显式加入`%llguidance {"no_forcing":true}`；JSON节点转换为原生Lark的`%json`子节点。此举是定位forcing影响的双侧实验，不是默认原生JSON服务的通过证据，也未改生产默认配置。

## 汇总

| 模式 | 用例数 | 逐前缀观察数 | 有限样本一致 | 实际位图不一致 | 原生编译/序列化不支持 |
|---|---:|---:|---:|---:|---:|
| 原生默认forcing | 270 | 3917 | 223 | 20 | 27（12编译、15序列化） |
| 两侧显式no_forcing辅助控制 | 270 | 3929 | 228 | 15 | 27（12编译、15序列化） |

在243个本轮原生可编译用例中，默认223例观测一致、20例出现差异。新增整数/小数multipleOf、多分支allOf、pattern+length、format+length六类各5例全部观测一致。关闭双方forcing后，仅5个canonical回调反例消失；URI6例、Unicode类别6例、Unicode大小写3例仍不同。

## 54类逐类结果

每行分母为5。原生拒绝由A已经报错的12个编译错误和15个入口序列化错误构成，不能记为方案3.1混淆反例。✅只标记该行5例实际观测全匹配，不代表范围定理成立。

| 类别 | 默认一致/5 | 默认差异/5 | 原生拒绝/5 | no_forcing控制一致/5 |
|---|---:|---:|---:|---:|
| JSON标量 | ✅ 5 | 0 | 0 | 5 |
| 属性名与required | ✅ 5 | 0 | 0 | 5 |
| 额外属性 | ✅ 5 | 0 | 0 | 5 |
| 数组元素与个数 | ✅ 5 | 0 | 0 | 5 |
| 数组前缀元组 | ✅ 5 | 0 | 0 | 5 |
| 字符串长度 | ✅ 5 | 0 | 0 | 5 |
| JSON pattern | ✅ 5 | 0 | 0 | 5 |
| 常见format | 4 | 1 | 0 | 4 |
| 网络format | ✅ 5 | 0 | 0 | 5 |
| Pointer等扩展format | 0 | 0 | 5 | 0 |
| 数字上下界 | ✅ 5 | 0 | 0 | 5 |
| anyOf | ✅ 5 | 0 | 0 | 5 |
| 不相交oneOf | ✅ 5 | 0 | 0 | 5 |
| type联合 | ✅ 5 | 0 | 0 | 5 |
| 局部引用 | ✅ 5 | 0 | 0 | 5 |
| 递归引用 | ✅ 5 | 0 | 0 | 5 |
| json_object入口 | ✅ 5 | 0 | 0 | 5 |
| 空/开放schema | ✅ 5 | 0 | 0 | 5 |
| patternProperties | ✅ 5 | 0 | 0 | 5 |
| propertyNames | 0 | 0 | 5 | 0 |
| 对象属性个数 | 4 | 0 | 1 | 4 |
| 注解元数据 | ✅ 5 | 0 | 0 | 5 |
| 一般FSM正则重复 | ✅ 5 | 0 | 0 | 5 |
| 显式Unicode集合及空白 | 4 | 1 | 0 | 4 |
| 正则扩展 | ✅ 5 | 0 | 0 | 5 |
| 原生GBNF转换入口 | ✅ 5 | 0 | 0 | 5 |
| Lark基本语法 | 4 | 0 | 1 | 4 |
| 递归CFG | ✅ 5 | 0 | 0 | 5 |
| 旧structural_tag | ✅ 5 | 0 | 0 | 5 |
| XGrammar新structural_tag格式 | 0 | 0 | 5 | 0 |
| XGrammar Token/ExcludeToken语法 | 0 | 0 | 5 | 0 |
| XGrammar专有宏/属性 | 0 | 0 | 5 | 0 |
| Guidance整数multipleOf | ✅ 5 | 0 | 0 | 5 |
| Guidance小数multipleOf | ✅ 5 | 0 | 0 | 5 |
| Guidance数字多分支allOf | ✅ 5 | 0 | 0 | 5 |
| Guidance对象多分支allOf | ✅ 5 | 0 | 0 | 5 |
| Guidance pattern与长度组合 | ✅ 5 | 0 | 0 | 5 |
| Guidance format与长度组合 | ✅ 5 | 0 | 0 | 5 |
| URI IPvFuture固定v | 0 | 5 | 0 | 0 |
| JSON ASCII d/w简写 | ✅ 5 | 0 | 0 | 5 |
| 原生Unicode d/w/s/p谓词 | 0 | 5 | 0 | 0 |
| Unicode忽略大小写 | 2 | 3 | 0 | 2 |
| canonical forcing回调 | 0 | 5 | 0 | 5 |
| Guidance Lark递归 | ✅ 5 | 0 | 0 | 5 |
| Lark正则交集/否定 | ✅ 5 | 0 | 0 | 5 |
| Lark内嵌JSON | ✅ 5 | 0 | 0 | 5 |
| Lark suffix/max_tokens | ✅ 5 | 0 | 0 | 5 |
| Lark substring_chunks | ✅ 5 | 0 | 0 | 5 |
| Lark内置imports | ✅ 5 | 0 | 0 | 5 |
| 原生choice入口 | ✅ 5 | 0 | 0 | 5 |
| JSON转义探针 | ✅ 5 | 0 | 0 | 5 |
| Lark命名特殊token | ✅ 5 | 0 | 0 | 5 |
| Lark数字token引用 | ✅ 5 | 0 | 0 | 5 |
| 参数文法去重序列 | ✅ 5 | 0 | 0 | 5 |

## 五个可复现反例与最小后续适配

### 1. 强制前缀重新分词不是纯词表查询

请求：`{"structured_outputs":{"regex":"  hello"}}`（两个前导空格）。当前真实词表上，初始位图A允许ID220而B不允许；B允许ID256而A不允许。原生HF预分词与B的单segment BPE对空白分组不同。Guidance即使没有启用跳跃解码，也会在`compute_bitmask`内部对强制字节串canonical tokenize，因而回调结果直接改变可采样ID。`    def fn`、特殊token拼写、NFC组合字符以及`  git status`也出现反例。
最小修复方向：为回调补齐与原HF normalizer、pretokenizer、added-token识别等价的混淆域实现，不能只传混淆词表/merges。本次仅实现包装接口并保留反例；未偷偷关闭forcing。双侧no_forcing使这5例观测匹配，仅用于定位。

### 2. URI隐含的IPvFuture前缀v

请求：`{"structured_outputs":{"json":{"type":"string","format":"uri"}}}`，候选`"http://[v1.a]"`。在已接受字节前缀`"http://`后，完整mask中A允许ID16042、B允许ID31439，两者相反。Guidance URI原生规则含固定ASCII字符`v`，当前134分组允许它移动；保持`format:"uri"`原字段不能把这一隐含常量同步改写。
最小修复方向：将v/V固定为当前分组的额外约束，可以修复此已知原因而不影响先前子群证明；仍需复测完整URI语言。另一条路是把该版本原生format规则提取为显式正则后按集合转译，并证明其与原生组合/长度处理一致。不得将“某些URI样本通过”写成全部format闭包。

### 3. standalone Unicode词/数字/脚本类别

请求：`{"structured_outputs":{"regex":"\\w+"}}`。初始完整mask就不同，例如ID173在A不允许/B允许，ID175相反。standalone Guidance使用Rust Unicode词类别，134映射保持UTF-8合法和基本CJK集合，并不保持全部Unicode字母、数字或脚本分类。`\d+`、`\p{Greek}+`、`\p{L}+`也测到差异。JSON pattern的d/w在Guidance中会转为ASCII，因此单列5例全部观测一致，不能把两种入口混用。
最小修复方向：绑定Rust regex-syntax对应版本的真实Unicode字符集合，将完整集合求π像后压成区间，替换谓词。不要用Python另一版本Unicode数据库就宣称与Rust完全一致；完整集合转换应按profile缓存。

### 4. Unicode空白不等于JSON的ASCII空白

请求：`{"structured_outputs":{"regex":"\\s+"}}`，候选含NBSP U+00A0。初始mask中ID126在A允许/B不允许，ID137相反。UTF-8置换可能把Unicode空白映射到非空白，保持原`\s`自然不等价。旧用例中的显式Unicode空白组合也得到同类反例。
最小修复方向：对该原生版本的Whitespace集合精确求像并显式展开，或收紧π使所有隐含空白谓词闭合。JSON结构分隔符本来只涉及已固定的ASCII空白，不应因此误判所有JSON失败。

### 5. ASCII大小写配对不能推出Unicode case folding闭包

请求：`{"structured_outputs":{"regex":"(?i)k"}}`，候选Kelvin符号`K`。初始mask中ID158和14504在A允许/B不允许。尽管当前π对k/K按同一索引置换，原生Unicode忽略大小写还包含K，后者的π像不一定属于混淆字母的原生fold等价类。带重音字母、希腊字母两个样本同样失败。
最小修复方向：在可信侧将具体literal/set的完整原生case-fold闭包先展开，再做π像，并去掉该子表达式的隐含i；或对选定字符类增加π闭包约束。单纯维持ASCII大小写成对移动不够。

## 原生不支持与已完成适配的区别

- 原生27例拒绝：5个Pointer等未实现format、5个propertyNames、1个对象属性数配置、1个Lark原生不支持语法；5个XGrammar新版structural_tag、5个Token/ExcludeToken语法、5个XGrammar专有宏/规则属性入口。这些结果不由本模块证明范围门禁产生。
- 同类能力有Guidance原生表达时另测：数字token写成`<[id]>`；命名特殊token reference随混淆后的special spelling改写，保持对应原ID；内嵌JSON写成`%json`；substring使用`%regex {"substring_chunks": ...}`。这些新增类别各5例观测匹配。
- Lark stop/suffix/max_tokens的已有数据/控制角色分开；capture名称保持标签语义，suffix与stop文本转译。参数文法的64位参数、bit操作与条件保持，终结符转译。有限样本不是所有lazy/backtracking/temperature组合的保证。
- 未实现通用Unicode谓词与canonical callback共轭；对应合法请求仍进入实际编译并暴露差异。只有用户显式打开可信侧A/B debug且检测到实际差异时才会拒绝该次诊断请求。默认实验路径不添加“未证明=拒绝”规则。

## 复现

在prototype工作树激活既有环境后执行：

```sh
source artifacts/scheme31-env/activate.sh
"$SCHEME31_PY" -B -m unittest discover -s tests -p test_scheme31_guidance_frontend.py -v
"$SCHEME31_PY" -B scripts/verify_scheme31_guidance.py \
  --runtime artifacts/t05f-review/base/tokenizer-build/runtime/mixed_tokenizer.json \
  --mapping artifacts/t05f-review/base/tokenizer-build/trusted/byte_permutation.json \
  --source /path/to/original/tokenizer \
  --output /path/to/coverage-default.json
# 辅助控制实验显式再加 --no-forcing；不能用其替代默认路径结果。
```

测试模块10项通过；数据见`results/guidance176-coverage-default.json`与`results/guidance176-coverage-no-forcing.json`。源码hash写入结果，当前仅工作树待用户检查，未commit。未验证正式27B/910B3/真实MTP前向/跨机器部署。
