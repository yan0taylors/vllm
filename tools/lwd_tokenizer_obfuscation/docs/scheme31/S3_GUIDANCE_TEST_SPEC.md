# S3：方案3.1 Guidance 1.7.6 一致性测试规格

本轮正确性增补：默认forcing完整回调、URI精确改写、Unicode属性/casefold/flags/集合运算与原生缺陷回归，执行规格见 [GUIDANCE_CORRECTNESS_DESIGN.md](GUIDANCE_CORRECTNESS_DESIGN.md)，结果以本轮报告为准。保留270例未证明范围覆盖；无新增schema范围门禁。

日期：2026-11-19。本文件定义本轮检查方法和判定标准，不替代执行结果。产物为实验适配；用户检查前不commit，不新增以“尚未证明”为理由拒绝输入的门禁。

## 1. 固定对象与输入/输出合同

- 原生A：本项目配对vLLM0.32.0 Guidance后端；`llguidance==1.7.6`，官方源码commit `0384f3f6aab6cebe8abf9b74db0079b96f5837ef`；通过真实 `llguidance.hf.from_tokenizer(original AutoTokenizer)` 构造参考词表。
- 混淆B：同版本原生序列化/Matcher实现，可信侧改写后的schema，公开TokenizerWrapper提供的混淆RAW bytes；复用当前受限134策略，T05服务控制profile继续固定尖括号。
- 输入：请求入口、原schema、原token ID前缀、相同原生编译选项、固定profile/词表宽度/特殊ID。原文与π只存在可信侧测试进程。
- 输出：完整模型词表bitmask、编译/运行错误状态、accepting/stopped/stop_reason、消费返回值、draft合法前缀长度、回滚后状态，以及必要的HTTP生成ID和可信侧还原结果。
- 参考代码/制品身份、测试用例、源码hash和实际依赖版本写入结果。不能把此工作树的未提交改动标成XGrammar打结点已验代码。

模块用途与验证层级：语义改写器负责schema数据操作数；Tokenizer桥负责ID→真实bytes及原生回调；vLLM接入负责保持原生Matcher与调度行为；可信侧debug负责发现差异，不颁发穷尽一致性证书。优先在能暴露错误的最低层测试，再用实际HTTP验证装配。

## 2. 判定规则

| 分类 | 判定条件 | 不能宣称的结论 |
|---|---|---|
| `PASS_SAMPLED` | 已访问前缀的完整位图和状态一致；没有编译或运行错误 | 不代表所有前缀，不代表测试路径均为原生合法完整输出 |
| `PASS_SAMPLED_BUDGET` | 已检查部分一致，但达到明确前缀预算 | 不能记为完整路径检查，报告应记录最后前缀及未检查部分 |
| `MASK_MISMATCH` | 相同ID前缀下真实完整位图不同 | 不能用后续最终文本相同抹掉此差异 |
| `STOP_MISMATCH` | 接受/终止状态或终止原因不同 | 不能仅因当前位图相同记通过 |
| `CONSUME_MISMATCH` | 两侧对同一下一ID的消费结果不同 | 不能把非法路径的共同拒绝当合法生成通过 |
| 原生序列化/编译错误 | A本身失败 | 不算混淆导致失败；也不计入原生支持类别的成功分母 |
| 混淆序列化/编译错误 | A可编译、B失败 | 是适配缺口，保留最小反例 |
| 原生/混淆运行错误 | 包括惰性编译、资源fuel/复杂度耗尽 | 即使两侧都返回EOS-only位图也不能记通过 |
| 改写缺口/诊断异常 | 变换尚未实现、预算耗尽、测试工具异常等 | 单独记录，不能伪装成真实Matcher不一致 |
| 未执行/环境缺失 | 本轮未跑或依赖缺失 | 不算通过，不继承其他后端或其他模型的实测结论 |

主覆盖中 `valid_outputs` 是候选路径标签。必须按实际原生mask确认合法性；若原生共同拒绝，记录 `equal_rejection` 和拒绝ID。这是共同拒绝观察，不是有效生成成功。汇总同时给出总用例数、原生可编译数、实际差异数、合法/共同拒绝路径数及检查前缀数。

**不增加证明门禁：** unknown/native extensions、Guidance新增allOf/multipleOf、Unicode类、URI、参数化Lark等均送入实际原生流程。仅保留既有资源预算、格式类型、绑定错误等必要检查。debug发现真实差异后可报警拒绝转发；生产debug关闭时不以证明范围裁剪输入。

## 3. 分层测试矩阵

### L0：版本、制品与装配

| 编号 | 输入与动作 | 预期行为 | 实现入口 |
|---|---|---|---|
| G0-01 | 正确后端、profile、digest、π commitment、词表宽度、生成stop绑定 | 可信会话成功；云侧仅加载混淆制品 | `test_scheme31_guidance_startup.py` |
| G0-02 | 逐项替换上述绑定及llguidance版本 | 一次性启动/装配拒绝，诊断不输出原文或π | 同上、runtime测试 |
| G0-03 | Guidance配置与XGrammar配置互换 | 后端错配拒绝；不把XGrammar TI/cache选项套入Guidance | prepare/startup测试 |
| G0-04 | debug开关开/关 | 制品内容/身份和转发schema相同；无证书DB或云侧在线交接 | startup/debug测试 |
| G0-05 | 普通请求与未启用混淆服务 | 普通请求不构造文法后端；原生服务仍调用HF loader | runtime/HTTP回归 |
| G0-06 | 同模型不同后端/选项 | 共享基础tokenizer，生成独立后端小配置；仅相关依赖参与绑定 | prepare/startup测试 |

### L1：语义改写

| 编号 | 样例范围 | 必须检查 |
|---|---|---|
| G1-01 | 六入口：json/json_object/choice/regex/grammar/legacy structural_tag | 使用各自原生输入形态；choice不转换成XGrammar EBNF |
| G1-02 | properties/required/enum/const，本地JSON Pointer含转义和数组路径 | 数据键、值和引用同步改写；原schema不被修改；字典顺序保留 |
| G1-03 | multipleOf、多分支allOf、互斥oneOf、pattern/format与length | 不沿用XGrammar能力排除；由Guidance编译决定 |
| G1-04 | 正则范围、补集、交并、重复、非ASCII字面量 | 映射完整集合，不能只替换范围端点；算子及量词保留 |
| G1-05 | JSON与独立regex的 `\d/\w/\s` | 按原生入口区分；未精确改写的Unicode类仍参加后端负例测试 |
| G1-06 | Lark命名/数字特殊token、capture、suffix/stop、%json、%llguidance | ID引用不变；命名引用与混淆特殊词表同名；输出数据转译，控制元数据保留 |
| G1-07 | x-guidance分隔符/空白正则、lenient、coerce、escapes | 数据regex转译，原生控制设置不变；unknown关键字交给原生处理 |
| G1-08 | 资源预算超限 | 明确资源错误，不归类为“约束尚未证明” |

这些单元测试验证改写合同；只有字符串比较或validate_grammar通过不能代替位图一致性实验。

### L2：实际词表与Matcher

| 编号 | 场景 | 预期/记录方式 |
|---|---|---|
| G2-01 | 完整248320词表逐ID比较 | 对真实词条核对 `B.decode_bytes(i)=π(A.decode_bytes(i))`；padding按原生合成表示；同时核对全部special分类 |
| G2-02 | EOS列表、added `<...>`但HF special=false、padding槽 | 复现原生类别；不能只校验HF special标志 |
| G2-03 | 中文/UTF-8跨token，JSON标点与内容跨同一token | 每个共同ID前缀比较全mask、状态与错误，禁止经Unicode替换字符丢失原始bytes |
| G2-04 | 默认slices开启 | 原生/混淆都保留默认优化；验证实际mask，不因证明方便默认关闭 |
| G2-05 | 每请求独立Matcher、共享LLTokenizer，重复/交错请求 | 一个请求消费/回滚不影响另一个；重复构造结果相同 |
| G2-06 | 同一LLTokenizer多线程并发构造/计算 | 不共享可变Matcher；结果与顺序基线一致。单纯交错独立性不冒充线程并发压力测试 |
| G2-07 | 原生编译后惰性错误/资源错误 | compute_bitmask后检查error；双侧同错不记PASS；错误原因单独保留 |
| G2-08 | prefix预算为1/恰好完整路径/小于路径总长 | 不越预算；部分观察状态明确；输出含当前路径位置及消费数 |

L2-G2-06/G2-07/G2-08是否已执行，以最终结果条目为准；本规格提出要求，不因列入表格自动宣称完成。

### L3：控制逻辑与推理集成

| 编号 | 场景 | 核验结果 |
|---|---|---|
| G3-01 | draft合法/非法前缀、-1 padding | `validate_tokens`合法前缀长度与原生一致，且不改变原状态 |
| G3-02 | accept后回滚，EOS后回滚/reset | 下一步完整mask恢复；保持原生wrapper语义，不暗改原生标志 |
| G3-03 | Qwen reasoner已配置，enable_in_reasoning=False | thinking阶段不应用正文schema；结束控制ID后正文应用schema；分跨draft边界仍正确 |
| G3-04 | enable_in_reasoning=True | thinking与正文均应用配置的schema；不能沿用关闭时的判定 |
| G3-05 | tools/tool_choice/legacy structural_tag | 参数schema与tag/trigger均到Guidance实际编译；新的XGrammar tag结构单列原生后端缺口 |
| G3-06 | prompt内特殊标记、stop序列、max_tokens=50 | 控制ID/停止判定/长度终止与参考一致；明确合法但未完成的schema前缀 |
| G3-07 | 多模态processor与特殊ID、普通请求输出视图 | 复用既有装配路径；本轮未进行的真实MM模型前向仍为待验 |
| G3-08 | CPU实际HTTP原生/混淆对照 | 相同提示词ID、采样配置、唯一生成ID序列和还原文本；普通请求不初始化Guidance，约束请求按需初始化 |

真实MTP模型前向、Qwen3.8-27B正式权重、910B3以及跨机器性能不在本轮本地通过声明内。G3-01至04是约束控制层验证，不等于实机MTP验收。

## 4. 已证与未证范围都进入覆盖

覆盖入口为 `scripts/verify_scheme31_guidance.py`。沿用原有160例，再增加Guidance特有及风险类别，每类至少5例。当前扩展库包含54类270例，最终数量以执行文件 `case_count`为准，源码变化后必须重新执行或说明差异。

正向族包含integer/decimal multipleOf、numeric/object allOf、pattern+length、format+length、oneOf、refs、递归、legacy标签、显式特殊ID、命名特殊token及参数化唯一列表。以下为必须保留的负向/未证族：

1. **默认forcing**：前导多空格、缩进代码、特殊token混合字面量；另外对NFC组合重音比较完整分词回调ID。
2. **Unicode类**：独立regex `\s/\w/\d`、JSON pattern Unicode空白、Unicode property与边界；原生支持时实际比较。
3. **Unicode大小写**：同时涉及ASCII和非ASCIIcasefold轨道，不能只验证g/G配对。
4. **URI**：IPvFuture `http://[v1.a]`与完整URI族；当前profile固定v条件未满足时应暴露位图差异。
5. **JSON转义**：控制字节 `\u0000/\u001f`，原生不接受的普通字母 `\u0067`共同拒绝；不得使用无效原生字符串构造伪反例。
6. **原生能力差异**：XGrammar特有format、新structural-tag节点、unsupported JSON关键字、重叠oneOf、patternProperties显式Guidance与auto回退选择差异。显式Guidance可以直接编译其原生支持的patternProperties子集；auto回退逻辑跳过Guidance不能被写成全部入口拒绝。必须分别记原生序列化拒绝、原生编译拒绝、宽松忽略，不能一概写混淆失败。

每个存在真实差异的类别至少保留一个最小样例：原请求、混淆请求的可公开合成示意、固定映射fixture说明、共同token前缀、首个差异ID与两侧允许位、Matcher错误/终止状态、原因和最小后续改进。真实私有π不写进公开报告。

## 5. 对照实验：no_forcing

主结果保持原生默认forcing。辅助实验可以在**双方**显式设置 `no_forcing=true`，用于隔离强制分词因素；辅助结果与主结果分表，不合并通过率。

对于JSON包装，脚本控制实验可构造等价 `%llguidance ... / %json`文法，但这属于改变双方测试配置；不能说原生JSON请求的 `x-guidance`支持no_forcing，也不能推导默认服务一致。原生 `x-guidance.no_forcing`字段应作为拒绝回归。Unicode/URI差异在双方关闭forcing后仍存在，才能排除分词callback干扰。

不同profile随机抽样和关闭slices实验可用于增强定位；如果本轮只测固定映射/default slices，结果必须如实注明，不能声称全profile或任意slice已测。

## 6. 执行命令与证据

从工作区根目录执行；复用当前受信任测试资产，下面的π路径只用于可信进程：

```sh
source worktrees/scheme31-prototype/artifacts/scheme31-env/activate.sh
cd "$SCHEME31_PROTO"

"$SCHEME31_PY" -B -m unittest discover -s tests -p 'test_scheme31_guidance*.py' -v

"$SCHEME31_PY" -B scripts/verify_scheme31_guidance.py \
  --runtime artifacts/t05f-review/base/tokenizer-build/runtime/mixed_tokenizer.json \
  --mapping artifacts/t05f-review/base/tokenizer-build/trusted/byte_permutation.json \
  --source ../../report/work/obfuscated_s1/evidence \
  --output ../../report/work/guidance176/coverage-default.json

"$SCHEME31_PY" -B scripts/verify_scheme31_guidance.py \
  --runtime artifacts/t05f-review/base/tokenizer-build/runtime/mixed_tokenizer.json \
  --mapping artifacts/t05f-review/base/tokenizer-build/trusted/byte_permutation.json \
  --source ../../report/work/obfuscated_s1/evidence \
  --no-forcing \
  --output ../../report/work/guidance176/coverage-no-forcing.json
```

HTTP脚本为 `scripts/validate_scheme31_guidance_online.py`，所需参数为 `--demo`、`--source-dir`、`--native-model`、`--output`。使用本轮生成的Guidance服务制品和已有CPU tiny模型；真实绝对路径、启动命令和日志应由最终实现报告记录，不把历史XGrammar制品目录冒充Guidance制品。

本规格对应的现有验证入口：

- `tests/test_scheme31_guidance_frontend.py`：改写合同及无证明门禁。
- `tests/test_scheme31_guidance_runtime.py`：RAW桥、完整词表、forcing反例、投机/回滚、thinking manager。
- `tests/test_scheme31_guidance_startup.py`及扩展的prepare测试：配置身份、绑定、轻量可信入口、debug局部性。
- `scripts/verify_scheme31_guidance.py`：真实原生HF参考与混淆RAW词表的完整mask覆盖。
- `scripts/validate_scheme31_guidance_online.py`：CPU HTTP装配与生成。
- `report/work/guidance_20261119/theory-probes.json`：独立toy词表机制探测，不能替代完整词表证据。

执行结果由最终报告和结果JSON记录，要求附源码hash、版本、时间、未执行范围。单元测试通过包含“成功检测到预期不一致”的回归，必须与“实际约束一致性通过率”分别统计。没有真实目标硬件数据时，不给出910B3 TTFT/吞吐达标结论。
