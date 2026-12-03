# 方案3.1双仓库功能配对规则

方案3.1以两个完整commit组成一个可复现的功能版本。分支用于继续开发，`PAIRINGS.json`用于记录已经验证的功能配对；仅凭两个分支名相同或更新日期相近，不能判定版本兼容。

## 固定开发入口

| 内容 | 仓库 | 独立分支 |
|---|---|---|
| 独立模块、设计、测试与结果 | [vllm-mixed-tokenizer-demo](https://github.com/Catherine-Chu/vllm-mixed-tokenizer-demo) | `demo/scheme3.1` |
| vLLM后端接入与CPU验证补丁 | [vllm fork](https://github.com/Catherine-Chu/vllm) | `demo/scheme3.1-structured-output` |

vLLM fork的上游为`vllm-project/vllm`。GitHub fork操作以仓库为单位，本项目用`baseline/v0.32.0`分支固定实际开发起点`5df63a7203cdb9328d824a27b682e77c7b9928be`。方案3.1功能分支从该commit派生，不以fork默认`main`的当前位置作为开发基线。

## 当前功能配对

当前已发布配对为 `scheme31-model-generality-native-boundaries`，包含五模型通用化及 DeepSeek-V4.1-Flash / BatchEncoding 修复。九模型共299项HTTP检查通过；已知原生错误和旧入口限制单列。详细结果见 [泛化修复报告](GENERALITY_FIXES_REPORT.md)。

| 配对编号 | prototype功能commit | vLLM功能commit | 验证结论 |
|---|---|---|---|
| `scheme31-model-generality-native-boundaries`（当前已发布） | `0b9d7ae538b2c88a287c19ddc9b55bac442d5b1e` | `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1` | 710方法无失败、299项HTTP、628约束实例无新增差异；原生及旧入口限制单列 |
| `scheme31-model-generality-deepseek`（历史） | `25492aa47826febd4d9e8f659cb0812b7e8ea4ea` | `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1` | 637个去重方法闭环、35项CPU HTTP、双后端抽样无位图差异 |
| `scheme31-guidance132`（历史本地打结，已随当前发布） | `9eb7aa61f53e024049768a43673580f0641b15f2` | `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1` | 606个方法、60项CPU HTTP；270例抽样无位图差异，原生错误单列 |
| `scheme31-t05f`（历史） | `16915930346912368359caa8d15c471b0d37f23e` | `45f5d321c3c576599f0e2cade9168c40531d4a00` | 513个方法闭环、28项CPU HTTP；本地请求组件新增<300ms，正式部署待验 |
| `scheme31-t05e`（历史） | `f36061acf9a7dd06246c7f8d1cdfb6c32ec6f2c4` | `85ffa86063b958d2f831302c29c9b9b1cc37961b` | 累计T05d/T05e通过464项回归、15项CPU集成与操作指南实跑；性能未重评 |
| `scheme31-t05c`（历史） | `54948d95f695c72ba3fb0c432752afee42d79514` | `85ffa86063b958d2f831302c29c9b9b1cc37961b` | 统一启动与最小配置绑定已测通过；正式部署性能未重新评估 |
| `scheme31-t05b`（历史） | `952643b29e469d79cd73d4086c0a7ccd0893aee3` | `3697740b523d8679ed8b8c8c580bc96d68a6ef80` | T05前置适配、通用解析及已测多模态通过；正式模型与真实MTP待验 |
| `scheme31-t03-134-product`（历史） | `55c0285d3d5f57e7b6db7ae85231edb29bd5a9c8` | `a426579da9cefcded8e90794cbbd280bfdf95b47` | 134策略集成功能通过；32类160例通过；300 ms门槛未通过 |
| `scheme31-t03`（历史） | `5125edcd182fe340f12dea04a7d7d1d083e4d67b` | `a426579da9cefcded8e90794cbbd280bfdf95b47` | 已测功能通过；300 ms新增编译处理时延门槛未通过 |

历史T05f配对默认关闭A/B验收和全量TI快照，每个TI生命周期只核对四个小字段；本地调试不影响制品唯一性，也不产生跨端证书交接。混淆输出视图及可信chat模板tokenizer随对应实例启动预建，原生未启用路径不变。发布前已核对最终源码与已通过证据，无未验证的运行时代码变化；审计见`results/t05f-release-check.json`。全量发现加针对性闭环覆盖513个唯一测试方法，2个Cohere依赖子用例跳过；28项真实CPU HTTP通过。322对约束组件与5对首次后端对照中未出现300ms以上额外开销；正式910B3、27B、真实MTP及整机TTFT/吞吐仍待验。T05f结果与Word保留原审阅快照中的“待提交”文字，实际版本以本配对为准。项目长期约定见`PROJECT_MEMORY.md`。

历史T05e配对包含T05d配置输入/诊断和T05e可信在线加载/装配校验。用户已确认实现及验证；128个Python文件与最终测试快照一致。全量464项无失败，2个Cohere依赖子用例跳过；15项真实CPU集成和操作指南新随机制品的两次服务启动通过。vLLM和XGrammar未新增修改。发布审计见`results/t05e-release-check.json`，完整操作见`DEPLOYMENT_GUIDE.md`。Word及原结果文件保留审阅时状态，当前commit以本配对为准。

历史T05c配对说明：该配对在T05b基础上增加可信侧独立制品生成、模型目录复用及云侧启动加载绑定。历史验收包含388个全量单元方法、随后6项目录补充测试、16项配置矩阵、1项等价CLI及6项真实CPU HTTP；发布前完整复跑结果以`results/t05c-release-check.json`为准。配置矩阵不是新增多模态模型前向验证。既有300 ms门槛未通过的历史结论仍保留，本轮不声明性能达标。

历史134功能配对包含231项分层回归、32类160个实际产物与已测运行时一致性用例，以及22项本轮HTTP和12项T02 HTTP回归。新产物证据不声明任意前缀完整证明；首次请求最大额外时延478.134 ms，部署性能门槛未通过。该134阶段的vLLM与XGrammar没有新增修改。详细边界见`PRODUCT_ADMISSION_RESULTS.json`。

历史`scheme31-t03`的两个commit固定旧T03运行代码及当时证据。2026年11月16日的发布补充只增加基础S1/S2文档、更新索引并加入配对规则，不改变功能代码，不产生新的功能验证结论。分支HEAD可以包含这类文档提交；复现功能时仍按上述完整commit配对，阅读完整文档时可使用最新分支。

## 后续阶段更新顺序

1. 开始修改前读取当前配对记录，核对两个仓库实际HEAD、工作树状态及相对已验证功能commit的差异。原方案3分支不纳入本分支修改。
2. 在两条指定独立分支完成本阶段必要修改与联合验证。若某一仓库无需修改，允许继续配对该仓库已有的验证commit，无需制造空提交。
3. 按用户当前阶段授权完成检查和阶段commit；先确定两个功能commit，再以单独的文档提交把配对、测试证据、限制和性能状态追加到`PAIRINGS.json`。这样避免在commit内容中循环记录自身hash。
4. 更新当前设计文档及相关索引。如果vLLM代码发生变化，同步更新本仓库的配套patch，并注明它针对的上游基线。
5. 获准发布时分别推送两条分支，使用`git ls-remote`核对远端HEAD与待发布本地HEAD完全一致。两个仓库之间没有Git跨仓库原子事务；只成功一边时必须报告发布未完成，补齐另一边后再宣布配对发布成功。
6. 保留全部历史配对。不得覆盖旧记录或把尚未完成验证的新HEAD标成已验证。原生依赖版本、语义配置、词表绑定或证据发生变化时，应记录新的配对与验证范围。

文档提交可以沿用已有功能配对，但应核对prototype的`src/`、`tests/`、`scripts/`、`patches/`、构建及依赖配置，以及vLLM的运行代码和配置均无变化。任何相关变化都应重新评估是否需要新的验证和功能配对。

## 固定版本复现

```sh
git -C /path/to/vllm-mixed-tokenizer-demo show 9eb7aa61f53e024049768a43673580f0641b15f2
git -C /path/to/vllm show ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1
```

需要运行历史版本时，在独立工作区检出记录中的两个commit；不要在含未提交修改的工作区执行破坏性回退。原生XGrammar保持0.2.8，未对其另建修改分支。配对正确不代表910B3、正式27B、真实MTP或所有模型的thinking/多模态组合均已验证；已测范围以该配对证据为准。
