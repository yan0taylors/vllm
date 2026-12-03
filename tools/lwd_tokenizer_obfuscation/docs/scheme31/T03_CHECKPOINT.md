# 方案3.1 T03阶段检查点

用户于2026年11月13日确认将当前T03代码、设计和验证结果提交到方案3.1独立分支。本检查点的功能验证通过，300 ms新增编译处理时延门槛仍未通过；提交不表示部署性能达标，也不扩大已证明的约束范围。

## 配套版本与回溯

| 仓库 | 分支 | 基线 | 本检查点 |
|---|---|---|---|
| prototype | `demo/scheme3.1` | `848992429596768ab4921eaa0c0acf7b19c424db` | 首次加入本文件的提交，按下方命令取得 |
| vLLM | `demo/scheme3.1-structured-output` | `5df63a7203cdb9328d824a27b682e77c7b9928be`，v0.32.0 | `a426579da9cefcded8e90794cbbd280bfdf95b47` |
| XGrammar | 原生v0.2.8 | `97787376faee5ed8466cfad57c99855e4ce2f6aa` | 没有新增提交或源码修改 |

在prototype仓库执行以下命令，取得此T03检查点的完整commit ID：

```sh
git log --diff-filter=A --format=%H -- docs/scheme31/T03_CHECKPOINT.md
```

如需查看检查点，在另一工作区对上述commit执行`git show <commit>`或`git worktree add --detach <新目录> <commit>`。不要对含未提交更改的工作区执行破坏性回退。配套vLLM业务补丁为`patches/vllm-0.32.0-scheme31-xgrammar.patch`；T02 CPU修复仍为`patches/vllm-0.32.0-cpu-slot-mapping.patch`。已经采用配套vLLM提交时不再应用补丁。

## 已提交能力

- 受限字节双射和schema语义改写；范围外输入或无法完成实际产物证明的输入明确拒绝。
- 可信入口在线编译原生A与混淆B并进行完整一致性验收；失败拒绝并输出ERROR事件。按需缓存及跨进程发布准入记录。
- 固定TokenizerInfo生命周期内复用已验证快照；原生编译默认8线程、缓存开启。
- EngineCore使用混淆schema与混淆TokenizerInfo原生编译C。默认信任入口A/B验收，不再比较B/C；完整B/C诊断保留为默认关闭的debug选项。
- 运行端复用不可变CompiledGrammar，每请求独立Matcher。

生产代码累计新增8个独立文件并修改4个原有文件，+2,972/-9行。vLLM业务修改一个文件，+54/-13行；另沿用T02 CPU兼容修复一个文件，+12/-15行。XGrammar内部0修改。行数含空行与注释，按本检查点相对上述基线统计，不包含测试、工具与文档。

## 验证与性能结果

当前结果汇总为`INGRESS_ONLY_RESULTS.json`。原始结果保留实际测量时的commit和review状态，以原始时间点为准；本文件记录后续用户确认和提交，不改写历史原始证据。

- 192项分段与回归测试通过；原T02真实服务12条、方案3.1真实服务14条通过。
- 最终端到端记录见`results/ingress-only-final-e2e.json`。默认B/C验证次数为0；运行端准入6次、复用14次。
- 640个时延样本覆盖8类约束、4种缓存场景、每种20次。长度64宽字符类（65个状态）的冷路径新增均值300.729 ms、最大350.767 ms，20次中8次超过300 ms。
- 以上为本机CPU与完整Qwen词表的组件级证据，不等于910B3目标系统TTFT、吞吐或正式27B模型验证。
- 本次提交前核对和快速检查的机器记录为`results/t03-checkpoint-verification.json`。46项关键回归、31个本项目Python文件及2个vLLM文件的Ruff和格式检查通过；vLLM实际提交时的全部适用原生钩子通过，包括mypy、typos、SPDX、导入约束和签名检查。

## 未交付的扩展

thinking、多模态、MTP、异步调度、正式27B/NPU及边云拆分仍未验证。当前证明器继续限制为满足验收条件的单根普通字节FSM；并非全部原生schema均可准入。

字符集合并压缩、A/B移入EngineCore并直接复用B、双路编译和产物展开并行、零词表预筛查及二进制只读mask导出，仍是分析或试验建议，没有作为生产优化提交。原方案3的Grammar序列化改写和XGrammar内部补丁也没有合入本分支。

当前设计及实现修改清单见`IMPLEMENTATION_REVIEW.md`和同目录《混淆字节约束解码_方案3.1_入口AB验收与运行时简化.docx》。旧版本报告保留为历史记录，默认策略以当前报告为准。

## 远端发布与后续配对

2026年11月16日，用户授权将T03发布到两个独立远端分支：

- [prototype 分支](https://github.com/Catherine-Chu/vllm-mixed-tokenizer-demo/tree/demo/scheme3.1)：功能commit为`5125edcd182fe340f12dea04a7d7d1d083e4d67b`。
- [vLLM 分支](https://github.com/Catherine-Chu/vllm/tree/demo/scheme3.1-structured-output)：功能commit为`a426579da9cefcded8e90794cbbd280bfdf95b47`。
- [vLLM 开发基线](https://github.com/Catherine-Chu/vllm/tree/baseline/v0.32.0)：固定为`5df63a7203cdb9328d824a27b682e77c7b9928be`。

本次发布补齐初始受限路径S1/S2设计文档，并更新索引和配对规则；运行代码与T03功能验证结论不变。因此prototype分支HEAD可以是功能commit之后的文档提交。完整功能配对及六份设计文档摘要见[PAIRINGS.json](PAIRINGS.json)，后续更新遵循[双仓库配对规则](PAIRING_POLICY.md)。
