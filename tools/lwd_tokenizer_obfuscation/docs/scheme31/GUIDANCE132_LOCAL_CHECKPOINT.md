# Guidance 132字节本地打结记录

2026年11月20日，用户确认保留132字节方案并授权本地commit，明确暂不推送。

| 仓库 | 分支 | 功能commit |
|---|---|---|
| prototype | `demo/scheme3.1` | `9eb7aa61f53e024049768a43673580f0641b15f2` |
| vLLM | `demo/scheme3.1-structured-output` | `ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1` |

配对编号为 `scheme31-guidance132`，精确记录见 [PAIRINGS.json](PAIRINGS.json)。本文及索引更新属于独立的文档提交，不改变功能代码。两个功能提交均未推送；最近已发布配对仍为 `scheme31-t05f`。

保留固定 `<`、`>` 的132字节可动范围及原π；历史策略族名 `jf_casefold_cjk134` 不代表本轮改回134。公共制品复用、原生单后端生命周期和Guidance正确性适配一并保存；XGrammar与llguidance核心均未修改。

606个单元方法无失败，2个既有依赖子用例跳过；60项CPU HTTP检查通过。270例覆盖含241个抽样通过、27个原生编译/序列化错误和2个两侧一致的原生运行错误，抽样位图差异为0。详细边界见[验证报告](GUIDANCE_CORRECTNESS_REPORT.md)。提交前167项源码摘要与最终测试快照一致，vLLM全部适用pre-commit检查通过，见[本地检查](results/guidance132-local-check.json)。

部署依次阅读[完整指南](DEPLOYMENT_GUIDE.md)、[两后端装配](BACKEND_LIFECYCLE_DEPLOYMENT.md)和[Guidance新增制品](GUIDANCE_CORRECTNESS_DEPLOYMENT.md)。原结果JSON、Word及设计中的“待检查/未commit”保留其审阅时状态，不代表当前本地提交状态。正式模型、910B3、真实MTP及整机性能仍待验。
