# 五模型完整词表与有限位图回归

最终结果在 `final3/MASK_CANONICAL_RESULTS.json`，每模型原始请求、改写结果、路径与状态在 `final3/<model>/mask-canonical/`。这是统一输出协议 parser 接入后的最终源码轮；旧 `final/`、`final2/` 均保留为先前冻结快照，全部计数与 final2 相同。五个模型均在执行前后检查产品 Python 源码未变，且五份源码快照完全相同。正式入口已收入仓库 `scripts/validate_scheme31_tokenizer_masks.py`，SHA-256 `7f72b6a1eec9deb7f46a6aaa04eb0989dc7937ae3fc75bf2e76fb3cda0f91054`。源 tokenizer 文件由各公共制品的真实来源绑定校验，再通过当前 vLLM 原生 `get_tokenizer` 和清单模式加载；Kimi 没有伪 HF 或额外 Guidance 桥接。

| 模型 | 完整模型词表宽度 | 原生/混淆输入 ID 一致 | Guidance canonical 一致 | XGrammar：有限一致 / 原生拒绝 | Guidance：有限一致 / 原生 compile / serialize / 双侧 runtime |
|---|---:|---:|---:|---:|---:|
| Qwen3.8-27B | 248320 | 182/182 | 315/315 | 176 / 0 | 247 / 12 / 15 / 2 |
| DeepSeek-V4-Flash | 129280 | 2682/2682 | 2815/2815 | 175 / 1 | 245 / 15 / 15 / 1 |
| GLM-5.3 | 154880 | 188/188 | 321/321 | 175 / 1 | 246 / 14 / 15 / 1 |
| MiniMax-M3 | 200064 | 238/238 | 371/371 | 175 / 1 | 244 / 15 / 15 / 2 |
| Kimi-K3 | 163840 | 148/148 | 原生不支持 | 175 / 1 | 原生 tokenizer 能力检查拒绝，无替代实现 |

输入 ID 总计 3438 例；Guidance canonical 总计 3822 例，含每个可达模型 133 个非法 UTF-8 fallback。文本取样覆盖中文、代码、空白、数字、NFC、Unicode，以及原生 tokenizer 公开 added/control 词面的单独与普通上下文；不是穷举所有可能输入。每个可达后端另逐 ID 比较完整词表字节视图，全部满足同一 π 对应；完整词表没有裁剪。

XGrammar 共 880 例、16387 个完整词表位图前缀：876 例有限一致，4 例原生与混淆均拒绝。后者均为原历史例 `Token(248060)` 超过当前非 Qwen 词表范围；没有替换或过滤它们。每模型另加 6 个从该模型真实普通/非 EOS special ID 构造的 Token/ExcludeToken 合法约束。Guidance 保留原 270 例，另加对应 6 个 numeric/negated token ranges，共 1104 例、16107 个完整位图前缀：982 例有限一致、56 原生 compile 错误、60 原生 serialize 错误、6 双侧原生 runtime 错误。9 个可达模型/后端组合的新增 ID 约束共 54/54 例有限一致；其他三后端不在本轮范围。

所有实测没有新增单侧错误或 A/B 位图、接受/完成状态差异。**有限一致包括两侧同样拒绝某个候选路径；不等于 schema 全前缀证明，也不等于该用例所有标称有效候选都能被原生采样。** Guidance 保持默认 forcing，没有为了通过测试关闭该功能。未证明 schema 进入真实原生 serialize/compile；没有按证明范围过滤。

## 原生缓存行为的独立记录

完整顺序回归保存了 `native_witness_mask_omissions`，不能把它们全部解释成混淆方案问题；无效候选路径本来也应被 mask 排除。针对有效显式 ID 路径的遗漏，另做最小原生探针：`probe_native_xgrammar_id_cache.py` 与 `final/native-xgrammar-id-cache-probe.json`。

使用实际 GLM tokenizer、XGrammar 0.2.8、原生 8 线程且 cache enabled 的同一 compiler，先编译 `root ::= Token(15)`，后编译 `root ::= Token(64)`：第二个初始 mask 仍仅允许 ID 15，但 `accept_token(64)` 返回 true 且完成。新 compiler 单独编 64 正确；诊断对照仅关闭 native cache，按同顺序编译后 mask 依次为 15 和 64。该反例不使用 π，也没有修改 XGrammar；说明原生缓存上下文会影响这类数值 ID mask。当前产品/正式回归保留原生缓存配置，两侧行为一致。本轮不把诊断禁缓存当产品修复，也不把这组有限一致写成原生缺陷已修复。

原生 EOS/control 标记作为普通 grammar 字面量时，部分候选路径同样被两侧拒绝；实际接受结果已逐例保存。普通/约束 HTTP 小模型的输出 ID 与还原文本验证由单独矩阵报告承载。本回归不验原模型权重、真实 MTP、NPU、多模态前向、全部 parser 组合或性能；执行时其他功能测试并行，不能用本次耗时作性能结论。
