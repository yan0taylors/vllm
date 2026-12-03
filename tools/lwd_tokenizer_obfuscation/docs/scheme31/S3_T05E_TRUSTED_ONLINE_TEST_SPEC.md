# 方案3.1 可信在线加载回归规格

本轮以实际绑定装配是否正确为判定对象，不改变现有文法产物一致性门禁。正确配对必须保持原有tokenID/输出；错配必须在网络请求或可用Session创建前拒绝。

| 组 | 核心场景 | 通过标准 |
|---|---|---|
| L1 索引 | 同目录多profile、不同服务变体、重复登记 | 按四项B选择唯一表；不重复复制π，重复登记不改索引时间戳 |
| L2 错配 | 缺索引/缺表、错profile/artifact、标签相同但表值不同、错误词表宽度 | 明确拒绝，无扫描或自动生成回退 |
| L3 存储 | 私有/portable目录互含、绝对或上级路径、符号链接逃逸、冲突索引 | 拒绝；索引0600，目录0700，云包不含私有表或索引 |
| L4 生命周期 | 已有catalog命中补索引、正确复用、丢失/错误π | 云包复用不漏私有绑定校验；无身份内容变化时共享 |
| C1 文本入口 | from_startup普通client、原显式入口 | π与artifact绑定一致；普通路径不创建registrar/compiler |
| C2 约束入口 | manifest的store重基、错误registrar、普通text/none工具 | 只有需要约束的请求开启约束；元数据不能替代实际π核对 |
| C3 CLI | manifest/root成对、自动/旧参数互斥、choice/regex/json/tools | 参数错误先拒绝；自动入口不要求手工map/artifact/config |
| S1 会话绑定 | 缺runtime、错π、codec三项错、registrar错runtime/π | 构造即拒绝，不调用renderer处理请求 |
| S2 原tokenizer | 同路径不同normalizer、特殊ID、源文件、无可序列化backend | 不仅验证名称/长度；拒绝无法判断的实现 |
| S3 原生包装 | cached/threadpool正例、普通registrar=None | 原生包装正常装配；普通不引入文法；请求不重复参考加载 |
| E1 独立准备 | 真CLI加载服务YAML/env、plain/grammar变体 | READY输出可信根；π内容不变；云目录同tokenizer共享 |
| E2 真实装配 | portable目录改位置、实际Session.from_startup与原生renderer | 自动选中原π；处理后包可解码；不需要私有路径写入云清单 |
| E3 真实CPU HTTP | 原生与混淆普通/stream、choice/regex、新在线CLI | 完整词表下输出还原一致；约束实际tokenID和promptID相同 |
| E4 操作指南 | 新随机基础π、两清单、原生服务、普通/单choice命令 | 按指南命令可连续完成；记录环境和执行结果 |

单元测试中必要的模拟边界必须明确：小型loader制品是真实格式，但client装配单测可替代固定原始前端和原生compiler创建；Session单测采用真实原生chat控制与完整词表，但媒体输入计算可用既有预处理夹具。E组真实CPU HTTP不能模拟model runner/sampler。

完整回归记录源码前后摘要、实际testsRun、失败、错误及依赖缺失skip；不能把重叠定向测试相加成总数。真实CPU测试不能替代27B/910B3/MTP性能验收。生产代码冻结后运行全量，若出现修改，只补跑受影响测试并如实记录，或重新执行最终全量。
