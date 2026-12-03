# 方案3.1 可信在线加载与映射绑定设计

本轮补齐离线制品与可信在线程序之间的装配边界。可信程序通过部署清单的完整绑定自动选择已有 π；创建 `TrustedNativeSession` 时检查 π、混淆 tokenizer、原 tokenizer、输入 codec 和约束改写器，错配时不创建可用会话。私有映射和索引保留在可信域，云侧制品格式和文法算法不变。

本轮T05d/T05e已由用户确认并提交到 `demo/scheme3.1`，功能commit为 `f36061acf9a7dd06246c7f8d1cdfb6c32ec6f2c4`，配对 vLLM `85ffa86063b958d2f831302c29c9b9b1cc37961b`。未增加vLLM或XGrammar核心修改。精确版本见 `PAIRINGS.json`；Word与结果JSON保留原审阅时状态，发布状态由配对记录说明。

逐条可执行的操作步骤见 [部署指南](DEPLOYMENT_GUIDE.md)，测试规格见 [本轮回归规格](S3_T05E_TRUSTED_ONLINE_TEST_SPEC.md)。

## 1 文件与身份

```text
可信域
  base/tokenizer-build/trusted/
    byte_permutation.json              已有的唯一 π 文件
    bindings/<binding_digest>.json     新增的小索引，只引用上面的相对路径
  原 tokenizer 资产                    在线原生模板和分词参考

可迁移的云侧模型目录
  startup-<variant>.json               服务配置变体
  tokenizers/<digest>/...              共享混淆 tokenizer
  text/<digest>.json                  共享输出配置
  grammar/configs/<digest>.json        约束配置
  state/admission/<digest>.sqlite3     动态准入证据
```

绑定 B 包含 `profile_id`、`artifact_sha256`、`permutation_commitment` 和 `model_vocab_size`。索引名由域分隔字符串和规范 JSON 的 B 做 SHA-256 得到。`profile_id` 只标识实例，不用于推导 π；实际映射内容仍从原 `byte_permutation.json` 读取。

索引 JSON 只含 `format`、`binding`、`mapping_path`。路径相对可信根解析，禁止绝对路径、`..` 或符号链接逃逸。可信根和可迁移模型目录互不包含。索引目录权限为0700、索引文件为0600；索引原子发布，重复登记不改内容和时间戳，不复制 π。既有映射文件沿用基础生成器的0600权限。

多种服务配置只要共享 B，就共享同一个索引与 π。新基础 tokenizer/profile 使用不同的 B。模型目录结构仍按 T05c 组织，新增可信目录位置不进入云清单或制品唯一性计算。

## 2 离线与在线流程

离线基础程序先生成 π 和混淆 tokenizer。独立准备程序根据实际 vLLM 配置生成云侧制品，并调用 `register_online_mapping` 验证原 π 后登记私有索引。首次生成、普通 bundle 复用和模型 catalog 命中都覆盖该步骤；因此旧部署清单也能在重新执行准备命令时补齐索引。表缺失或错配不能由缓存命中掩盖。

准备命令的 READY 输出新增 `trusted_online_root`，只供可信操作者取得本地目录。这一字段不写入 `startup.json`。人工向云侧复制时仍只复制 READY 中的 `model_directory`，不复制基础 demo 根目录或可信根。

在线流程如下：

```text
startup manifest + trusted root
  → 验证部署清单及其云侧资产
  → 取得 B，加载清单指向的混淆 tokenizer
  → 按 B 直接查找 bindings/<digest>.json
  → 加载索引选中的 π，验证双射、profile、制品摘要和实际 commitment
  → TrustedRuntimeContext
      ├─ 普通文本 client：同 π 混淆输入，用 π⁻¹ 还原输出
      ├─ 约束 client：同 π 改写 schema，使用清单指定的准入 store
      └─ NativeSession：验证所有组件绑定，再允许原生请求预处理
```

没有索引时不扫描其他目录、不挑选“最新”映射、不回退到硬编码值，也不生成新 π。错误在发出请求前返回。索引和 manifest 的摘要用于一致性绑定，不构成跨主机身份认证协议。

`load_trusted_runtime` 不导入或创建 XGrammar compiler、registrar、原 tokenizer；普通文本请求不因服务具有约束能力而自动初始化文法路径。约束入口按实际请求需要创建 registrar，并将 portable admission 配置中的 store 定位在内存中重基到清单引用的实际路径，保留所有语义绑定，不修改带摘要的配置文件。

## 3 模块和接口

| 模块 | 新增或修改接口 | 作用 |
|---|---|---|
| `scheme31_trusted_loader.py` | `register_trusted_mapping(root, runtime, mapping_path)` | 校验原表，幂等发布可信索引 |
| 同上 | `load_trusted_runtime(startup_manifest, trusted_root)` | 返回绑定好的 runtime、π 和只读 manifest 快照；按身份自动选择表 |
| 同上 | `runtime_binding`、`validate_runtime_mapping` | 统一四项绑定和实际 π commitment 校验 |
| `scheme31_prepare_startup.py` | `register_online_mapping`；新建/复用时调用 | 不漏掉离线准备到在线加载的交接 |
| `scheme31_startup_catalog.py` | catalog 命中时补充登记 | 复用已有云包仍能补齐私有索引 |
| `scheme31_startup_cli.py` | READY 的 `trusted_online_root` | 输出可信在线启动所需位置，不新增 vLLM 参数 |
| `client.py` | `TrustedInferenceClient.from_startup`；`--startup-manifest`、`--trusted-root` | 普通文本和约束请求共用统一加载；保留旧显式路径 API 的绑定校验 |
| `scheme31_registration.py` | `from_dynamic_config(..., admission_store=...)` | 从 manifest 指定 store，重用已验证 registry，避免重复读取 |
| `runtime.py` | 只读 `source_files_sha256` | 暴露已有源文件摘要供可信装配核对，不增加原文或 π |
| `scheme31_native_session.py` | 必填 `runtime`；`from_startup` 工厂 | 创建会话前硬校验独立组装的组件 |
| `scripts/run_scheme31_mm_e2e.py` | 显式传 runtime/source | 迁移已有真实多模态测试调用，不能通过旧无绑定构造绕过 |

新客户端自动入口与旧 `--artifact/--trusted-map/--scheme31-config` 参数互斥。`--source-dir` 仍指向可信域的原 tokenizer。普通请求没有约束配置时不创建 registrar；`response_format.type=text` 和 `tool_choice=none` 不单独触发约束初始化。

## 4 会话启动检查与具体反例

| 检查 | 不检查时的具体风险 | 本轮如何拒绝 |
|---|---|---|
| π 与混淆 tokenizer | 词表按 π₁ 构建，stop 或 schema 却用 π₂ 替换；相同原文得到不同混淆字节 | 对实际256字节表重算 commitment，要求与 runtime 相同 |
| codec profile、artifact、vocab | 把 profile A 的处理后输入包提交到 B 模型实例，或采用不同ID宽度 | 三项必须匹配 runtime，构造时拒绝 |
| registrar runtime 与 π | 文本来自 A，约束改写器来自 B；即便同一模型也不能混用 | registrar 四项绑定等于 runtime，并再次核对其实际 π |
| 原 tokenizer 的源文件 | renderer 从另一版词表加载，同一明文得到不同ID | 与混淆 artifact 已绑定的 tokenizer 源文件摘要逐项比较 |
| 已加载 tokenizer 的实际语义 | 文件未变，但内存 normalizer 被改为小写；`ABC` 的分词会变化，路径/词表长度检查发现不了 | 与从已验证源独立原生加载的参考对象比较 backend、词表及控制属性 |
| 特殊控制ID | 源词表相同，但内存对象的 eos_token_id 被换成其他ID，影响原生控制 | 比较声明的特殊ID和相关控制项，启动拒绝 |
| 原生线程池 tokenizer | 外层对象看似正确，线程池复制源却属于另一语义对象 | 额外核对 native pool 序列化协议暴露的内部源对象 |
| portable store 路径 | 配置从原目录复制后仍指向旧准入库，云侧找不到本次 schema 的证据 | 从已验证 manifest 解析 store，客户端和本机服务使用同一实例 |

参考原 tokenizer 必须独立加载，不能通过缓存取得被检查对象本身。HF 在加载时会合法重建部分 `tokenizer.json` 内容，因此不能直接要求磁盘 JSON 与 backend JSON 字面相等。本轮使用同原生 tokenizer mode/runner/revision 加载语义作为参考。

当前可检查具备稳定 backend 序列化接口的 HF tokenizer 及原生 cached/threadpool 包装。没有该接口的 slow/自定义 tokenizer、`trust_remote_code=True` 会明确拒绝；将来需增加对应语义绑定适配器。该检查不按模型名分支，但也不代表所有原生 tokenizer 已通过适配。任意 Python 方法替换、运行期间手工修改组件不属于配置装配一致性的保证；服务期间应保持对象不变，轮换需新建实例。

## 5 一致性论证

设 runtime 的绑定为 B，加载表为 π。索引按 B 寻址，随后验证实际 π 的 commitment 等于 B 的 commitment；复制标识而替换表值不能通过检查。普通输入前端和输出还原器持有同一 π，故还原满足 π⁻¹(π(x))=x。

约束改写器只有其 runtime 绑定等于 B 且实际 π 通过同一校验才允许装配，因此文本字节映射、schema 语义改写和混淆词表来自同一坐标系。已有实际 A/B 产物验收继续执行，EngineCore默认不增加 B/C 比较。本轮不扩展 schema 接受范围，也不将历史 `runtime_proof=false` 产物证据升级为任意前缀证明。

NativeSession 的文本/媒体输入由原生 renderer 生成最终ID和处理后媒体数据。新增原 tokenizer 语义检查保证已覆盖的分词配置与该混淆 tokenizer 的源绑定一致；codec 绑定保证处理后包属于同一runtime；schema和文本stop继续使用同一π。所有新增检查发生在创建会话之前，不修改采样、grammar matcher、回退或逐token位图算法。

本轮增加的是启动装配拒绝条件。对原来正确配对的输入，生成/推理算法不变；对错配输入，系统在发送请求或建立会话前停止。失败不会静默重新生成映射，避免生成一个“可加载但与现有制品不同”的新坐标系。

## 6 生命周期与开销

一个长期在线实例加载一次 `TrustedRuntimeContext`，初始化一次 client/session，并在请求间复用。Session 的源文件校验、独立原生参考加载和语义摘要比较只在构造期执行，不进入 `prepare_chat` 或 token decode 循环。约束准入上下文和现有缓存的生命周期不变。

命令行 client 是连通性和操作演示程序，每次启动一个新进程，因此每次执行命令都会支付初始化成本。生产可信网关应复用实例，不能把“每个请求新起CLI”的成本当成持续服务的每请求成本。本轮不重做300ms门槛或910B3吞吐验收，原有性能未达标记录保留。

同一 π 的服务配置重制继续引用原表。π轮换需重新生成基础bundle、导出匹配部署制品并创建新的在线实例；在途实例沿用旧π到请求结束。没有本轮自动热切换、跨进程撤销或密钥服务。

## 7 部署范围

集中式Demo可按指南从基础生成、启动服务到普通/约束请求连续执行。跨机器时人工复制模型目录，私有索引和π仍留在可信机器。在线动态约束证据和请求级reasoner context目前仍依赖现有共享/发布机制；只复制启动文件不能自动实现跨机器动态状态同步。后续边云工程必须单独接入该发布通道，不能把本轮本机HTTP验证当作完整边云验收。

正式27B权重、910B3和真实MTP不是本轮新增验证范围。完整多模态模型前向的历史结果仍见T05b；本轮新Session校验的真实自动加载验证采用CPU小模型与完整词表。最终执行范围、失败修正和统计见 `T05E_RESULTS.json`。
