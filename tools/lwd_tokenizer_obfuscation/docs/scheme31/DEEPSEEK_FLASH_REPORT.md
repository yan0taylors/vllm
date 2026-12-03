# 方案3.1 模型普适性与DeepSeek验证报告

结论：模型适配应跟随vLLM原生tokenizer装配，并按实际分词算子分派能力；可以做到不按模型名称复制实现，但当前不能保证任意tokenizer零适配。XGrammar和Guidance都存在输入、输出与控制标记的共享边界；Guidance因默认forcing重新分词，额外需要canonical分词回调。本轮已按该原则扩展公共模块，并以DeepSeek-V4-Flash完整词表完成两个后端的小模型验证。

保留132字节可动子集，不修改vLLM、XGrammar和llguidance核心。当前修改尚未commit或推送；基于本地配对scheme31-guidance132。详细工程设计见MODEL_BACKEND_GENERALITY.md，命令行操作见DEEPSEEK_FLASH_DEPLOYMENT.md。

## 1 原生机制与可复用边界

原生vLLM先解析模型architecture和tokenizer_mode，再通过registry/get_tokenizer得到实际tokenizer。约束后端消费该对象及模型词表宽度，不直接识别模型网络结构。因此应复用实际对象和原生转换入口，不能只读model_id后选一套手写分词规则。

| 项目 | XGrammar原生及混淆路径 | Guidance原生及混淆路径 |
|---|---|---|
| 模型和tokenizer装配 | 复用vLLM配置解析与原生tokenizer入口；常规HF走TokenizerInfo.from_huggingface，原生特殊tokenizer另有入口 | 同样复用实际原生tokenizer；后端调用llguidance.hf.from_tokenizer |
| 约束校验需要的数据 | 每ID的字节视图、词表宽度、stop及前缀语义；原生编译缓存与Matcher继续使用 | 同左，另需默认forcing调用的完整canonical tokenizer |
| 本轮最小边界转换 | 公共混淆词表转为RAW TI；schema改写后仍用原生编译器 | 共用混淆词表，附加混淆normalizer/Split/added规则；保持原生Matcher及forcing |
| 不能据此推导的能力 | 原生支持某种tokenizer，不代表当前byte-BPE输入及输出适配器也已经支持它 | 相同词表并不保证forcing重新分词得到相同ID；必须验证原生回调行为 |

原生通常不需要为每个新模型分别修改每个后端。新模型的配置由已有tokenizer引擎执行，后端使用统一对象和词表接口；只有新算法、自定义加载器或特殊控制协议超出这些接口时才需适配。Mistral、Plamo等已有特殊入口，说明原生也存在能力边界，不能理解为任意tokenizer自动兼容。

DeepSeek原模型架构在当前vLLM的auto配置中会选择deepseek_v4。其消息编码由原生Python wrapper完成，没有Jinja模板。本轮小模型架构为Llama，所以测试明确指定deepseek_v4，避免替代网络影响tokenizer选择。可信前端复用同一registry/wrapper，未自行新增DeepSeek聊天模板。

## 2 不同组合对离线和在线的影响

| 阶段 | 两后端共用 | XGrammar增量 | Guidance增量 |
|---|---|---|---|
| 可信离线 | 固定源revision与配置摘要；读取原生加载后的词表、merges、added flags和控制角色；生成同ID混淆词表及输出视图 | 小型TI/编译选项配置 | 查询实际llguidance内嵌分词语义，导出混淆分词规则 |
| 云侧启动 | 按有效配置加载公共制品并预建输出视图；π仍只在可信域 | 显式选择时绑定对应小配置 | 显式选择时绑定对应小配置与canonical规则 |
| 普通请求 | 可信侧运行原生normalizer和预分词；云侧混淆BPE得到原ID；输出按原生stop/特殊标记规则处理并由可信侧还原 | 不触发文法处理 | 不触发文法处理或forcing |
| 首次约束 | 可信侧根据原schema按原生逻辑选择后端、改写并转发；云侧同步所选后端 | 原生编译改写schema与混淆TI | 原生编译/Matcher加混淆canonical回调 |
| 后续请求 | 复用不可变制品；保留原生单后端生命周期和每请求状态 | 保留原生8线程及编译缓存 | 保留原生tokenizer、slicer、forcing和rollback机制 |

公共制品可在同一模型/profile的两后端间复用；不同模型的词表、模板或控制配置变化仍需生成相应内容身份。公共Unicode规则表可以跨模型复用，含π相关规则的制品必须绑定对应profile。auto装配机制未改变，普通请求仍不初始化约束后端。

模型差异主要在可信侧读取原生配置及离线生成等价制品时消化；在线并非完全没有差异。两后端共用可信原生预处理、混淆输入分段和输出控制；XGrammar编译器只换schema与TI输入。Guidance还需在原生forcing调用点执行已导出的等价分词回调，但回调按制品配置执行，不按模型名称选择手写代码。schema语义改写依然后端相关，不因新模型换词表就重写一套。

“根据配置组合算子”可行，但前提是每个算子及连接处都有等价转换。本轮已实现参数化导入和Split序列生成；还不是任意递归算子树的通用registry。普通可信输入直接复用原生normalizer及预分词对象；Guidance回调目前支持identity/NFC，单层Sequence的多个Regex Split后接ByteLevel。Split须为Isolated、invert=false，ByteLevel须关闭add_prefix_space及use_regex。added的single_word/lstrip/rstrip须为false；normalized=true暂限identity。相同条件内的新词表或Split参数可生成新制品，无需模型专用分支；NFC加normalized added、全新分词算法等组合仍需扩展算子能力。

具体例子是DeepSeek的“数字Split→CJK Split→其他字符Split→ByteLevel”：本轮从实际配置读取顺序，在可信输入侧直接执行原生Sequence，在Guidance侧导出各规则的混淆像并交给原生Split执行。以后同类模型增减已支持的Split步骤，不需要再增加DeepSeek式模型名称判断。量词、断言和字符集合仍须落在已实现的正则转换范围内，不能任意组合后自动视作已验证。

## 3 DeepSeek资产与最小适配

使用官方deepseek-ai/DeepSeek-V4-Flash，固定revision为60d8d70770c6776ff598c94bb586a859a38244f1。未换成0731、V4.1或修改image ID的其他tokenizer。下载17个tokenizer、配置、许可和说明文件，无原模型权重。

| 项目 | 实际内容及处理 |
|---|---|
| ID空间 | 完整0至129279，共129280个ID；没有缩小词表或重编号 |
| BPE与added | 原BPE表128000条、merges127741条；added1283条，其中ID0/1/2在两表重叠；没有merge引用这些重叠ID |
| 预分词 | identity normalizer；数字分组、CJK及其他字符规则三层Split，最后ByteLevel；运行顺序保持原生 |
| 特殊配置 | 原生HF声明的all_special_ids为0/1，底层special flags有1230条，两个口径分别保留；tokenizer PAD为1，名字含pad的ID2不是当前PAD；generation没有声明PAD |
| 小模型 | 随机单层Llama，hidden/head_dim32，完整embedding与head均为129280×32；两侧权重摘要一致；不验证原DeepSeek网络结构和效果 |
| 制品大小 | 公共mixed_tokenizer.json为5,886,218字节；Guidance分词附加JSON为212,541字节。大小不是请求时延测试 |

| 修改模块 | 改动原因及一致性依据 |
|---|---|
| reference与build | 新source manifest替代固定Qwen来源假设；从原生HF加载后snapshot读取有效配置。重叠ID只保留added视图，确认不参与merge后排除普通视图，避免把全角标记误当ByteLevel拼写 |
| frontend与client | 直接复用原生normalizer/完整预分词Sequence；按原生先后处理normalized=false及true两次added匹配。新source必须与runtime摘要绑定；模板继续走原生get_tokenizer |
| runtime与部署facade | tokenizer BOS/PAD和generation角色分开保存；DeepSeek原生pad=1得以保留，generation未声明的状态不被篡改 |
| detokenizer | ByteLevel载体供DecodeStream使用，可见混淆Unicode标记供原生added-token输出分支使用；原先拒绝全角标记的问题已解决 |
| Guidance分词模块 | 按实际Split列表导出字符谓词的混淆像，保持原生量词、前瞻及顺序；不把DeepSeek三层Split近似成Qwen单层 |
| 来源绑定 | 补充可被原生加载器读取的辅助文件摘要与非JSON模板处理；有效EOS来自原生对象，仍与generation EOS分开；versioned tokenizer限已绑定直接文件 |

对于同类ByteLevel BPE，仅词表/merges改变时，这套适配不需要新增模型名称分支。新模型若使用Unigram、WordPiece、byte-fallback、不同decoder或自定义Python逻辑，则需要对应算子适配；不能只给词表就宣称全部兼容。Mistral等原生特殊入口也必须按实际原生路径另行核对。

## 4 一致性依据和具体例子

普通输入先使用原生预处理确定分段，再混淆每段。BPE词表字节、左右操作数和合并结果同步映射，token ID及rank不变，因此每一步合并选择不变。这一性质不依赖模型名称。added匹配两次处理的先后关系同样保留，不能合成一个最长匹配器。

XGrammar的额外条件是改写后的语言等于原语言的字节置换像，且每ID字节、stop与编译选项对应。Guidance还要求canonical分词回调在混淆前后返回同一ID序列。DeepSeek三层Split的字符集合通过实际llguidance内嵌引擎枚举，然后做置换并交给原生Split；不依赖另一个Unicode库猜测类别。

示例：原JSON候选为 {"任务": "修复", "完成": true}，本次profile下的混淆候选为 {"侾錡": "俩鰏", "驊莟": true}。两侧候选使用同一组11个ID：24313、6533、3362、582、23229、1760、582、4715、3362、3292、95。XGrammar的12个完整位图检查以及接受/完成状态一致；Guidance同例也通过。这里是指定候选的文法路径对照，不是声称随机模型具有任务理解能力。

本轮还保留一般FSM、中文EBNF、JSON对象/数组/属性、递归等实际编译用例。有限样本未出现差异不能推出任意schema和全部前缀的一致性；原生自身错误或mask遗漏也不因两侧一致而变成正确输出。

## 5 验证结果

| 验证层 | 实际结果 | 解释 |
|---|---|---|
| 工程全量回归 | 635个方法通过，0失败、0错误；2个既有Cohere依赖子用例跳过 | 包含既有Qwen路径及本轮DeepSeek来源/输入/模板回归 |
| 来源绑定闭环 | 全量后两项补强，13项定向回归通过 | 其中2项为新增；累计覆盖637个去重方法，不能相加写成648项独立测试；CLI绑定补参另以2次实际text/chat准备验证 |
| 真实CPU HTTP | 35项检查通过，4个服务生命周期 | XGrammar15对、Guidance18对真实生成；另2项确认普通请求不初始化grammar |
| XGrammar完整mask | 170例：169例有限观察一致，1例双方原生词表越界失败；差异0 | 比较3289次129280-ID位图；失败例引用旧Qwen的Token248060，超出本词表 |
| Guidance完整mask | 270例：239例有限观察一致，15原生编译错误、15原生序列化错误、1原生运行错误；差异0 | 比较4010次完整位图，默认forcing未关闭；失败与成功生成分开统计 |
| added及输出控制 | 全1283 added ID、408组合、60,480次更新全部一致 | 四种skip/spaces组合、普通/特殊边界、Unicode分片、prompt priming、跨token stop与截断 |
| 输入与模板 | 全added独立/夹杂输入、多语言/代码/随机字符串、thinking开关与tools模板的prompt ID一致 | 模板输入检查不是完整reasoning/tool parser生成流程验收 |

XGrammar的部分候选仍表现出原生accept_token接受而mask未放行：已记录递归JSON例与Token(15,16)例，两侧相同。EOS字面量例的ID1由原生作为stop处理，不能当作普通字符串输出。Guidance中literal <think>abc</think>保留两侧相同的原生forcing运行失败。以上均不计为模型适配新增差异，也不计为完整功能成功。

所有最终推理和mask对照均记录代码及制品摘要。来源补强后重新生成同profile的公共payload与Guidance附加制品，内容与已测制品完全一致；修复不会暗中修改π或词表。

## 6 本轮边界与下一步

已验证的是官方完整tokenizer/词表与两个后端，在集中式CPU随机小模型下的ID、文本及约束行为。没有加载原DeepSeek-V4权重，没有验证其MoE/注意力/MTP、多模态、真实NPU性能、模型效果，或全部模型parser组合。没有新做300ms、TTFT或吞吐性能验收。

后续模型接入优先读取原生实际tokenizer和有效服务配置，匹配已支持算子；相同算子只增加数据和绑定。超出算子集合时补独立适配器及原生对照，不修改后端核心，不以“尚未证明”拒绝在线schema来掩盖实际覆盖问题。

当前版本保持两个配对分支，完成后供用户检查，未commit/push。原方案3与既有已发布XGrammar节点不变。

## 7 证据和官方来源

完整数据见DEEPSEEK_FLASH_RESULTS.json及results/deepseek-flash-*文件；中文JSON、中文EBNF和一般FSM轨迹收录在mask汇总。具体部署命令见DEEPSEEK_FLASH_DEPLOYMENT.md，模块接口与扩展论证见MODEL_BACKEND_GENERALITY.md。

官方模型固定版本：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/60d8d70770c6776ff598c94bb586a859a38244f1

官方消息编码说明：https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/60d8d70770c6776ff598c94bb586a859a38244f1/encoding/README.md

原生vLLM代码依据：当前配对ec26b7bb691fd5d3b5f6abc7aebd59216c1861d1中的ModelConfig、tokenizer registry、deepseek_v4 wrapper及两个structured_output后端。官方preview encoding与当前vLLM内置版本存在差异，本轮严格以当前vLLM原生流程为比较基线。
