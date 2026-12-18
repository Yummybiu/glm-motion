# 画面里有后轮，能证明工人正在装后轮吗？

2026-12-18 · GLM-4.6V-Flash · [汇总计数](wheel_counts.json) · [动作取证](evidence.md) · [工单与复核](review.md)

**任务**　复核员要找同一辆玩具车安装后轮的片段。输入只有工单要求和若干已有候选，系统可以推荐一段，也可以交给人工。推荐必须能回到原录像、帧和局部坐标。候选由步骤标注给出，评测不包括从长录像生成候选、判定安装质量或自动验收。

## 一次真实误报

在录像 `18_assy_0_1` 中，第 2151 帧标为后轮安装，手握着黑色轮胎，部分连接结构被挡住。第 2471 帧标为前支架和螺钉安装，原图左侧的后轮已经装好，双手正在右边操作粉色部件。第 3387 帧标为前轮安装。三者各再取 4 帧和 8 帧之后的图。

| 步骤起始取图帧 | 手局部两种问法的校正分差 | CLIP 全图分差 | 联合建议 |
|---|---|---|---|
| 2151 | −0.0625，+0.4813 | −0.01360 | 分歧，暂缓 |
| 2471 | −0.3125，−0.2687 | −0.00377 | 后轮，误推 |
| 3387 | −0.0625，+0.3563 | −0.01491 | 分歧，暂缓 |

负号支持后轮。模型没有被告知上述帧号和步骤。复看第 2471 帧的实际局部，里面主要是手、白色支架和粉色部件，轮胎只在边缘露出少量黑色。即使再问两次是否在操作轮组，分差也均为 +3。不能把错误直接归因于模型看到了完整后轮。**两种提示一致、两个模型也一致，仍然可能指错操作。** 这一条错误在后面的索引保护下仍会保留。

## 1. 先区分三种问题

- **同车排序**　已知两段恰好各装一端。两段各自打分，前轮段得分更高才算该车成功，平分记失败。一辆车只计一次。
- **单段判断**　独立看一段，按正负号判前后，零分计未决且不算对。两段都被判后轮时，排序仍可能正确。
- **工单取证**　允许混入其他操作、找不到目标、或多个候选冲突。只有唯一的候选符合条件才推荐。分开计正确、错误和转人工。删除目标的实验沿用剩余片段的原分数，检查在缺少证据时会不会误推。

数据来自 [IndustReal](https://github.com/TimSchoonbeek/IndustReal) 的 [4TU 资料](https://data.4tu.nl/datasets/b008dd74-020d-4ea4-a8ba-7bb60769d224)。按[官方步骤表](https://github.com/TimSchoonbeek/IndustReal/blob/main/PSR/procedure_info.json)在 PSR_labels_with_errors.csv 取前轮 27/28、后轮 30/31 的安装完成事件，和原始状态列核对。装错同样算该轮组的操作。保留同时含两端的全部录像。开发组为 train 20 段加 val 10 段，共 17 人。复验为 test 19 段、10 人，与开发组人员不重叠。事先知道标签分布，6 段曾用于另一项返工试验，结果按开发、复验和剔除这 6 段后三种口径分别保留。这里并非未接触过的盲测。

开发先固定选图和问题。看过开发结果后才固定校正方式及测试组策略。三候选实验是看过复验后追加的诊断。两次查询共用同一录像，同一操作者可能有多条录像，不能当作 38 个独立样本估计显著性。

## 2. 怎样让比较有意义

每段取完成时刻 t、t+4、t+8，10 FPS，跨度 0.8 秒，允许离线使用随后画面。每次 GLM 前向均检查 432 个视觉位置，三张图各 144 个。全图与局部用 448×252，全景和局部拼图用 336×336。后者每个子图分辨率降低。输入包只有匿名编号、哈希及 PNG。模型看不到真值、候选的时间顺序和另一段的画面。

- **位置**　从 HoloLens 的每只手 26 个点中取画内有效点的中位数，至少需 13 个。可用手的中心再取平均，裁 768×432，无手回退画心。比较固定中心、同车交换另一时段的手轨迹、遮掉手窗及重复中帧。交换轨迹要额外访问同一录像的另一时段，只作干预。
- **问题**　同一全图，直接问前后轮，或问正操作的轮组接在宽横板还是两根长梁，由开发图整理宽板对应前轮、长梁对应后轮的项目规则。官方标注只有步骤，结构映射仍需手册或多人复核。问题措辞、知识量和标签字也改变，不能将差异全部归因于某一种能力。
- **分数**　GLM 固定禁用思考，预填原生答案框起始标记，比较第一个内容字“宽”减“梁”的 logit。交换两个描述顺序，按语义对齐后平均。自然生成在全图及手局部另外核验。借鉴 [Batch Calibration](https://arxiv.org/abs/2309.17249)，从均衡的 40 个训练候选预先算出两种问法的均值，用于扣除偏移。训练样本复算时排除同一操作者。复验偏移固定为 +1.56250、−3.48125。固定减同一常数只可能改变分类阈值，不能改善同车排序。
- **纯图像与检测**　冻结 CLIP ViT-B/32，每帧特征单位化，三个向量均值再单位化。用训练库的前后轮类别中心中点作原点，投影到两中心的差向量，排除同人。另用英文短句打分。手轨迹、暗区几何和通用检测框另作标准化原型与近邻对照。Faster R-CNN R50-FPN 用 COCO 权重、置信度 ≥0.25、剔除人框，复验 114 帧有 113 帧返回框。它没有专门识别轮轴或支架的能力。CLIP 原型使用了有标注的参照库，不能解读成零样本比较。
- **成本**　原版 BF16 权重，单 RTX 4090，Torch 2.6.0+cu124、Transformers 5.8.0、SDPA。复验手局部两次分差前向的中位耗时为 0.417 秒，峰值分配约 19,788 MiB。独立的动作问题再花约 0.401 秒。每种问法都重新编码图片。这里不计加载、建库、检测、CLIP 或自然生成，不能当作端到端耗时。

## 3. 手引导的收益没有稳定复现

| 方法 | 开发排序 /30 | 复验排序 /19 | 复验单段 /38 |
|---|---:|---:|---:|
| 先装后轮 | 24 | 12 | 不适用 |
| 只看手轨迹的原型 | 17 | 10 | 19 |
| 通用检测框原型，追加对照 | — | 13 | 26 |
| 手轨迹加通用框原型，追加对照 | — | 12 | 19 |
| CLIP 全图原型 | 26 | 15 | 29 |
| GLM 全图，直接问前后轮 | 10 | 1 | 11 |
| GLM 全图，问结构 | 14 | 14 | 23 |
| GLM 固定中心 | 22 | 13 | 22 |
| GLM 手引导 | 23 | 13 | 25 |
| GLM 换手轨迹 | 22 | 14 | 22 |
| GLM 全图加手局部 | 22 | 15 | 19 |
| GLM 全图加中心局部 | 20 | 14 | 19 |
| GLM 重复中帧 | 17 | 14 | 21 |
| GLM 全图遮掉手窗 | 11 | 7 | 19 |
| GLM 保持过去手位置 | 24 | 15 | 28 |
| GLM 匀速外推 | 23 | 15 | 27 |

表中 GLM 单段用未校正的双顺序分差。复验手引导相对全图改对 2 辆、改错 3 辆，相对固定中心改对 2、改错 2。遮挡整块区域会同时遮掉手和物品，不能证明精确手轨迹必需。直接问前后轮时，38 段里没有一段在交换顺序后两次分差严格同号。1/19 反映这个特定读出不可靠。复验先装前轮的 7 辆中手引导排对 5 辆，先装后轮的 12 辆中排对 8 辆。手引导按人等权的排序准确率 70%，全图 CLIP 为 80%。

开发手局部校正前后 33→44/60，改对 17、改错 6。复验为 **25→25/38**，改对 6、改错 6。前轮由 7→13/19，后轮由 18→12/19。按人汇总 3 人改善、3 人退步、4 人不变。剔除旧录像后 17→18/26。独立自然生成有 28/38 段在交换选项后答案变化，另 10 段全答“梁”，其中 7 段正确。不能把受限打分当作自由生成的准确率。

手部预测只使用取图前 400、200 毫秒的坐标，比较保持与匀速外推。复验有 20/114 帧无当前手中心，92 帧能同时比较，像素平均误差为 59.46 和 71.11。同车排序均 15/19，判对的车完全相同。这个结果没有验证人体姿态预测器的收益，也没有证明需要三帧时序推理。

## 4. 让系统有机会答“这里没有”

先看二选一。CLIP 全图分差和 GLM 手局部两种校正分差同时支持同一端，才接纳这条线索。独立看 38 段已知轮组时，接受 15 条、14 条正确。只用 CLIP 全图按绝对分差取前 15，12 条正确。若同车两段都给出，按工单选择唯一匹配，联合推荐 13 次全对、25 次转人工。单路 CLIP 推荐 20 次全对、18 次转人工。

旧返工录像中，保留紧固锚点 ±15 帧内有步骤完成且 ±50 帧无轮组完成的 17 个窗口，来自 12 段。沿用两组三帧，跨度 3 或 5 秒。给“宽、梁、无”及逆序，在三个字中取分数最高项，两种顺序都判梁的有 17/17。这里“无”也覆盖看不清，测试的是受限选择。原二选一结构提示本身假设存在轮组，在这些窗口仍有 6 次同向，结合 CLIP 后有 2 次误推。

**同车、等时长干扰**　再对每辆复验车取最后一次与所有轮组完成事件间隔超过 50 帧的其他安装完成，排除移除。仍取 t、t+4、t+8，纳入 19 段全部候选。与旧压力组共享一帧，不合并计数。标注只能说明步骤完成时刻，单帧能否判清需要独立复核。重复运行的 38 个轮组二选一分差、三选一分数逐项一致，CLIP 复算最大差异小于 0.000001。

先单独问“手里正在安装或调整轮胎或轮轴吗”。以两种问法的平均分看，同车轮组分数高于干扰的有 34/38，CLIP 英文动作短句 32/38，手窗暗区比例和选更晚时刻均 29/38。GLM 相比 CLIP 多排对 4 次又少排对 2 次。若要求两种问法都支持“是”，接受 32/38 个轮组，也接受 10/19 个干扰。CLIP 用零阈值时只接受 16/38 个轮组、0/19 个干扰。三选一在等时长干扰中 13 次一致误判为梁、5 次顺序分歧、1 次一致判无。

现在同车混入三段，问前轮和后轮各一次。再移除每次所问目标，只保留另一端和干扰。

| 策略 | 正确推荐 /38 | 错推 /38 | 转人工 /38 | 移除真目标后错推 /38 |
|---|---:|---:|---:|---:|
| 全图 CLIP，按方向符号 | 10 | 2 | 26 | 14 |
| 全图 CLIP 与局部 CLIP 结构同向 | 13 | 4 | 21 | 4 |
| 全图 CLIP 加局部 CLIP 动作筛选 | 12 | 2 | 24 | 3 |
| GLM 三选一，两序一致 | 4 | 3 | 31 | 12 |
| 全图 CLIP 加 GLM 局部结构同向 | 11 | 1 | 26 | 3 |
| 上一行再加 GLM 动作筛选 | 11 | 1 | 26 | 3 |
| 全图 CLIP 加 GLM 局部结构及 CLIP 动作筛选 | 6 | 0 | 32 | 0 |

同样推荐 12 条，按全图目标分第一、二名分差排序命中 9 条。事后再把已通过 CLIP 动作筛选且唯一匹配的 14 条按所选片段相对其他片段的分差截到 12 条，命中 11 条，与联合方案打平。该截取使用整批额度，不能当作线上阈值。未截取时，联合方案相对 CLIP 动作筛选多找到 6 条，又少找到 7 条。目标缺失时各有 3 次误报，错在不同查询。**现有数据支持保留便宜的纯图像基线。**

## 5. 删除证据反而让系统敢回答

两个片段同时满足后轮条件时，系统暂缓。如果恰好丢了真后轮，错误片段会成为唯一匹配。在 38 次移除目标中，联合方案误推 3 次，其中 2 次原来暂缓，另 1 次原本就错。新增[索引快照检查](../wheel_guard.py)，用 SQLite 固定工单、录像、候选摘要和原建议，查询时核对录入快照。摘要包含帧、裁图、分数等，输入变更需要重新核验。

| 缺失处理 | 删目标 38 次误推 | 删非目标 76 次正确 / 错误 / 转人工 |
|---|---:|---:|
| 重新挑唯一匹配 | 3 | 24 / 1 / 51 |
| 索引不全一律转人工 | 0 | 0 / 0 / 76 |
| 只保留完整索引中原本已推荐且未变化的片段 | 1 | 22 / 1 / 53 |

这里专门模拟**可信建库后**查询侧丢失候选。快照不知道建库之前漏了什么，无法修复视觉识别错误。114 次删减来自同 19 段录像，属于软件故障回放。SQLite 中提议与已核实事实分表，三候选回放 38 张工单，12 次建议、26 次转人工，已核实事实和关单均为 0。证据完整性与结论正确性要分别检查。

## 6. 这三张图够人判断吗

已实现[双人独立复核工具](../wheel_visibility.py)，本轮尚无人工成绩。两名获准使用数据的复核者各自查看独立乱序的 57 个三帧局部，窗口与 GLM 手局部输入逐字节相同。复核者只拿各自的 A 或 B 文件夹，不看步骤、车辆编号、模型分数或对方表单。mapping.json 仅供本地对齐。分别判断当前动作和连接结构，圈定支持判断的帧，允许写不清楚。两人都说不清楚也算意见一致，所以另计两人都能判、支持帧有交集、判断与完成事件相符。分歧需进一步复核，不能据此把原测试中的错题删掉。这个检查只覆盖手局部。

## 7. 复现与审计

Python 3.11，基础测试用仓库 requirements.txt。完整实验还需 torch、torchvision、transformers、accelerate、safetensors、opencv-python 及本地权重。按官方说明准备每条录像的步骤表和原始状态表、相关 hands.csv 和 rgb/六位帧号.jpg。三组输入包在新目录中创建，复用结果时保留原包和推理代码。推理端只需匿名包、模型及相应代码。下列路径作示例。

```sh
python -m unittest test_wheels
python evidence_frames.py repair --recordings /data/recordings --prepare /data/action_recognition_labels.zip
python wheel_views.py /data/action_recognition_labels.zip /data/recordings dev
python wheel_views.py /data/action_recognition_labels.zip /data/recordings check --check
python wheel_baselines.py dev --config /models/clip --safe /models/clip/model.safetensors
python wheel_baselines.py check --reference dev --config /models/clip --safe /models/clip/model.safetensors
python wheel_detect.py dev check /data/recordings /models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth
python wheel_glm.py /models/GLM-4.6V-Flash dev/views.zip dev/outputs
python wheel_glm.py /models/GLM-4.6V-Flash check/views.zip check/outputs
python wheel_score.py dev dev/counts.json
python wheel_score.py check check/counts.json
python wheel_calibrate.py dev dev dev/calibration.json --database dev/verified.sqlite
python wheel_calibrate.py check dev check/calibration.json --previous repair/manifest.json --database check/verified.sqlite
python wheel_stress.py pack check /data/recordings repair/manifest.json
python wheel_stress.py cpu check dev /models/clip /models/clip/model.safetensors
python wheel_stress.py infer /models/GLM-4.6V-Flash check/stress.zip check/stress_results
python wheel_stress.py score check dev
python wheel_matched.py pack check /data/recordings
python wheel_matched.py cpu check dev /models/clip /models/clip/model.safetensors
python wheel_matched.py infer /models/GLM-4.6V-Flash check/matched.zip check/matched_results
python wheel_matched_score.py check --database check/matched.sqlite
python wheel_guard.py check check/inventory.sqlite --create --replay check/guard_counts.json
python wheel_review.py check check/matched.sqlite --asset 18_assy_0_1 --part 后轮 --source matched --recordings /data/recordings
python wheel_audit.py dev check repair/manifest.json /data/recordings local_counts.json
python wheel_visibility.py check visibility
# 两人各自完成表单后才执行下一行
python wheel_visibility.py check visibility --score
```

核对过程按源文件 SHA-256 和裁剪坐标重建全图、手局部，再逐像素比较输入。开发组 180 帧，复验组 114 帧，三候选组 171 帧，其中 114 帧沿用复验组。逐条回放建议，检查提议没有写入事实或关单。复算依赖本地已有输出。脚本不含录像、逐例模型输出、检查点或工单数据库。汇总中的 `check` 是复验，`matched` 是同车干扰，`posthoc` 是额外配对和预算分析，`inventory` 是删除回放。
