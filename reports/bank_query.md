# 同一录像换个问题，按候选位置重读手部

一位训练者放下了哑铃。第 28 秒是不是又抓了一下？如果临时改问“手有没有碰到脸”，之前算过的东西能保留多少？

先为两个手腕附近各保存一幅 112×112 局部图的视觉词元。换题时从数据库读取需要的行，重新编码问题、重建图像占位与位置编号、运行全部语言层。这样可以在录制结束后补问新问题，也可以只复核一段有争议的画面。程序输出具体时间、两次判读和待核原因，不承诺从局部图恢复完整场景或追踪多人。

## 本地操作

需有权使用的单人短视频、两份 ONNX 姿态相关权重和本地 GLM-4.6V-Flash。准备见[视频提取与运行环境](episode_seek.md)。提取可用 CPU，建库和问答在支持 BF16 的 CUDA 卡上执行。示例用本地模型目录，命令中的预算、秒数与帧号需按自己的档案替换。已有档案从第二条命令开始。

```shell
python episode_seek.py extract clip.mp4 --out clip.sqlite --weights ./pose_models --click 0.5 0.5
python bank_query.py build --archive clip.sqlite --bank clip.tokens.sqlite --index clip.map.json --model ./GLM-4.6V-Flash --codec bf16 --batch 16
python bank_query.py info --index clip.map.json
python bank_query.py ask --index clip.map.json --bank clip.tokens.sqlite --model ./GLM-4.6V-Flash --question "图中这只手是否正握着哑铃？" --max-views 200 --details
```

- `info` 无需 GPU，显示取样位置数、去重视图数、批数、视觉词元、两种问法需执行的样本数及有效载荷字节。全表查询可重复传 `--question`。预算为每个问题的去重视图数之和，两种选项映射分别执行并单列开销。
- 建议先用小档案加 `--verify-archive clip.sqlite` 做一次 BF16 回归。核对存档重算与原图前向的末位全词表，计费视图翻倍。常规读取无需再次提供原始档案。首次绑定模型会校验本地文件，耗时与 GPU 推理分开看。
- 相同建库命令重试可复用已提交的完整批。更新模型、预处理、代码或运行设备时请创建新的索引。索引与词元库均视作敏感数据，在可信的本地环境保存。不要提交录像、手部图、特征、模型或查询回执。

**只问几个位置。** 秒数按原档案的播放时间，区间左闭右开。帧号须为已索引的原片帧号。两种入口不能混用。下面演示第 28、29 秒以及对应的一个 30 fps 示例。先检查报价中的 `model_rows`，它包含保持源批形状所需的填充。

```shell
python bank_shortlist.py --index clip.map.json --seconds 28 30 --quote
python bank_shortlist.py --index clip.map.json --frames 840 870 --bank clip.tokens.sqlite --model ./GLM-4.6V-Flash --question "图中这只手是否正握着哑铃？" --max-views 16
```

经常查询少量位置时，可将完整的块库一次性转为独立的行库。保留原映射，转存需额外空间。行库节约读出的数据量，语言层执行的批大小与填充数保持不变。

```shell
python row_bank.py --bank clip.tokens.sqlite --index clip.map.json --rows slim.sqlite
python bank_shortlist.py --index clip.map.json --seconds 28 30 --rows slim.sqlite --quote
python bank_shortlist.py --index clip.map.json --seconds 28 30 --rows slim.sqlite --model ./GLM-4.6V-Flash --question "这只手是否接触了头部或脸部？" --max-views 16
```

## 为什么要保留两次判读

固定图片，先设 A 表示是、B 表示否，再交换 A/B 含义。倒序时把差值转回“是减否”。两次都为正且整词表首选均合法才认为该腕支持肯定。平分、方向冲突或输出其他词都保留不确定。任一腕支持肯定即可报告该时刻。只有两腕都明确否定才记录为否。若最高分并列或缺乏肯定证据，返回待核。腕槽是姿态模型的关节索引。候选之外没有判读，无法据此断言整段没发生。

| 代码 | 需要保证的条件 |
|---|---|
| [视觉存储](../visual_bank.py) 与 [模型接入](../glm_visual_bank.py) | 以像素顺序、模型版本、批形状和精度区分条目。仅复用 merger 的输出。语言层不用旧问题的 KV |
| [索引与重读](../bank_query.py) | 还原每个原始帧的 PTS 和腕槽。保留交换选项前后的分差与全词表首选是否合法 |
| [组批](../sparse_bank.py) 与 [范围检索](../bank_shortlist.py) | 按源批大小分别重组，末批可重复最后一行，计入执行成本并丢弃填充预测 |
| [可选行库](../row_bank.py) | 绑定原块与行偏移，校验来源和载荷。用一个只读连接加载需要的行 |

## 本地回归记录

开发用 RTX 4090，冻结 GLM-4.6V-Flash。材料为已经看过的三个短片，共 98 个一秒位置、196 个腕图。以下时间为模型常驻后的复查时间，不含解码、姿态建档、模型加载及首次建库。此处是实现一致性测试，没有用来估计新用户准确率。

1. **能否换进程。** 两道问题、两种选项映射的 784 份末位全词表，BF16 复算与从原图开始逐项相同。跨进程复查 18 个请求，判读与位置一致。BF16 有效载荷为 25,690,112 字节。逐词元 INT8 为 12,857,600 字节，出现一次短暂抓握被判为未知。默认保留 BF16。
2. **能否少算。** 在其中一轮对照，三片一次完整问答合计 392 次样本前向，耗时 5.26 秒。每片给定三个候选时刻，合计 18 个有效视图，含填充 48 行、两种映射共 96 次样本前向，耗时 1.52 秒。所选位置与全查判读一致。这九处由调用方提供，全片召回没有被验证。
3. **钱花在哪里。** 另一组研究回放中，1,925 个位置预选出 742 个。保持源批大小需执行 749 行。在相同的 749 行和同一连接策略下，读完整块的有效载荷为 979,894,272 字节，按行读为 389,021,696 字节。交替三轮，读库到问题隐藏状态及分数的平均用时为 20.39 和 16.05 秒，核对的输出逐项相等。计时不含创建候选、后续检索和转存约 96 秒，使用另一种研究读出。仅存储与重组机制和此处共用。低频查询优先保留块库。

```shell
python -m unittest -q test_visual_bank test_bank_query test_sparse_bank test_row_bank
```

测试覆盖伪造输入的拒绝、索引变化、成本上限、尾批、空档、选项冲突和恢复。GPU 和视频不随仓库发布，复现数值需另备本地材料。
