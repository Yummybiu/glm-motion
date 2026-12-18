# glm-motion

**用 GLM 做视频取证，哪些结论能交给人复核？**

一辆玩具车已经装了后轮，操作者正在拧前支架。工单要求“找出安装后轮那一步”。系统会选手握轮胎、连接处被挡住的镜头，还是轮子一目了然、手却在做另一件事的镜头？

[装配视频取证实验](reports/wheels.md)记录了这个真实误报。对 19 段录像中的 38 次复核请求，GLM-4.6V-Flash 与 CLIP 联合筛选推荐 12 次，其中 11 次正确。加入动作筛选的 CLIP 在相同推荐数下也答对 11 次。删掉候选再提问，发现系统有时会把原来的暂缓变成错误推荐。现在可以[回放这类故障](wheel_guard.py)，逐帧核对证据来源。候选时刻由标注给出，未测长视频端到端检索。

[多看哪一帧能纠正错单](reports/recall.md)追踪了同一误报。给真后轮补图，工单从错推变成转人工。再补支架画面，才选对后轮。对 38 段轮组，按原判断分歧触发回看时，姿态选时与预选固定帧在全图上分别答对 25、27 段，在手部局部上分别答对 29、28 段。去掉示例录像后，局部两者打平。报告把单段判断、同车排序、正确推荐与缺失目标误推分开统计。

[手移开后还是刚才拧的那一处吗](reports/binding.md)用 15 条新维修录像检验跨段关联。45 次查询中，同样推荐 15 次，手部和图像联合选时再由 GLM 判断推对 10 次，固定早期 GLM 与纯图像五档检索各推对 14 次。另用 30 组实际换位检验模型会不会接受其他部件。探索中先靠早期图像找来源，再看同一候选稍晚的画面，来源正确且能看清连接处的次数从 10/45 增至 22/45，来源误判仍有 9 次。

[从接触位置跟到松手以后](reports/contact.md)把选起点、传递位置和判断证据拆开。15 条维修录像中有 32 个可核对的短时终点，给定起点时，CoTracker3 配合邻域变换命中 29 个。自动选起点时，手部关键点密度命中 20 个，GLM 选择命中 8 个。手换到另一枚销后，即便给定起点，四种取帧和分段组合都只跟对 4/11。另用自拟工单检验 GLM 能否区分用户想看操作过程、松手后的细节，还是需要额外记录才能核实的结论。

## 从动作检索到取证

> 找出手腕在画面中下移、但相对同侧肩膀上移的片段。

两种方向可以同时成立。比如一个人蹲下时，手腕在画面里往下走了 30 像素，肩膀往下走了 70 像素。把两帧的肩膀对齐再看，手腕反而抬高了 40 像素。

这里把短视频里的手腕运动记成两个字段，建好索引后可以用中文查。YOLOX 和 RTMPose 负责找人、估计关节位置，程序算位移。碰到规则读不懂的方向描述，再请 GLM-4.6V-Flash 帮忙。

沿着这两种方向，我还做了一个[视频问答实验](reports/pose-transfer.md)。给 GLM 加上姿态轨迹以后，它能判对方向，却经常写不出符合要求的短答。改过监督目标后，又换了一段视频，看看它到底在跟着什么回答。

如果追问“倒牛奶的那只手，拿瓶前上一次拿起了什么”，还得认出物品、分清两只手。我对照了 [KIT 同一任务的 60 段双手动作标注](reports/kit.md)，发现看起来最均衡的一组，几乎都包含双手一起抬砧板的动作。

另一个问题是[看到返工，能确定修好了吗](reports/procedures.md)？在 IndustReal 的 84 段录像里，按动作标注找“拧紧、松开、再拧紧”，能找到全部 9 段有部件从装错变为正确的录像，也会多报 9 段。这里记录了手部轨迹、颜色区域、原帧特征的对照，以及为什么还不能据此判断大模型有用。

在这 18 段候选里，我让 [GLM 自己选择两张高清图](reports/evidence.md)，和固定延迟、清晰度、手部轨迹加检测框、直接读 RGB 做对照。模型选的时刻覆盖了 8 次窗口内修复中的 6 次，固定晚看 5 秒能覆盖 7 次。交换 A、B 的含义，还发现了答案位置偏好。

接着问一个可以实际执行的问题。[一处修好了，可以关哪张单？](reports/review.md) 用 SQLite 回放两个部件的历史，检验取证、审批、重试和审计的关系。运行 `python review_store.py` 即可查看模拟工单，不需要下载模型或真实录像。

## 先试一条

Python 3.11，依赖只有 NumPy 和 Pillow。下面用四条模拟轨迹跑一遍，不用下载视频或模型。

```sh
python -m pip install -r requirements.txt
python demo.py --out runs/demo
```

```text
demo_1   画面 +30 px   相对肩膀 -40 px
demo_2   画面 +30 px   相对肩膀 +20 px
demo_3   画面 -20 px   相对肩膀 -20 px
demo_4   末帧缺少关键点，跳过
找出手腕在画面中下移、但相对同侧肩膀上移的片段。
匹配片段 demo_1
```

去掉 `--out` 可以反复试。想看完整的返回结果，可以查刚才生成的索引。

```sh
python motion.py search --views runs/demo --method grammar --question "画面中右腕往下移动。"
python motion.py search --views runs/demo --screen D --body U
python motion.py search --views runs/demo --method grammar --batch examples/search.txt
```

第一条会找到 `demo_2`。第二条直接筛选字段，和开头的问题等价。第三条逐行读[示例问题](examples/search.txt)，最后一条问手腕摆动了几次，超出了索引能回答的范围。返回值里的 `executed` 可以区分没查到和没执行。

## 用自己的视频

在首帧点一下要跟踪的人，选定一只手，再给四个帧号。`click` 是相对画面宽高的横、纵坐标，左上角为零。`left` 和 `right` 以画面中的人自身为准。

建索引要额外安装 OpenCV、rtmlib 和 CPU 版 ONNX Runtime。将以下两个 ONNX 文件放在 `weights/` 下，或者用 `--weights` 指定它们所在的目录。

- `yolox_m_8xb8-300e_humanart-c2c7a14a.onnx`
- `rtmpose-l_simcc-body7_pt-body7_420e-256x192-4dba18fc_20230504.onnx`

```sh
python -m pip install opencv-python rtmlib==0.0.15 onnxruntime
python motion.py clip --input data/video.mp4 --frames 0 2 4 6 --click 0.45 0.5 --side left --weights weights --out runs/clip
```

帧号从 0 开始，按时间递增。`runs/clip/answer.json` 里有首尾坐标和位移，可以对着导出的 PNG 检查人物框。多个片段写进 [clips.jsonl](examples/clips.jsonl)，每行对应一个时间段里的一只手。视频路径相对于清单文件，示例的两行分别查同一个人的左手和右手。

```sh
python motion.py index --manifest examples/clips.jsonl --weights weights --out runs/index
python motion.py search --views runs/index --method grammar --question "手腕距画面底边更近。"
```

每次建索引都用一个新目录。索引里会保存视频帧和本机路径，自己留着就好。

## 什么情况下会用到 GLM

[规则解析器](guard.py)先看问题限定了哪只手、哪种参照。比如“把肩膀看成不动的零点，手腕最后比之前低了一些”，参照是肩膀，方向的说法比较绕。`hybrid` 模式下，[GLM](slots.py) 可以补全方向。即使它还猜了一个画面方向，[查询逻辑](runtime.py)也只取问题问到的部分。

```sh
python motion.py search --views runs/demo --method hybrid --model models/GLM-4.6V-Flash --question "把肩膀看成不动的零点，手腕最后比之前低了一些。"
```

默认的 `hybrid` 按需加载本地模型，需要 CUDA 环境。只在 CPU 上跑时显式传 `--method grammar`，或直接指定 `--screen`、`--body` 等字段。模型配置和各组对照见[实验记录](reports/decoding.md)。

## 为什么让程序算位移

最初让 GLM 试了几种看法。直接给它原视频，它常答“向上”，换成固定裁剪就常答“向下”。如果先看正确答案，允许每个问题挑一路，48 段里有 47 段的两问都能答对。把两路预测一起随机打乱，重新分配给这 48 段视频，这个数字的期望仍有 45.375 段。

写两个函数，一个永远答上，一个永远答下，按同样的办法还能拿满分。后来就把两个方向直接算进索引，用 GLM 读中文问题。运行 `python metrics.py` 可以看这个[打乱对照](reports/decoding.md#打乱视频再试一次)怎么算。

## GLM 用上了姿态吗

用同一只手的四个时间点训练[姿态适配器](pose_adapter.py)，把 8 个连续向量放进提示序列。另取 32 段视频，每段分别问画面方向和相对肩膀的方向。原版 GLM 有 9 段两问都对，接入姿态并训练完整短答后有 28 段。只训练投影层、再加 LoRA、直接用坐标计算，答对的都是同样的 28 段。

保留姿态，把视觉特征换成另一段视频的，联合训练模型的 64 个回答一个也没变。保留视频，把姿态倒过来，两次训练分别有 64 和 61 个回答变化。这个任务里，轨迹已经足够回答大部分问题。检索入口仍使用上面的几何索引。

运行 `python pose_eval.py` 可用[配对计数](reports/pose_counts.json)复算新一组结果。[实验记录](reports/pose-transfer.md)里还有 Qwen3-VL 对照、短答训练和固定工具对话的失败案例。

## 还会漏掉什么

在一个 35 段视频的小库里，开头这条查询找出了 3 段，标注里还有 5 段符合条件。就算给对了检索条件，跟错人、关节位置偏差或首尾帧缺少关键点也会影响结果。现在只比较首尾的竖直位移，中途抬起又放下的动作看不出来。

[实验记录](reports/decoding.md)里分开列了模型看视频、程序算坐标、模型读中文问题的结果。`python metrics.py` 从[汇总计数](reports/counts.json)复算指标，`python -m unittest -v` 跑离线测试。
