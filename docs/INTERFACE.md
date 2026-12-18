# 异地接入协议

[首页](../README.md)　[技术方案](TECHNICAL.md)　[复核方法](VALIDATION.md)

## 1　数据边界

`python -B -m qm_eval template --output demo.npz` 会写出格式 A 的合成示例。用 `numpy.savez_compressed` 将自己的同名数组保存为一个 NPZ。禁止对象数组，读取时关闭 pickle。每个文件只放公共字段及 A、B 两套中的一套，不要附标签、窗口 ID 或其它列。对应关系另存于接收端。建议从 1 到 32 窗小批开始。

N 表示窗口数且必须大于零。所有字段在第 0 维一一对应。浮点输入建议使用 float32，`paths` 与风险、估值可保留源数据 float64 精度。全部数值必须有限，概率为 0 至 1。每个窗口内部从旧到新，当前时刻为 0。几何量以当前后轴为原点，x 向前，y 向左，米、秒、弧度。每行的 25 个候选必须保持相同顺序，0 号为原轨。切勿只重排一张数组。

### 公共字段

| 名称 | 形状 | 含义 |
|---|---|---|
| `time` | N × 4 | 实际相对时间，严格递增并以 0 结束，如 −1.5、−1、−0.5、0 |
| `ego` | N × 4 × 7 | 各帧车体坐标中的 vx、vy、ax、ay，随后是相对当前帧的 x、y、yaw |
| `camera` | N × 4 × 8 × 24 | 冻结 DINOv2 特征经原 PCA 和缩放后对 16 × 32 空间求均值。相机顺序 L0、F0、R0、B0、L1、R1、L2、R2 |
| `objects` | N × 4 × 16 × 10 | 四路主相机上每帧至多 16 个检测槽。字段见下文 |
| `color` | N × 4 × 16 × 24 | B、G、R 各 8 格直方图，每通道和 1/3。无效槽填零 |
| `edge` | N × 4 × 16 | 布尔值，真表示检测位于边缘或可见性存疑 |
| `paths` | N × 25 × 8 × 3 | 请求的首段轨迹，从 0.5 到 4 秒，逐点 x、y、yaw |
| `first` | N × 25 × 4 × 6 | 控制器响应的八个半秒位姿转为四组控制量，生成法见下 |
| `xy` | N × 25 × 41 × 4 × 2 | 当前至 4 秒，每 0.1 秒一个响应位姿的四角坐标，依次左前、右前、左后、右后 |
| `B8`、`C8` | 各 N × 128 × 112 | 两种预测道路有符号距离场，单位米，界内正。协议要求两者齐备，以便同窗比较 |
| `wa_risk`、`student` | 各 N × 25 × 4 | 两套冻结的上游风险，顺序为有责碰撞、越界、方向违规、信号灯违规。数值越大风险越高 |

检测槽依次为对齐后的 x、y、置信度、COCO 类别、相机号、归一化框中心 u、v、归一化宽、高、有效位。类别 3、4、6、8 分别对应小汽车、摩托车、公交、卡车，相机编号 0 到 3 对应上述前四路。原检测筛选采用分数至少 0.20、范围 65 米。有效位 1，无效槽十列全零。每帧需要唯一检测行，颜色和标记必须与行号绑定。

`paths` 是请求，`first` 和 `xy` 来自同一控制器响应，不能假设两者始终相同。原实验用 LQR 跟踪请求轨迹。下例的 `response_knots` 是跟踪后每半秒的位姿，`successor_knots` 是从当前历史得到的六种局部后继请求。二者末两维均为 8 × 3，均不含 0 时刻。禁止把真实未来轨迹作为控制输入。

```python
from qinmeng_worldmodel.failure_world import commands

first = commands(response_knots)       # N × 25 × 4 × 6
request = commands(successor_knots)    # N × 6 × 4 × 6
```

道路网格中心起点为 (−4, −24)，两轴间距 0.5，终点 (59.5, 31.5)，含端点。任意候选的任意角出界都会令整窗回退。`complete` 由坐标计算，不判断遮挡、相机失效或传感器质量。上游缺失时不要用零特征冒充真实输入。

### 格式 A　重算反事实分支

| 名称 | 形状 | 含义 |
|---|---|---|
| `context` | N × 215 | 冻结共享上下文与记忆特征的拼接，包含参考计划先验 |
| `branch` | N × 25 × 565 | 原 `failure70_train.observed` 的 `x`，包含候选条件和上游归一化特征 |
| `request` | N × 6 × 4 × 6 | 上述六种后继控制，供每个首段的端点使用 |
| `history_anchor` | N | 进入 CF 之前的整数动作 0 至 24。非零时保留 |

字段构造见 `examples/wa_jepa_fusion/failure70_train.py` 的 `observed`。相同维度的其它编码不保证语义一致。包内双种子世界模型计算下面四项。

### 格式 B　复用已有 CF 结果

| 名称 | 形状 | 含义 |
|---|---|---|
| `prior` | N × 128 | 先 721 后 722 两个初态拼接 |
| `now` | N × 25 | 两颗网络即时效用经 sigmoid 后平均 |
| `future` | N × 25 × 6 | 六个后继的独立效用经 sigmoid 后平均，尚未乘即时效用 |
| `anchor` | N | 原 CF 最终选择，整数 0 至 24。不是专家标签 |

## 2　可选的道路投影与预测

已有 B8、C8 距离场时跳过。已有原定义的 33 通道投影时直接调用 `fields.predict`。若有八路图像及匹配视觉特征，可先用 `fields.project`。原始 RGB 单独不能生成约定的特征。

```python
from qm_eval import fields

# rgb          uint8    [N,4,8,192,352,3]
# patches      float    [N,4,8,24,16,32]
# projection   float    [N,4,8,3,4]
for name in ("B8", "C8"):
    features = fields.project(rgb, patches, projection, name)
    packet[name] = fields.predict(features, name)
packet["camera"] = patches.astype("float32").mean(axis=(-2, -1))
```

矩阵将当前后轴系中的三维点投到每张原始 1920 × 1080 图像的像素系，需含历史位姿补偿。投影按时间、相机顺序排布，建议先用单窗核查。PCA 基、DINOv2 和检测权重由调用方提供。

## 3　选轨、切换配置和查看结果

```python
import numpy as np
from qm_eval.packets import prepare
from qm_eval.runtime import ARMS, VERSIONS, predict

with np.load("demo.npz", allow_pickle=False) as f:
    packet = {k: f[k] for k in f.files}
for version in VERSIONS:
    batch = prepare(packet, version)
    for arm in ARMS:
        result = predict(batch, version, arm)
        changed = (result["action"] != batch["anchor"]).sum()
        print(version, arm, int(changed))
```

`v1` 为几何关联，`v2` 为学习关联和速度，`speed` 为学习关联加旧速度。六个配置是 `B8_static`、`C8_static`、`B8_memory`、`C8_memory`、`B8_history`、`C8_history`。一个版本只需构造一次特征，跨版本必须重新构造。命令行的 `--device cuda --bf16` 仅改变记忆读出的计算精度。默认 CPU FP32，CF 在 CPU 计算。

命令行 `evaluate` 输出一个 NPZ。`action` 是 N 个选择编号，`selected_paths` 是对应的 N × 8 × 3 请求轨迹。`anchor` 与 `complete` 用于复核。`road_risk`、`eligible`、`utility` 都是 N × 25，依次为校准新增道路损害概率、硬门控资格、相对原轨的净收益。资格尚未应用历史锁定和切换门槛。`probabilities` 的形状为 N × 25 × 25，末维按以下零起始编号解读。

| 列 | 意义 |
|---|---|
| 0–3 | 1 秒最近车身净空四档，分界为 2、5、10 米 |
| 4–5 | 1 秒无前车、存在前车 |
| 6–7 | 四秒内无道路违规、有道路违规 |
| 8–9 | 四硬项全过、至少一项失败 |
| 10–13 | 1 秒近距与越界联合，类别为 2 × 近距标记 + 越界标记 |
| 14–21 | 1、2、4 秒净空小于 2 米的联合模式，类别权重 4、2、1 |
| 22、23、24 | 即时价值、相对原轨新增道路违规、相对原轨修复道路违规，三项独立 |

前六组分别归一化。`complete = False` 时输出保留锚点，资格全假，三个浮点预测数组为 NaN。统计预测误差时排除这些空预测，并单独报告回退次数。Python 的 `predict` 只返回五个推理数组，锚点和完整标记见 `batch`。
