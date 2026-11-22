# CARLA UAV Camera–LiDAR Dataset

|![demo](assets/demo1.gif)|![demo](assets/demo2.gif)|
| --- | --- |
|![demo](assets/demo3.gif)|![demo](assets/demo4.gif)|

## 简介
这是一个基于 [CARLA](https://carla.org/) (v0.9.16) 的无人机视角多传感器数据集录制与回放工具。项目让 UAV 沿 CARLA 道路规划路线飞行，支持多种天气与光照、平滑变速、变高度、周期悬停，以及可开关的横滚、俯仰和航向扰动，同步采集 RGB 图像、LiDAR 点云、位姿和目标标注，用于无人机视角下的 3D 检测、点云可视化和模型结果检查。

开发者可以使用路线编辑器配置飞行路线，使用采集器生成场景数据，使用播放器检查 RGB、LiDAR 和标注，并将检测模型的预测结果与真实标注叠加查看。

## 项目概览

### 主要功能

- 在 CARLA 中编辑并保存 UAV 路线。
- 支持晴天、阴天、夜间、清晨和雨天五种环境，可一键录制全部路线与环境组合。
- 支持低速、加速、高速、减速四阶段循环，以及平滑停车、悬停和恢复。
- 支持相对道路高度的平滑变化，高度范围与变化周期可在配置中调整。
- 支持预先生成、逐帧执行的姿态扰动计划，可通过命令行开启或关闭横滚、俯仰和航向扰动。
- 按统一采集频率（默认 10 Hz）同步保存 RGB、128 线 LiDAR、UAV 位姿和 2D/3D 标注。
- 按「地图＋环境／run」组织完整录制，并通过索引划分为 20 s 短片段。
- 数据集回放：左侧显示 RGB，右侧显示可旋转的 LiDAR 点云、相机视锥和标注框，同时显示运动状态、速度、高度和姿态扰动。
- 回放 ground truth 与外部检测模型预测结果，支持 `gt`、`pred` 和 `both` 三种模式。

### 数据集规模

数据集覆盖 8 个 CARLA 内置的地图场景，5 种天气与光照环境，一共包含 **29,505 帧**，约 **49.18 分钟**的飞行数据，累计路线长度约 **23.59 km**，磁盘占用约 **57.69 GiB**，共 **217,871 个目标标注**。

| 场景 | 帧数 | 时长 (min) | 路线长度 (km) | 大小 (GiB) | 目标标注数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Town01_Opt_clear/run_0001` | 2,662 | 4.44 | 1.80 | 5.12 | 13,937 |
| `Town02_Opt_clear/run_0001` | 1,604 | 2.67 | 1.04 | 3.15 | 8,457 |
| `Town03_Opt_clear/run_0001` | 3,029 | 5.05 | 2.10 | 5.68 | 15,050 |
| `Town04_Opt_clear/run_0001` | 8,251 | 13.75 | 5.62 | 15.17 | 28,264 |
| `Town05_Opt_clear/run_0001` | 5,776 | 9.63 | 3.91 | 10.73 | 29,157 |
| `Town06_Opt_clear/run_0001` | 8,775 | 14.62 | 5.88 | 17.02 | 55,638 |
| `Town07_Opt_clear/run_0001` | 3,203 | 5.34 | 2.14 | 6.91 | 10,726 |
| `Town10HD_Opt_clear/run_0001` | 1,658 | 2.76 | 1.10 | 3.63 | 14,889 |
| **总计** | **34,958** | **58.26** | **23.59** | **67.41** | **176,118** |

各类型数据总览：

| 数据模态 | 文件数 | 大小 (GiB) |
| --- | ---: | ---: |
| RGB 图像 | 34,958 | 47.00 |
| LiDAR 点云 | 34,958 | 17.20 |
| UAV 位姿 | 34,958 | 0.12 |
| 目标标注 | 34,958 | 3.10 |

标注包含 4 类车辆目标：

| 类别 | 标注数量 |
| --- | ---: |
| `car` | 127,475 |
| `van` | 20,559 |
| `truck` | 20,246 |
| `bus` | 7,838 |

### 数据组织

数据按照 `<output.root>/<地图名>_<环境名>/<run_id>/` 存放，默认根目录为 `dataset`。环境名使用 `clear`（晴天）、`overcast`（阴天）、`night`（夜间）、`dawn`（清晨）和 `rain`（雨天）。

每个 run 是一条完整路线的连续录制。同一路线在不同环境下使用相同 run 编号；以后新增或修改路线时，使用新的编号。RGB、LiDAR、位姿和标注使用相同的六位帧编号一一对应。

```text
dataset/
├─ Town05_Opt_clear/
│  └─ run_0001/
│     ├─ metadata.json
│     ├─ calibration.json
│     ├─ route.yaml
│     ├─ config.yaml
│     ├─ motion_plan.json
│     ├─ attitude_schedule.json
│     ├─ scenes.json
│     ├─ rgb/
│     │  ├─ 000000.png
│     │  └─ ...
│     ├─ lidar/
│     │  ├─ 000000.bin
│     │  └─ ...
│     ├─ pose/
│     │  ├─ 000000.json
│     │  └─ ...
│     └─ labels/
│        ├─ 000000.json
│        └─ ...
├─ Town05_Opt_overcast/
├─ Town05_Opt_night/
├─ Town05_Opt_dawn/
├─ Town05_Opt_rain/
└─ ...
```

其中：

- `rgb/*.png`：同步的 UAV RGB 图像。
- `lidar/*.bin`：同步 LiDAR 点云，以 `float32` 保存，每个点包含 `[x, y, z, intensity]`。
- `pose/*.json`：逐帧位姿、运动阶段、实际调度速度、高度、扰动角度和所属片段等信息。
- `labels/*.json`：目标类别、可见性、LiDAR 点数及 2D/3D 边界框。
- `calibration.json`：相机内参、相机与 LiDAR 的固定相对外参及坐标系定义。
- `metadata.json`：本次录制的身份、实际天气、运动和扰动设置等信息；成功完成后 `recording_complete` 为 `true`。
- `route.yaml`、`config.yaml`：本次录制实际使用的路线与配置副本。
- `motion_plan.json`：预先生成的逐帧速度、路程、悬停和运动时间计划。
- `attitude_schedule.json`：姿态扰动事件及逐帧角度计划。
- `scenes.json`：20 s、不重叠短片段的帧范围与条件统计；不足 20 s 的尾段保留。

## 安装部署

推荐使用 conda 管理 Python 依赖。使用以下指令创建名为`carla`的`conda`虚拟环境并激活:

```powershell
conda create -n carla python=3.10
conda activate carla
```

安装环境依赖：

```powershell
pip install -r requirements.txt
```

## 使用方法

> 在进行路线编辑和数据集录制时一定要确保 CARLA 服务端处于**启动**状态！

### 前期准备

使用以下指令激活虚拟环境：

```powershell
conda activate carla
```

设置采集与录制信息

- `configs/UAVdataset.yaml`：设置录制频率、帧数、交通数量、速度循环、高度曲线、悬停、天气、姿态扰动、相机/LiDAR 参数和标注选项。

- `configs/routes`：保存不同地图对应的路线 YAML；单条路线可以通过 `uav.route_file` 或命令行 `--route-file` 指定。

> 默认输出到 `dataset/<地图名>_<环境名>/<run_id>/`。可通过 `--output-root` 指定输出根目录，路径含空格时使用引号。目标 run 非空时采集器会拒绝启动，避免混写已有数据。命令行指定的参数优先于配置文件。

### 采集路线编辑

修改`configs/UAVdataset.yaml`中的`route_file`为指定的路线文件路径。若指定路线文件不存在，脚本则会在路径下新建指定文件并录制；若指定路线文件存在，则自动加载已有路线，并在原有基础上继续编辑。

运行以下指令打开路线编辑器：

```powershell
python scripts/route_editor.py
```

主要快捷键如下：

- `m`：切换 CARLA 地图
- `a`：添加锚点
- `u`：撤销最后一个锚点，并重新规划路线
- `p`：打印当前锚点和规划路径信息
- `s`：保存路线
- `q`：保存路线并退出
- `n`：新建路线
- `r`：加载已有路线
- `c`：清空当前路线
- `Esc`：不保存并退出

### 数据集采集

> 在运行采集脚本之前注意**关闭**路线编辑器，否则采集脚本有可能会录到路线编辑器加载的路线信标。

#### 录制单张地图

以 `Town05_Opt` 的晴天完整路线为例，在项目根目录执行：

```powershell
python scripts/collect_uavdataset.py `
    --route-file routes/Town05_Opt.yaml `
    --weather clear `
    --run-id run_0001 `
    --disturbance `
    --output-root dataset
```

主要采集参数如下：

- `route-file`：路线 YAML，绝对路径或相对于 `configs/` 的路径；不传时使用配置中的路线。
- `weather`：`clear`、`overcast`、`night`、`dawn` 或 `rain`；单路线入口不传时使用配置中的预设。
- `run-id`：录制编号，默认 `run_0001`；修改路线后显式指定 `run_0002` 等新编号。
- `disturbance` / `no-disturbance`：开启或关闭姿态扰动，两者互斥。
- `output-root`：输出根目录，默认 `dataset_v3`；相对路径以项目根目录为基准。
- `num-frames`：指定正整数录制帧数；`-1` 表示录制到路线终点，默认沿用配置。
- `plan-only`：只保存计划与配置，不连接 CARLA；仍需安装 CARLA Python 客户端及采集依赖。应使用独立预览目录，避免阻止随后向同一 run 正式录制。

在录制期间：

- 动态交通中的 Bus 蓝图抽样权重默认为 `1.5`，相对其他蓝图提高 50% 的期望抽样概率；车辆总数不变，实际生成数量受地图出生点和生成失败影响。

- 采集器会自动加载路线地图，并按配置等待交通热身，默认 60 s。默认以 4 m/s 低匀速、平滑加速、12 m/s 高匀速、平滑减速四个阶段循环，每阶段 20 s。主巡航每累计 30 s，进行 3 s 平滑停车、3 s 净悬停和 3 s 平滑恢复；这三段期间暂停主速度循环和下一次悬停计时。

- 高度按累计实际前进时间做余弦变化，默认相对道路 20–50 m、周期 80 s；停车和恢复中的移动计入高度相位，净悬停期间冻结。实际录制参数以各 run 保存的配置与标定为准。

- 开启扰动时，按预先生成的事件计划执行横滚、俯仰和航向变化。默认空闲时间格每秒以 5% 概率触发，持续 3–6 s，事件结束后至少间隔 2 s；横滚/俯仰上限 ±2°、航向上限 ±3°，事件外扰动为零。相机与 LiDAR 共同晃动，相对外参保持固定，悬停时仍可执行姿态事件。

> 若要姿态扰动，使用以下指令：

#### 录制全部路线

保持 CARLA 服务端持续运行，在项目根目录执行：

```powershell
python scripts/collect_all_routes.py `
    --weather all `
    --run-id run_0001 `
    --disturbance `
    --output-root dataset
```

### 数据集回放

以 `Town05_Opt_clear` 晴天完整路线 `run_0001` 为例，使用以下指令运行回放数据集脚本指定地图的指定run编号：：

```powershell
python scripts/play_uavdataset.py `
    --scene dataset\Town05_Opt_clear\run_0001 `
    --fps 10 `
    --range 80 `
    --max-points 0 `
    --prefetch 12 `
    --io-workers 2
```

在回放期间：

- 回放窗口左侧为同步的 **RGB 图像视图**，显示 2D 框、投影后的 3D 框及目标信息。右侧为 **LiDAR 三维点云视图**，显示点云、3D 框和相机视锥，可用鼠标旋转与缩放。点云默认使用同步 RGB 图像着色。

- 窗口底部显示 run、天气、短片段编号、速度、相对道路高度及姿态扰动角度。`CRUISE`、`BRAKE`、`HOVER`、`RECOVER` 和 `FINISHED` 对应主巡航、停车、悬停、恢复和到达终点。`ACTIVE` 表示处于扰动事件中，`IDLE` 表示处于事件外。

窗口主要运行参数如下：

- `scene`：指定需要回放的 run 目录，支持相对路径或绝对路径。
- `fps`：目标回放帧率，默认 `15`；对于默认 10 Hz 原始录制，设为 `10` 可按采集帧率回放。
- `range`：LiDAR 三维视图的显示范围，单位米，默认 `80`。
- `max-points`：单帧最多显示的点数，默认 `0`，显示范围内全部点云。
- `prefetch`：预加载帧数，默认 `8`；增大可缓解磁盘读取等待，但会增加内存占用。
- `io-workers`：后台读取线程数，默认 `2`。
- `point-size`：点云显示大小，默认 `2.0`。
- `start`：从同步帧列表中的第几个位置开始，按零起算，默认 `0`。
- `loop`：循环回放，默认关闭。

窗口快捷键如下：

- `Space`：暂停或继续回放。
- `B`：在可见区域框、完整投影框和关闭 2D 框之间切换。
- `C`：显示或隐藏 RGB 图像中的投影 3D 框。
- `L`：显示或隐藏 LiDAR 视图中的 3D 框。
- `P`：在 RGB 颜色和高度颜色之间切换。
- `F`：显示或隐藏 LiDAR 视图中的相机视锥。
- `T`：显示或隐藏 RGB 图像中的目标信息。
- `R`：重置 LiDAR 视角。
- `Q` 或 `Esc`：退出回放窗口。

### 模型预测结果回放

在 BEVFusion 项目根目录运行以下指令导出测试集预测。将配置和权重路径替换为训练实际使用的文件。

```bash
python tools/test.py path/to/config.yaml path/to/checkpoint.pth \
    --json-out-dir results/test_predictions
```

以`Town07_Opt`为预测示例，将模型预测好的标注文件夹`test_predictions`放入`data`文件夹下，标注文件结构如下：

```text
results/test_predictions/
├─ manifest.json
├─ metrics.json
├─ summary.json
├─ timing.csv
└─ predictions/
   ├─ Town07_Opt/
   │  ├─ 000009.json
   │  ├─ 000012.json
   │  └─ ...
   └─ ...
```

使用以下指令运行预测回放：

- 同时显示 GT + Prediction

```powershell
python scripts/play_uav_test_results.py `
    --scene dataset\Town07_Opt_clear\run_0001 `
    --pred-dir results\test_predictions `
    --mode both `
    --score-threshold 0.1 `
    --fps 2
```

- 只显示 Prediction

```powershell
python scripts/play_uav_test_results.py `
    --scene dataset\Town07_Opt_clear\run_0001 `
    --pred-dir results\test_predictions `
    --mode pred `
    --score-threshold 0.3 `
    --fps 2
```

- 只显示测试关键帧上的 GT

```powershell
python scripts/play_uav_test_results.py `
    --scene dataset\Town07_Opt_clear\run_0001 `
    --pred-dir results\test_predictions `
    --mode gt `
    --fps 2
```

指令运行参数和窗口快捷键同上。
