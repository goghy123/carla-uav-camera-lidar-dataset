# CARLA UAV Camera–LiDAR Dataset

|![demo](assets/demo1.gif)|![demo](assets/demo2.gif)|
| --- | --- |
|![demo](assets/demo3.gif)|![demo](assets/demo4.gif)|

## 简介

这是一个基于 CarlaAir v0.1.7 的无人机道路巡检数据集录制与回放工具。AirSim SimpleFlight 控制无人机沿道路飞行，CARLA 同步采集下视 RGB、实例分割、固态 LiDAR、机身位姿和车辆标注。项目支持路线编辑、数据集回放，以及检测模型预测结果与真实标注的叠加检查。

## 项目概览

### 主要功能

- 在 CARLA 中编辑并保存 UAV 路线。
- 支持晴天、阴天、夜间、清晨和雨天，同一路线可按相同交通种子录制昼夜航次。
- 直线目标地速默认 10 m/s，弯道按曲率减速，在观察点停稳后净悬停 10 s。
- 相对指定路面在 30 m、60 m 两档间平滑切换，巡航段注入持续 20 s、峰值 0.50 m 的高度偏移。

- 按统一采集频率（默认 10 Hz）同步保存 RGB、128 线 LiDAR、UAV 位姿和 2D/3D 标注。
- 按「地图＋环境／run」组织完整录制，并通过索引划分为 20 s 短片段。
- 数据集回放：左侧显示 RGB，右侧显示可旋转的 LiDAR 点云、相机视锥和标注框，同时显示运动状态、速度、高度和姿态扰动。
- 回放 ground truth 与外部检测模型预测结果，支持 `gt`、`pred` 和 `both` 三种模式。

> 还没统计！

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

每个 run 对应一次连续录制。同一路线在不同环境下使用相同 run 编号；以后新增或修改路线时，使用新的编号。RGB、LiDAR、位姿和标注使用相同的六位帧编号一一对应。

```text
dataset/
├─ Town10HD_clear/
│  └─ run_0001/
│     ├─ metadata.json
│     ├─ calibration.json
│     ├─ route.yaml
│     ├─ config.yaml
│     ├─ motion_plan.json
│     ├─ scenes.json
│     ├─ rgb/
│     │  ├─ 000000.png
│     │  └─ ...
│     ├─ instance/
│     ├─ lidar/
│     │  ├─ 000000.bin
│     │  └─ ...
│     ├─ pose/
│     │  ├─ 000000.json
│     │  └─ ...
│     └─ labels/
│        ├─ 000000.json
│        └─ ...
├─ Town10HD_overcast/
├─ Town10HD_night/
├─ Town10HD_dawn/
├─ Town10HD_rain/
└─ ...
```

其中：

- `rgb/*.png`：同步的 UAV RGB 图像。
- `lidar/*.bin`：同步 LiDAR 点云，以 `float32` 保存，每个点包含 `[x, y, z, intensity]`。
- `pose/*.json`：逐帧机身位姿、AirSim 时间戳与四元数、实际速度、任务高度、注入偏移及运动阶段。
- `labels/*.json`：目标类别、可见性、LiDAR 点数及 2D/3D 边界框。
- `calibration.json`：相机内参、相机与 LiDAR 的固定相对外参及坐标系定义。
- `metadata.json`：记录航次身份、实际天气、交通数量、时钟和降落状态。`static_environment.hidden_classes` 列出本次生效的静态屏蔽类别，`static_environment.disabled_ids` 列出按类别和按地图 ID 合并后禁用的静态实例。写盘完成后 `recording_complete` 为 `true`。
- `route.yaml`、`config.yaml`：本次录制实际使用的路线与配置副本。
- `motion_plan.json`：预先生成的逐帧速度、路程、悬停和运动时间计划。
- `instance/*.png`：与 RGB 对齐的实例分割图。
- `scenes.json`：20 s、不重叠短片段的帧范围与条件统计；不足 20 s 的尾段保留。

## 安装部署

将 Windows 版 CarlaAir v0.1.7 解压到项目同级目录，从项目根目录执行以下命令，安装发行包配套的 CARLA 客户端、AirSim 及回放依赖。

```powershell
Push-Location ..\CarlaAir-v0.1.7-Windows11-x86_64
.\SetupEnv.bat
Pop-Location
conda activate carlaair
python -m pip install -r requirements.txt
```

## 使用方法

### 前期准备

**预编译版**　启动待录制的地图，采集使用 `carlaair` 环境。交通由采集器统一生成。

```powershell
..\CarlaAir-v0.1.7-Windows11-x86_64\StartCarlaAir.bat Town10HD --no-traffic
```

**Windows 源码版**　同级目录需要已编译的 `UE426`、`CarlaAir`，以及指向 `Carla916` 同名目录的 Maps、Static、Goghy 联接。使用安装了本地编译 wheel 的 `carlaairbuild` 环境，保留源码版的 CARLA 客户端。关闭其他 UE 编辑器和仿真进程后，从项目根目录启动。

```powershell
conda activate carlaairbuild
.\scripts\start_carlaair_source.ps1 -Map Town10HD
```

启动脚本会输出进程号和 UE 日志路径。等日志出现 `Drone pawn registered with CARLA` 且无人机落稳，再在同一环境运行采集命令。脚本使用 UE4Editor 的 `-game` 模式，无需 Cook 或打包。不要同时开启 Carla916 编辑共享地图，也不要运行其他推进仿真时钟的车流脚本。

下例对晴天进行 400 帧试录。已有同名非空目录时请换一个 `--run-id`。短段验收检查 `data_valid`、`integrity`、`sync` 和 `landing`，全程标志只用于完整航次。

```powershell
python scripts/collect_uavdataset.py --route-file routes/Town10HD/001.yaml --weather clear --num-frames 400 --output-root dataset/trials --run-id run_0002
python scripts/inspect_carlaair_run.py --scene dataset/trials/Town10HD_clear/run_0002
```

**TestMap**　等上一次采集显示 `Cleanup complete.`，关闭仿真窗口，再用 `.\scripts\start_carlaair_source.ps1 -Map TestMap` 直接启动。命令中的路线换为 `routes/TestMap/001.yaml`，验收目录换为 `TestMap_clear` 对应航次。启动脚本从源码模板生成独立的 SimpleFlight 设置，使用当前路面验证过的 NED 出生位置 `(0, 0, -11)`，不改用户设置。跨 TestMap 切图需要重启以应用对应出生位置。

TestMap 路线至少需要三个锚点，第二个锚点应位于实际路口连接车道上，作为巡检观察点。车辆使用路线附近 500 m 内的非路口出生点，仍由同一个采集进程控制 Traffic Manager。默认批量任务仍只包括八张官方地图。

**共用配置**　录制参数集中在 `configs/UAVdataset.yaml`，路线文件保存在 `configs/routes/<地图名>/`，原路线统一为 `001.yaml`。

- `carlaair.cruise_speed_mps` 设置直线目标地速，`uav.route_file` 选择默认路线。
- `traffic.num_vehicles` 设置全图请求生成的车辆数，默认 500。`traffic.bus_spawn_weight` 调整巴士蓝图的抽样权重，实际生成数量见航次元数据。交通热身默认 60 个仿真秒。
- `simulation.disabled_environment_objects` 按地图配置静态实例的整数 ID 和名称。采集器在热身前禁用对应对象，录制时跳过其标注，清理时重新启用。
- `annotations.lidar_fov_filter.min_bbox_volume_fraction` 设置 3D 标注框的最低体积覆盖率，当前为 `0.85`。录制器估算框内同时位于 LiDAR 视场和 120 m 量程内的体积，再除以完整框体积。动态车和静态地图车均须达到该阈值，恰好 85% 也通过。
- `simulation.hide_static_targets.enabled` 控制录制时是否按类别屏蔽静态地图对象，默认关闭。开启后，只有同时出现在 `simulation.hide_static_targets.classes` 和 `annotations.classes` 中的类别才会被屏蔽。可选类别为 `car`、`truck`、`bus`、`motorcycle`、`bicycle`、`pedestrian`。静态面包车随 `car` 一起处理。命中的静态对象在生成交通前被禁用，录制时跳过其标注，清理时重新启用。按地图 ID 配置的禁用清单独立生效。

### 网页录制与分析

在项目根目录使用 `carlaairbuild` 环境运行 `python dashboard/app.py`，进入「数据集 → 数据集录制」。请先关闭其他 UE 编辑器、仿真窗口及外部车流脚本。网页会自行启动和关闭所选客户端，每次录制一张地图。录制期间请保持网页服务所在终端运行，刷新网页可重新查看正在执行的任务。

- 默认使用预编译版 `../CarlaAir-v0.1.7-Windows11-x86_64`，采集环境为 `carlaair`。切换至源码编译版时默认使用 `../CarlaAir` 和引擎 `../UE426`，采集环境为 `carlaairbuild`。路径相对项目根目录。其他安装可浏览选择根目录，或粘贴路径后按回车检查。需保持相同目录结构，并与对应的 Python 环境兼容。队列运行期间锁定客户端。
- 录制页读取所选客户端的地图。预编译版若启动在其他地图，会在采集前加载并核对路线地图。每张卡片可选择 `configs/routes/<地图名>/` 中的路线，长度为规划轨迹的 XY 累计里程。卡片底边按已采样的路线里程推进，起飞、预热、驻留和降落时里程可能保持不变。
- 左侧勾选白天、阴天、夜间、黎明或雨天，默认仅白天。卡片「录制」执行该图的所有勾选天气。「一键录制」按地图列表顺序逐图执行，每张图按天气列表顺序逐项执行。红色表示正在录制，绿色表示该图所选天气均已录完。
- 保存到 `dataset/<地图名>_<天气>/run_0001`，如 `dataset/Town04_night/run_0001`。同一地图的各天气共用编号，默认取该图所有勾选天气目录中的最大编号加一，空目录从 `001` 开始。统一编号对所有卡片生效，单独改号后统一栏显示灰色。任一目标编号已占用都会阻止启动，包括空目录和未完成的航次。刷新地图可重算编号。试录目录 `dataset/trials` 不占正式编号。
- 录制页约每 3 秒检查模拟器、地图、采集进程和端口。检测到其他采集任务、残留窗口或端口占用会阻止启动，请确认来源并关闭对应程序。网页只关闭本次启动的仿真实例。预编译版收到关闭请求 15 秒后仍未退出时，会强制结束本次启动的 Shipping 进程，再检查端口。
- 「停止录制」安全结束当前地图的当前天气，随后继续下一项。「终止全部队列」还会取消所有等待项。请等待清理车流、降落、关闭仿真和检查端口完成。手动停止或失败时会清理当前项的临时目录及全部已录帧，该项不占编号。此前已完成的航次不受影响。录制失败会停止后续任务。
- 每个地图与天气组合单独启动一次可见的 UE4 窗口。为避免 UE4.26 创建传感器时崩溃，网页启动源码版时仅为本进程关闭网格距离场生成，可能影响距离场阴影。手动启动脚本仍沿用工程的渲染设置。
- 自定义地图需要在源码工程共享的 `Goghy/Maps` 下有同名关卡与 OpenDRIVE、可用的无人机出生位置和车辆出生点。按 TestMap 规则准备至少三个锚点，第二点为路口观察点。仅 TestMap 使用专用出生高度，其他地图需先确认默认出生点安全。仅有外部路网时可以离线规划，不能直接录制。

「数据集 → 数据集分析」默认汇总全部已分析航次。勾选地图叠加高度分布，点「仅看」切到单图，展开地图可按天气和航次选择。裁剪与回放分别填写 Z 下限和上限，单位为米。GT 中心高度区间用于排除区间外的标注，留空的一侧不限。

打开网页、从录制页返回或点击「读取目录」会检查航次。缓存保存在 `dataset/dataset_analysis/`，按点云、位姿和标注的文件名、大小和修改时间核对。新增、改动或当前参数下没有结果的航次会单独列出，点击分析按钮可更新选中项。已缓存结果直接复用，过期结果不参与汇总。

### 采集路线编辑

在项目根目录运行 `python dashboard/app.py`，进入「地图展示」。勾选「飞行路线」后可在俯视图和拓扑图查看编号星标（`anchors`）和按 `planned_path` 逐点绘制的玫红色轨迹，小箭头指示飞行方向。下拉列表默认选择编号最小的路线，文件夹按钮可临时切换读取目录。

点击「新建」后，在图上依次点选至少两个锚点。锚点吸附到驾驶车道。从第二个锚点起，网页用本机 OpenDRIVE 和项目的 `GlobalRoutePlanner` 只规划最新一段，无需启动模拟器。规划失败会保留此前的路线。撤销上一点会移除对应路径段，全部撤销会清空草稿。名称默认为本图最大数字编号加一，也可输入不含后缀的名称。编辑期间仅在内存中保留草稿。点击「保存路线」才会将预览的各段轨迹合并为 `planned_path`，写入 `configs/routes/<地图名>/<名称>.yaml`。新建路线不会覆盖同名文件。网页不会更改默认采集配置。

选择已有路线并点击「编辑」，拖动星标后松开即可调整位置。点击星标或在下拉列表中选择锚点，点击「删除」移除该点，或点击「插入」后在图上选点，将新锚点插到选中点和下一点之间。选中最后一个锚点时按钮变为「追加」，可以在地图上连续点选，逐段延长路线。点击「退出」或在地图上按 Esc 结束追加。重叠的星标可按编号分别选择。编辑时至少保留两个锚点。

修改只重新规划相邻路径段。点击「撤销修改」恢复上一步，点击「全部撤销」恢复打开时的路线。默认「另存为」写入当前地图的项目目录。选择「覆盖原路线」并确认后，会更新最初读取的文件（包括自定义目录中的文件），保留原 `route.name` 和 `route.map`。如果原文件已被其他程序修改，请另存为新路线。

现有巡检脚本使用八张地图原路线的固定观察点。录制新路线前请核对 `scripts/inspection_flight.py` 里的观察点和里程，并用 `--plan-only` 检查计划。自定义地图和短路线可能需要单独适配巡检策略。

使用命令行编辑器时，`configs/UAVdataset.yaml` 中的 `uav.route_file` 指定当前路线。文件存在时加载已有路线，否则可选择地图新建。命令行编辑器保存后会更新默认采集路线。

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

> **提醒**　回放 `Town10HD` 时，请留意进度 `540/2135` 至 `569/2135` 的桥面路段，部分桥下车辆有 LiDAR 回波，但在 RGB 中仅露出很小一部分或完全不可见。整理数据时，请结合两侧视图逐帧核对，仅手动删除确认需要剔除的桥下车辆实例标注，保留同帧其他目标。

以 Town10HD 晴天全程为例，在项目根目录激活对应环境后执行。以下示例使用预编译版，源码版将环境名换成 `carlaairbuild`。

```powershell
conda activate carlaair
python scripts/collect_uavdataset.py --route-file routes/Town10HD/001.yaml --weather clear --run-id run_0001
```

默认写入 `dataset/Town10HD_clear/run_0001/`。等终端显示 `Cleanup complete.` 后重新启动同一地图，把 `--weather clear` 改为 `--weather night` 即可录制夜间航次。

- `--num-frames` 指定录制帧数，默认 `-1` 录到路线终点。
- `--cruise-speed-mps` 临时覆盖直线目标地速。
- `--plan-only` 只生成路线计划和配置快照，可配合 `--output-root previews` 预览。

完整航次可用以下命令验收。检查 `data_valid`、`full_route_flight_passed`、`endpoint_settled` 均为 `True`，并确认 `landing` 为 `landed`。

```powershell
$scene = 'dataset/Town10HD_clear/run_0001'
$r = python scripts/inspect_carlaair_run.py --scene $scene | Out-String | ConvertFrom-Json
$r | Select-Object samples, data_valid, full_route_flight_passed, endpoint_settled, landing
```

#### 批量录制

> 请确定成功安装官方提供的地图拓展包！

使用以下命令录制指定地图的五种环境。省略 `--route-file` 时只录制八张巡检地图各自的 `001.yaml`，避免同图多条路线写入相同航次。其他路线请指定文件和独立的 `--run-id`。

```powershell
python scripts/collect_all_routes.py --route-file routes/Town10HD/001.yaml --weather all --run-id run_0001
```

### 数据集回放

以 Town10HD 晴天航次为例，在项目根目录执行：

```powershell
python scripts/play_uavdataset.py `
    --scene dataset\Town10HD_clear\run_0001 `
    --fps 10 `
    --range 80 `
    --max-points 0 `
    --min-lidar-points 1 `
    --prefetch 12 `
    --io-workers 2
```

在回放期间：

- 可点击窗口底部的“上一帧”“暂停 / 继续”和“下一帧”，或拖动进度条定位，松开后停在所选帧。播放结束后可点击“重播”。进度条旁显示当前播放序号，状态栏显示数据文件帧号。
- “显示选项”可切换二维框、两侧三维框、目标文字、相机视锥和点云着色，也可重置点云视角。

- 回放窗口左侧为同步的 **RGB 图像视图**，显示 2D 框、投影后的 3D 框及目标信息。右侧为 **LiDAR 三维点云视图**，显示点云、3D 框和相机视锥，可用鼠标旋转与缩放。点云默认使用同步 RGB 图像着色。

- 窗口底部显示录制编号、天气、片段、地速、任务高度、实际飞行阶段和高度偏移状态。

窗口主要运行参数如下：

- `scene`：指定需要回放的 run 目录，支持相对路径或绝对路径。
- `fps`：目标回放帧率，默认 `15`；对于默认 10 Hz 原始录制，设为 `10` 可按采集帧率回放。
- `range`：LiDAR 三维视图的显示范围，单位米，默认 `80`。
- `max-points`：单帧最多显示的点数，默认 `0`，显示范围内全部点云。
- `--min-lidar-points` 设置回放时显示 GT 框所需的最少框内点数，默认 `3`。
- `prefetch`：预加载帧数，默认 `8`；增大可缓解磁盘读取等待，但会增加内存占用。
- `io-workers`：后台读取线程数，默认 `2`。
- `point-size`：点云显示大小，默认 `2.0`。
- `start`：从同步帧列表中的第几个位置开始，按零起算，默认 `0`。
- `loop`：循环回放，默认关闭。

窗口快捷键如下：

- `Space`：暂停，从当前帧继续，或在播放结束后重播。
- `←` / `→`：暂停并切换到上一帧 / 下一帧。默认到首尾即止，启用 `--loop` 后可从首帧回到末帧，也可从末帧前进到首帧。
- `B`：在可见区域框、完整投影框和关闭 2D 框之间切换。
- `C`：显示或隐藏 RGB 图像中的投影 3D 框。
- `L`：显示或隐藏 LiDAR 视图中的 3D 框。
- `P`：在 RGB 颜色和高度颜色之间切换。
- `F`：显示或隐藏 LiDAR 视图中的相机视锥。
- `T`：显示或隐藏 RGB 图像中的目标信息。
- `R`：重置 LiDAR 视角。
- 点击“下一帧”右侧的“退出”，或按 `Q` / `Esc` 关闭回放窗口。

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
