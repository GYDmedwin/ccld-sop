# CCL-D SOP

面向分布式训练的跨层稳定性运维原型。运行时收集异常证据，单任务层判断训练能否继续或从哪里重启，集群层协调共享节点、复检和人工介入。

例如，训练进程退出后，如果原节点复检通过，任务可以从可用检查点在原节点重启。若节点已不可用，任务需要等待集群授权替代节点。**进程退出、节点不可用和训练复工是三个需要分别确认的事实。**

## 快速开始

在仓库根目录使用 Python 3.12。下面的决策测试只依赖标准库，无需 GPU、调度器或外部数据。

```bash
git clone https://github.com/GYDmedwin/ccld-sop.git
cd ccld-sop
python3.12 -S -B -m unittest tests.test_policy tests.test_benefit
```

下面用同一个中断事件演示资源状态如何改变决策。第 25 步已有共同进度记录，最后一个可用检查点保存在第 24 步。

```python
from ccld_sop.policy import Evidence, Resources, decide

facts = Evidence(
    hosts=("node-a", "node-b"),
    common_update=25,
    interrupted=True,
    checkpoint=24,
)
for resources in (
    Resources(),
    Resources(ready=frozenset(facts.hosts)),
    Resources(
        ready=frozenset({"node-a", "node-c"}),
        unavailable=frozenset({"node-b"}),
        spares=("node-c",),
    ),
):
    plan = decide(facts, resources)
    print(plan.action.value, plan.from_step, plan.target)
```

```text
WAIT None ()
RESTART_SAME 24 ('node-a', 'node-b')
REPLACE 24 ('node-a', 'node-c')
```

第一行表示仍需复检。最后一行假设集群已经授权使用 `node-c`。`decide()` 只返回计划，不会实际重启进程或分配机器。

## 从一次异常读懂代码

| 环节 | 输入与处理 | 源码入口 |
| --- | --- | --- |
| 运行时上报 | 按事件标识和版本传递症状、关联 rank、通信域、训练步及可选的硬件佐证。允许根因未知。 | [事件结构](ccld_sop/runtime.py) · [采集与合并](adapters/runtime_events.py) · [硬件观测](adapters/hardware.py) |
| 任务判断与执行 | 结合共同进度、可用检查点和节点复检结果选择动作。训练仍可继续时，可随进度变化重新评估换机收益。 | [可行性](ccld_sop/policy.py) · [收益评估](ccld_sop/benefit.py) · [协调与确认](adapters/coordination.py) |
| 集群协调 | 区分处置通知、人工协助和资源申请。以作业、执行尝试和成员版本约束授权，跟踪资源归还与复检。 | [处置与协助消息](ccld_sop/impact.py) · [资源接口](ccld_sop/capacity.py) · [控制器扩展](adapters/metastack/controller/) |

单任务层可以自行执行已获授权范围内的操作，并将实际动作和后续训练进度分别上报。需要额外节点时，任务先获取授权。集群批准资源只说明节点可用，复工仍需训练侧的进度证据。

## 离线验证

在 Python 3.12 环境安装 pytest，并确保 `cc` 支持 C11。下面的测试使用[本地模拟接口](tests/queue_fixture.c)编译控制器扩展，覆盖队列优先级、备机保护、收益估算和重试等路径，不连接真实集群。

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install pytest==8.3.5
python -B -m pytest -q -p no:cacheprovider \
  tests/test_priority_controller.py tests/test_cover_ctld.py \
  tests/test_dual_ctld.py tests/test_solo.py \
  tests/test_direct_price.py tests/test_direct_retry.py \
  tests/test_priority_accounting.py tests/test_stream_accounting.py
```

## 接入外部环境

代码仓库不包含上游完整源码、训练数据、运行日志或回放档案。完整测试集需要额外输入，初次使用可先运行上面的两组离线测试。

- **任务管理器**　将匹配版本的源码放在相邻目录 `../outputs/CCLD-Runtime/hcu-training-reliability/cluster_manager/`，执行 `python3.12 -B tools/prepare_cm.py`。工具按[源码校验值](adapters/cm-source.json)验证输入，在 `.build/cluster_manager/` 构建并校验补丁副本。
- **集群控制器**　上游版本见[版本与文件摘要](adapters/metastack/source.json)。运行 `python3.12 -B tools/prepare_metastack.py --source /path/to/metastack` 只检查补丁适用性。加上 `--out /path/to/new-tree` 可在新目录生成打过补丁的源码。
- **集成回放**　[工具](tools/)和[场景脚本](experiments/)按需读取相邻 `../outputs/` 下的运行时组件与记录。部分检查还需本地 `results/` 中的对照数据。缺少这些输入时，单独运行对应的回放测试会失败。
- **真机运行**　启动脚本和控制器保留了受控测试环境的限制。使用前应核对站点路径、设备、授权范围及资源占用。离线测试无需运行任何 `reuse.sh` 脚本。

第三方代码及补丁的许可说明见 [licenses](licenses/) 和 [通信适配代码声明](experiments/one_side/LICENSE.txt)。
