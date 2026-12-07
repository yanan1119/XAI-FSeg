# 数据准备

Git 只保留 `datasets/` 加载器代码；原始医学图像需自行取得并遵守对应数据使用条件。

当前四臂损失入口默认读取：

```text
data/busi200/images/<图像文件>
data/busi200/masks/0/<对应掩码文件>
dataset_manifests/busi200_manifest.json
```

骨干跨数据集入口另用 `data/9_cvc/`、`data/glas/`、`data/kvasir/`，具体图像/掩码配对规则见 `experiments/framework/expA_11_a2_data.py`。原有的全部冻结清单都保留；旧配置的 `dataset_manifest.json` 和当前 `busi200_manifest.json` 并非可以互换的文件。

需要与清单完全一致的数据才能通过严格校验。如果使用不同数据，应按 `dataset_protocol.py` 创建新清单和新实验配置，不要伪造旧哈希。`EXPA_DATA_ROOT` 支持部分共享加载器的外部数据根目录；当前损失入口显式使用 `data/busi200`，可通过目录联接/符号链接指向独立数据存储。

Windows 可在项目根目录使用：

```powershell
New-Item -ItemType Junction -Path data/busi200 -Target "实际数据目录"
```

Linux 可使用 `ln -s /actual/path/busi200 data/busi200`。目标应包含 `images/` 与 `masks/`。链接不应添加进 Git。
