# Hugging Face 运行时资产

Taco 的大型运行时资产托管在 Hugging Face。
[Tabero_X-assets 数据集](https://huggingface.co/datasets/xiangxin0923/Tabero_X-assets)

部署脚本读取 `assets/hf_assets.lock.json`，只下载其中固定的 Hugging Face revision，并用 manifest 校验文件大小和 SHA-256。验证通过后，脚本会在仓库的运行时资产路径创建软链接。

## 受管资产

当前 lock 文件在仓库中部署五个资源目录：

```text
assets/USD
assets/USD_aug
source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs
source/tac_manip/tac_manip/assets/data/Robots/xarm_umi
source/tac_manip/tac_manip/assets/data/Scenes/RealArmless
```

背景仅使用 `RealArmless/lab0903/real_armless_lab0903.usda`，并保留它的
`t505_shell_lab0903.usda` 独立验证包装；这个包装不依赖旧 T505 扫描。
旧 `Scenes/T505`、`RealArmless/real_armless_tabero.usda` 和其专用
`RealArmless/visual` 已通过 lock 的 `excluded_paths` 排除，下载和校验均跳过。
HF revision 及其原始 manifest 保持不变；`total_size_bytes` 仍表示发布版本的完整大小，
下载器先核对原始 manifest 的来源和总大小，再校验未排除文件的大小和 SHA-256。

XENSE 标定文件（包括 `OG001939`、`OG001940`）统一由该 HF 资产库管理，
不再在 Git 中重复维护。传感器路径、marker 网格及旧参数注释仍保存在
`source/tac_manip/tac_manip/assets/sensors/xense/xense_calibration.py`；
更新标定资产时，应同时更新 HF manifest 和 `assets/hf_assets.lock.json`。

`assets/hf_assets.py` 提供统一入口。部署用 `fetch`，离线检查用 `check`。准备发布时，用 `create-manifest` 生成清单，用 `verify-manifest` 核对清单里的文件。用 `python assets/hf_assets.py <命令> --help` 查看参数。

## 首次部署

在 Taco 仓库根目录下载并校验资产。

```bash
python assets/hf_assets.py fetch
python assets/hf_assets.py check
```

第一条命令下载并部署资产；第二条命令进行离线、只读校验。

## 下载位置与软链接

下载内容默认保存在：

```text
.assets/<HF_REVISION>/
```

snapshot 保留 Hugging Face 发布时的目录结构。锁文件中的 `paths` 指定 snapshot 内的源目录，
`mount_paths` 指定需要挂载到不同位置的目录。USD 模型的挂载关系如下：

```text
assets/USD
  -> .assets/<HF_REVISION>/benchmarks/datasets/realworld/USD
assets/USD_aug
  -> .assets/<HF_REVISION>/benchmarks/datasets/realworld/USD_aug
```

其余三个资产目录沿用 snapshot 内的相对路径。例如，标定代码读取：

```text
source/tac_manip/tac_manip/assets/data/Sensors/Xense/calibs
```

实际文件则位于当前锁定 revision 的 `.assets/` snapshot 中。对 Python、USD 和普通文件访问而言，软链接目录与原目录的使用方式相同。

`.assets/` 已被 Git 忽略，不会把下载的大型资产加入代码提交。使用相对软链接后，只要 `.assets/` 与仓库一起移动，链接仍能保持有效。

## `check` 校验什么

```bash
python assets/hf_assets.py check
```

`check` 不访问网络，也不写文件，主要检查：

- snapshot 中存在 lock 指定的 manifest；
- manifest 的来源 commit 和总字节数与 lock 一致；
- snapshot 内未排除文件的大小和 SHA-256 正确；
- 五个仓库资源路径指向当前锁定的 snapshot。

## 安全行为与常见问题

下载脚本不会覆盖已有的真实文件或目录。如果某个受管路径已经是真实目录，请先确认其中内容并手动备份或移动，再重新执行部署命令。

如果目标路径是错误或悬空的软链接，脚本也不会默认替换。确认目标后可显式修复：

```bash
python assets/hf_assets.py fetch --repair-links
python assets/hf_assets.py check
```

`--repair-links` 只替换错误软链接，不会替换真实文件或目录。

如果部署环境不支持软链接，可以使用复制模式：

```bash
python assets/hf_assets.py fetch --mode copy
python assets/hf_assets.py check --mode copy
```

复制模式会在五个运行时资产路径创建真实目录，并额外占用一份资产空间。
