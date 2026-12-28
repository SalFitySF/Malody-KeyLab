# Malody KeyLab

4K / 6K 本地铺面研究工具。目标是可控选音、键形、长条、段落压力与人制谱手感；**当前没有可自动部署的最终模型**。仓库不是歌曲或铺面下载器，也不提供权重、训练集、私有身份清单或任何音频。

## 能直接运行的部分

Python 3.10+（标准库即可）：

```powershell
python -B -m unittest discover -s tests -v
python -B -m keylab.timing_pressure --demo
```

`keylab/` 是可复用的计时、4K合法轨道/长条检查、局部手压和镜像对照研究代码。纯合成测试区分结构非法、未支持的时钟格式及难度提示。无需任何私有文件、GPU或联网；不会输出音乐或新谱面。CLI 的 `--stdin` 仅分析由用户明确传入的普通 4K MC JSON 并返回聚合诊断。不要把该适配器用于未经核实的复杂变速/停顿或6K。

## 训练研究代码

`research/` 保存按研究阶段组织的自有 CPU/GPU 实验源码快照，含部分阶段临时脚本；不是已经整理成统一可运行训练框架。历史脚本的工作目录、输入依赖、需要的私有拟合/独立验证角色、权重与收据原本存放在用户本地。这里不复制这些内容。见 [research/README.md](research/README.md) 与 [docs/private-receipts.md](docs/private-receipts.md)。

[匿名研究进度](docs/model-status.md) 记录实际通过/失败及当前边界；不含任何原谱名、事件序列、歌组身份或原始日志。工程合法、给定时间网格排键、音频选音、难度校准和真人试玩是不同验收。

## 协作

从 main 新开分支，提交可审查的小改动和合成回归测试，通过 Pull Request 讨论。见 [CONTRIBUTING.md](CONTRIBUTING.md)。禁止在 PR 中提交歌曲、谱面、权重、私有日志、收据、账号或 API 密钥；默认继续私有研究，未经所有者另行明确同意不公开、不加外部协作者。
