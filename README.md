# 玉米期货的多因素预测与交易策略研究

**大连商品交易所 · 2016—2023 · Python / PyTorch**

玉米价格受供需、贸易与天气共同影响。这些信息在前一交易日收盘时已经可用多少？加进模型后，能否提高次日涨跌预测的准确性？如果按信号交易，交易成本会改变结论吗？

这是根据本科毕业设计主题重新实现的研究项目。代码、样本处理和实验结果均来自本次重建，未沿用原始毕业设计的结果。

[数据预处理](docs/preprocessing.md) · [优化日志](docs/optimization.md) · [研究报告](docs/research.md) · [数据与方法](docs/methods.md) · [逐日预测](results/predictions.csv) · [回测结果](results/strategies.csv)

## 多源数据如何变成可用样本

四个来源共 159 个文件、496,546 条不同粒度的记录，最终对齐到 **1,944 个交易日、32 个特征**。其中 46.8 万条来自包含多种作物和地区的供需报告。程序分块筛选，检查重复键和单位，按可用日对齐。每个交易日都能[追溯到实际采用的观测日期](results/quality/availability.csv)。

![进口数据缺失、补采与估算](figures/quality.png)

进口金额从 88 个月补齐至 96 个月，重量从 78 个月增至 89 个月。其中 3 个月采用按千克计的数量估算值，另 7 个月保留缺失标记。异常低成交不直接删掉交易日，量仓变化和关联品种收益分别处理。[查看完整清洗流程](docs/preprocessing.md)

## 方向优化的结果

各方案均预测同一批 1,213 个交易日，排除 24 个平盘后计算命中率。

| 方案 | 命中天数 / 可评分天数 | 方向准确率 |
| --- | ---: | ---: |
| [未调参单变量 LSTM](results/optimization/plain_scores.csv) | 591 / 1,189 | 49.71% |
| 多因素 LSTM + 时间注意力，预测收益 | 614 / 1,189 | 51.64% |
| 清洗后直接分类的 LSTM + 时间注意力 | 623 / 1,189 | 52.40% |
| 五日动量对照 | 635 / 1,189 | 53.41% |

分类器比未调参 LSTM 多答对 32 天，提高 2.69 个百分点，仍未达到 65%。分类器在两个测试年度只预测下跌，不能据此认定预测能力稳定增强。

[优化日志](docs/optimization.md)记录了每轮改动及失败案例。[逐日方向](results/optimization/directions.csv)和[分项得分](results/optimization/scores.csv)可核对每轮分母、方向和覆盖率。下文的收益误差与回测针对原版回归，分类概率不直接当作收益率。

![2016 至 2023 年收盘价和滚动日内波动](figures/market.png)

## 研究设计

- **数据**　从新浪财经、美国农业部 WASDE、UN Comtrade、Open-Meteo 采集数据，按可用日期对齐为 1,944 个交易日、8 组共 32 个特征。
- **预测**　以过去 20 个交易日为输入，使用单层 LSTM 加时间注意力预测下一交易日开盘到收盘的收益率。与普通 LSTM、岭回归、动量和零收益预测比较。
- **检验**　2019—2023 年逐年向前滚动，共 1,213 个样本外预测。逐组去掉外部因素重新训练，另比较疫情前后波动及策略成本。
- **执行**　连续行情用于研究。另用事先固定月份的分合约检验同一信号，避免直接把连续行情视为可成交合约。

## 三个主要发现

| 问题 | 样本外证据 |
| --- | --- |
| 时间注意力有帮助吗？ | 平均绝对误差从普通多因素 LSTM 的 55.24 降至 54.69 个基点，仍高于零收益基线的 54.47。 |
| 疫情观察期市场如何变化？ | 平均绝对日内收益由 50.69 升至 60.08 个基点。政策调整后回落到 53.01。同期还有其他冲击，无法单独归因。 |
| 信号能覆盖成本吗？ | 6 个基点触发阈值下，连续行情模拟累计收益由不计成本的 +0.28% 降至单边 3 个基点时的 −34.95%。 |

![样本外预测、模拟净值及交易成本](figures/signals.png)

## 复现

只想核对结果时，克隆后用 Python 标准库直接重算。无需联网获取原始数据，也无需安装 PyTorch。

```bash
python -m corn.replay
python -m corn.replay --model LSTM --target fixed --band 10 --cost 1
```

完整重训需要 Python 3.12 或 3.13、curl、网络及 CPU。建议使用独立虚拟环境。

```bash
python -m venv .venv
# Windows PowerShell 请运行 .\.venv\Scripts\Activate.ps1
# macOS / Linux 请运行 source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m corn.fetch
python -m corn.wasde
python -m corn.audit
python -m corn.run
python -m corn.run --lag 120
python -m corn.plain
python -m corn.optimize
python -m corn.figures
```

采集有缓存，可重跑续传。网络限流或来源撤下旧合约可能影响完整重训。绘图需微软雅黑、苹方、黑体或 Noto Sans CJK SC。想先检查流程可运行 `python -m corn.run --quick`，简短训练结果写入 `scratch/`，不覆盖正式结果。

| 路径 | 内容 |
| --- | --- |
| [corn/fetch.py](corn/fetch.py) · [wasde.py](corn/wasde.py) | 公开接口采集、限速、缓存及供需报告下载 |
| [clean.py](corn/clean.py) · [audit.py](corn/audit.py) | 多源清洗、质量统计和时间检查 |
| [optimize.py](corn/optimize.py) | 方向优化及配对检验 |
| [corn/data.py](corn/data.py) | 价格清洗、特征、发布日期对齐、分合约规则 |
| [corn/models.py](corn/models.py) · [run.py](corn/run.py) | LSTM、注意力、逐年训练及消融 |
| [corn/stats.py](corn/stats.py) | 疫情分析、误差比较及交易成本 |
| [results/](results/) · [tests/](tests/) | 预测值、指标、参数和自动化检查 |

原始数据保留在本机，不随仓库分发。外部资料的使用遵循各数据提供方条款。结果用于历史研究，不构成投资建议。
