# A 股量化分析与回测系统

输入股票代码即可获取 A 股历史行情、绘制交互式 K 线图、运行常见交易策略并在历史数据上回测。

## 功能

- **数据获取**:基于 [akshare](https://akshare.akfuture.xyz/) 免费获取 A 股日线行情(支持前/后/不复权),带本地缓存。
- **K 线图**:plotly 交互式蜡烛图,叠加 MA5/20/60 均线与成交量。
- **技术指标**:MA、EMA、MACD、RSI、BOLL、KDJ、ATR。
- **交易策略**:双均线交叉、MACD、RSI 超买超卖、布林带、KDJ。
- **回测引擎**:向量化回测(信号次日生效,规避未来函数),计算总收益、年化、最大回撤、夏普比率、胜率、盈亏比等,并与"买入持有"基准对比。
- **两种界面**:网页图形界面(Streamlit)与命令行模式。

## 安装

```bash
pip install -r requirements.txt
```

## 使用

### 图形界面(推荐)

```bash
python run.py
# 或
streamlit run app.py
```

浏览器打开后,在左侧输入股票代码(如 `600519`)、选择日期区间与策略参数,点击「运行回测」。

### 命令行

```bash
# 双均线策略回测贵州茅台
python run.py --cli 600519 --start 20220101 --end 20240101 --strategy ma_cross --fast 5 --slow 20

# MACD 策略回测平安银行
python run.py --cli 000001 --strategy macd
```

命令行模式会打印绩效指标,并生成可交互的 `<代码>_<策略>_backtest.html` 图表文件。

可用策略:`ma_cross` / `macd` / `rsi` / `boll` / `kdj`。

## 项目结构

```
quant/
  data.py        行情获取(akshare)+ 本地缓存
  indicators.py  技术指标
  strategies.py  交易策略 + 策略注册表
  backtest.py    向量化回测引擎与绩效指标
  plotting.py    plotly 绘图
app.py           Streamlit 图形界面
run.py           统一入口(GUI / CLI)
```

## 扩展新策略

在 [quant/strategies.py](quant/strategies.py) 中继承 `Strategy` 实现 `generate_signals(df) -> pd.Series`(返回 0/1 目标仓位),再注册到 `REGISTRY`,GUI 与 CLI 会自动识别。

## 免责声明

本项目仅用于技术学习与研究,所有策略与回测结果**不构成任何投资建议**。历史回测不代表未来收益,据此交易风险自负。
