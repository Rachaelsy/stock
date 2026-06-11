"""A 股量化分析与回测工具包。

模块概览:
    data        —— 行情数据获取(基于 akshare),带本地缓存
    indicators  —— 常用技术指标(MA/EMA/MACD/RSI/BOLL/KDJ/ATR)
    strategies  —— 常见交易策略,统一输出持仓信号
    backtest    —— 向量化回测引擎与绩效指标
    plotting    —— 基于 plotly 的 K 线 / 指标 / 资金曲线绘制
"""

from . import data, indicators, strategies, backtest, plotting

__all__ = ["data", "indicators", "strategies", "backtest", "plotting"]
__version__ = "0.1.0"
