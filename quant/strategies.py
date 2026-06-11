"""交易策略。

约定:每个策略实现 generate_signals(df) -> pd.Series,
返回**目标持仓**序列(1 = 满仓持有,0 = 空仓),索引与行情对齐。

该信号表示"在当日收盘后得到的、对次日的目标仓位"。回测引擎会自动把仓位
顺延一日(shift)再撮合成交,从而避免使用未来数据(look-ahead bias)。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from . import indicators as ind


class Strategy:
    """策略基类。"""

    name: str = "base"

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        raise NotImplementedError

    def __repr__(self) -> str:  # 便于打印参数
        params = ", ".join(f"{k}={v}" for k, v in self.__dict__.items())
        return f"{self.__class__.__name__}({params})"


@dataclass
class MACrossStrategy(Strategy):
    """双均线交叉。

    短期均线上穿长期均线(金叉)做多,下穿(死叉)平仓。
    """

    fast: int = 5
    slow: int = 20
    name: str = field(default="双均线交叉", init=False)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        fast_ma = ind.sma(df["close"], self.fast)
        slow_ma = ind.sma(df["close"], self.slow)
        pos = (fast_ma > slow_ma).astype(float)
        pos[fast_ma.isna() | slow_ma.isna()] = 0.0
        return pos


@dataclass
class MacdStrategy(Strategy):
    """MACD 策略:DIF 上穿 DEA(柱状由负转正)持有,反之空仓。"""

    fast: int = 12
    slow: int = 26
    signal: int = 9
    name: str = field(default="MACD", init=False)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        m = ind.macd(df["close"], self.fast, self.slow, self.signal)
        pos = (m["dif"] > m["dea"]).astype(float)
        pos[m["dif"].isna() | m["dea"].isna()] = 0.0
        return pos


@dataclass
class RsiStrategy(Strategy):
    """RSI 超买超卖:RSI 低于 lower 时买入并持有,直到高于 upper 时卖出。"""

    window: int = 14
    lower: float = 30.0
    upper: float = 70.0
    name: str = field(default="RSI 超买超卖", init=False)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        r = ind.rsi(df["close"], self.window)
        pos = pd.Series(np.nan, index=df.index)
        pos[r < self.lower] = 1.0  # 超卖 -> 进场
        pos[r > self.upper] = 0.0  # 超买 -> 离场
        return pos.ffill().fillna(0.0)


@dataclass
class BollStrategy(Strategy):
    """布林带:收盘下破下轨买入,上破中轨/上轨卖出。

    exit_on: 'mid' 触及中轨即离场(较保守),'upper' 触及上轨才离场。
    """

    window: int = 20
    num_std: float = 2.0
    exit_on: str = "mid"
    name: str = field(default="布林带", init=False)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        b = ind.boll(df["close"], self.window, self.num_std)
        close = df["close"]
        exit_line = b["mid"] if self.exit_on == "mid" else b["upper"]
        pos = pd.Series(np.nan, index=df.index)
        pos[close < b["lower"]] = 1.0
        pos[close > exit_line] = 0.0
        return pos.ffill().fillna(0.0)


@dataclass
class KdjStrategy(Strategy):
    """KDJ 金叉死叉:K 上穿 D 且处于低位买入,K 下穿 D 卖出。"""

    n: int = 9
    k_period: int = 3
    d_period: int = 3
    name: str = field(default="KDJ", init=False)

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        kd = ind.kdj(df, self.n, self.k_period, self.d_period)
        pos = (kd["k"] > kd["d"]).astype(float)
        pos[kd["k"].isna() | kd["d"].isna()] = 0.0
        return pos


# 策略注册表:供 GUI / CLI 动态列出与构造。
# 每项: key -> (策略类, 参数说明 {参数名: (默认值, 最小, 最大, 步长)})
REGISTRY: dict[str, dict[str, Any]] = {
    "ma_cross": {
        "cls": MACrossStrategy,
        "label": "双均线交叉",
        "params": {
            "fast": (5, 2, 60, 1),
            "slow": (20, 5, 250, 1),
        },
    },
    "macd": {
        "cls": MacdStrategy,
        "label": "MACD",
        "params": {
            "fast": (12, 2, 50, 1),
            "slow": (26, 5, 100, 1),
            "signal": (9, 2, 50, 1),
        },
    },
    "rsi": {
        "cls": RsiStrategy,
        "label": "RSI 超买超卖",
        "params": {
            "window": (14, 2, 50, 1),
            "lower": (30.0, 5.0, 50.0, 1.0),
            "upper": (70.0, 50.0, 95.0, 1.0),
        },
    },
    "boll": {
        "cls": BollStrategy,
        "label": "布林带",
        "params": {
            "window": (20, 5, 120, 1),
            "num_std": (2.0, 1.0, 4.0, 0.1),
        },
    },
    "kdj": {
        "cls": KdjStrategy,
        "label": "KDJ",
        "params": {
            "n": (9, 3, 60, 1),
            "k_period": (3, 2, 20, 1),
            "d_period": (3, 2, 20, 1),
        },
    },
}


def build_strategy(key: str, **params: Any) -> Strategy:
    """按注册表 key 构造策略实例,缺省参数用注册表默认值补齐。"""
    if key not in REGISTRY:
        raise KeyError(f"未知策略: {key},可选: {list(REGISTRY)}")
    spec = REGISTRY[key]
    defaults = {p: cfg[0] for p, cfg in spec["params"].items()}
    defaults.update(params)
    return spec["cls"](**defaults)
