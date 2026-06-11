"""向量化回测引擎。

设计要点:
  * 策略输出的目标仓位在**次日**才生效(position.shift(1)),避免未来函数;
  * 默认按当日收盘价撮合(可扩展为开盘价);
  * 仓位变动时按成交额双边收取手续费(含印花税的近似);
  * 输出资金曲线、逐笔交易记录与常用绩效指标。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252  # A 股年化交易日近似


@dataclass
class BacktestResult:
    equity: pd.DataFrame          # 资金曲线及中间过程
    trades: pd.DataFrame          # 逐笔交易(买入/卖出配对)
    stats: dict                   # 绩效指标
    signals: pd.Series            # 实际执行仓位(已 shift)

    def summary(self) -> str:
        s = self.stats
        pct = lambda x: f"{x * 100:.2f}%"
        lines = [
            f"回测区间      : {s['start']} ~ {s['end']}  ({s['days']} 个交易日)",
            f"策略总收益    : {pct(s['total_return'])}",
            f"年化收益      : {pct(s['annual_return'])}",
            f"基准(买入持有): {pct(s['benchmark_return'])}",
            f"超额收益      : {pct(s['excess_return'])}",
            f"最大回撤      : {pct(s['max_drawdown'])}",
            f"夏普比率      : {s['sharpe']:.2f}",
            f"年化波动率    : {pct(s['volatility'])}",
            f"交易次数      : {s['num_trades']}",
            f"胜率          : {pct(s['win_rate'])}",
            f"盈亏比        : {s['profit_factor']:.2f}",
        ]
        return "\n".join(lines)


def _max_drawdown(equity: pd.Series) -> float:
    roll_max = equity.cummax()
    drawdown = equity / roll_max - 1.0
    return float(drawdown.min())


def _build_trades(df: pd.DataFrame, price_col: str) -> pd.DataFrame:
    """根据实际持仓变化,把买入/卖出配对成逐笔交易。"""
    pos = df["position"]
    price = df[price_col]
    records = []
    entry_date = entry_price = None
    for dt, p in pos.items():
        if entry_price is None and p > 0:
            entry_date, entry_price = dt, price.loc[dt]
        elif entry_price is not None and p == 0:
            ret = price.loc[dt] / entry_price - 1.0
            records.append((entry_date, dt, entry_price, price.loc[dt], ret))
            entry_date = entry_price = None
    # 区间结束仍持仓 -> 按最后价格平仓估值
    if entry_price is not None:
        last = pos.index[-1]
        ret = price.loc[last] / entry_price - 1.0
        records.append((entry_date, last, entry_price, price.loc[last], ret))
    return pd.DataFrame(
        records,
        columns=["entry_date", "exit_date", "entry_price", "exit_price", "return"],
    )


def run_backtest(
    df: pd.DataFrame,
    position: pd.Series,
    initial_capital: float = 100_000.0,
    commission: float = 0.0005,
    slippage: float = 0.0,
    price_col: str = "close",
) -> BacktestResult:
    """执行向量化回测。

    参数
    ----
    df              标准 OHLCV 行情
    position        策略目标仓位序列(0/1),与 df 对齐
    initial_capital 初始资金
    commission      单边手续费率(含印花税近似,默认万 5)
    slippage        单边滑点率
    price_col       撮合价格列,默认收盘价
    """
    data = df.copy()
    price = data[price_col]

    # 次日生效,避免未来函数
    exec_pos = position.reindex(data.index).fillna(0.0).shift(1).fillna(0.0)
    data["position"] = exec_pos

    # 标的每日收益
    asset_ret = price.pct_change().fillna(0.0)

    # 仓位变动产生的交易成本(按仓位变化绝对值 * (手续费+滑点))
    turnover = exec_pos.diff().abs().fillna(exec_pos.abs())
    cost = turnover * (commission + slippage)

    # 策略每日净收益
    strat_ret = exec_pos * asset_ret - cost
    equity_curve = (1.0 + strat_ret).cumprod()

    data["asset_ret"] = asset_ret
    data["strat_ret"] = strat_ret
    data["equity"] = equity_curve * initial_capital
    data["benchmark"] = (1.0 + asset_ret).cumprod() * initial_capital
    data["drawdown"] = data["equity"] / data["equity"].cummax() - 1.0

    trades = _build_trades(data, price_col)

    # ---- 绩效指标 ----
    total_return = float(equity_curve.iloc[-1] - 1.0)
    benchmark_return = float((1.0 + asset_ret).cumprod().iloc[-1] - 1.0)
    days = len(data)
    years = max(days / TRADING_DAYS, 1e-9)
    annual_return = float((1.0 + total_return) ** (1 / years) - 1.0)
    volatility = float(strat_ret.std(ddof=0) * np.sqrt(TRADING_DAYS))
    sharpe = float(strat_ret.mean() / strat_ret.std(ddof=0) * np.sqrt(TRADING_DAYS)) if strat_ret.std(ddof=0) > 0 else 0.0

    if len(trades):
        wins = trades[trades["return"] > 0]["return"]
        losses = trades[trades["return"] <= 0]["return"]
        win_rate = len(wins) / len(trades)
        profit_factor = float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else float("inf")
    else:
        win_rate = 0.0
        profit_factor = 0.0

    stats = {
        "start": data.index[0].strftime("%Y-%m-%d"),
        "end": data.index[-1].strftime("%Y-%m-%d"),
        "days": days,
        "total_return": total_return,
        "annual_return": annual_return,
        "benchmark_return": benchmark_return,
        "excess_return": total_return - benchmark_return,
        "max_drawdown": _max_drawdown(equity_curve),
        "sharpe": sharpe,
        "volatility": volatility,
        "num_trades": int(len(trades)),
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "final_equity": float(data["equity"].iloc[-1]),
    }

    return BacktestResult(equity=data, trades=trades, stats=stats, signals=exec_pos)
