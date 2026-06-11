"""基于 plotly 的可视化。

提供两类图:
  * kline_figure   —— K 线 + 均线 + 成交量(可叠加买卖点)
  * backtest_figure —— K 线/买卖点 + 资金曲线 vs 基准 + 回撤

返回的都是 plotly.graph_objects.Figure,既可在 streamlit 中 st.plotly_chart,
也可在 CLI 中 fig.write_html(...) 保存为可交互网页。
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import indicators as ind

# 红涨绿跌(A 股习惯)
_UP = "#e74c3c"
_DOWN = "#2ecc71"


def _candlestick(df: pd.DataFrame) -> go.Candlestick:
    return go.Candlestick(
        x=df.index,
        open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        increasing_line_color=_UP, decreasing_line_color=_DOWN,
        name="K线",
    )


def _volume_bars(df: pd.DataFrame) -> go.Bar:
    colors = [_UP if c >= o else _DOWN for o, c in zip(df["open"], df["close"])]
    return go.Bar(x=df.index, y=df["volume"], marker_color=colors, name="成交量")


def kline_figure(
    df: pd.DataFrame,
    title: str = "K 线图",
    ma_windows: tuple[int, ...] = (5, 20, 60),
    trades: pd.DataFrame | None = None,
) -> go.Figure:
    """绘制 K 线图(含均线、成交量,可选买卖点)。"""
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25], vertical_spacing=0.03,
        subplot_titles=(title, "成交量"),
    )
    fig.add_trace(_candlestick(df), row=1, col=1)

    for w in ma_windows:
        fig.add_trace(
            go.Scatter(x=df.index, y=ind.sma(df["close"], w),
                       mode="lines", name=f"MA{w}", line=dict(width=1)),
            row=1, col=1,
        )

    _add_trade_markers(fig, trades)
    fig.add_trace(_volume_bars(df), row=2, col=1)

    fig.update_layout(
        xaxis_rangeslider_visible=False, height=650,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=40, r=20, t=50, b=20), template="plotly_white",
    )
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])  # 隐藏周末空档
    return fig


def _add_trade_markers(fig: go.Figure, trades: pd.DataFrame | None) -> None:
    if trades is None or trades.empty:
        return
    fig.add_trace(
        go.Scatter(
            x=trades["entry_date"], y=trades["entry_price"], mode="markers",
            marker=dict(symbol="triangle-up", size=11, color=_UP,
                        line=dict(width=1, color="white")),
            name="买入",
        ),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=trades["exit_date"], y=trades["exit_price"], mode="markers",
            marker=dict(symbol="triangle-down", size=11, color="#34495e",
                        line=dict(width=1, color="white")),
            name="卖出",
        ),
        row=1, col=1,
    )


def backtest_figure(result, title: str = "回测结果") -> go.Figure:
    """绘制回测结果:K 线+买卖点 / 资金曲线对比 / 回撤。"""
    data = result.equity
    fig = make_subplots(
        rows=3, cols=1, shared_xaxes=True,
        row_heights=[0.5, 0.3, 0.2], vertical_spacing=0.04,
        subplot_titles=(title, "资金曲线 vs 基准", "回撤"),
    )
    # 第 1 行:K 线 + 买卖点
    fig.add_trace(_candlestick(data), row=1, col=1)
    _add_trade_markers(fig, result.trades)

    # 第 2 行:资金曲线 vs 买入持有
    fig.add_trace(go.Scatter(x=data.index, y=data["equity"], mode="lines",
                             name="策略", line=dict(color="#2980b9", width=1.6)),
                  row=2, col=1)
    fig.add_trace(go.Scatter(x=data.index, y=data["benchmark"], mode="lines",
                             name="买入持有", line=dict(color="#95a5a6", width=1.2, dash="dash")),
                  row=2, col=1)

    # 第 3 行:回撤
    fig.add_trace(go.Scatter(x=data.index, y=data["drawdown"] * 100, mode="lines",
                             name="回撤(%)", fill="tozeroy",
                             line=dict(color=_DOWN, width=1)),
                  row=3, col=1)

    fig.update_layout(
        xaxis_rangeslider_visible=False, height=820,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=40, r=20, t=50, b=20), template="plotly_white",
    )
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig
