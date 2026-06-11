"""A 股量化分析与回测 —— Streamlit 图形界面。

运行:
    streamlit run app.py
或:
    python run.py
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from quant import data as qdata
from quant import strategies as qstrat
from quant import backtest as qbt
from quant import plotting as qplot

st.set_page_config(page_title="A股量化分析", layout="wide", page_icon="📈")


@st.cache_data(show_spinner="正在获取行情数据 ...", ttl=3600)
def load_data(symbol: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    return qdata.get_stock_data(symbol, start, end, adjust=adjust)


@st.cache_data(ttl=3600)
def load_name(symbol: str) -> str:
    return qdata.get_stock_name(symbol)


def sidebar_inputs() -> dict:
    st.sidebar.header("⚙️ 参数设置")

    symbol = st.sidebar.text_input("股票代码", value="", placeholder="如 600519、000001",
                                   help="输入 6 位 A 股代码,然后点击下方「确认 / 加载行情」")

    today = date.today()
    default_start = today - timedelta(days=365 * 3)
    col1, col2 = st.sidebar.columns(2)
    start = col1.date_input("开始日期", value=default_start)
    end = col2.date_input("结束日期", value=today)

    adjust_label = st.sidebar.selectbox("复权方式", ["前复权", "后复权", "不复权"], index=0)
    adjust = {"前复权": "qfq", "后复权": "hfq", "不复权": ""}[adjust_label]

    confirm = st.sidebar.button("✅ 确认 / 加载行情", use_container_width=True, type="primary")

    st.sidebar.divider()
    st.sidebar.subheader("📊 交易策略")
    keys = list(qstrat.REGISTRY)
    labels = [qstrat.REGISTRY[k]["label"] for k in keys]
    idx = st.sidebar.selectbox("选择策略", range(len(keys)),
                               format_func=lambda i: labels[i])
    strat_key = keys[idx]

    # 动态生成策略参数控件
    params = {}
    for pname, (dft, lo, hi, step) in qstrat.REGISTRY[strat_key]["params"].items():
        if isinstance(dft, float):
            params[pname] = st.sidebar.slider(pname, float(lo), float(hi), float(dft), float(step))
        else:
            params[pname] = st.sidebar.slider(pname, int(lo), int(hi), int(dft), int(step))

    st.sidebar.divider()
    st.sidebar.subheader("💰 回测设置")
    capital = st.sidebar.number_input("初始资金(元)", 10_000, 100_000_000, 100_000, step=10_000)
    commission = st.sidebar.number_input("单边手续费率", 0.0, 0.01, 0.0005, step=0.0001, format="%.4f")

    run = st.sidebar.button("🚀 运行回测", use_container_width=True)

    return dict(symbol=symbol, start=start, end=end, adjust=adjust,
                strat_key=strat_key, params=params, capital=capital,
                commission=commission, confirm=confirm, run=run)


def main() -> None:
    st.title("📈 A 股量化分析与回测系统")
    cfg = sidebar_inputs()

    # 仅当点击「确认」时,才把本次要加载的标的写入会话状态
    if cfg["confirm"]:
        if not cfg["symbol"].strip():
            st.warning("请先输入股票代码,再点击「确认 / 加载行情」。")
        else:
            try:
                st.session_state["query"] = {
                    "symbol": qdata.normalize_symbol(cfg["symbol"]),
                    "start": cfg["start"].strftime("%Y%m%d"),
                    "end": cfg["end"].strftime("%Y%m%d"),
                    "adjust": cfg["adjust"],
                }
            except ValueError as e:
                st.error(str(e))

    # 尚未确认任何标的 -> 显示欢迎引导,不加载数据、不画图
    if "query" not in st.session_state:
        st.info("👈 在左侧输入 **股票代码**、选择日期与复权方式,然后点击 **✅ 确认 / 加载行情**,即可查看 K 线图与回测。")
        return

    q = st.session_state["query"]
    try:
        df = load_data(q["symbol"], q["start"], q["end"], q["adjust"])
    except Exception as e:
        st.error(f"获取数据失败:{e}")
        st.info("请确认股票代码正确,且已安装 akshare(`pip install akshare`)。")
        return

    name = load_name(q["symbol"])
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) > 1 else latest
    chg = (latest["close"] / prev["close"] - 1) * 100

    st.subheader(f"{name}({q['symbol']})")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("最新收盘", f"{latest['close']:.2f}", f"{chg:+.2f}%")
    c2.metric("最高 / 最低", f"{df['high'].max():.2f} / {df['low'].min():.2f}")
    c3.metric("成交量(最新)", f"{latest['volume']:,.0f}")
    c4.metric("交易日数", f"{len(df)}")

    strategy = qstrat.build_strategy(cfg["strat_key"], **cfg["params"])

    tab_kline, tab_bt = st.tabs(["📉 K 线图", "🧪 策略回测"])

    with tab_kline:
        fig = qplot.kline_figure(df, title=f"{name} K 线图")
        st.plotly_chart(fig, use_container_width=True)

    with tab_bt:
        if not cfg["run"]:
            st.info("在左侧设置好策略与参数后,点击 **🚀 运行回测**。")
            st.caption(f"当前策略:{strategy}")
            return

        position = strategy.generate_signals(df)
        result = qbt.run_backtest(df, position,
                                  initial_capital=cfg["capital"],
                                  commission=cfg["commission"])

        s = result.stats
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("策略总收益", f"{s['total_return']*100:.2f}%",
                  f"{s['excess_return']*100:+.2f}% vs 基准")
        m2.metric("年化收益", f"{s['annual_return']*100:.2f}%")
        m3.metric("最大回撤", f"{s['max_drawdown']*100:.2f}%")
        m4.metric("夏普比率", f"{s['sharpe']:.2f}")
        m5, m6, m7, m8 = st.columns(4)
        m5.metric("买入持有收益", f"{s['benchmark_return']*100:.2f}%")
        m6.metric("交易次数", f"{s['num_trades']}")
        m7.metric("胜率", f"{s['win_rate']*100:.1f}%")
        m8.metric("最终权益", f"{s['final_equity']:,.0f}")

        st.plotly_chart(qplot.backtest_figure(result, title=f"{name} 回测"),
                        use_container_width=True)

        st.subheader("逐笔交易明细")
        if result.trades.empty:
            st.write("回测区间内无完整交易。")
        else:
            t = result.trades.copy()
            t["return"] = (t["return"] * 100).round(2).astype(str) + "%"
            t.columns = ["买入日", "卖出日", "买入价", "卖出价", "收益率"]
            st.dataframe(t, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
