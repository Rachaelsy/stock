"""统一入口。

GUI 模式(默认,启动网页界面):
    python run.py

命令行回测模式(无界面,直接出结果并生成可交互 HTML 图表):
    python run.py --cli 600519 --strategy ma_cross --fast 5 --slow 20
    python run.py --cli 000001 --start 20220101 --end 20240101 --strategy macd
"""

from __future__ import annotations

import argparse
import sys


def run_gui() -> None:
    """以 streamlit 方式启动 app.py。"""
    import os
    from streamlit.web import cli as stcli

    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app.py")
    sys.argv = ["streamlit", "run", app]
    sys.exit(stcli.main())


def run_cli(args: argparse.Namespace) -> None:
    from quant import data as qdata
    from quant import strategies as qstrat
    from quant import backtest as qbt
    from quant import plotting as qplot

    print(f"获取 {args.symbol} 行情数据 ...")
    df = qdata.get_stock_data(args.symbol, args.start, args.end, adjust=args.adjust)
    name = qdata.get_stock_name(args.symbol)
    print(f"  {name}  共 {len(df)} 个交易日  ({df.index[0].date()} ~ {df.index[-1].date()})")

    # 收集策略参数(命令行里出现的、且属于该策略的参数)
    spec = qstrat.REGISTRY[args.strategy]
    params = {p: getattr(args, p) for p in spec["params"] if getattr(args, p, None) is not None}
    strategy = qstrat.build_strategy(args.strategy, **params)
    print(f"策略: {strategy}")

    position = strategy.generate_signals(df)
    result = qbt.run_backtest(df, position, initial_capital=args.capital,
                              commission=args.commission)

    print("\n" + "=" * 48)
    print(result.summary())
    print("=" * 48)

    out = f"{qdata.normalize_symbol(args.symbol)}_{args.strategy}_backtest.html"
    qplot.backtest_figure(result, title=f"{name} {strategy.name} 回测").write_html(out)
    print(f"\n已生成交互式图表: {out}")


def build_parser() -> argparse.ArgumentParser:
    from quant import strategies as qstrat

    p = argparse.ArgumentParser(description="A 股量化分析与回测")
    p.add_argument("--cli", dest="symbol", metavar="SYMBOL",
                   help="命令行回测模式,后接股票代码;不加则启动图形界面")
    p.add_argument("--start", default="20220101", help="开始日期 YYYYMMDD")
    p.add_argument("--end", default=None, help="结束日期 YYYYMMDD,默认今天")
    p.add_argument("--adjust", default="qfq", choices=["qfq", "hfq", ""], help="复权方式")
    p.add_argument("--strategy", default="ma_cross", choices=list(qstrat.REGISTRY),
                   help="策略名")
    p.add_argument("--capital", type=float, default=100_000.0, help="初始资金")
    p.add_argument("--commission", type=float, default=0.0005, help="单边手续费率")

    # 把所有策略的参数都加进来(可选,类型按默认值推断)
    seen: dict[str, type] = {}
    for cfg in qstrat.REGISTRY.values():
        for pname, (dft, *_rest) in cfg["params"].items():
            if pname not in seen:
                seen[pname] = type(dft)
                p.add_argument(f"--{pname}", type=type(dft), default=None,
                               help=f"策略参数 {pname}")
    return p


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.symbol:
        run_cli(args)
    else:
        run_gui()


if __name__ == "__main__":
    main()
