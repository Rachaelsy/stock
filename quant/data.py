"""行情数据获取模块。

使用 akshare 获取 A 股历史日线数据,并做本地缓存以减少重复网络请求。
对外统一输出标准的 OHLCV DataFrame:

    index: DatetimeIndex(交易日)
    columns: open, high, low, close, volume, amount

所有列均为英文小写,方便后续指标与回测模块统一处理。
"""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from datetime import datetime, date
from functools import lru_cache

import pandas as pd

# A 股数据源(东方财富/新浪等)均为国内站点,无需也不应走科学上网代理。
# 若用户环境设置了 HTTP(S)_PROXY 指向本地代理(如 Clash 的 127.0.0.1:7890),
# 走代理反而会导致连接失败,故取数时临时屏蔽这些代理变量。
_PROXY_ENV_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy")


@contextmanager
def _no_proxy():
    """在上下文内临时清除代理环境变量,退出后原样恢复(仅影响本进程)。"""
    saved = {k: os.environ.pop(k, None) for k in _PROXY_ENV_KEYS}
    # 显式置空,确保 requests 不再读取系统代理
    os.environ["NO_PROXY"] = "*"
    try:
        yield
    finally:
        os.environ.pop("NO_PROXY", None)
        for k, v in saved.items():
            if v is not None:
                os.environ[k] = v


def _fetch(call):
    """执行一次网络取数,带代理容错。

    很多用户开着科学上网代理(如 Clash 的 127.0.0.1:7890),但该代理
    可能没启动或不转发国内站点,导致 akshare 取数失败。这里先按当前
    代理设置正常请求;若失败,自动绕过代理直连国内数据源再重试一次。
    """
    has_proxy = any(os.environ.get(k) for k in _PROXY_ENV_KEYS)
    try:
        return call()
    except Exception:
        if not has_proxy:
            raise  # 没设代理却失败,说明是真的网络问题,直接抛出
        with _no_proxy():
            return call()

# 本地缓存目录(放在包同级的 data_cache 下)
_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data_cache")

# akshare 中文列名 -> 标准英文列名
_COLUMN_MAP = {
    "日期": "date",
    "开盘": "open",
    "收盘": "close",
    "最高": "high",
    "最低": "low",
    "成交量": "volume",
    "成交额": "amount",
    "涨跌幅": "pct_change",
    "换手率": "turnover",
}


def _ensure_cache_dir() -> None:
    os.makedirs(_CACHE_DIR, exist_ok=True)


def normalize_symbol(symbol: str) -> str:
    """把各种写法的股票代码归一为 6 位纯数字。

    支持: '600519' / 'sh600519' / 'SH600519' / '600519.SH' / '000001.SZ'
    """
    s = symbol.strip().upper()
    digits = re.sub(r"\D", "", s)
    if len(digits) != 6:
        raise ValueError(f"无法识别的股票代码: {symbol!r}(应为 6 位数字)")
    return digits


def _fmt_date(d: str | date | datetime) -> str:
    """统一日期为 akshare 需要的 'YYYYMMDD' 字符串。"""
    if isinstance(d, (date, datetime)):
        return d.strftime("%Y%m%d")
    return re.sub(r"\D", "", str(d))


def _cache_path(symbol: str, start: str, end: str, adjust: str) -> str:
    return os.path.join(_CACHE_DIR, f"{symbol}_{start}_{end}_{adjust or 'none'}.parquet")


def _exchange_prefix(sym: str) -> str:
    """给 6 位代码加上交易所前缀(新浪/腾讯接口需要)。

    上证: 6/9 开头(含 688 科创板) -> sh
    北证: 4/8 开头 -> bj
    深证: 其余(0/2/3,含创业板 300)-> sz
    """
    if sym[0] in "69":
        return "sh" + sym
    if sym[0] in "48":
        return "bj" + sym
    return "sz" + sym


_STD_COLS = ["open", "high", "low", "close", "volume", "amount"]


def _finalize(df: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """把任意数据源的行情统一为标准 OHLCV(DatetimeIndex),并按日期裁剪。"""
    df = df.rename(columns=_COLUMN_MAP).copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df.loc[pd.to_datetime(start): pd.to_datetime(end)]
    for col in _STD_COLS:
        if col not in df.columns:
            df[col] = float("nan")  # 个别源缺成交量等,补空列保持结构一致
    return df[_STD_COLS].astype(float)


# ---- 三个数据源适配器:东方财富(首选)、新浪、腾讯 ----

def _src_eastmoney(sym: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    import akshare as ak

    raw = ak.stock_zh_a_hist(
        symbol=sym, period="daily", start_date=start, end_date=end, adjust=adjust
    )
    return _finalize(raw, start, end)


def _src_sina(sym: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    import akshare as ak

    raw = ak.stock_zh_a_daily(symbol=_exchange_prefix(sym), adjust=adjust or "")
    return _finalize(raw, start, end)


def _src_tencent(sym: str, start: str, end: str, adjust: str) -> pd.DataFrame:
    import akshare as ak

    raw = ak.stock_zh_a_hist_tx(
        symbol=_exchange_prefix(sym), start_date=start, end_date=end, adjust=adjust or ""
    )
    return _finalize(raw, start, end)


_SOURCES = (
    ("东方财富", _src_eastmoney),
    ("新浪财经", _src_sina),
    ("腾讯财经", _src_tencent),
)


def get_stock_data(
    symbol: str,
    start_date: str | date | datetime = "20200101",
    end_date: str | date | datetime | None = None,
    adjust: str = "qfq",
    use_cache: bool = True,
) -> pd.DataFrame:
    """获取单只 A 股的历史日线行情。

    参数
    ----
    symbol      股票代码,如 '600519' / 'sh600519' / '000001.SZ'
    start_date  开始日期,'YYYYMMDD' 或 'YYYY-MM-DD' 或 date 对象
    end_date    结束日期,默认今天
    adjust      复权方式: 'qfq' 前复权(默认)/ 'hfq' 后复权 / '' 不复权
    use_cache   是否使用本地缓存

    返回
    ----
    标准 OHLCV DataFrame(DatetimeIndex)。
    """
    sym = normalize_symbol(symbol)
    start = _fmt_date(start_date)
    end = _fmt_date(end_date or datetime.today())

    _ensure_cache_dir()
    cache_file = _cache_path(sym, start, end, adjust)
    if use_cache and os.path.exists(cache_file):
        try:
            return pd.read_parquet(cache_file)
        except Exception:
            pass  # 缓存损坏则重新下载

    # 依次尝试多个数据源,任一成功即返回;每个源内部还带代理容错。
    errors = []
    for name, fetch_src in _SOURCES:
        try:
            df = _fetch(lambda: fetch_src(sym, start, end, adjust))
        except Exception as e:  # 网络/接口错误 -> 换下一个源
            errors.append(f"  · {name}: {type(e).__name__}: {str(e)[:80]}")
            continue
        if df is None or df.empty:
            errors.append(f"  · {name}: 返回空数据(代码或日期区间可能无交易)")
            continue

        if use_cache:
            try:
                df.to_parquet(cache_file)
            except Exception:
                pass  # 缺少 pyarrow 等情况下静默跳过缓存
        return df

    raise ValueError(
        f"未能获取 {sym} 的行情数据,已尝试全部数据源:\n" + "\n".join(errors)
        + "\n请检查股票代码、日期区间与网络/代理设置。"
    )


@lru_cache(maxsize=1)
def _code_name_table() -> pd.DataFrame:
    import akshare as ak

    return _fetch(ak.stock_info_a_code_name)


def get_stock_name(symbol: str) -> str:
    """根据代码查询股票简称,失败时返回代码本身。"""
    sym = normalize_symbol(symbol)
    try:
        table = _code_name_table()
        hit = table.loc[table["code"] == sym, "name"]
        if len(hit):
            return str(hit.iloc[0])
    except Exception:
        pass
    return sym
