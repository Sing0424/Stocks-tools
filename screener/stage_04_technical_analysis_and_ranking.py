# stage_04_technical_analysis_and_ranking.py

import os
import sys
import logging
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import numpy as np
import yfinance as yf
import multiprocessing as mp
from neonize.client import NewClient
from neonize.events import ConnectedEv
from neonize.utils import build_jid

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

def _fetch_single_stock_metadata(symbol, ticker):
    """Fetch sector, industry, QoQ EPS%, and YoY EPS% for a single ticker."""
    record = {
        "symbol": symbol,
        "industry": "N/A",
        "sector": "N/A",
        "EPS_%": "N/A",
        "EPS_YoY_%": "N/A",
    }

    if ticker is None:
        logging.debug("Could not find yfinance ticker object for %s.", symbol)
        return record

    try:
        info = ticker.info or {}
        record["sector"] = info.get("sector") or "N/A"
        record["industry"] = info.get("industry") or "N/A"
    except Exception as e:
        logging.debug("Could not fetch sector/industry for %s: %s", symbol, e)

    try:
        income_stmt = ticker.quarterly_income_stmt
        if (
            income_stmt is None
            or income_stmt.empty
            or "Diluted EPS" not in income_stmt.index
        ):
            income_stmt = ticker.quarterly_financials

        if (
            income_stmt is not None
            and not income_stmt.empty
            and "Diluted EPS" in income_stmt.index
        ):
            eps_series = income_stmt.loc["Diluted EPS"].dropna()
            try:
                eps_series = eps_series.sort_index(ascending=False)
            except Exception:
                pass

            if len(eps_series) >= 2:
                eps_current = float(eps_series.iloc[0])
                eps_previous = float(eps_series.iloc[1])
                if eps_previous != 0:
                    record["EPS_%"] = round(
                        ((eps_current - eps_previous) / abs(eps_previous)) * 100,
                        2,
                    )

            if len(eps_series) >= 5:
                eps_current = float(eps_series.iloc[0])
                eps_year_ago = float(eps_series.iloc[4])
                if eps_year_ago != 0:
                    record["EPS_YoY_%"] = round(
                        ((eps_current - eps_year_ago) / abs(eps_year_ago)) * 100,
                        2,
                    )
    except Exception as e:
        logging.debug("EPS calculation error for %s: %s", symbol, e)

    return record


def get_stock_metadata_batch(symbols):
    """
    一次接收多個股票代號，平行取得每檔股票的：
    - Sector
    - Industry
    - 最近兩季 Diluted EPS 的季對季變化百分比 (EPS_%) 與年對年變化百分比 (EPS_YoY_%)

    個別股票資料取得失敗時，仍會回傳該股票的預設資料，
    不影響其他股票。
    """
    symbols = list(symbols)

    if not symbols:
        return []

    try:
        ticker_collection = yf.Tickers(" ".join(symbols))
        tickers = ticker_collection.tickers
    except Exception as e:
        logging.warning(
            "Could not create yfinance ticker collection: %s",
            e,
        )
        tickers = {}

    max_workers = max(1, min(Config.WORKERS, len(symbols)))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        records = list(
            executor.map(
                lambda sym: _fetch_single_stock_metadata(
                    sym, tickers.get(sym) or tickers.get(sym.upper())
                ),
                symbols,
            )
        )

    return records

def send_whatsapp_message(phone, message, done, sent):
    client = NewClient(Config.WTSAPP_DB)

    # Register the handler BEFORE connecting.
    @client.event(ConnectedEv)
    def on_connected(client: NewClient, event: ConnectedEv):
        try:
            client.send_message(build_jid(phone), message)
            sent.set()
            logging.info("WhatsApp message sent.")
        except Exception:
            logging.exception("Failed to send WhatsApp message")
        finally:
            done.set()

    try:
        client.connect()
        # Some versions return from connect(); others keep it running.
        done.wait(timeout=90)
    except Exception:
        logging.exception("WhatsApp connection failed")
        done.set()
    finally:
        try:
            client.disconnect()
        except Exception:
            logging.exception("WhatsApp disconnect failed")


def screen_universe(close_wide, high_wide, low_wide, vol_wide):
    """
    計算 IBD CAN SLIM RS 分數與排名，並套用 Minervini 趨勢模板與流動性篩選。
    回傳 (candidates_df, total_universe_count)。若資料天數不足 252 天則回傳 (None, total_universe_count)。
    """
    # Drop sparse dates (e.g. partial holiday trading) where <50% of universe has data
    min_valid = max(1, int(len(close_wide.columns) * 0.5))
    valid_dates = close_wide.notna().sum(axis=1) >= min_valid
    close_wide = close_wide.loc[valid_dates]
    high_wide = high_wide.reindex(close_wide.index)
    low_wide = low_wide.reindex(close_wide.index)
    vol_wide = vol_wide.reindex(close_wide.index)

    total_universe_count = len(close_wide.columns)

    if len(close_wide) < 252:
        logging.error(
            "Insufficient historical data: %d dates found, minimum 252 required.",
            len(close_wide),
        )
        return None, total_universe_count

    p_now = close_wide.iloc[-1]
    p_3m = close_wide.iloc[-63]
    p_6m = close_wide.iloc[-126]
    p_9m = close_wide.iloc[-189]
    p_12m = close_wide.iloc[-252]

    valid_rs_mask = (
        p_now.notna()
        & (p_3m > 0)
        & (p_6m > 0)
        & (p_9m > 0)
        & (p_12m > 0)
    )

    rs_score = pd.Series(np.nan, index=close_wide.columns)
    rs_score[valid_rs_mask] = (
        ((p_now[valid_rs_mask] / p_3m[valid_rs_mask]) - 1) * Config.RS_WEIGHT_3M
        + ((p_now[valid_rs_mask] / p_6m[valid_rs_mask]) - 1) * Config.RS_WEIGHT_6M
        + ((p_now[valid_rs_mask] / p_9m[valid_rs_mask]) - 1) * Config.RS_WEIGHT_9M
        + ((p_now[valid_rs_mask] / p_12m[valid_rs_mask]) - 1) * Config.RS_WEIGHT_12M
    ) * 100

    rs_rank = rs_score.rank(pct=True) * 100

    sma50 = close_wide.rolling(50).mean().iloc[-1]
    sma150 = close_wide.rolling(150).mean().iloc[-1]
    rolling_sma200 = close_wide.rolling(200).mean()
    sma200 = rolling_sma200.iloc[-1]
    sma200_trend = rolling_sma200.iloc[-Config.SMA200_TREND_DAYS]

    high_52w = high_wide.iloc[-252:].max()
    low_52w = low_wide.iloc[-252:].min()
    avg_volume_20d = vol_wide.iloc[-20:].mean()
    avg_dollar_volume_20d = (close_wide.iloc[-20:] * vol_wide.iloc[-20:]).mean()

    passed_mask = (
        valid_rs_mask
        & (p_now > Config.MIN_PRICE)
        & (p_now > sma150)
        & (p_now > sma200)
        & (sma150 > sma200)
        & (sma200 > sma200_trend)
        & (sma50 > sma150)
        & (sma50 > sma200)
        & (p_now > sma50)
        & (p_now >= low_52w * Config.MIN_52W_LOW_INCREASE_FACTOR)
        & (p_now >= high_52w * Config.MIN_52W_HIGH_DECREASE_FACTOR)
        & (avg_volume_20d >= Config.MIN_AVG_VOLUME_20D)
        & (avg_dollar_volume_20d >= Config.MIN_AVG_DOLLAR_VOLUME_20D)
        & (rs_rank >= Config.MIN_RS_RANK)
    )

    passed_symbols = close_wide.columns[passed_mask].tolist()

    candidates_df = pd.DataFrame({
        "symbol": passed_symbols,
        "price": p_now[passed_symbols].round(2).values,
        "rs_rank": rs_rank[passed_symbols].round(2).values,
        "rs_score": rs_score[passed_symbols].round(2).values,
        "high_52w": high_52w[passed_symbols].round(2).values,
        "low_52w": low_52w[passed_symbols].round(2).values,
        "avg_volume_20d": avg_volume_20d[passed_symbols].round(0).values,
        "avg_dollar_volume_20d": avg_dollar_volume_20d[passed_symbols].round(0).values,
    }).sort_values("rs_rank", ascending=False)

    return candidates_df, total_universe_count


def _deliver_whatsapp_report(symbols_list):
    """Send Finviz screener URL(s) via WhatsApp without failing the pipeline."""
    if not Config.PHONE_NUM:
        logging.warning("PHONE_NUM is not configured; skipping WhatsApp notification.")
        return False

    chunk_size = 100
    urls = [
        "https://finviz.com/screener.ashx?v=211"
        f"&t={','.join(symbols_list[i:i + chunk_size])}&o=tickersfilter&p=w"
        for i in range(0, len(symbols_list), chunk_size)
    ]
    message = "\n\n".join(urls)

    done = mp.Event()
    sent = mp.Event()

    whatsapp_process = mp.Process(
        target=send_whatsapp_message,
        args=(Config.PHONE_NUM, message, done, sent),
    )
    whatsapp_process.start()

    completed = done.wait(timeout=90)
    message_sent = sent.is_set()

    whatsapp_process.join(timeout=5)
    if whatsapp_process.is_alive():
        logging.warning("WhatsApp process did not exit; stopping it.")
        whatsapp_process.terminate()
        whatsapp_process.join(timeout=5)
    if whatsapp_process.is_alive():
        whatsapp_process.kill()
        whatsapp_process.join()

    if not completed or not message_sent:
        logging.warning("Report saved, but WhatsApp delivery failed or timed out.")
        return False
    return True


def analyze_and_rank(send_whatsapp=True):
    """
    執行技術分析、全市場 RS 排名、取得股票 metadata，
    並輸出 Excel 報告。
    """
    logging.info(
        "Stage 4: Starting technical analysis and market-wide RS ranking..."
    )

    if (
        Config.USE_PARQUET
        and os.path.exists(Config.CONSOLIDATED_PRICE_DATA_PARQUET)
    ):
        data_file = Config.CONSOLIDATED_PRICE_DATA_PARQUET
        logging.info("Loading price data from Parquet: %s", data_file)
        df_all = pd.read_parquet(data_file)
    elif os.path.exists(Config.CONSOLIDATED_PRICE_DATA_FILE):
        data_file = Config.CONSOLIDATED_PRICE_DATA_FILE
        logging.info("Loading price data from CSV: %s", data_file)
        df_all = pd.read_csv(data_file)
    else:
        logging.error(
            "Consolidated price data file not found. Run Stage 3 first."
        )
        return False

    df_all["Date"] = pd.to_datetime(df_all["Date"]).dt.tz_localize(None)

    logging.info("Pivoting price and volume tables for vectorized evaluation...")
    close_wide = df_all.pivot(index="Date", columns="Symbol", values="Close").sort_index()
    high_wide = df_all.pivot(index="Date", columns="Symbol", values="High").sort_index()
    low_wide = df_all.pivot(index="Date", columns="Symbol", values="Low").sort_index()
    vol_wide = df_all.pivot(index="Date", columns="Symbol", values="Volume").sort_index()

    logging.info(
        "Loaded %d stocks in market universe across %d dates.",
        len(close_wide.columns),
        len(close_wide),
    )

    candidates_df, total_universe_count = screen_universe(
        close_wide, high_wide, low_wide, vol_wide
    )
    if candidates_df is None:
        return False

    logging.info(
        "%d stocks passed all technical criteria and RS Rank >= %s.",
        len(candidates_df),
        Config.MIN_RS_RANK,
    )

    cols_order = [
        "symbol",
        "industry",
        "sector",
        "price",
        "rs_rank",
        "rs_score",
        "high_52w",
        "low_52w",
        "avg_volume_20d",
        "avg_dollar_volume_20d",
        "EPS_%",
        "EPS_YoY_%",
    ]

    if candidates_df.empty:
        logging.warning("No stocks passed the technical and RS screening criteria.")
        final_df = pd.DataFrame(columns=cols_order)
        finviz_url = ""
    else:
        logging.info(
            "Fetching metadata for %d qualifying stocks...",
            len(candidates_df),
        )
        metadata_records = get_stock_metadata_batch(
            candidates_df["symbol"].tolist()
        )
        metadata_df = pd.DataFrame(metadata_records)
        final_df = pd.merge(candidates_df, metadata_df, on="symbol", how="left")
        final_df = (
            final_df[[c for c in cols_order if c in final_df.columns]]
            .sort_values("rs_rank", ascending=False)
        )
        symbols_list = final_df["symbol"].tolist()
        finviz_url = (
            "https://finviz.com/screener.ashx?v=211"
            f"&t={','.join(symbols_list[:100])}&o=tickersfilter&p=w"
        )

    logging.info(
        "Saving %d screened stocks to %s...",
        len(final_df),
        Config.EXCEL_REPORT_FILE,
    )

    summary_df = pd.DataFrame([
        {
            "Metric": "Execution Date",
            "Value": str(pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")),
        },
        {
            "Metric": "Market Universe Evaluated",
            "Value": total_universe_count,
        },
        {
            "Metric": "Screened Stocks Count",
            "Value": len(final_df),
        },
        {
            "Metric": "Minimum RS Rank Threshold",
            "Value": Config.MIN_RS_RANK,
        },
        {
            "Metric": "Minimum Price ($)",
            "Value": Config.MIN_PRICE,
        },
        {
            "Metric": "Minimum 20D Average Volume (shares)",
            "Value": f"{Config.MIN_AVG_VOLUME_20D:,.0f}",
        },
        {
            "Metric": "Minimum 20D Average Dollar Volume ($)",
            "Value": f"${Config.MIN_AVG_DOLLAR_VOLUME_20D:,.0f}",
        },
        {
            "Metric": "Finviz Screener URL",
            "Value": finviz_url,
        },
    ])

    with pd.ExcelWriter(Config.EXCEL_REPORT_FILE, engine="openpyxl") as writer:
        final_df.to_excel(writer, index=False, sheet_name="Screening Results")
        summary_df.to_excel(writer, index=False, sheet_name="Summary")

    if send_whatsapp and not final_df.empty:
        _deliver_whatsapp_report(final_df["symbol"].tolist())

    logging.info(
        "[SUCCESS] Stage 4 complete: %d stocks saved to %s",
        len(final_df),
        Config.EXCEL_REPORT_FILE,
    )
    return True

if __name__ == "__main__":
    analyze_and_rank()
