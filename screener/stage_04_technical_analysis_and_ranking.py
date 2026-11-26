# stage_04_technical_analysis_and_ranking.py

import os
import sys
import logging
import asyncio

import pandas as pd
import numpy as np
import yfinance as yf


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from config import Config


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)


async def send_telegram_alert(message):
    """若已設定 Telegram，傳送通知；發生錯誤時記錄警告。"""
    if not Config.ENABLE_TELEGRAM:
        logging.info(
            "Telegram alerts disabled "
            "(TG_BOT_TOKEN or TG_CHAT_ID not configured)."
        )
        return

    try:
        import telegram

        bot = telegram.Bot(Config.TG_BOT_TOKEN)

        async with bot:
            await bot.send_message(
                text=message,
                chat_id=Config.TG_CHAT_ID,
            )

        logging.info("Telegram alert sent successfully.")

    except Exception as e:
        logging.warning("Failed to send Telegram alert: %s", e)


def get_stock_metadata_batch(symbols):
    """
    一次接收多個股票代號，取得每檔股票的：
    - Sector
    - Industry
    - 最近兩季 Diluted EPS 的季對季變化百分比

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

    records = []

    for symbol in symbols:
        record = {
            "symbol": symbol,
            "industry": "N/A",
            "sector": "N/A",
            "EPS_%": "N/A",
        }

        # yf.Tickers 的字典 key 通常與輸入 symbol 相同；
        # 額外嘗試大寫形式，以相容不同輸入格式。
        ticker = tickers.get(symbol) or tickers.get(symbol.upper())

        if ticker is None:
            logging.debug(
                "Could not find yfinance ticker object for %s.",
                symbol,
            )
            records.append(record)
            continue

        # 取得 sector 與 industry
        try:
            info = ticker.info or {}

            record["sector"] = info.get("sector") or "N/A"
            record["industry"] = info.get("industry") or "N/A"

        except Exception as e:
            logging.debug(
                "Could not fetch sector/industry for %s: %s",
                symbol,
                e,
            )

        # 取得最近兩季 Diluted EPS，計算季對季變化百分比
        try:
            income_stmt = ticker.quarterly_income_stmt

            # 相容部分 yfinance 版本或資料格式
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

                # 財報欄位通常是日期；由新到舊排序，確保取到最近兩季。
                try:
                    eps_series = eps_series.sort_index(ascending=False)
                except Exception:
                    # 若索引無法排序，保留 yfinance 回傳的原始順序。
                    pass

                if len(eps_series) >= 2:
                    eps_current = float(eps_series.iloc[0])
                    eps_previous = float(eps_series.iloc[1])

                    if eps_previous != 0:
                        record["EPS_%"] = round(
                            (
                                (eps_current - eps_previous)
                                / abs(eps_previous)
                            ) * 100,
                            2,
                        )

        except Exception as e:
            logging.debug(
                "EPS calculation error for %s: %s",
                symbol,
                e,
            )

        records.append(record)

    return records


def analyze_and_rank():
    """
    執行技術分析、全市場 RS 排名、取得股票 metadata，
    並輸出 Excel 報告。
    """
    logging.info(
        "Stage 4: Starting technical analysis and market-wide RS ranking..."
    )

    # Step 1: 載入合併後的價格資料（優先 Parquet，否則 CSV）
    data_file = None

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

    # Step 2: 建立價格與成交量矩陣，供向量化計算使用
    logging.info(
        "Pivoting price and volume tables for vectorized evaluation..."
    )

    close_wide = (
        df_all.pivot(index="Date", columns="Symbol", values="Close")
        .sort_index()
    )
    high_wide = (
        df_all.pivot(index="Date", columns="Symbol", values="High")
        .sort_index()
    )
    low_wide = (
        df_all.pivot(index="Date", columns="Symbol", values="Low")
        .sort_index()
    )
    vol_wide = (
        df_all.pivot(index="Date", columns="Symbol", values="Volume")
        .sort_index()
    )

    total_universe_count = len(close_wide.columns)

    logging.info(
        "Loaded %d stocks in market universe across %d dates.",
        total_universe_count,
        len(close_wide),
    )

    if len(close_wide) < 252:
        logging.error(
            "Insufficient historical data: %d dates found, "
            "minimum 252 required.",
            len(close_wide),
        )
        return False

    # Step 3: 計算 IBD CAN SLIM 相對強度（RS）
    logging.info(
        "Calculating True IBD CAN SLIM RS scores and percentiles "
        "across all stocks..."
    )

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
        (
            (p_now[valid_rs_mask] / p_3m[valid_rs_mask]) - 1
        ) * Config.RS_WEIGHT_3M
        + (
            (p_now[valid_rs_mask] / p_6m[valid_rs_mask]) - 1
        ) * Config.RS_WEIGHT_6M
        + (
            (p_now[valid_rs_mask] / p_9m[valid_rs_mask]) - 1
        ) * Config.RS_WEIGHT_9M
        + (
            (p_now[valid_rs_mask] / p_12m[valid_rs_mask]) - 1
        ) * Config.RS_WEIGHT_12M
    ) * 100

    # 對全市場股票計算百分位排名，範圍約為 1–100
    rs_rank = rs_score.rank(pct=True) * 100

    # Step 4: 計算 Minervini 趨勢模板與流動性條件
    logging.info(
        "Applying Minervini Trend Template and liquidity criteria "
        "vectorially..."
    )

    sma50 = close_wide.rolling(50).mean().iloc[-1]
    sma150 = close_wide.rolling(150).mean().iloc[-1]
    sma200 = close_wide.rolling(200).mean().iloc[-1]
    sma200_trend = (
        close_wide.rolling(200)
        .mean()
        .iloc[-Config.SMA200_TREND_DAYS]
    )

    high_52w = high_wide.iloc[-252:].max()
    low_52w = low_wide.iloc[-252:].min()
    avg_volume_20d = vol_wide.iloc[-20:].mean()
    avg_dollar_volume_20d = (
        close_wide.iloc[-20:] * vol_wide.iloc[-20:]
    ).mean()

    # 評估篩選條件
    cond_price = p_now > Config.MIN_PRICE
    cond_above_150_200 = (p_now > sma150) & (p_now > sma200)
    cond_150_above_200 = sma150 > sma200
    cond_200_trend = sma200 > sma200_trend
    cond_50_above_both = (sma50 > sma150) & (sma50 > sma200)
    cond_above_50 = p_now > sma50
    cond_above_low = (
        p_now >= low_52w * Config.MIN_52W_LOW_INCREASE_FACTOR
    )
    cond_near_high = (
        p_now >= high_52w * Config.MIN_52W_HIGH_DECREASE_FACTOR
    )
    cond_avg_volume = avg_volume_20d >= Config.MIN_AVG_VOLUME_20D
    cond_avg_dollar_volume = (
        avg_dollar_volume_20d >= Config.MIN_AVG_DOLLAR_VOLUME_20D
    )
    cond_rs = rs_rank >= Config.MIN_RS_RANK

    passed_mask = (
        valid_rs_mask
        & cond_price
        & cond_above_150_200
        & cond_150_above_200
        & cond_200_trend
        & cond_50_above_both
        & cond_above_50
        & cond_above_low
        & cond_near_high
        & cond_avg_volume
        & cond_avg_dollar_volume
        & cond_rs
    )

    passed_symbols = close_wide.columns[passed_mask].tolist()

    logging.info(
        "%d stocks passed all technical criteria and RS Rank >= %s.",
        len(passed_symbols),
        Config.MIN_RS_RANK,
    )

    if not passed_symbols:
        logging.warning(
            "No stocks passed the technical and RS screening criteria."
        )
        return False

    # Step 5: 建立候選股票 DataFrame
    candidates_df = pd.DataFrame({
        "symbol": passed_symbols,
        "price": p_now[passed_symbols].round(2).values,
        "rs_rank": rs_rank[passed_symbols].round(2).values,
        "rs_score": rs_score[passed_symbols].round(2).values,
        "high_52w": high_52w[passed_symbols].round(2).values,
        "low_52w": low_52w[passed_symbols].round(2).values,
        "avg_volume_20d": (
            avg_volume_20d[passed_symbols].round(0).values
        ),
        "avg_dollar_volume_20d": (
            avg_dollar_volume_20d[passed_symbols].round(0).values
        ),
    }).sort_values("rs_rank", ascending=False)

    # Step 6: 批次建立 ticker 集合並取得 metadata
    logging.info(
        "Fetching metadata for %d qualifying stocks...",
        len(candidates_df),
    )

    metadata_records = get_stock_metadata_batch(
        candidates_df["symbol"].tolist()
    )

    metadata_df = pd.DataFrame(metadata_records)

    final_df = pd.merge(
        candidates_df,
        metadata_df,
        on="symbol",
        how="left",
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
    ]

    final_df = (
        final_df[
            [column for column in cols_order if column in final_df.columns]
        ]
        .sort_values("rs_rank", ascending=False)
    )

    # Step 7: 輸出 Excel 報告與摘要工作表
    logging.info(
        "Saving %d screened stocks to %s...",
        len(final_df),
        Config.EXCEL_REPORT_FILE,
    )

    symbols_list = final_df["symbol"].tolist()

    finviz_url = (
        "https://finviz.com/screener.ashx?v=211"
        f"&t={','.join(symbols_list)}&o=tickersfilter&p=w"
    )

    summary_df = pd.DataFrame([
        {
            "Metric": "Execution Date",
            "Value": str(
                pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
            ),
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
            "Value": (
                f"${Config.MIN_AVG_DOLLAR_VOLUME_20D:,.0f}"
            ),
        },
        {
            "Metric": "Finviz Screener URL",
            "Value": finviz_url,
        },
    ])

    with pd.ExcelWriter(
        Config.EXCEL_REPORT_FILE,
        engine="openpyxl",
    ) as writer:
        final_df.to_excel(
            writer,
            index=False,
            sheet_name="Screening Results",
        )
        summary_df.to_excel(
            writer,
            index=False,
            sheet_name="Summary",
        )

    # Step 8: 傳送 Telegram 通知
    if Config.ENABLE_TELEGRAM:
        top_symbols = ", ".join(
            final_df["symbol"].head(10).tolist()
        )

        tg_message = (
            f"📈 Stock Screener Report "
            f"({pd.Timestamp.now().strftime('%Y-%m-%d')})\n"
            f"Passed: {len(final_df)} stocks "
            f"(RS Rank >= {Config.MIN_RS_RANK})\n"
            f"Top 10: {top_symbols}\n\n"
            f"Finviz: {finviz_url}"
        )

        asyncio.run(send_telegram_alert(tg_message))

    logging.info(
        "[SUCCESS] Stage 4 complete: %d stocks saved to %s",
        len(final_df),
        Config.EXCEL_REPORT_FILE,
    )
    logging.info("Finviz URL: %s", finviz_url)

    return True


if __name__ == "__main__":
    analyze_and_rank()
