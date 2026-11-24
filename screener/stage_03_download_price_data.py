# stage_03_download_price_data.py

import os
import sys
import time
import random
import logging
import threading
import traceback
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm
import yfinance as yf


CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from config import Config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)

_download_start_lock = threading.Lock()
_last_download_start = 0.0

PRICE_DATA_SCHEMA = pa.schema([
    ("Symbol", pa.string()),
    ("Date", pa.timestamp("ms")),
    ("Open", pa.float64()),
    ("High", pa.float64()),
    ("Low", pa.float64()),
    ("Close", pa.float64()),
    ("Volume", pa.float64()),
])


class YFPricesMissingFilter(logging.Filter):
    """只隱藏 yfinance 的「可能已下市／找不到價格資料」訊息。"""

    def filter(self, record):
        message = record.getMessage()

        if record.exc_info:
            message += "".join(traceback.format_exception(*record.exc_info))

        message_lower = message.lower()

        is_missing_price_message = (
            "possibly delisted" in message_lower
            or "no price data found" in message_lower
            or "no data found" in message_lower
            or "symbol may be delisted" in message_lower
        )

        return not is_missing_price_message


def install_yfinance_log_filter():
    """
    安裝 yfinance 價格資料缺失訊息的 logging filter。
    在啟動下載執行緒前呼叫一次。
    """
    log_filter = YFPricesMissingFilter()

    # 加到 yfinance logger 及其現有子 logger
    logger_items = list(logging.root.manager.loggerDict.items())

    for name, logger_obj in logger_items:
        if (
            name == "yfinance"
            or name.startswith("yfinance.")
        ):
            if isinstance(logger_obj, logging.Logger):
                logger_obj.addFilter(log_filter)

                for handler in logger_obj.handlers:
                    handler.addFilter(log_filter)

    # 加到 root handlers，過濾往上傳遞的 yfinance 訊息
    for handler in logging.root.handlers:
        handler.addFilter(log_filter)

    # root 尚未設定一般 handler 時使用的 fallback handler
    if logging.lastResort is not None:
        logging.lastResort.addFilter(log_filter)


def wait_for_download_slot():
    """在所有下載執行緒間共用，限制 batch 的啟動頻率。"""
    global _last_download_start

    with _download_start_lock:
        now = time.monotonic()
        wait_seconds = Config.BATCH_BUFFER - (
            now - _last_download_start
        )

        if wait_seconds > 0:
            time.sleep(wait_seconds)

        _last_download_start = time.monotonic()


def is_rate_limit_error(error_message):
    """判斷錯誤訊息是否與 Yahoo Finance 限流有關。"""
    message = error_message.lower()

    return (
        "yfratelimiterror" in message
        or "too many requests" in message
        or "rate limited" in message
        or "rate limit" in message
    )


def download_multiple_stocks(symbols):
    """
    下載一個 batch 的股票資料。

    限流例外或空結果會重試；一般例外則記錄後返回空結果。
    """
    data = None
    last_error_message = ""

    for attempt in range(Config.MAX_DOWNLOAD_ATTEMPTS):
        wait_for_download_slot()

        try:
            # 外層已使用有限數量的 ThreadPoolExecutor 執行緒，
            # 因此關閉 yfinance 內部執行緒，避免巢狀並行增加請求量。
            data = yf.download(
                tickers=symbols,
                period=Config.PRICE_DATA_PERIOD,
                group_by="ticker",
                progress=False,
                threads=False
            )

            if data is not None and not data.empty:
                break

            # yfinance 有時會將限流狀況記錄成 logging，
            # 而不是直接拋出例外，這時可能回傳空 DataFrame。
            last_error_message = "yf.download returned empty data"

        except Exception as e:
            last_error_message = str(e)

            if not is_rate_limit_error(last_error_message):
                logging.warning(
                    "Download failed for batch %s: %s",
                    symbols,
                    last_error_message,
                )
                return [None] * len(symbols)

        # 還有重試機會時，使用指數退避加隨機延遲
        if attempt < Config.MAX_DOWNLOAD_ATTEMPTS - 1:
            delay = min(10 * (2 ** attempt), 120) + random.uniform(1, 8)

            logging.warning(
                "Download attempt %d/%d failed for batch %s. "
                "Retrying in %.1f seconds. Reason: %s",
                attempt + 1,
                Config.MAX_DOWNLOAD_ATTEMPTS,
                symbols,
                delay,
                last_error_message,
            )

            time.sleep(delay)

    if data is None or data.empty:
        logging.warning(
            "No data returned for batch %s after %d attempts. Last reason: %s",
            symbols,
            Config.MAX_DOWNLOAD_ATTEMPTS,
            last_error_message,
        )
        return [None] * len(symbols)

    results = []
    is_multi_index = isinstance(data.columns, pd.MultiIndex)

    for symbol in symbols:
        try:
            if is_multi_index:
                column_symbols_level_0 = data.columns.get_level_values(0)
                column_symbols_level_1 = data.columns.get_level_values(1)

                if symbol in column_symbols_level_0:
                    symbol_data = (
                        data[symbol]
                        .dropna(how="all")
                        .reset_index()
                    )
                elif symbol in column_symbols_level_1:
                    # 相容 yfinance 不同版本的 MultiIndex 欄位順序
                    symbol_data = (
                        data.xs(symbol, axis=1, level=1)
                        .dropna(how="all")
                        .reset_index()
                    )
                else:
                    results.append(None)
                    continue
            else:
                # 單一 ticker 時，結果通常是一般欄位而非 MultiIndex
                symbol_data = (
                    data.dropna(how="all")
                    .reset_index()
                )

            if not symbol_data.empty and "Close" in symbol_data.columns:
                symbol_data["Symbol"] = symbol

                columns = [
                    "Symbol",
                    "Date",
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Volume",
                ]

                symbol_data = symbol_data[
                    [column for column in columns if column in symbol_data.columns]
                ]

                results.append(symbol_data)
            else:
                results.append(None)

        except Exception as e:
            logging.debug("Could not process %s: %s", symbol, e)
            results.append(None)

    return results


def download_price_data():
    print(f"Download threads: {Config.WORKERS}")
    print(f"Batch size: {Config.BATCH_SIZE}")
    print(f"[{datetime.now()}] Stage 3: Downloading to consolidated file...")

    if not os.path.exists(Config.FILTERED_SYMBOLS_FILE):
        print("Run stage 2 first.")
        return False

    target_file = (
        Config.CONSOLIDATED_PRICE_DATA_PARQUET
        if Config.USE_PARQUET
        else Config.CONSOLIDATED_PRICE_DATA_FILE
    )

    if os.path.exists(target_file) and not Config.FORCE_REFRESH_PRICE_DATA:
        print(
            f"Consolidated file exists at {target_file}. "
            "Set FORCE_REFRESH_PRICE_DATA=True to re-download."
        )
        return True

    df = pd.read_csv(Config.FILTERED_SYMBOLS_FILE)

    if "symbol" not in df.columns:
        logging.error(
            "The filtered symbols file does not contain a 'symbol' column."
        )
        return False

    symbols = df["symbol"].dropna().astype(str).unique().tolist()

    if not symbols:
        logging.error("No symbols found in the filtered symbols file.")
        return False

    if Config.BATCH_SIZE <= 0:
        logging.error("Config.BATCH_SIZE must be greater than zero.")
        return False

    symbol_batches = [
        symbols[i:i + Config.BATCH_SIZE]
        for i in range(0, len(symbols), Config.BATCH_SIZE)
    ]

    total_records_saved = 0
    parquet_writer = None
    is_first_csv_batch = True

    # 在啟動執行緒前安裝 logging filter
    install_yfinance_log_filter()

    try:
        max_workers = max(
            1,
            min(Config.WORKERS, len(symbol_batches)),
        )

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            batch_results = executor.map(
                download_multiple_stocks,
                symbol_batches,
            )

            for batch_result in tqdm(
                batch_results,
                total=len(symbol_batches),
                desc="Downloading",
            ):
                successful_downloads = [
                    result
                    for result in batch_result
                    if result is not None and not result.empty
                ]

                if not successful_downloads:
                    continue

                batch_df = pd.concat(
                    successful_downloads,
                    ignore_index=True,
                )

                batch_df["Date"] = pd.to_datetime(
                    batch_df["Date"]
                ).dt.tz_localize(None)

                numeric_columns = [
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Volume",
                ]

                for column in numeric_columns:
                    if column in batch_df.columns:
                        batch_df[column] = pd.to_numeric(
                            batch_df[column],
                            errors="coerce",
                        ).astype("float64")

                batch_df["Symbol"] = batch_df["Symbol"].astype(str)

                batch_df = batch_df[
                    [
                        "Symbol",
                        "Date",
                        "Open",
                        "High",
                        "Low",
                        "Close",
                        "Volume",
                    ]
                ]

                if Config.USE_PARQUET:
                    parquet_path = Config.CONSOLIDATED_PRICE_DATA_PARQUET
                    parquet_directory = os.path.dirname(parquet_path) or "."
                    os.makedirs(parquet_directory, exist_ok=True)

                    table = pa.Table.from_pandas(
                        batch_df,
                        schema=PRICE_DATA_SCHEMA,
                        preserve_index=False,
                    )

                    if parquet_writer is None:
                        parquet_writer = pq.ParquetWriter(
                            parquet_path,
                            PRICE_DATA_SCHEMA,
                            compression="snappy",
                        )

                    parquet_writer.write_table(table)

                else:
                    csv_path = Config.CONSOLIDATED_PRICE_DATA_FILE
                    csv_directory = os.path.dirname(csv_path) or "."
                    os.makedirs(csv_directory, exist_ok=True)

                    if is_first_csv_batch:
                        batch_df.to_csv(
                            csv_path,
                            index=False,
                            mode="w",
                        )
                        is_first_csv_batch = False
                    else:
                        batch_df.to_csv(
                            csv_path,
                            index=False,
                            mode="a",
                            header=False,
                        )

                total_records_saved += len(batch_df)

    except Exception:
        logging.exception("An error occurred while downloading or saving data.")
        return False

    finally:
        if parquet_writer is not None:
            parquet_writer.close()

    if total_records_saved == 0:
        print("No data was successfully downloaded.")

        if os.path.exists(target_file):
            os.remove(target_file)

        return False

    print(f"Saved {total_records_saved:,} records to {target_file}")
    return True


if __name__ == "__main__":
    download_price_data()
