# stage_03_download_price_data.py

import os
import sys
import time
import random
import logging
import threading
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


class SkipMissingPriceLogs(logging.Filter):
    """避免 yfinance 將缺少價格資料的錯誤顯示在 terminal。"""

    def filter(self, record):
        message = record.getMessage()

        # yf.download() 會先輸出「N Failed downloads:」摘要，
        # 再輸出各股票的錯誤。摘要無法區分錯誤種類，因此一併隱藏；
        # 其他種類的詳細錯誤仍會顯示。
        if "Failed download" in message:
            return False

        if "YFPricesMissingError" in message:
            return False

        return True


logging.getLogger("yfinance").addFilter(SkipMissingPriceLogs())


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


def download_multiple_stocks(symbols):
    """
    下載一個 batch 的股票資料。

    沒有價格資料的股票會跳過；一般下載例外則記錄後返回空結果。
    """
    data = None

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
                threads=False,
                auto_adjust=True,
            )

            if data is not None and not data.empty:
                break

            # yfinance 通常會自行處理 YFPricesMissingError，
            # 並對沒有價格資料的股票回傳空資料。
            # 若首次嘗試為空，重試一次以排除暫時性空回應，之後直接跳過。
            if attempt == 0 and Config.MAX_DOWNLOAD_ATTEMPTS > 1:
                time.sleep(1.0 + random.uniform(0.1, 0.5))
                continue

            return [None] * len(symbols)

        except Exception as e:
            if attempt < Config.MAX_DOWNLOAD_ATTEMPTS - 1:
                backoff = min(30.0, (2 ** attempt) + random.uniform(0.2, 1.0))
                logging.warning(
                    "Download failed for batch (attempt %d/%d): %s. Retrying in %.1fs...",
                    attempt + 1,
                    Config.MAX_DOWNLOAD_ATTEMPTS,
                    e,
                    backoff,
                )
                time.sleep(backoff)
                continue

            logging.warning(
                "Download failed for batch %s after %d attempts: %s",
                symbols,
                Config.MAX_DOWNLOAD_ATTEMPTS,
                e,
            )
            return [None] * len(symbols)

    if data is None or data.empty:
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
                    [
                        column
                        for column in columns
                        if column in symbol_data.columns
                    ]
                ]

                results.append(symbol_data)
            else:
                # 該股票沒有價格資料，跳過。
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
        logging.exception(
            "An error occurred while downloading or saving data."
        )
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
