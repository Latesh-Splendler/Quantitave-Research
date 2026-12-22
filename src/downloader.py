
import json
import time
from pathlib import Path

import pandas as pd
import websocket


# ==========================================
# CONFIGURATION
# ==========================================

WS_URL = (
    "wss://api.derivws.com/"
    "trading/v1/options/ws/public"
)

SYMBOL_NAME = "Volatility 75 Index"

DAYS_TO_DOWNLOAD = 30
TICKS_PER_REQUEST = 5000

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = RAW_DIR / "v75_ticks.csv"


# ==========================================
# DERIV DATA DOWNLOADER
# ==========================================

class DerivDownloader:

    def __init__(self):
        self.ws = None
        self.req_id = 0

    # --------------------------------------
    # CONNECT
    # --------------------------------------

    def connect(self):

        print("\nConnecting to Deriv...")

        self.ws = websocket.create_connection(
            WS_URL,
            timeout=30
        )

        print("Successfully connected to Deriv.")

    # --------------------------------------
    # SEND REQUEST
    # --------------------------------------

    def request(self, payload):

        self.req_id += 1

        request_id = self.req_id

        payload["req_id"] = request_id

        self.ws.send(json.dumps(payload))

        while True:

            raw_response = self.ws.recv()

            response = json.loads(raw_response)

            # Match response to request.
            if response.get("req_id") != request_id:
                continue

            # Handle API errors.
            if "error" in response:

                error = response["error"]

                raise RuntimeError(
                    f"Deriv API Error: "
                    f"{error.get('code')} - "
                    f"{error.get('message')}"
                )

            return response

    # --------------------------------------
    # IDENTIFY VOLATILITY 75
    # --------------------------------------

    def find_symbol(self):

        print("\nRetrieving available markets...")

        response = self.request({
            "active_symbols": "brief"
        })

        symbols = response.get(
            "active_symbols", []
        )

        if not symbols:

            raise RuntimeError(
                "Deriv returned no active symbols."
            )

        matches = []

        print("\nSearching for Volatility 75...\n")

        for item in symbols:

            name = item.get(
                "underlying_symbol_name",
                item.get("display_name", "")
            )

            code = item.get(
                "underlying_symbol",
                item.get("symbol", "")
            )

            if "volatility 75" in name.lower():

                matches.append({
                    "name": name,
                    "code": code
                })

                print(
                    f"Market: {name} | "
                    f"Symbol: {code}"
                )

        if not matches:

            raise RuntimeError(
                "Volatility 75 was not found. "
                "Check the available markets."
            )

        # Prefer the standard V75 index.
        standard = [
            item for item in matches
            if "(1s)" not in item["name"].lower()
        ]

        if len(standard) != 1:

            raise RuntimeError(
                "Could not uniquely identify standard "
                "Volatility 75. Check the markets listed "
                "above before selecting a symbol."
            )

        selected = standard[0]

        print("\nSelected market:")
        print(selected["name"])

        print("Symbol code:", selected["code"])

        return selected["code"]

    # --------------------------------------
    # DOWNLOAD HISTORICAL TICKS
    # --------------------------------------

    def download(self, symbol, days=30):

        print("\nStarting historical data download...")

        end_time = int(time.time())

        start_time = (
            end_time - days * 24 * 60 * 60
        )

        cursor = end_time

        all_batches = []

        page = 0

        previous_oldest = None

        total_ticks = 0

        while cursor > start_time:

            page += 1

            print(
                f"\nDownloading batch {page}..."
            )

            payload = {
                "ticks_history": symbol,
                "start": start_time,
                "end": str(cursor),
                "count": TICKS_PER_REQUEST,
                "style": "ticks"
            }

            response = self.request(payload)

            history = response.get(
                "history", {}
            )

            prices = history.get(
                "prices", []
            )

            times = history.get(
                "times", []
            )

            if not prices or not times:

                print("No additional historical ticks.")
                break

            if len(prices) != len(times):

                raise RuntimeError(
                    "Price and timestamp counts do not match."
                )

            batch = pd.DataFrame({
                "timestamp": times,
                "price": prices
            })

            # Preserve repeated quotes.
            all_batches.append(batch)

            batch_count = len(batch)

            total_ticks += batch_count

            oldest = int(min(times))

            newest = int(max(times))

            print(
                f"Ticks received: {batch_count:,}"
            )

            print(
                f"Oldest timestamp: {oldest}"
            )

            print(
                f"Newest timestamp: {newest}"
            )

            print(
                f"Total downloaded: {total_ticks:,}"
            )

            # Check pagination progress.
            if oldest <= start_time:

                print(
                    "\nReached requested starting date."
                )

                break

            if (
                previous_oldest is not None
                and oldest >= previous_oldest
            ):

                print(
                    "\nPagination made no backward progress."
                )

                break

            previous_oldest = oldest

            # Move the next request backwards.
            cursor = oldest - 1

            time.sleep(0.3)

        if not all_batches:

            raise RuntimeError(
                "No historical tick data was downloaded."
            )

        # Combine all batches.
        df = pd.concat(
            all_batches,
            ignore_index=True
        )

        # Convert timestamps.
        df["timestamp"] = pd.to_datetime(
            df["timestamp"],
            unit="s",
            utc=True
        )

        df["price"] = pd.to_numeric(
            df["price"],
            errors="coerce"
        )

        df = df.dropna(
            subset=["timestamp", "price"]
        )

        # Sort chronologically.
        # Do NOT remove repeated observations.
        df = df.sort_values(
            "timestamp"
        ).reset_index(drop=True)

        # Save CSV.
        df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        # ----------------------------------
        # DOWNLOAD SUMMARY
        # ----------------------------------

        print("\n" + "=" * 45)

        print("DOWNLOAD COMPLETE")

        print("=" * 45)

        print(
            f"Total observations: {len(df):,}"
        )

        print(
            f"First timestamp: {df['timestamp'].min()}"
        )

        print(
            f"Last timestamp: {df['timestamp'].max()}"
        )

        print(
            f"Minimum price: {df['price'].min()}"
        )

        print(
            f"Maximum price: {df['price'].max()}"
        )

        print(
            f"Output file: {OUTPUT_FILE}"
        )

        print("=" * 45)

        return df

    # --------------------------------------
    # CLOSE CONNECTION
    # --------------------------------------

    def close(self):

        if self.ws:

            self.ws.close()

            print("\nDeriv connection closed.")


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    downloader = DerivDownloader()

    try:

        downloader.connect()

        symbol = downloader.find_symbol()

        data = downloader.download(
            symbol,
            DAYS_TO_DOWNLOAD
        )

        print("\nFirst five observations:")

        print(data.head())

        print("\nDownloader finished successfully.")

    except KeyboardInterrupt:

        print("\nDownload interrupted by user.")

    except Exception as error:

        print("\nDOWNLOAD FAILED")

        print(error)

    finally:

        downloader.close()
