import argparse
import os
from datetime import datetime, timedelta, timezone

import dukascopy_python
import pandas as pd

INTERVAL_MAP = {
    "4h": dukascopy_python.INTERVAL_HOUR_4,
    "15min": dukascopy_python.INTERVAL_MIN_15,
    "5min": dukascopy_python.INTERVAL_MIN_5,
}


def download_dukascopy(symbol: str, interval_name: str, years: float) -> pd.DataFrame:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=int(years * 365))

    df = dukascopy_python.fetch(
        symbol,
        INTERVAL_MAP[interval_name],
        dukascopy_python.OFFER_SIDE_BID,
        start,
        end,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.reset_index()
    dt_col = df.columns[0]
    df["datetime"] = pd.to_datetime(df[dt_col]).dt.tz_localize(None)
    return df[["datetime", "open", "high", "low", "close"]].sort_values("datetime").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Descargar datos históricos gratuitos desde Dukascopy")
    parser.add_argument("--years", type=float, default=2.0, help="Años de historia a descargar (ej. 2, 3, 5)")
    parser.add_argument("--symbols", nargs="+", default=["XAU/USD", "EUR/USD"], help="Lista de pares")
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    for sym in args.symbols:
        sym_safe = sym.replace("/", "_")
        for interval in ["4h", "15min", "5min"]:
            print(f"Descargando {sym} ({interval}) - {args.years} año(s) desde Dukascopy...")
            df = download_dukascopy(sym, interval, args.years)
            if not df.empty:
                out_path = os.path.join("data", f"{sym_safe}_{interval}.csv")
                df.to_csv(out_path, index=False)
                print(f"  -> Guardado en {out_path} ({len(df)} velas)")
            else:
                print(f"  -> Sin datos para {sym} {interval}")


if __name__ == "__main__":
    main()
