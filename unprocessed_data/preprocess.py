import argparse
import csv
import re
from pathlib import Path
import pandas as pd

# First days of religious holidays (Diyanet calendar).
FEASTS = {
    2021: ("2021-05-13", "2021-07-20"),
    2022: ("2022-05-02", "2022-07-09"),
    2023: ("2023-04-21", "2023-06-28"),
    2024: ("2024-04-10", "2024-06-16"),
    2025: ("2025-03-30", "2025-06-06"),
    2026: ("2026-03-20", "2026-05-27"),
}
FIXED = {"01-01", "04-23", "05-01", "05-19", "07-15", "08-30", "10-29"}

# Turkish EPİAŞ display format, e.g. 34.416,38 or 34416,38.
TR_NUMBER = re.compile(r"(?:[0-9]{1,3}(?:\.[0-9]{3})+|[0-9]+),[0-9]{2}")
# Also accept an unambiguous plain decimal with exactly two decimal places.
PLAIN_NUMBER = re.compile(r"[0-9]+\.[0-9]{2}")
# Broad sanity limits for this national hourly demand series (not universal).
MIN_MWH, MAX_MWH = 10_000, 100_000


def parse_consumption(value, path, line):
    value = value.strip()
    if TR_NUMBER.fullmatch(value):
        number = float(value.replace(".", "").replace(",", "."))
    elif PLAIN_NUMBER.fullmatch(value):
        number = float(value)
    else:
        raise ValueError(f"{path}:{line}: invalid or ambiguous consumption {value!r}")
    if not MIN_MWH <= number <= MAX_MWH:
        raise ValueError(
            f"{path}:{line}: implausible consumption {number:,.2f} MWh "
            f"from {value!r}; check raw CSV and decimal separators"
        )
    return number


def read_raw(path):
    records = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        header_line = f.readline().lstrip("\ufeff")
        if not header_line.strip():
            raise ValueError(f"{path}: empty CSV")
        delimiter = ";" if ";" in header_line else ","
        header = [x.strip() for x in next(csv.reader([header_line], delimiter=delimiter))]
        expected = ["Tarih", "Saat", "Tüketim Miktarı(MWh)"]
        if header != expected and not (delimiter == "," and header == expected + [""]):
            raise ValueError(f"{path}: unexpected header {header!r}")

        reader = csv.reader(f, delimiter=delimiter, strict=True)
        for line, row in enumerate(reader, start=2):
            if not row or not any(x.strip() for x in row):
                raise ValueError(f"{path}:{line}: blank row")
            if len(row) == 3:
                date, hour, value = row
            elif delimiter == "," and len(row) == 4:
                # Unquoted Turkish decimal comma is split into two CSV fields.
                date, hour, integer, fraction = row
                value = integer.strip() + "," + fraction.strip()
                if not TR_NUMBER.fullmatch(value):
                    raise ValueError(f"{path}:{line}: malformed decimal fields {row!r}")
            else:
                raise ValueError(f"{path}:{line}: unexpected fields {row!r}")
            records.append((date.strip(), hour.strip(), parse_consumption(value, path, line)))

    if not records:
        raise ValueError(f"{path}: no observations")
    return pd.DataFrame(records, columns=["date", "time", "consumption_mwh"])


def preprocess(path):
    path = Path(path)
    df = read_raw(path)
    df["timestamp"] = pd.to_datetime(df.date + " " + df.time, format="%d.%m.%Y %H:%M")
    df = df.sort_values("timestamp").reset_index(drop=True)
    t = df.timestamp
    day = t.dt.normalize()
    year = int(path.stem)
    if not t.dt.year.eq(year).all():
        raise ValueError(f"{path}: timestamps do not match file year")
    if t.iloc[0] != pd.Timestamp(f"{year}-01-01"):
        raise ValueError(f"{path}: year must start at January 1, 00:00")
    if t.duplicated().any():
        raise ValueError(f"{path}: duplicate timestamps")
    if not t.diff().dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError(f"{path}: missing or irregular hourly timestamps")
    if year < 2026 and t.iloc[-1] != pd.Timestamp(f"{year}-12-31 23:00"):
        raise ValueError(f"{path}: incomplete historical year")
    if df.consumption_mwh.isna().any():
        raise ValueError(f"{path}: missing consumption")
    ramadan, kurban = map(pd.Timestamp, FEASTS[int(t.dt.year.iloc[0])])
    df["hour"] = t.dt.hour
    df["is_weekend"] = (t.dt.dayofweek >= 5).astype(int)
    df["is_ramadan"] = ((day >= ramadan) & (day < ramadan + pd.Timedelta(days=3))).astype(int)
    df["is_kurban"] = ((day >= kurban) & (day < kurban + pd.Timedelta(days=4))).astype(int)
    df["is_arife"] = day.isin([ramadan - pd.Timedelta(days=1), kurban - pd.Timedelta(days=1)]).astype(int)
    df["is_public_holiday"] = (
        t.dt.strftime("%m-%d").isin(FIXED)
        | df.is_ramadan.eq(1) | df.is_kurban.eq(1)
        | (df.is_arife.eq(1) & df.hour.ge(13))
        | (t.dt.strftime("%m-%d").eq("10-28") & df.hour.ge(13))
    ).astype(int)
    return df[["timestamp", "consumption_mwh", "hour", "is_weekend", "is_public_holiday", "is_ramadan", "is_kurban", "is_arife"]]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, default=Path("../src"),
                        help="Directory for train.csv and test.csv (default: ../src)")
    args = parser.parse_args()
    # Validate every raw file before writing either output.
    data = {}
    for year in FEASTS:
        path = args.input / f"{year}.csv"
        df = preprocess(path)
        data[year] = df
        values = df.consumption_mwh
        print(f"{year}: {len(df)} rows | min={values.min():,.2f} | "
              f"max={values.max():,.2f} | mean={values.mean():,.2f} MWh")
    args.output.mkdir(parents=True, exist_ok=True)
    train = pd.concat([data[y] for y in range(2021, 2025)], ignore_index=True)
    test = pd.concat([data[y] for y in range(2025, 2027)], ignore_index=True)
    # Keep all original observations, including the potentially incomplete last hour.
    train.to_csv(args.output / "../src/train.csv", index=False)
    test.to_csv(args.output / "../src/test.csv", index=False)
    print(f"Output directory: {args.output.resolve()}")
    for name, df in [("train", train), ("test", test)]:
        print(name, len(df), df[["is_ramadan", "is_kurban", "is_arife"]].sum().to_dict())

if __name__ == "__main__":
    main()
