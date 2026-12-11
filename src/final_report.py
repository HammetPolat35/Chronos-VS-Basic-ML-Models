"""English quarterly plots and hourly error comparisons for all seven methods."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np
import pandas as pd

from .config import DATA_DIR, RESULTS_DIR, TARGET
from .data import testing_data
from .metrics import evaluate_groups

CHRONOS = ("chronos2_covariates", "chronos2_univariate", "chronos3")
MODELS = {
    "lightgbm": ("LightGBM", "#E0702E", "-"),
    "xgboost": ("XGBoost", "#3778B7", "-"),
    "chronos2_covariates": ("Chronos-2 (Covariates)", "#009879", "-"),
    "chronos2_univariate": ("Chronos-2 (Univariate)", "#B95786", "--"),
    "naive_24": ("Naive-24", "#808991", "--"),
    "historical_average": ("4-Year Historical Average", "#BE9B28", ":"),
    "chronos3": ("Chronos-3 (Covariates)", "#6C52B5", "-."),
}
HOLIDAYS = (
    ("is_ramadan", "Eid al-Fitr", "#C7E8DC", "#17664E"),
    ("is_kurban", "Eid al-Adha", "#F9DFBC", "#8F501B"),
)
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun",
          "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def english_date(x, pos=None):
    d = mdates.num2date(x)
    return f"{d.day:02d} {MONTHS[d.month - 1]}"


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "text.color": "#233141",
    "axes.labelcolor": "#344456",
    "xtick.color": "#536171",
    "ytick.color": "#536171",
    "axes.edgecolor": "#D2D9E0",
    "axes.linewidth": .8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "lines.antialiased": True,
})
GROUP_NAMES = {
    "overall": "Overall", "normal_hours": "Normal Hours",
    "fixed_only_holidays": "Fixed-date Public Holidays",
    "moving_holidays": "Moving Holidays", "ramazan": "Eid al-Fitr",
    "kurban": "Eid al-Adha", "arife": "Holiday Eves",
}


def read_predictions(path, expected, columns):
    df = pd.read_csv(path, parse_dates=["timestamp"])
    required = ["timestamp", *columns]
    if not set(required).issubset(df.columns):
        raise ValueError(f"{path}: missing columns {set(required) - set(df.columns)}")
    df = df[required].sort_values("timestamp").reset_index(drop=True)
    if not df.timestamp.equals(expected.timestamp.reset_index(drop=True)):
        raise ValueError(f"{path}: missing, extra or duplicate forecasts; expected {len(expected)} hours")
    if not np.isfinite(df[columns].to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite predictions")
    return df


def load_all(args):
    expected = testing_data(args.data_dir)
    boosting = [TARGET, "lightgbm", "xgboost", "naive_24", "historical_average"]
    first = read_predictions(args.boosting_predictions, expected, boosting)
    if not np.allclose(first[TARGET], expected[TARGET], rtol=0, atol=1e-6):
        raise ValueError("Actual consumption differs; rerun src.evaluate on current CSVs")
    data = expected[["timestamp", TARGET, "is_ramadan", "is_kurban",
                     "is_arife", "is_public_holiday"]].copy()
    for col in boosting[1:]:
        data[col] = first[col].to_numpy()
    for col in CHRONOS:
        other = read_predictions(args.chronos_dir / f"{col}.csv", expected, [col])
        data[col] = other[col].to_numpy()
    if args.chronos3_long_dir is not None:
        short_meta_path = args.chronos_dir / "chronos3.json"
        long_meta_path = args.chronos3_long_dir / "chronos3.json"
        short_meta = json.loads(short_meta_path.read_text())
        long_meta = json.loads(long_meta_path.read_text())
        digest = hashlib.sha256()
        for name in ("train.csv", "test.csv"):
            digest.update((args.data_dir / name).read_bytes())
        expected_hash = digest.hexdigest()
        for meta, length in ((short_meta, 8192), (long_meta, 32768)):
            if (meta.get("variant") != "chronos3"
                    or meta.get("context_length") != length
                    or meta.get("dataset_sha256") != expected_hash):
                raise ValueError("Chronos-3 metadata has wrong context or dataset; use matching runs")
        for name in ("model", "quantile", "covariates", "chronos_version"):
            if name not in short_meta or short_meta[name] != long_meta.get(name):
                raise ValueError(f"Chronos-3 settings differ: {name}")
        if short_meta.get("device") != long_meta.get("device"):
            print("WARNING: context experiments used different devices; record this in the report.")
        other = read_predictions(args.chronos3_long_dir / "chronos3.csv", expected, ["chronos3"])
        data["chronos3_32768"] = other.chronos3.to_numpy()
        MODELS["chronos3"] = ("Chronos-3 (8,192 h)", "#6C52B5", "-.")
        MODELS["chronos3_32768"] = ("Chronos-3 (32,768 h)", "#BD2053", "-")
    return data


def holiday_spans(frame, flag):
    """Group adjacent calendar days, independent of pandas datetime units."""
    dates = pd.DatetimeIndex(
        frame.loc[frame[flag].eq(1), "timestamp"].dt.normalize().unique()
    ).sort_values()
    if len(dates) == 0:
        return []
    groups = []
    left = previous = dates[0]
    for day in dates[1:]:
        if day - previous != pd.Timedelta(days=1):
            groups.append((left, previous + pd.Timedelta(days=1)))
            left = day
        previous = day
    groups.append((left, previous + pd.Timedelta(days=1)))
    return groups


def shade_holidays(ax, subset, start, end, annotate=False, include_eves=False):
    handles = []
    for flag, label, color, text_color in HOLIDAYS:
        spans = holiday_spans(subset, flag)
        for left, right in spans:
            left, right = max(left, start), min(right, end)
            ax.axvspan(left, right, color=color, alpha=.75, linewidth=0, zorder=0)
            if annotate:
                # Align labels inward when an Eid crosses a quarter boundary.
                center = left + (right - left) / 2
                margin = (end - start) * .085
                if center < start + margin:
                    center, align = start + pd.Timedelta(hours=6), "left"
                elif center > end - margin:
                    center, align = end - pd.Timedelta(hours=6), "right"
                else:
                    align = "center"
                ax.text(center, .975, label, transform=ax.get_xaxis_transform(),
                        ha=align, va="top", fontsize=9.5, weight="semibold",
                        color=text_color, zorder=8,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.88, pad=3))
        if spans:
            handles.append(Patch(facecolor=color, edgecolor="none", label=label))
    if include_eves:
        spans = holiday_spans(subset, "is_arife")
        for left, right in spans:
            ax.axvspan(max(left, start), min(right, end), color="#E6E9EE",
                       linewidth=0, alpha=.9, zorder=0)
        if spans:
            handles.append(Patch(facecolor="#E6E9EE", edgecolor="none", label="Holiday Eve"))
    return handles


def plot_series(ax, series, smooth=False, dense=False):
    # Smoothing is strictly visual PCHIP interpolation of existing daily means.
    # No new observations are used for metrics, and original points are retained.
    x = mdates.date2num(series.index.to_pydatetime())
    use_smooth = smooth and len(x) >= 2
    if use_smooth:
        from scipy.interpolate import PchipInterpolator
        xx = np.linspace(x[0], x[-1], (len(x) - 1) * 8 + 1)
    else:
        xx = x
    handles = {}
    for name, (label, color, style) in MODELS.items():
        vals = series[name].to_numpy(dtype=float) / 1000
        yy = PchipInterpolator(x, vals)(xx) if use_smooth else vals
        baseline = name in {"naive_24", "historical_average"}
        line, = ax.plot(xx, yy, label=label, color=color, linestyle=style,
                       linewidth=(1.0 if dense else 1.45) if baseline else (1.15 if dense else 1.65),
                       alpha=.68 if baseline else .90, zorder=1 if baseline else 3,
                       solid_capstyle="round", solid_joinstyle="round",
                       dash_capstyle="round", dash_joinstyle="round")
        handles[name] = line
    vals = series[TARGET].to_numpy(dtype=float) / 1000
    yy = PchipInterpolator(x, vals)(xx) if use_smooth else vals
    actual, = ax.plot(xx, yy, label="Actual Consumption", color="#17212B",
                     linewidth=2.25 if dense else 2.55, zorder=5,
                     solid_capstyle="round", solid_joinstyle="round")
    return [actual, *handles.values()]


def style_axes(ax, start, end, dense=False):
    ax.set_xlim(start, end)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E1E6EB", linewidth=.8)
    ax.grid(axis="x", color="#F0F2F4", linewidth=.6)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=8, labelsize=9.5)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=1) if dense else
                               mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(english_date)
    ax.margins(y=.12)


def quarter_plot(data, year, quarter, resolution, smooth=True):
    start = pd.Timestamp(year=year, month=3 * quarter - 2, day=1)
    end = start + pd.DateOffset(months=3)
    subset = data[(data.timestamp >= start) & (data.timestamp < end)]
    end = min(end, subset.timestamp.max() + pd.Timedelta(hours=1))
    series = subset.set_index("timestamp")[[TARGET, *MODELS]]
    smooth = smooth and resolution == "daily"
    if resolution == "daily":
        series = series.resample("D").mean()
    fig, ax = plt.subplots(figsize=(15, 6.4))
    fig.subplots_adjust(left=.075, right=.975, top=.81, bottom=.24)
    holiday_handles = shade_holidays(ax, subset, start, end, annotate=True)
    handles = plot_series(ax, series, smooth=smooth, dense=resolution == "hourly")
    style_axes(ax, start, end)
    ax.set_ylabel("Mean hourly consumption (GWh)" if resolution == "daily" else "Hourly consumption (GWh)")
    fig.text(.075, .94, f"Türkiye electricity consumption | {year} Q{quarter}",
             fontsize=20, weight="bold", va="top", color="#182A3B")
    last = end - pd.Timedelta(hours=1)
    date_range = f"{start.day:02d} {MONTHS[start.month-1]} – {last.day:02d} {MONTHS[last.month-1]} {year}"
    detail = "Daily means" if resolution == "daily" else "Hourly forecasts"
    if smooth:
        detail += " · Shape-preserving interpolation for display"
    fig.text(.075, .875, f"{date_range}   |   {detail}", fontsize=11.3, color="#536171")
    fig.legend(handles + holiday_handles, [h.get_label() for h in handles + holiday_handles],
               loc="lower center", bbox_to_anchor=(.52, .075), ncol=4,
               frameon=False, fontsize=10, handlelength=3.0, columnspacing=1.6,
               labelspacing=.8)
    fig.text(.075, .035, "All error metrics use the original hourly observations.",
             fontsize=9, color="#647383")
    return fig


def eid_windows(data):
    """Four hourly panels with an eve, the official Eid, and nearby days."""
    fig, axes = plt.subplots(2, 2, figsize=(15.6, 9.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.16, top=.84, wspace=.11, hspace=.38)
    legend = None
    patches = {}
    for row, year in enumerate((2025, 2026)):
        for col, (flag, label, _, _) in enumerate(HOLIDAYS):
            ax = axes[row, col]
            year_data = data[data.timestamp.dt.year.eq(year)]
            spans = holiday_spans(year_data, flag)
            if len(spans) != 1:
                raise ValueError(f"Expected exactly one {label} in {year}")
            first, last_exclusive = spans[0]
            start = first - pd.Timedelta(days=2)
            end = last_exclusive + pd.Timedelta(days=3)
            subset = data[(data.timestamp >= start) & (data.timestamp < end)]
            for h in shade_holidays(ax, subset, start, end, include_eves=True):
                patches[h.get_label()] = h
            lines = plot_series(ax, subset.set_index("timestamp")[[TARGET, *MODELS]], dense=True)
            if legend is None:
                legend = lines
            style_axes(ax, start, end, dense=True)
            ax.set_title(f"{label} {year}", loc="left", fontsize=13.5,
                         weight="bold", pad=10, color="#24364A")
            if col == 0:
                ax.set_ylabel("Hourly consumption (GWh)")
    fig.text(.075, .965, "Forecasts around Eid holidays", fontsize=22, weight="bold", va="top", color="#182A3B")
    fig.text(.075, .915, "2025–2026  |  Actual hourly consumption and day-ahead forecasts",
             fontsize=11.5, color="#536171")
    handles = legend + list(patches.values())
    fig.legend(handles, [h.get_label() for h in handles], loc="lower center",
               bbox_to_anchor=(.52, .045), ncol=4, frameon=False,
               fontsize=10, handlelength=2.8, columnspacing=1.5, labelspacing=.75)
    fig.text(.075, .018, "Shading: official holiday days and holiday eves. No administrative leave is assumed.",
             fontsize=9, color="#647383")
    return fig


def metrics_table(data, out):
    reports = [evaluate_groups(data, list(MODELS)).assign(period="2025–2026")]
    for year, subset in data.groupby(data.timestamp.dt.year):
        reports.append(evaluate_groups(subset, list(MODELS)).assign(period=str(year)))
    report = pd.concat(reports, ignore_index=True)
    report["model"] = report.model.map(lambda x: MODELS[x][0])
    report["group"] = report.group.map(GROUP_NAMES)
    report.to_csv(out / "error_comparison_all_groups.csv", index=False)
    if "chronos3_32768" in MODELS:
        labels = [MODELS[col][0] for col in ("chronos3", "chronos3_32768")]
        context_report = report[report.model.isin(labels)].copy()
        context_report.to_csv(out / "chronos3_context_comparison.csv", index=False)
        print("\nChronos-3 context comparison (MAPE %, same forecast timestamps):")
        pivot_context = context_report[context_report.period == "2025–2026"].pivot(
            index="group", columns="model", values="mape_percent"
        ).reindex(columns=labels)
        pivot_context["Change (percentage points)"] = pivot_context[labels[1]] - pivot_context[labels[0]]
        print(pivot_context.round(3).to_string())

    main = report[(report.period == "2025–2026") & (report.group == "Overall")].copy()
    pivot = report[report.period == "2025–2026"].pivot(index="model", columns="group", values="mape_percent")
    summary = main[["model", "mae", "rmse", "mape_percent", "wape_percent"]].copy()
    for group in ["Eid al-Fitr", "Eid al-Adha", "Holiday Eves"]:
        summary[group + " MAPE (%)"] = summary.model.map(pivot[group])
    summary = summary.sort_values("mae").rename(columns={
        "model": "Model", "mae": "MAE (MWh)", "rmse": "RMSE (MWh)",
        "mape_percent": "MAPE (%)", "wape_percent": "WAPE (%)",
    })
    summary.to_csv(out / "error_comparison.csv", index=False)
    display = summary.copy()
    for c in display.columns[1:]:
        display[c] = display[c].map(lambda v: f"{v:,.2f}")
    fig, ax = plt.subplots(figsize=(15, 5.3 if "chronos3_32768" in MODELS else 4.8), layout="constrained")
    ax.axis("off")
    ax.set_title("Forecast Error Comparison — 2025–2026\nHourly test observations",
                 loc="left", fontsize=15, fontweight="bold", pad=20)
    headers = ["Model", "MAE\n(MWh)", "RMSE\n(MWh)", "MAPE\n(%)", "WAPE\n(%)",
               "Eid al-Fitr\nMAPE (%)", "Eid al-Adha\nMAPE (%)", "Holiday Eves\nMAPE (%)"]
    table = ax.table(cellText=display.values.tolist(), colLabels=headers, cellLoc="right",
                     colWidths=[.25, .105, .105, .09, .09, .12, .12, .12],
                     bbox=[0, .08, 1, .83])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#dddddd")
        if r == 0:
            cell.set_facecolor("#213547")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f1f5f9" if r % 2 else "white")
            if c > 0 and np.isclose(summary.iloc[r-1, c], summary.iloc[:, c].min()):
                cell.set_facecolor("#d8ead9")
                cell.set_text_props(weight="bold")
        if c == 0:
            cell.set_text_props(ha="left")
    fig.savefig(out / "error_comparison.png", dpi=220, bbox_inches="tight", facecolor="white")
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--boosting-predictions", type=Path, default=RESULTS_DIR / "calendar" / "predictions.csv")
    p.add_argument("--chronos-dir", type=Path, default=RESULTS_DIR / "chronos")
    p.add_argument("--chronos3-long-dir", type=Path, default=None,
                   help="Optionally add 32,768-hour Chronos-3 forecasts to all comparisons.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--resolution", choices=["daily", "hourly"], default="daily")
    p.add_argument("--no-smooth", action="store_true", help="Use straight segments between daily means")
    args = p.parse_args()
    if args.output_dir is None:
        args.output_dir = RESULTS_DIR / ("final" if args.chronos3_long_dir is None
                                         else "final_context_comparison")
    data = load_all(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output_dir / "all_hourly_predictions.csv", index=False)
    with PdfPages(args.output_dir / f"quarterly_forecasts_{args.resolution}.pdf") as pdf:
        for year in (2025, 2026):
            for quarter in range(1, 5):
                fig = quarter_plot(data, year, quarter, args.resolution, smooth=not args.no_smooth)
                fig.savefig(args.output_dir / f"{year}_Q{quarter}_{args.resolution}.png", dpi=220,
                            bbox_inches="tight", facecolor="white")
                pdf.savefig(fig, bbox_inches="tight", facecolor="white")
                plt.close(fig)
        fig = eid_windows(data)
        fig.savefig(args.output_dir / "eid_windows.png", dpi=240, bbox_inches="tight", facecolor="white")
        pdf.savefig(fig, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        fig = metrics_table(data, args.output_dir)
        pdf.savefig(fig, bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved 8 quarterly plots, Eid windows, merged forecasts and error tables to {args.output_dir}")


if __name__ == "__main__":
    main()
