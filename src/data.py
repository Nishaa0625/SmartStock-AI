"""Data loading and calendar features.

Only features that are knowable IN ADVANCE are built here (holiday calendar,
seasonality). Temperature, fuel price, CPI and unemployment are deliberately
excluded from the forecasting models: they are not known for future weeks, so a
model relying on them could not be used in a real forecast.
"""
import numpy as np
import pandas as pd

HOLIDAY_COLS = ["super_bowl", "labor_day", "thanksgiving", "xmas_eve_week", "new_year_week"]
FOURIER_COLS = [f"{f}{k}" for k in (1, 2, 3) for f in ("sin", "cos")]


def load_sales(path: str = "data/walmart_sales.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"], format="%d-%m-%Y")
    return df.sort_values(["Store", "Date"]).reset_index(drop=True)


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    """Add holiday-type and seasonality features derived from the date.

    The dataset's single Holiday_Flag is misleading: the flagged 'Christmas' week
    (week ending Dec 30/31) sells BELOW average, while the real pre-Christmas surge
    is in the unflagged week before. We split the flag by type and add our own
    `xmas_eve_week` indicator (week ending 0-6 days before Dec 25).
    """
    df = df.copy()
    d, month = df["Date"], df["Date"].dt.month
    hol = df["Holiday_Flag"].astype(int) == 1

    df["super_bowl"] = (hol & (month == 2)).astype(int)
    df["labor_day"] = (hol & (month == 9)).astype(int)
    df["thanksgiving"] = (hol & (month == 11)).astype(int)
    df["new_year_week"] = (hol & (month == 12)).astype(int)

    xmas = pd.to_datetime(d.dt.year.astype(str) + "-12-25")
    days_to_xmas = (xmas - d).dt.days
    df["xmas_eve_week"] = ((days_to_xmas >= 0) & (days_to_xmas <= 6)).astype(int)

    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["month"] = month
    doy = d.dt.dayofyear
    for k in (1, 2, 3):
        df[f"sin{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        df[f"cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    return df


def event_label(df: pd.DataFrame) -> pd.Series:
    """Single label per week, used for error analysis."""
    lab = pd.Series("regular", index=df.index)
    for c, name in [("super_bowl", "Super Bowl"), ("labor_day", "Labor Day"),
                    ("thanksgiving", "Thanksgiving"), ("xmas_eve_week", "Pre-Christmas"),
                    ("new_year_week", "Post-Christmas")]:
        lab[df[c] == 1] = name
    return lab
