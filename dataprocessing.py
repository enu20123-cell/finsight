import numpy as np
import pandas as pd

import config


def _clip(value, low, high):
    return max(low, min(high, value))


def load_sba_data(filepath):
    df = pd.read_csv(filepath, low_memory=False, encoding="latin1")
    return df


def _parse_currency(series):
    return (
        series.astype(str)
        .str.replace(r"[\$,]", "", regex=True)
        .str.strip()
        .replace("", np.nan)
        .astype(float)
    )


def clean_sba_data(df):
    col = config.SBA_COLUMN_MAP
    df = df.copy()

    df = df.dropna(subset=[col["target"]])
    df = df[df[col["target"]].isin(["P I F", "PIF", "CHGOFF"])]
    df["default"] = (df[col["target"]].str.strip() == "CHGOFF").astype(int)

    for money_col in [col["loan_amount"], col["sba_appv"]]:
        if df[money_col].dtype == object:
            df[money_col] = _parse_currency(df[money_col])

    df[col["term"]] = pd.to_numeric(df[col["term"]], errors="coerce")
    df[col["no_emp"]] = pd.to_numeric(df[col["no_emp"]], errors="coerce")
    df[col["urban_rural"]] = pd.to_numeric(df[col["urban_rural"]], errors="coerce")

    required = [
        col["loan_amount"], col["term"], col["no_emp"],
        col["new_exist"], col["urban_rural"], col["sba_appv"],
    ]
    df = df.dropna(subset=required)
    df = df[df[col["loan_amount"]] > 0]
    df = df[df[col["term"]] > 0]

    return df.reset_index(drop=True)


def _seed_from_row(row_values):
    return int(abs(hash(tuple(row_values))) % (2 ** 32))


def engineer_loan_context_features(df):
    col = config.SBA_COLUMN_MAP
    out = pd.DataFrame(index=df.index)

    out["loan_amount"] = df[col["loan_amount"]]
    out["term"] = df[col["term"]]
    out["no_emp"] = df[col["no_emp"]]
    out["new_business"] = (df[col["new_exist"]] == 2).astype(int)
    out["urban_rural"] = df[col["urban_rural"]]
    out["sba_guarantee_ratio"] = (
        df[col["sba_appv"]] / df[col["loan_amount"]]
    ).clip(0, 1)

    return out


def engineer_financial_proxies_from_loan(df, loan_context):
    rng = np.random.default_rng(config.MOCK_SEED)
    n = len(df)

    guarantee_signal = loan_context["sba_guarantee_ratio"].to_numpy()
    term_signal = (loan_context["term"] / loan_context["term"].max()).to_numpy()
    size_signal = 1.0 / (1.0 + loan_context["no_emp"].to_numpy())

    noise = rng.normal(0, 0.12, size=(n, 6))

    liquidity_ratio = np.clip(0.4 + 1.6 * guarantee_signal + noise[:, 0], 0.0, 3.0)
    cash_reserve_days = np.clip(5 + 45 * term_signal + noise[:, 1] * 10, 0.0, 60.0)
    revenue_stability = np.clip(0.3 + 0.6 * (1 - size_signal) + noise[:, 2], 0.0, 1.0)
    seasonality_index = np.clip(0.5 - 0.3 * guarantee_signal + noise[:, 3], 0.0, 1.0)
    revenue_volatility = np.clip(0.7 - 0.5 * revenue_stability + noise[:, 4], 0.0, 1.5)
    growth_rate = np.clip(0.05 + 0.2 * guarantee_signal - 0.15 * seasonality_index + noise[:, 5], -0.5, 0.5)

    return pd.DataFrame({
        "liquidity_ratio": liquidity_ratio,
        "cash_reserve_days": cash_reserve_days,
        "revenue_stability": revenue_stability,
        "seasonality_index": seasonality_index,
        "revenue_volatility": revenue_volatility,
        "growth_rate": growth_rate,
    }, index=df.index)


def build_training_frame(df):
    loan_context = engineer_loan_context_features(df)
    financial = engineer_financial_proxies_from_loan(df, loan_context)
    features = pd.concat([loan_context, financial], axis=1)
    features["default"] = df["default"].to_numpy()
    return features.reset_index(drop=True)


def generate_mock_sba_dataset(n_samples=None):
    n_samples = n_samples or config.MOCK_N_TRAIN_SAMPLES
    rng = np.random.default_rng(config.MOCK_SEED)

    loan_amount = rng.lognormal(mean=10.5, sigma=0.7, size=n_samples)
    term = rng.integers(12, 240, size=n_samples).astype(float)
    no_emp = rng.integers(1, 60, size=n_samples).astype(float)
    new_business = rng.integers(0, 2, size=n_samples)
    urban_rural = rng.integers(0, 2, size=n_samples).astype(float)
    sba_guarantee_ratio = np.clip(rng.normal(0.6, 0.15, size=n_samples), 0.1, 0.95)

    guarantee_signal = sba_guarantee_ratio
    term_signal = term / term.max()
    size_signal = 1.0 / (1.0 + no_emp)

    noise = rng.normal(0, 0.12, size=(n_samples, 6))

    liquidity_ratio = np.clip(0.4 + 1.6 * guarantee_signal + noise[:, 0], 0.0, 3.0)
    cash_reserve_days = np.clip(5 + 45 * term_signal + noise[:, 1] * 10, 0.0, 60.0)
    revenue_stability = np.clip(0.3 + 0.6 * (1 - size_signal) + noise[:, 2], 0.0, 1.0)
    seasonality_index = np.clip(0.5 - 0.3 * guarantee_signal + noise[:, 3], 0.0, 1.0)
    revenue_volatility = np.clip(0.7 - 0.5 * revenue_stability + noise[:, 4], 0.0, 1.5)
    growth_rate = np.clip(0.05 + 0.2 * guarantee_signal - 0.15 * seasonality_index + noise[:, 5], -0.5, 0.5)

    risk_score = (
        -1.8 * liquidity_ratio / 3.0
        - 1.2 * cash_reserve_days / 60.0
        - 1.0 * revenue_stability
        + 1.3 * seasonality_index
        + 1.1 * revenue_volatility / 1.5
        - 0.9 * growth_rate
        - 0.4 * guarantee_signal
        + rng.normal(0, 0.5, size=n_samples)
    )
    default_prob = 1 / (1 + np.exp(-risk_score))
    default = (rng.random(n_samples) < default_prob).astype(int)

    df = pd.DataFrame({
        "loan_amount": loan_amount,
        "term": term,
        "no_emp": no_emp,
        "new_business": new_business,
        "urban_rural": urban_rural,
        "sba_guarantee_ratio": sba_guarantee_ratio,
        "liquidity_ratio": liquidity_ratio,
        "cash_reserve_days": cash_reserve_days,
        "revenue_stability": revenue_stability,
        "seasonality_index": seasonality_index,
        "revenue_volatility": revenue_volatility,
        "growth_rate": growth_rate,
        "default": default,
    })
    return df


def generate_mock_sales_data(n_days=None, business_profile="stable"):
    n_days = n_days or config.MOCK_DAYS
    rng = np.random.default_rng(config.MOCK_SEED + hash(business_profile) % 1000)

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n_days)
    day_of_week = dates.dayofweek.to_numpy()

    base_revenue = {"stable": 1400, "volatile": 1200, "declining": 1600, "growing": 900}.get(business_profile, 1400)
    trend = {"stable": 0.0, "volatile": 0.0, "declining": -6.0, "growing": 8.0}.get(business_profile, 0.0)
    noise_scale = {"stable": 90, "volatile": 320, "declining": 130, "growing": 140}.get(business_profile, 90)

    weekly_pattern = np.where(day_of_week >= 5, 1.35, 1.0)
    trend_component = base_revenue + trend * np.arange(n_days)
    noise = rng.normal(0, noise_scale, size=n_days)

    revenue = np.clip(trend_component * weekly_pattern + noise, 50, None)
    expenses = np.clip(revenue * rng.normal(0.65, 0.05, size=n_days), 50, None)

    cash_balance = np.zeros(n_days)
    cash_balance[0] = revenue[0] - expenses[0] + base_revenue * 10
    for i in range(1, n_days):
        cash_balance[i] = cash_balance[i - 1] + revenue[i] - expenses[i]

    return pd.DataFrame({
        "date": dates,
        "revenue": revenue.round(2),
        "expenses": expenses.round(2),
        "cash_balance": cash_balance.round(2),
    })


def load_sales_workbook(filepath):
    df = pd.read_excel(filepath)
    df.columns = [c.strip().lower() for c in df.columns]

    rename_map = {}
    for c in df.columns:
        if "дата" in c or "date" in c:
            rename_map[c] = "date"
        elif "выруч" in c or "revenue" in c or "sales" in c or "продаж" in c:
            rename_map[c] = "revenue"
        elif "расход" in c or "expense" in c or "cost" in c:
            rename_map[c] = "expenses"
        elif "остаток" in c or "balance" in c or "касс" in c:
            rename_map[c] = "cash_balance"

    df = df.rename(columns=rename_map)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    if "cash_balance" not in df.columns:
        if "expenses" not in df.columns:
            df["expenses"] = df["revenue"] * 0.65
        net = df["revenue"] - df["expenses"]
        df["cash_balance"] = net.cumsum() + df["revenue"].iloc[:7].mean() * 10

    return df[["date", "revenue", "expenses", "cash_balance"]]


def compute_business_features_from_sales(sales_df):
    revenue = sales_df["revenue"].to_numpy()
    expenses = sales_df["expenses"].to_numpy()
    cash_balance = sales_df["cash_balance"].to_numpy()
    dates = pd.to_datetime(sales_df["date"])

    avg_daily_expense = max(expenses.mean(), 1e-6)
    monthly_expense = avg_daily_expense * 30

    liquidity_ratio = _clip(cash_balance[-1] / max(monthly_expense, 1e-6), 0.0, 3.0)
    cash_reserve_days = _clip(cash_balance[-1] / avg_daily_expense, 0.0, 60.0)

    revenue_mean = max(revenue.mean(), 1e-6)
    revenue_std = revenue.std()
    coefficient_of_variation = revenue_std / revenue_mean

    revenue_stability = _clip(1 - coefficient_of_variation, 0.0, 1.0)
    revenue_volatility = _clip(coefficient_of_variation, 0.0, 1.5)

    weekday_avg = pd.Series(revenue, index=dates.dt.dayofweek).groupby(level=0).mean()
    seasonality_index = _clip(
        (weekday_avg.max() - weekday_avg.min()) / max(weekday_avg.mean(), 1e-6), 0.0, 1.0
    )

    half = len(revenue) // 2
    first_half_mean = max(revenue[:half].mean(), 1e-6)
    second_half_mean = revenue[half:].mean()
    growth_rate = _clip((second_half_mean - first_half_mean) / first_half_mean, -0.5, 0.5)

    return {
        "liquidity_ratio": round(float(liquidity_ratio), 4),
        "cash_reserve_days": round(float(cash_reserve_days), 2),
        "revenue_stability": round(float(revenue_stability), 4),
        "seasonality_index": round(float(seasonality_index), 4),
        "revenue_volatility": round(float(revenue_volatility), 4),
        "growth_rate": round(float(growth_rate), 4),
    }


def benford_leading_digit_distribution(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    values = np.abs(values)
    values = values[values >= 1]

    if len(values) == 0:
        return None

    leading_digits = (values / 10 ** np.floor(np.log10(values))).astype(int)
    leading_digits = leading_digits[(leading_digits >= 1) & (leading_digits <= 9)]

    counts = pd.Series(leading_digits).value_counts(normalize=True).sort_index()
    observed = {d: float(counts.get(d, 0.0)) for d in range(1, 10)}
    return observed, len(leading_digits)


def benford_anomaly_indicator(values):
    result = benford_leading_digit_distribution(values)
    if result is None:
        return {
            "status": "insufficient_data",
            "n_observations": 0,
            "mad": None,
            "conformity": None,
            "observed": None,
            "expected": config.BENFORD_EXPECTED,
        }

    observed, n = result
    expected = config.BENFORD_EXPECTED

    abs_diffs = [abs(observed[d] - expected[d]) for d in range(1, 10)]
    mad = float(np.mean(abs_diffs))

    thresholds = config.BENFORD_MAD_THRESHOLDS
    if n < 50:
        conformity = "недостаточно данных для надёжного вывода"
    elif mad <= thresholds["close_conformity"]:
        conformity = "близкое соответствие закону Бенфорда"
    elif mad <= thresholds["acceptable_conformity"]:
        conformity = "приемлемое соответствие"
    elif mad <= thresholds["marginal_conformity"]:
        conformity = "пограничное соответствие, рекомендуется проверка"
    else:
        conformity = "существенное отклонение от закона Бенфорда"

    return {
        "status": "ok",
        "n_observations": int(n),
        "mad": round(mad, 5),
        "conformity": conformity,
        "observed": {int(k): round(v, 4) for k, v in observed.items()},
        "expected": expected,
    }