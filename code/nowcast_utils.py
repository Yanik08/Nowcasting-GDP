"""Functions used in the notebooks."""
import copy
import re
import warnings
from pathlib import Path

import holidays
import numpy as np
import pandas as pd
import statsmodels.api as sm
from joblib import Parallel, delayed
from scipy import stats
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, lasso_path
from sklearn.model_selection import TimeSeriesSplit
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent  # main folder of the project
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"

TRAIN_END = "2021-12-31"  # last training day, before the energy crisis
VALIDATION_YEARS = [2019, 2021]  # without 2020 (lockdown)

# 21 December to 6 January, one dummy per day
CHRISTMAS_DAYS = [f"12-{d}" for d in range(21, 32)] + [f"01-{d:02d}" for d in range(1, 7)]

# Timing of the nowcasts
NOWCAST_DAY = 15  # day of the month
WEA_LAG_DAYS = 21  # publication delay, a bit longer than observed (15 to 17 days)

# Models for the signals
FIRST_SIGNAL_TRAIN_YEAR = 2015
NETWORK_CONFIG = {"hidden": (64, 32, 16), "activation": "relu", "solver": "adam",
                  "alpha": 0.01}  # chosen in notebook 04
NETWORK_SEEDS = range(10)

# Evaluation
FIRST_NOWCAST = "2016-01-01"
COVID_YEARS = [2020, 2021]
SAVING_PERIOD = ("2022-07-01", "2023-01-01")  # 2022Q3 to 2023Q1


def load_daily_data():
    """Daily consumption, weather, solar capacity and holidays."""
    electricity = pd.read_csv(PROCESSED_DIR / "electricity_daily.csv", parse_dates=["date"])
    weather = pd.read_csv(PROCESSED_DIR / "weather_daily.csv", parse_dates=["date"])
    solar = pd.read_csv(PROCESSED_DIR / "solar_capacity_daily.csv", parse_dates=["date"])

    # Mean over the stations with data (Lugano has no sunshine data for part of 2019)
    weather_avg = weather.groupby("date", as_index=False).agg(
        temp=("temp_mean_c", "mean"), sunshine_h=("sunshine_min", lambda s: s.mean() / 60))

    df = electricity.merge(weather_avg, on="date", how="left").merge(solar, on="date", how="left")
    # The register ends a few weeks earlier, so the last value is kept
    df["pv_capacity_gw"] = df["pv_capacity_mw"].ffill() / 1000

    # Scale days with a clock change to 96 quarter-hours
    df["log_consumption"] = np.log(df["consumption_kwh"] * 96 / df["n_quarter_hours"])

    df = _add_calendar(df)
    return df


def _add_calendar(df):
    """Share of cantons with a holiday, and bridge days."""
    cantons = [c for c in holidays.CH.subdivisions if len(c) == 2]  # without "Stadt Zurich"
    years = range(df["date"].dt.year.min(), df["date"].dt.year.max() + 1)
    n_cantons = pd.Series(0, index=df["date"].dt.date)
    for canton in cantons:
        for day in holidays.CH(subdiv=canton, years=years):
            if day in n_cantons.index:
                n_cantons[day] += 1

    # Christmas days already have their own dummies
    in_christmas = df["date"].dt.strftime("%m-%d").isin(CHRISTMAS_DAYS)
    df["holiday_share"] = n_cantons.values / len(cantons) * ~in_christmas

    # Working day between a holiday and the weekend
    weekday = df["date"].dt.day_of_week  # 0 = Monday
    holiday = df["holiday_share"] >= 0.5
    bridge = (((weekday == 4) & holiday.shift(1, fill_value=False))
              | ((weekday == 0) & holiday.shift(-1, fill_value=False)))
    df["bridge"] = (bridge & ~holiday & ~in_christmas).astype(float)
    return df


def build_features(df, t_heat, t_cool):
    """Weather and calendar features for the given degree-day thresholds."""
    X = pd.get_dummies(df["date"].dt.day_of_week, prefix="weekday", drop_first=True).astype(float)
    month_day = df["date"].dt.strftime("%m-%d")
    for d in CHRISTMAS_DAYS:
        X[f"christmas_{d}"] = (month_day == d).astype(float)
    # Seasonal cycle
    day_of_year = df["date"].dt.day_of_year / 365.25
    for k in (1, 2):
        X[f"sin_{k}"] = np.sin(2 * np.pi * k * day_of_year)
        X[f"cos_{k}"] = np.cos(2 * np.pi * k * day_of_year)
    X["holiday_share"] = df["holiday_share"]
    X["bridge"] = df["bridge"]
    # Holidays have a smaller effect on weekends
    weekend = (df["date"].dt.day_of_week >= 5).astype(float)
    X["holiday_x_weekend"] = df["holiday_share"] * weekend
    X["christmas_x_weekend"] = month_day.isin(CHRISTMAS_DAYS).astype(float) * weekend
    X["hdd"] = (t_heat - df["temp"]).clip(lower=0)
    X["hdd_lag1"] = X["hdd"].shift(1)  # buildings cool down slowly
    X["cdd"] = (df["temp"] - t_cool).clip(lower=0)
    X["sunshine_h"] = df["sunshine_h"]
    # Sunshine matters more when there are more panels
    X["sunshine_x_pv"] = df["sunshine_h"] * df["pv_capacity_gw"]
    X["trend"] = (df["date"] - pd.Timestamp("2010-01-01")).dt.days / 365.25
    # First lockdown
    X["covid_lockdown"] = df["date"].between("2020-03-16", "2020-05-10").astype(float)
    return sm.add_constant(X)


def fit_ols(X, y, rows):
    """OLS on the given rows, without features that are always zero."""
    used = X.columns[(X[rows] != 0).any()]
    return sm.OLS(y[rows], X.loc[rows, used]).fit()


def choose_thresholds(df, heat_range=range(10, 21), cool_range=range(18, 25), train_end=TRAIN_END):
    """Thresholds with the smallest sum of squared residuals on the training years."""
    y = df["log_consumption"]
    results = []
    for t_heat in heat_range:
        for t_cool in cool_range:
            X = build_features(df, t_heat, t_cool)
            rows = (df["date"] <= train_end) & X.notna().all(axis=1)
            results.append((t_heat, t_cool, fit_ols(X, y, rows).ssr))
    results = pd.DataFrame(results, columns=["t_heat", "t_cool", "ssr"]).sort_values("ssr")
    t_heat, t_cool = results.iloc[0][["t_heat", "t_cool"]].astype(int)
    return t_heat, t_cool, results


def error_summary(residual):
    """Mean error and RMSE in percent."""
    return pd.Series({"mean error (%)": 100 * residual.mean(),
                      "RMSE (%)": 100 * np.sqrt((residual ** 2).mean())})


def validate(fit_predict, df, y, valid):
    """Train up to the year before and predict each validation year."""
    table = {}
    for year in VALIDATION_YEARS:
        train_rows = valid & (df["date"] <= f"{year - 1}-12-31")
        test_rows = valid & (df["date"].dt.year == year)
        table[year] = error_summary(y[test_rows] - fit_predict(train_rows, test_rows))
    return pd.DataFrame(table).T


def winter_gaps(df, columns, first=2018, last=2025):
    """Mean residual (%) from October to March."""
    table = {}
    for year in range(first, last + 1):
        rows = df["date"].between(f"{year}-10-01", f"{year + 1}-03-31")
        table[f"{year}/{(year + 1) % 100:02d}"] = 100 * df.loc[rows, columns].mean()
    table = pd.DataFrame(table).T
    table.index.name = "winter (Oct-Mar)"
    return table


def quarterly_gaps(df, columns, start="2019-01-01"):
    """Mean residual (%) per quarter."""
    recent = df[df["date"] >= start]
    return recent.groupby(recent["date"].dt.to_period("Q"))[columns].mean().mul(100)


def load_quarterly_data():
    """GDP growth and the indicators, complete quarters only."""
    gdp = pd.read_csv(PROCESSED_DIR / "gdp_quarterly.csv", parse_dates=["date"]).set_index("date")
    wea = pd.read_csv(PROCESSED_DIR / "wea_weekly.csv", parse_dates=["date"]).set_index("date")
    kof = pd.read_csv(PROCESSED_DIR / "kof_vintages.csv", parse_dates=["date"])
    electricity = pd.read_csv(PROCESSED_DIR / "electricity_daily.csv", parse_dates=["date"])

    quarterly = pd.DataFrame(index=gdp.index)
    quarterly["gdp_growth"] = 100 * (gdp["gdp_real_cssa"] / gdp["gdp_real_cssa"].shift(4) - 1)

    # At least 12 weeks per quarter, 53rd weeks have no value
    wea_q = wea["wea"].dropna().resample("QS").agg(["mean", "count"])
    quarterly["wea"] = wea_q.loc[wea_q["count"] >= 12, "mean"]

    kof_latest = kof[kof["release"] == kof["release"].max()].set_index("date")["kof_barometer"]
    kof_q = kof_latest.resample("QS").agg(["mean", "count"])
    quarterly["kof"] = kof_q.loc[kof_q["count"] == 3, "mean"]

    electricity = electricity.set_index("date")
    elec_q = electricity["consumption_kwh"].resample("QS").agg(["mean", "count"])
    days_in_quarter = elec_q.index.to_series().apply(
        lambda d: (d + pd.offsets.QuarterBegin(startingMonth=1) - d).days)
    daily_mean = elec_q.loc[elec_q["count"] == days_in_quarter, "mean"]
    quarterly["electricity_growth"] = 100 * (daily_mean / daily_mean.shift(4) - 1)

    quarterly.index.name = "date"
    return quarterly


def load_nowcast_data(start="2011-01-01"):
    """One row per quarter and nowcast date, only with data published by then.

    gdp_growth is the target, last_gdp_growth the latest growth known on that date.
    """
    gdp = pd.read_csv(PROCESSED_DIR / "gdp_quarterly.csv", parse_dates=["date"]).set_index("date")
    wea = pd.read_csv(PROCESSED_DIR / "wea_weekly.csv", parse_dates=["date"]).dropna()
    kof = pd.read_csv(PROCESSED_DIR / "kof_vintages.csv", parse_dates=["date"])
    electricity = pd.read_csv(PROCESSED_DIR / "electricity_daily.csv", parse_dates=["date"])
    electricity = electricity.set_index("date")["consumption_kwh"]

    growth = 100 * (gdp["gdp_real_cssa"] / gdp["gdp_real_cssa"].shift(4) - 1)
    first_kof_release = kof["release"].min()
    year = pd.DateOffset(years=1)

    rows = []
    for quarter in pd.date_range(start, electricity.index.max(), freq="QS"):
        for n_months in (1, 2, 3):
            last_day = quarter + pd.offsets.MonthEnd(n_months)
            if last_day > electricity.index.max():
                continue  # not published yet
            nowcast_date = last_day + pd.Timedelta(days=NOWCAST_DAY)

            # On the first date, GDP of the previous quarter is not out yet
            gdp_quarter = quarter - pd.DateOffset(months=6 if n_months == 1 else 3)

            # Same months a year earlier
            now = electricity.loc[quarter:last_day].mean()
            before = electricity.loc[quarter - year:quarter - year + pd.offsets.MonthEnd(n_months)].mean()

            published = wea["date"] + pd.Timedelta(days=WEA_LAG_DAYS) <= nowcast_date
            weeks = wea[published & wea["date"].between(quarter, last_day)]

            release = max(last_day.strftime("%Y-%m"), first_kof_release)
            months = kof[(kof["release"] == release) & kof["date"].between(quarter, last_day)]

            rows.append({
                "quarter": quarter, "n_months": n_months, "nowcast_date": nowcast_date,
                "gdp_growth": growth.get(quarter), "last_gdp_growth": growth.get(gdp_quarter),
                "electricity_growth": 100 * (now / before - 1),
                "wea": weeks["wea"].mean(), "kof": months["kof_barometer"].mean(),
                "last_gdp_quarter": gdp_quarter, "last_electricity_day": last_day,
                "last_wea_week": weeks["date"].max(), "kof_release": release})
    return pd.DataFrame(rows)


def rmse_percent(prediction, target):
    return 100 * np.sqrt(np.mean((prediction - target) ** 2))


def _new_network(config, seed):
    # warm_start with max_iter=1: each call of fit is one epoch
    return MLPRegressor(hidden_layer_sizes=config["hidden"], activation=config["activation"],
                        solver=config["solver"], alpha=config["alpha"], batch_size=200,
                        learning_rate_init=0.001, max_iter=1, warm_start=True, random_state=seed)


def _train_epoch(net, X_train, y_train):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        net.fit(X_train, y_train)


def fit_early_stopping(X, y, config, train_rows, val_rows, seed=0, max_epochs=400, patience=30):
    """Train until the validation error stops falling and keep the best network."""
    scaler = StandardScaler().fit(X[train_rows])
    y_mean = y[train_rows].mean()
    X_train, y_train = scaler.transform(X[train_rows]), y[train_rows] - y_mean
    X_val, y_val = scaler.transform(X[val_rows]), y[val_rows] - y_mean
    net = _new_network(config, seed)
    history, best = [], {"rmse": np.inf}
    for epoch in range(1, max_epochs + 1):
        _train_epoch(net, X_train, y_train)
        history.append({"epoch": epoch, "training": rmse_percent(net.predict(X_train), y_train),
                        "validation": rmse_percent(net.predict(X_val), y_val)})
        if history[-1]["validation"] < best["rmse"]:
            best = {"rmse": history[-1]["validation"], "epoch": epoch, "net": copy.deepcopy(net)}
        elif epoch - best["epoch"] >= patience:
            break
    return {**best, "scaler": scaler, "y_mean": y_mean, "history": pd.DataFrame(history)}


def fit_fixed_epochs(X, y, config, train_rows, epochs, seed):
    """Train for a fixed number of epochs."""
    scaler = StandardScaler().fit(X[train_rows])
    y_mean = y[train_rows].mean()
    X_train, y_train = scaler.transform(X[train_rows]), y[train_rows] - y_mean
    net = _new_network(config, seed)
    for _ in range(epochs):
        _train_epoch(net, X_train, y_train)
    return {"net": net, "scaler": scaler, "y_mean": y_mean}


def predict_network(model, features):
    return model["net"].predict(model["scaler"].transform(features)) + model["y_mean"]


def _without_lockdown(X):
    """Set the lockdown dummy to zero."""
    return X.assign(covid_lockdown=0.0)


def yearly_residuals(df, n_jobs=4):
    """Daily residuals (%) of both models, trained again for each last training year.

    The number of epochs comes from early stopping on the last year (2019 for 2020 and 2021).
    """
    y = df["log_consumption"]
    year = df["date"].dt.year
    ols, mlp, summary = {}, {}, {}
    for last_year in range(FIRST_SIGNAL_TRAIN_YEAR, int(TRAIN_END[:4]) + 1):
        t_heat, t_cool, _ = choose_thresholds(df, train_end=f"{last_year}-12-31")
        X = build_features(df, t_heat, t_cool)
        complete = X.notna().all(axis=1)
        train_rows = complete & (year <= last_year)

        model = fit_ols(X, y, train_rows)
        prediction = model.predict(_without_lockdown(X)[model.params.index])
        ols[last_year] = 100 * (y - prediction)

        X = X.drop(columns="const")  # the network has its own bias
        val_year = min(last_year, 2019)
        epochs = fit_early_stopping(X, y, NETWORK_CONFIG, complete & (year < val_year),
                                    complete & (year == val_year), max_epochs=1500, patience=200)["epoch"]
        networks = Parallel(n_jobs=n_jobs)(
            delayed(fit_fixed_epochs)(X, y, NETWORK_CONFIG, train_rows, epochs, seed)
            for seed in NETWORK_SEEDS)
        features = _without_lockdown(X[complete])
        prediction = np.mean([predict_network(network, features) for network in networks], axis=0)
        mlp[last_year] = 100 * (y - pd.Series(prediction, index=features.index).reindex(y.index))

        summary[last_year] = {"training days": int(train_rows.sum()), "heating (°C)": t_heat,
                              "cooling (°C)": t_cool, "epochs": epochs}
    summary = pd.DataFrame(summary).T
    summary.index.name = "last training year"
    return {"ols": pd.DataFrame(ols), "mlp": pd.DataFrame(mlp)}, summary


def add_signals(data, df, residuals):
    """Add the change of the mean residual against the same months a year earlier."""
    data = data.copy()
    data["signal_train_year"] = (data["quarter"].dt.year - 1).clip(FIRST_SIGNAL_TRAIN_YEAR, int(TRAIN_END[:4]))
    year = pd.DateOffset(years=1)
    for name, table in residuals.items():
        table = table.set_index(df["date"])
        changes = []
        for row in data.itertuples():
            residual = table[row.signal_train_year]
            start = row.quarter - year
            before = residual.loc[start:start + pd.offsets.MonthEnd(row.n_months)].mean()
            changes.append(residual.loc[row.quarter:row.last_electricity_day].mean() - before)
        data[f"signal_{name}"] = changes
    return data


def fit_lasso(X, y, n_splits=5, n_penalties=60):
    """Lasso with standardised predictors, penalty chosen by cross-validation in time order."""
    X, y = X.to_numpy(), y.to_numpy()
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    largest = np.abs(Z.T @ (y - y.mean())).max() / len(y)
    penalties = largest * np.logspace(0, -3, n_penalties)
    errors = np.zeros(n_penalties)
    for train, test in TimeSeriesSplit(n_splits=n_splits).split(X):
        fold = StandardScaler().fit(X[train])
        mean = y[train].mean()
        _, coefficients, _ = lasso_path(fold.transform(X[train]), y[train] - mean, alphas=penalties,
                                        max_iter=100_000)
        predictions = mean + fold.transform(X[test]) @ coefficients
        errors += ((y[test][:, None] - predictions) ** 2).sum(axis=0)
    penalty = penalties[errors.argmin()]
    return Lasso(alpha=penalty, max_iter=100_000).fit(Z, y), scaler, penalty / largest


def expanding_nowcasts(data, models, use_covid=True, lasso=False, live=False, releases=None):
    """Nowcast each quarter with models estimated on the quarters known at that date.

    models: {name: predictors}
    use_covid: use 2020 and 2021 in the estimation
    live: nowcast the quarters without GDP instead
    releases: use the GDP figures published at the time (from load_gdp_releases)
    """
    known = data.dropna(subset=["gdp_growth"])
    targets = data[data["gdp_growth"].isna()] if live else known
    rows = []
    for row in targets[targets["quarter"] >= FIRST_NOWCAST].itertuples():
        past = known[(known["n_months"] == row.n_months) & (known["quarter"] <= row.last_gdp_quarter)]
        if not use_covid:
            past = past[~past["quarter"].dt.year.isin(COVID_YEARS)]
        if releases is not None:
            if row.last_gdp_quarter not in releases:
                continue
            published = releases[row.last_gdp_quarter]
            past = past.assign(gdp_growth=past["quarter"].map(published),
                               last_gdp_growth=past["last_gdp_quarter"].map(published))
            row = row._replace(last_gdp_growth=published[row.last_gdp_quarter])
        for name, predictors in models.items():
            current = [getattr(row, p) for p in predictors]
            if lasso:
                fit, scaler, share = fit_lasso(past[predictors], past["gdp_growth"])
                nowcast = fit.predict(scaler.transform([current]))[0]
                extra = {"penalty_share": share, **{f"coef_{p}": b for p, b in zip(predictors, fit.coef_)}}
            else:
                fit = sm.OLS(past["gdp_growth"], sm.add_constant(past[predictors])).fit()
                nowcast = fit.params["const"] + fit.params[predictors] @ current
                extra = {"last_coefficient": fit.params[predictors[-1]]}
            rows.append({"quarter": row.quarter, "n_months": row.n_months, "model": name,
                         "gdp_growth": row.gdp_growth, "nowcast": nowcast,
                         "error": row.gdp_growth - nowcast, "training_quarters": len(past), **extra})
    return pd.DataFrame(rows)


def load_gdp_releases():
    """GDP growth in each release. Columns are named after the last quarter of the release."""
    levels = pd.read_csv(PROCESSED_DIR / "gdp_vintages.csv", parse_dates=["date"])
    levels = levels.pivot(index="date", columns="release", values="gdp_real_cssa")
    growth = 100 * (levels / levels.shift(4) - 1)
    return growth.rename(columns={release: growth[release].last_valid_index() for release in growth})


def rmse_by_period(results):
    """RMSE by nowcast date, model and period."""
    quarter = results["quarter"]
    covid = quarter.dt.year.isin(COVID_YEARS)
    saving = quarter.between(*SAVING_PERIOD)
    periods = {"all quarters": covid | ~covid, "without 2020-21": ~covid,
               "normal times": ~covid & ~saving, "COVID 2020-21": covid, "2022Q3-2023Q1": saving}
    table = {name: results[rows].groupby(["n_months", "model"], sort=False)["error"].agg(
        lambda e: np.sqrt((e ** 2).mean())) for name, rows in periods.items()}
    return pd.DataFrame(table)


def diebold_mariano(benchmark_errors, model_errors, horizon=1):
    """Diebold-Mariano test with the correction of Harvey, Leybourne and Newbold (1997).

    A positive statistic means that the model is better than the benchmark.
    """
    difference = np.asarray(benchmark_errors) ** 2 - np.asarray(model_errors) ** 2
    n = len(difference)
    centred = difference - difference.mean()
    variance = centred @ centred / n
    for lag in range(1, horizon):
        variance += 2 * (centred[lag:] @ centred[:-lag]) / n
    if variance <= 0:
        return np.nan, np.nan
    correction = np.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = correction * difference.mean() / np.sqrt(variance / n)
    return statistic, 2 * stats.t.sf(abs(statistic), df=n - 1)


def compare_errors(results, benchmark, models):
    """Diebold-Mariano tests against a benchmark, by nowcast date and period."""
    errors = results.pivot(index=["n_months", "quarter"], columns="model", values="error")
    rows = []
    for n_months, table in errors.groupby(level="n_months"):
        quarter = table.index.get_level_values("quarter")
        covid, saving = quarter.year.isin(COVID_YEARS), quarter.isin(pd.date_range(*SAVING_PERIOD, freq="QS"))
        # On the first date the latest GDP is two quarters old
        horizon = 2 if n_months == 1 else 1
        for period, chosen in {"all quarters": covid | ~covid, "without 2020-21": ~covid,
                               "normal times": ~covid & ~saving}.items():
            for model in models:
                base, other = table.loc[chosen, benchmark], table.loc[chosen, model]
                statistic, p_value = diebold_mariano(base, other, horizon)
                rows.append({"n_months": n_months, "period": period, "model": model, "benchmark": benchmark,
                             "quarters": len(base), "statistic": statistic, "p_value": p_value,
                             "rmse_change": np.sqrt((other ** 2).mean()) - np.sqrt((base ** 2).mean())})
    return pd.DataFrame(rows)


def simple_benchmarks(data, use_covid=True):
    """Random walk (latest known growth) and historical mean, on the same quarters and dates."""
    known = data.dropna(subset=["gdp_growth"])
    rows = []
    for row in known[known["quarter"] >= FIRST_NOWCAST].itertuples():
        past = known[(known["n_months"] == row.n_months) & (known["quarter"] <= row.last_gdp_quarter)]
        if not use_covid:
            past = past[~past["quarter"].dt.year.isin(COVID_YEARS)]
        for name, nowcast in {"random walk": row.last_gdp_growth, "historical mean": past["gdp_growth"].mean()}.items():
            rows.append({"quarter": row.quarter, "n_months": row.n_months, "model": name,
                         "gdp_growth": row.gdp_growth, "nowcast": nowcast, "error": row.gdp_growth - nowcast})
    return pd.DataFrame(rows)


def in_normal_times(quarter):
    """True for quarters outside 2020-21 and the energy-saving period."""
    return ~quarter.dt.year.isin(COVID_YEARS) & ~quarter.between(*SAVING_PERIOD)


def _ljung_box(errors, lags):
    """Ljung-Box p-value. Missing quarters are skipped, so that gaps are not treated as neighbours."""
    e = (errors - errors.mean()).to_numpy()
    n = np.isfinite(e).sum()
    r = np.array([np.nansum(e[k:] * e[:-k]) for k in range(1, lags + 1)]) / np.nansum(e ** 2)
    return stats.chi2.sf(n * (n + 2) * (r ** 2 / (n - np.arange(1, lags + 1))).sum(), lags)


def absolute_tests(results, data, normal_only=False, lags=4):
    """Tests of each nowcast on its own, third date: unbiased, Mincer-Zarnowitz, strong and weak efficiency.

    A small p-value means that the nowcast could be better. Ordinary F-tests are used, because
    Newey-West rejects good nowcasts far too often with about 30 quarters.
    """
    known = data.loc[data["n_months"] == 3, ["quarter", "last_gdp_growth", "signal_ols"]]
    rows = {}
    for model, table in results[results["n_months"] == 3].groupby("model", sort=False):
        table = table.merge(known, on="quarter").set_index("quarter").sort_index().asfreq("QS")
        if normal_only:
            table = table.where(in_normal_times(table.index.to_series()))
        table["last_error"] = table["error"].shift(1)

        mincer = sm.OLS(table["gdp_growth"], sm.add_constant(table["nowcast"]), missing="drop").fit()
        strong = sm.OLS(table["error"], sm.add_constant(table[["last_gdp_growth", "signal_ols", "last_error"]]),
                        missing="drop").fit()
        rows[model] = {"quarters": table["error"].count(), "mean error": table["error"].mean(),
                       "unbiased": stats.ttest_1samp(table["error"].dropna(), 0).pvalue,
                       "MZ slope": mincer.params["nowcast"],
                       "Mincer-Zarnowitz": mincer.f_test((np.eye(2), [0, 1])).pvalue,
                       "strong efficiency": strong.f_test(np.eye(4)).pvalue,
                       "weak efficiency": _ljung_box(table["error"], lags)}
    return pd.DataFrame(rows).T.rename_axis("model")


def past_coverage(results, model, n_months, z, first=8):
    """Share of normal quarters inside a range that is built only from errors known on that date."""
    chosen = results[(results["model"] == model) & (results["n_months"] == n_months)]
    errors = chosen[in_normal_times(chosen["quarter"])].set_index("quarter")["error"].sort_index()
    inside = []
    for quarter, error in errors.items():
        known = errors[errors.index < quarter - pd.DateOffset(months=3 if n_months == 1 else 0)]
        if len(known) >= first:
            inside.append(abs(error) <= z * np.sqrt((known ** 2).mean()))
    return np.mean(inside), len(inside)


def save_figure(fig, name, size=(7, 3.2)):
    """Save a figure as PDF in results/figures."""
    folder = RESULTS_DIR / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    fig.set_size_inches(size)
    fig.tight_layout()
    # No creation date, so that the file stays the same if the figure does
    fig.savefig(folder / f"{name}.pdf", dpi=300, metadata={"CreationDate": None})


def save_table(table, name, decimals=2, labels=None):
    """Save a table as LaTeX in results/tables and return it rounded."""
    folder = RESULTS_DIR / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    labels = labels or {}

    def is_count(values):
        numbers = [x for x in values if isinstance(x, (int, float, np.number)) and not pd.isna(x)]
        return all(x == round(x) for x in numbers)

    def as_text(x, count, p_value):
        if not isinstance(x, (int, float, np.number)):
            return "" if x is None else str(x)
        if pd.isna(x):
            return ""
        if p_value and x < 10 ** -decimals / 2:
            return f"<{10 ** -decimals:.{decimals}f}"
        return f"{x:.{0 if count else decimals}f}"

    values = table.astype(object).to_numpy()
    count_rows, count_columns = [is_count(row) for row in values], [is_count(column) for column in values.T]
    p_columns = ["p-value" in str(column) or "p_value" in str(column) for column in table.columns]
    text = pd.DataFrame([[as_text(x, count_rows[i] or count_columns[j], p_columns[j]) for j, x in enumerate(row)]
                         for i, row in enumerate(values)], index=table.index, columns=table.columns)
    text = text.rename(index=labels, columns=labels)
    several = table.index.nlevels > 1
    text.index.names = [labels.get(level, level) if several else None for level in table.index.names]
    latex = text.to_latex(escape=True, column_format="l" * table.index.nlevels + "r" * table.shape[1],
                          multicolumn_format="c", multirow=False)
    # Minus and < signs in math mode
    latex = re.sub(r"(?<=& )([-<])(?=\d)", r"$\1$", latex)
    (folder / f"{name}.tex").write_text(latex)
    return table.round(decimals)
