"""Writes prophet_reference.json: prophet 1.6.0 at the maximum of its own posterior.

    python scripts/reference-fixtures/prophet_forecasts.py

prophet stops its optimiser before the maximum (the prior on the changepoints has a corner at zero, which L-BFGS does not
handle), and where it stops depends on the platform. Its posterior is therefore maximised further here, from its own result:
the reference is the same model with the better parameters put back into it, and Stan's own log density and gradient are
what certifies them. "stan_gain" is by how much the log density improved.

Where trend, floor and multiplicative terms meet, prophet 1.6.0's predict() multiplies the floor too, which its fit does not:
"yhat" is the prediction of the fitted model instead (trend above the floor times the terms, plus the floor), and those cases
store prophet's own prediction as "prophet_yhat". "prophet_lower" and "prophet_upper" are the intervals of prophet's default
approximation; "lower" and "upper" those of its exact simulation.
"""
import dataclasses
import json
import logging
import os
import warnings

import holidays
import numpy as np
import pandas as pd
import prophet
from prophet import Prophet
from prophet.make_holidays import make_holidays_df

from exponential_smoothing import AIRLINE

PINNED = {"numpy": "2.5.5", "prophet": "1.6.0", "holidays": "0.111"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "TimeSeries", "ReferenceData", "prophet_reference.json")
EPOCH = pd.Timestamp("1899-12-30")
DRAWS = 20000


def values(x):
    return [float(f"{v:.11g}") for v in np.asarray(x, float)]


def days(dates):
    return ((pd.DatetimeIndex(dates) - EPOCH) / pd.Timedelta(days=1)).to_numpy()


class Posterior:
    """prophet's Stan model written out: parameters q = (k, m, delta, beta), noise s."""

    def __init__(self, inputs):
        self.t, self.y = np.asarray(inputs.t, float), np.asarray(inputs.y, float)
        self.cap, self.x = np.asarray(inputs.cap, float), inputs.X.to_numpy(float)
        self.kind = inputs.trend_indicator
        self.hinge = np.maximum(0.0, self.t[:, None] - np.asarray(inputs.t_change, float)[None])
        self.additive, self.multiplicative = np.asarray(inputs.s_a, float), np.asarray(inputs.s_m, float)
        self.s_count, self.tau = self.hinge.shape[1], inputs.tau
        self.ridge = np.concatenate([[1 / 25.0, 1 / 25.0], np.zeros(self.s_count), 1.0 / np.asarray(inputs.sigmas, float) ** 2])

    def curve(self, q):
        k, m, delta, beta = q[0], q[1], q[2:2 + self.s_count], q[2 + self.s_count:]
        one = np.ones((len(self.t), 1))
        if self.kind == 1:
            u = k * (self.t - m) + self.hinge @ delta
            p = 1.0 / (1.0 + np.exp(-u))
            g = self.cap * p
            dg = (g * (1.0 - p))[:, None] * np.hstack([(self.t - m)[:, None], -k * one, self.hinge])
        elif self.kind == 0:
            g = k * self.t + m + self.hinge @ delta
            dg = np.hstack([self.t[:, None], one, self.hinge])
        else:
            g, dg = np.full(len(self.t), m), np.hstack([0 * one, one, 0 * self.hinge])
        factor = 1.0 + self.x @ (beta * self.multiplicative)
        f = g * factor + self.x @ (beta * self.additive)
        return f, np.hstack([dg * factor[:, None], self.x * (self.additive + g[:, None] * self.multiplicative)])

    def value(self, q, s):
        r = self.y - self.curve(q)[0]
        return (-len(r) * np.log(s) - r @ r / (2 * s * s) - 2 * s * s - (self.ridge * q * q).sum() / 2
                - np.abs(q[2:2 + self.s_count]).sum() / self.tau)

    def noise(self, q):
        r = self.y - self.curve(q)[0]
        n = len(r)
        # 4 s^4 + n s^2 = residual sum of squares
        return np.sqrt(max((np.sqrt(n * n + 16.0 * (r @ r)) - n) / 8.0, 1e-18))

    def step(self, q, s):
        """The minimum of the linearised problem: ridge plus an absolute-value penalty, by the feature-sign method."""
        f, j = self.curve(q)
        h = j.T @ j + s * s * np.diag(self.ridge)
        b = j.T @ (self.y - f + j @ q)
        limit, n = s * s / self.tau, len(q)
        corner = np.zeros(n, bool)
        corner[2:2 + self.s_count] = True
        z, sign = q.copy(), np.where(corner, np.sign(q), 0.0)
        active = ~corner | (z != 0)
        for _ in range(2000):
            target = np.zeros(n)
            where = np.flatnonzero(active)
            target[where] = np.linalg.lstsq(h[np.ix_(where, where)], b[where] - limit * sign[where], rcond=1e-15)[0]
            crossed = active & corner & (target * sign < 0)
            if crossed.any():
                ratio = np.where(crossed, z / np.where(crossed, z - target, 1.0), np.inf)
                first = int(np.argmin(ratio))
                z = z + ratio[first] * (target - z)
                z[first], sign[first], active[first] = 0.0, 0.0, False
                continue
            z = target
            pull = np.where(corner & ~active, b - h @ z, 0.0)
            worst = int(np.argmax(np.abs(pull)))
            if abs(pull[worst]) <= limit * (1 + 1e-9):
                break
            active[worst], sign[worst] = True, np.sign(pull[worst])
        return z

    def maximise(self, q):
        s = self.noise(q)
        for _ in range(3000):
            z, start, share = self.step(q, s), self.value(q, s), 1.0
            while share > 1e-10 and not self.value(q + share * (z - q), s) >= start - 1e-13 * abs(start):
                share /= 2
            moved = share * (z - q)
            q = q + moved
            before, s = s, self.noise(q)
            if np.abs(moved).max() < 1e-12 and abs(s - before) < 1e-13 * s:
                break
        return q, s


def options(**changed):
    return changed


def build(config):
    names = {"growth": "growth", "seasonality_mode": "seasonality_mode", "holidays_mode": "holidays_mode", "scaling": "scaling",
             "n_changepoints": "n_changepoints", "changepoint_range": "changepoint_range",
             "changepoint_prior_scale": "changepoint_prior_scale", "seasonality_prior_scale": "seasonality_prior_scale",
             "holidays_prior_scale": "holidays_prior_scale", "yearly": "yearly_seasonality", "weekly": "weekly_seasonality",
             "daily": "daily_seasonality", "interval_width": "interval_width"}
    given = {names[key]: value for key, value in config.items() if key in names}
    if "changepoints" in config:
        given["changepoints"] = [EPOCH + pd.Timedelta(days=d) for d in config["changepoints"]]
    if "holidays" in config:
        given["holidays"] = pd.DataFrame([{**h, "ds": EPOCH + pd.Timedelta(days=h["ds"])} for h in config["holidays"]])
    model = Prophet(uncertainty_samples=0, **given)
    for s in config.get("seasonalities", []):
        model.add_seasonality(**s)
    if "country" in config:
        model.add_country_holidays(config["country"])
    for name, r in config.get("regressors", {}).items():
        model.add_regressor(name, **r)
    return model


def case(name, frame, history, config, intervals=False):
    """frame has ds, y and any other columns; the first `history` rows are the training data."""
    config = {**config}
    model = build(config)
    train = frame.iloc[:history].copy()
    model.fit(train)
    inputs = build(config).preprocess(train.copy())
    posterior = Posterior(inputs)
    own = np.concatenate([[model.params["k"].item(), model.params["m"].item()], np.ravel(model.params["delta"]),
                          np.ravel(model.params["beta"])])
    own_noise = model.params["sigma_obs"].item()
    q, s = posterior.maximise(own)

    backend = model.stan_backend
    count = posterior.s_count
    point = {"k": q[0], "m": q[1], "delta": q[2:2 + count].tolist(), "beta": q[2 + count:].tolist(), "sigma_obs": s}
    _, data = backend.prepare_data(dataclasses.asdict(build_initial(config, train)), dataclasses.asdict(inputs))
    row = backend.model.log_prob(point, data=data, jacobian=False).iloc[0]
    gradient = row.to_numpy(float)[1:]
    # Stan differentiates |delta| at zero as 0; there the smooth part has to stay within the prior's slope. sigma_obs comes on
    # the log scale and in the last place.
    corner = np.zeros(len(gradient), bool)
    corner[2:2 + count] = q[2:2 + count] == 0
    curvature = np.sqrt(np.concatenate([(posterior.curve(q)[1] ** 2).sum(0) / s ** 2 + posterior.ridge, [2 * len(train)]]))
    slack = np.where(corner, np.maximum(0, np.abs(gradient) - 1 / posterior.tau), np.abs(gradient)) / np.maximum(curvature, 1e-12)
    gain = posterior.value(q, s) - posterior.value(own, own_noise)
    if not slack.max() <= 1e-3 or gain < -1e-6 or abs(float(row.iloc[0]) - posterior.value(q, s)) > 1e-3 * max(1, abs(float(row.iloc[0]))) * 1e-2:
        raise RuntimeError(f"{name}: not at the maximum (slack {slack.max()}, gain {gain}, Stan {row.iloc[0]}, here {posterior.value(q, s)})")

    model.params = {"k": q[:1].reshape(1, 1), "m": q[1:2].reshape(1, 1), "delta": q[2:2 + count].reshape(1, -1),
                    "beta": q[2 + count:].reshape(1, -1), "sigma_obs": np.array([[s]])}
    wanted = frame.drop(columns="y")
    predicted = model.predict(wanted)
    floor = predicted["floor"].to_numpy() if "floor" in predicted else np.zeros(len(wanted))
    if config.get("scaling") == "minmax" and "floor" not in predicted:
        floor = np.full(len(wanted), model.y_min)
    trend = predicted["trend"].to_numpy()
    yhat = (trend - floor) * (1 + predicted["multiplicative_terms"].to_numpy()) + floor + predicted["additive_terms"].to_numpy()
    prophets_own = None
    if not np.allclose(floor, 0) and not np.allclose(predicted["multiplicative_terms"], 0):
        prophets_own = predicted["yhat"]
    elif not np.allclose(yhat, predicted["yhat"], rtol=1e-12):
        raise RuntimeError(f"{name}: prediction differs from prophet's")
    result = {"name": name, "config": config, "history": history, "ds": values(days(frame["ds"])),
              "y": [None if np.isnan(v) else float(v) for v in train["y"]],
              "columns": {c: values(frame[c]) for c in frame.columns if c not in ("ds", "y")},
              "yhat": values(yhat), "trend": values(trend), "sigma": float(s * model.y_scale), "log_density": float(posterior.value(q, s)),
              "stan_gain": float(gain)}
    if prophets_own is not None:
        result["prophet_yhat"] = values(prophets_own)
    width = config.get("interval_width", 0.8)
    model.uncertainty_samples = DRAWS
    later = wanted.iloc[history:].copy()
    np.random.seed(0)
    samples = model.predictive_samples(later.copy())["yhat"]
    result["prophet_lower"] = values(np.percentile(samples, 50 * (1 - width), axis=1))
    result["prophet_upper"] = values(np.percentile(samples, 50 * (1 + width), axis=1))
    if intervals:
        np.random.seed(0)
        # The exact simulation, not the vectorised one, which moves changepoints onto the grid of the asked-for dates.
        samples = model.predictive_samples(later, vectorized=False)["yhat"]
        result["lower"] = values(np.percentile(samples, 50 * (1 - width), axis=1))
        result["upper"] = values(np.percentile(samples, 50 * (1 + width), axis=1))
    print(f"{name}: log density {result['log_density']:.6f}, gained {gain:.2e}, slack {slack.max():.1e}, largest change of yhat "
          f"{np.abs(own_forecast(build(config), train, wanted, own, own_noise, count, floor) - yhat).max() / result['sigma']:.1e} sigma", flush=True)
    return result


def sampled(name, frame, history, config, samples):
    """The means and spreads of prophet's own MCMC draws."""
    model = Prophet(uncertainty_samples=0, mcmc_samples=samples, **config)
    model.fit(frame.iloc[:history], seed=1, show_progress=False)
    p = model.params
    t = ((frame["ds"] - model.start) / model.t_scale).to_numpy()
    trend = np.stack([model.piecewise_linear(t, p["delta"][i], p["k"][i], p["m"][i], model.changepoints_t) for i in range(len(p["k"]))])
    x, _, columns, _ = model.make_all_seasonality_features(model.setup_dataframe(frame.drop(columns="y").copy()))
    curve = (trend + p["beta"] @ x.to_numpy().T) * model.y_scale
    noise = np.ravel(p["sigma_obs"]) * model.y_scale
    print(f"{name}: {len(noise)} draws, noise {noise.mean():.5f}", flush=True)
    return {"name": name, "history": history, "ds": values(days(frame["ds"])), "y": values(frame["y"].iloc[:history]),
            "yhat": values(curve.mean(0)), "spread": values(curve.std(0)), "sigma": float(noise.mean()), "sigma_spread": float(noise.std())}


def country_samples():
    """The days of 2024 for a few countries, asked for as prophet asks."""
    result = {}
    for code in ("US", "DE", "TU", "IN", "JP", "SA"):
        table = make_holidays_df([2024], code)
        result[code] = {name: values(days(group["ds"].sort_values())) for name, group in table.groupby("holiday")}
    return result


def build_initial(config, train):
    model = build(config)
    inputs = model.preprocess(train.copy())
    return model.calculate_initial_params(inputs.K)


def own_forecast(model, train, wanted, q, s, count, floor):
    model.preprocess(train.copy())
    model.params = {"k": q[:1].reshape(1, 1), "m": q[1:2].reshape(1, 1), "delta": q[2:2 + count].reshape(1, -1),
                    "beta": q[2 + count:].reshape(1, -1), "sigma_obs": np.array([[s]])}
    p = model.predict(wanted)
    return ((p["trend"].to_numpy() - floor) * (1 + p["multiplicative_terms"].to_numpy()) + floor + p["additive_terms"].to_numpy())


def main():
    for name, module in (("numpy", np), ("prophet", prophet), ("holidays", holidays)):
        if module.__version__ != PINNED[name]:
            raise SystemExit(f"{name} {module.__version__} is installed; these references need {PINNED[name]}")
    warnings.simplefilter("ignore")
    logging.disable(logging.CRITICAL)
    rng = np.random.default_rng(20)

    def daily(n, start="2019-01-06", freq="D"):
        ds = pd.date_range(start, periods=n, freq=freq)
        return ds, np.arange(n, dtype=float), rng.normal(0, 1, n)

    def frame(ds, y, **columns):
        return pd.DataFrame({"ds": ds, "y": np.round(np.asarray(y, float), 6), **columns})

    ds, t, e = daily(850)
    week, year = np.sin(2 * np.pi * t / 7), np.cos(2 * np.pi * t / 365.25)
    base = 50 + 0.03 * t - 0.05 * np.maximum(0, t - 300) + 3 * week + 5 * year + e
    plain = frame(ds, base)
    airline = frame(pd.date_range("1949-01-01", periods=len(AIRLINE), freq="MS"), AIRLINE)

    dl, tl, el = daily(400)
    s_curve = 100 / (1 + np.exp(-(tl - 180) / 45))
    logistic = frame(dl, s_curve + 2 * np.sin(2 * np.pi * tl / 7) + el)
    moving_cap = np.round(110 + 0.05 * tl, 6)
    raised = frame(dl, 40 + s_curve * (1 + 0.05 * np.sin(2 * np.pi * tl / 7)) + el, cap=40 + moving_cap, floor=np.full(400, 40.0))

    dh, th, eh = daily(24 * 24, freq="h")
    hourly = frame(dh, 20 + 4 * np.sin(2 * np.pi * th / 24) + 2 * np.sin(2 * np.pi * th / 168) + 0.5 * eh)

    x1, x2 = np.round(rng.normal(5, 2, 300), 6), (rng.random(300) < 0.3).astype(float)
    dr, tr, er = daily(300)
    driven = frame(dr, 30 + 0.02 * tr + 2 * x1 + 4 * x2 + 0.5 * er, x1=x1, x2=x2)
    on = (tr % 180 < 90).astype(float)
    conditional = frame(dr, 30 + 0.02 * tr + 3 * on * np.sin(2 * np.pi * tr / 7) + 0.5 * er, on_season=on)
    gaps = plain.iloc[:300].copy()
    gaps.loc[[0, 5, 6, 7, 100, 239], "y"] = np.nan

    # A few dates far apart, where prophet's approximation of the intervals and its exact simulation differ.
    dfar = dl[:300].append(pd.DatetimeIndex([dl[299] + pd.Timedelta(days=d) for d in (90, 180, 300)]))
    bent = 0.05 * tl[:300] + 0.15 * np.maximum(0, tl[:300] - 100) - 0.2 * np.maximum(0, tl[:300] - 190)
    far = frame(dfar, np.concatenate([50 + bent + el[:300], np.zeros(3)]))
    far_logistic = frame(dfar, np.concatenate([(s_curve * (1 - 0.3 * (tl > 200) * (tl - 200) / 200) + el)[:300], np.zeros(3)]))

    parties = [{"holiday": "party", "ds": float(days([dr[i]])[0]), "lower_window": -1, "upper_window": 2, "prior_scale": 5.0}
               for i in (20, 90, 160, 230, 280)]
    parties += [{"holiday": "fair", "ds": float(days([dr[i]])[0]), "lower_window": 0, "upper_window": 0, "prior_scale": 0.3}
                for i in (45, 140, 270)]
    bump = np.zeros(300)
    for i in (20, 90, 160, 230, 280):
        bump[i - 1:i + 3] += [2, 6, 4, 1]
    for i in (45, 140, 270):
        bump[i] -= 5
    festive = frame(dr, 30 + 0.02 * tr + bump + 0.5 * er)
    names = holidays.US(years=[2019, 2020, 2021])
    american = frame(ds, base + np.array([8.0 if d.date() in names else 0.0 for d in ds]))

    cases = [
        case("default, daily", plain, 760, {}, intervals=True),
        case("default, monthly", airline, 96, {}),
        case("multiplicative, monthly", airline, 96, {"seasonality_mode": "multiplicative"}, intervals=True),
        case("yearly off, weekly off", plain, 760, {"yearly": False, "weekly": False}),
        case("short, yearly on", plain.iloc[:200], 180, {"yearly": True}),
        case("logistic", logistic.assign(cap=120.0), 340, {"growth": "logistic", "cap": 120.0}, intervals=True),
        case("logistic, moving cap, floor, multiplicative", raised, 340,
             {"growth": "logistic", "floor": 40.0, "seasonality_mode": "multiplicative"}),
        case("flat", plain, 760, {"growth": "flat"}),
        case("hourly", hourly, 24 * 20, {}),
        case("changepoints given", plain, 760, {"changepoints": [float(d) for d in days(ds[[100, 300, 500]])]}),
        case("no changepoints", plain, 760, {"n_changepoints": 0}),
        case("changepoint settings", plain, 760, {"n_changepoints": 10, "changepoint_range": 0.5, "changepoint_prior_scale": 0.5}),
        case("stiff seasonality", plain, 760, {"seasonality_prior_scale": 0.01, "interval_width": 0.95}, intervals=True),
        case("monthly season", plain, 760, {"yearly": False, "seasonalities": [
            {"name": "monthly", "period": 30.5, "fourier_order": 5, "prior_scale": 0.1, "mode": "multiplicative"}]}),
        case("conditional season", conditional, 270, {"weekly": False, "seasonalities": [
            {"name": "in season", "period": 7, "fourier_order": 3, "condition_name": "on_season"}]}),
        case("holidays with windows", festive, 270, {"holidays": parties}),
        case("holidays, multiplicative", festive, 270, {"holidays": parties, "holidays_mode": "multiplicative"}),
        case("country holidays", american, 760, {"country": "US"}),
        case("regressors", driven, 270, {"regressors": {"x1": {}, "x2": {}}}),
        case("regressors, settings", driven, 270, {"regressors": {
            "x1": {"prior_scale": 0.05, "standardize": False, "mode": "multiplicative"}, "x2": {"prior_scale": 1.0, "standardize": True}}}),
        case("minmax scaling", plain, 760, {"scaling": "minmax"}),
        case("minmax scaling, multiplicative", airline, 96, {"scaling": "minmax", "seasonality_mode": "multiplicative"}),
        case("missing values", gaps, 270, {}),
        case("far dates", far, 300, {"changepoint_prior_scale": 0.5}, intervals=True),
        case("far dates, logistic", far_logistic.assign(cap=150.0), 300,
             {"growth": "logistic", "cap": 150.0, "changepoint_prior_scale": 0.5}, intervals=True),
    ]
    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"generator": "scripts/reference-fixtures/prophet_forecasts.py", "versions": PINNED, "cases": cases,
                   "sampled": sampled("MCMC", plain.iloc[:220], 200, {}, 4000), "country_holidays_2024": country_samples()}, handle, allow_nan=False)


if __name__ == "__main__":
    main()
