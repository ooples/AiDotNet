using AiDotNet.Enums;

namespace AiDotNet.TimeSeries;

/// <summary>What the ARIMA and SARIMA options ask for, in the terms of the shared estimation.</summary>
internal sealed class SarimaxSettings
{
    internal int P { get; set; }
    internal int D { get; set; }
    internal int Q { get; set; }
    internal int SeasonalP { get; set; }
    internal int SeasonalD { get; set; }
    internal int SeasonalQ { get; set; }
    internal int Period { get; set; }
    internal bool DetectPeriod { get; set; }
    internal AutoRegressiveTrend Trend { get; set; }

    /// <summary>
    /// Where the trend enters: in the state equation, as SARIMAX's (a constant is then a drift once differenced), or as a
    /// regression on the level, as ARIMA's.
    /// </summary>
    internal bool TrendInState { get; set; }

    internal int MaxIterations { get; set; }
    internal double Tolerance { get; set; }
}

/// <summary>A fitted seasonal ARIMA model together with the series it continues.</summary>
internal sealed class SarimaxPredictor
{
    private readonly SarimaxParameters _model;
    private readonly SarimaxFilter _filter;
    private readonly double[] _series;
    private readonly bool _constant, _linear, _trendInState;

    /// <param name="form">The orders.</param>
    /// <param name="settings">The settings; only where the trend enters is read.</param>
    /// <param name="ar">The regular autoregressive coefficients.</param>
    /// <param name="ma">The regular moving-average coefficients.</param>
    /// <param name="seasonalAr">The seasonal autoregressive coefficients.</param>
    /// <param name="seasonalMa">The seasonal moving-average coefficients.</param>
    /// <param name="regression">The constant and the slope, where the model has them, then the regressors' coefficients.</param>
    /// <param name="constant">Whether the model has a constant.</param>
    /// <param name="linear">Whether the model has a slope.</param>
    /// <param name="variance">The variance of the innovations.</param>
    /// <param name="series">The series to continue; NaN where a value is missing.</param>
    /// <param name="exogenous">The regressors, as long as the series.</param>
    internal SarimaxPredictor(
        SarimaxForm form, SarimaxSettings settings, double[] ar, double[] ma, double[] seasonalAr, double[] seasonalMa,
        double[] regression, bool constant, bool linear, double variance, double[] series, double[][] exogenous)
    {
        _series = series;
        _constant = constant;
        _linear = linear;
        _trendInState = settings.TrendInState;
        int trends = (constant ? 1 : 0) + (linear ? 1 : 0);
        _model = new SarimaxParameters(form)
        {
            Ar = ar,
            Ma = ma,
            SeasonalAr = seasonalAr,
            SeasonalMa = seasonalMa,
            Variance = variance,
            Regression = _trendInState ? regression.Skip(trends).ToArray() : regression,
            Intercept = _trendInState && constant ? regression[0] : 0.0,
            InterceptSlope = _trendInState && linear ? regression[trends - 1] : 0.0,
        };
        _filter = SarimaxFilter.Run(_model, series, Columns(exogenous, 0, series.Length));
    }

    /// <summary>The prediction of every value of the series from those before it.</summary>
    internal double[] Fitted => _filter.Fitted;

    internal double[] FittedVariance => _filter.FittedVariance;

    private double[][] Columns(double[][] exogenous, int from, int count)
        => TrendColumns(_constant && !_trendInState, _linear && !_trendInState, from, count).Concat(exogenous).ToArray();

    // Regression trend terms at the times from `from` (0-based); time is counted from 1.
    private static IEnumerable<double[]> TrendColumns(bool constant, bool linear, int from, int count)
    {
        if (constant) yield return Enumerable.Repeat(1.0, count).ToArray();
        if (linear) yield return Enumerable.Range(0, count).Select(i => from + i + 1.0).ToArray();
    }

    /// <summary>Forecasts the steps that follow the series, with the variance of each forecast's error.</summary>
    internal (double[] Mean, double[] Variance) Forecast(double[][] exogenous, int steps)
        => _filter.Forecast(Columns(exogenous, _series.Length, steps), steps);

    /// <summary>
    /// The statistics statsmodels reports: the likelihood leaves out the first d + sD values, which the differencing uses
    /// up, and the criteria count every value after them.
    /// </summary>
    internal TimeSeriesFitStatistics Statistics()
    {
        // A perfect fit has an unbounded Gaussian likelihood. The filter floors variance only for numerical stability.
        double likelihood = _model.Variance == 0.0 ? double.PositiveInfinity : 0.0;
        for (int t = _model.Form.Degree; _model.Variance > 0.0 && t < _series.Length; t++)
        {
            if (double.IsNaN(_series[t])) continue;
            double error = _series[t] - Fitted[t];
            likelihood -= 0.5 * (Math.Log(2.0 * Math.PI) + Math.Log(FittedVariance[t]) + error * error / FittedVariance[t]);
        }

        double n = _series.Length - _model.Form.Degree;
        double k = _model.Form.Coefficients + _model.Regression.Length + 1.0;
        if (_trendInState) k += (_constant ? 1.0 : 0.0) + (_linear ? 1.0 : 0.0);
        double left = n - k - 1.0;
        return new TimeSeriesFitStatistics(
            likelihood,
            aic: 2.0 * k - 2.0 * likelihood,
            aicc: left > 0.0 ? 2.0 * k * n / left - 2.0 * likelihood : double.PositiveInfinity,
            bic: k * Math.Log(n) - 2.0 * likelihood,
            hqic: 2.0 * k * Math.Log(Math.Log(n)) - 2.0 * likelihood);
    }

    /// <summary>The outcome of a fit, in the layout the constructor takes.</summary>
    internal sealed class Result
    {
        internal Result(SarimaxForm form, SarimaxParameters parameters, double[] regression, bool constant, bool linear)
            => (Form, Parameters, Regression, Constant, Linear) = (form, parameters, regression, constant, linear);

        internal SarimaxForm Form { get; }
        internal SarimaxParameters Parameters { get; }
        internal double[] Regression { get; }
        internal bool Constant { get; }
        internal bool Linear { get; }
    }

    // Every time series option type inherits LagOrder; an ARIMA's lags are its order P (statsmodels' order=(p, d, q)).
    internal static void RefuseUnusedLagOrder(int lagOrder, int p)
    {
        if (lagOrder > 1 && lagOrder != p)
        {
            throw new ArgumentException(
                $"LagOrder is {lagOrder}, but this model reads the number of past values from P, which is {p}. Set P instead.");
        }
    }

    /// <summary>Settles the orders and the trend, and fits the model.</summary>
    /// <exception cref="ArgumentException">The settings contradict each other or do not suit the series.</exception>
    internal static Result Fit(SarimaxSettings settings, double[] series, double[][] exogenous, CancellationToken cancellation)
    {
        foreach (int order in new[] { settings.P, settings.Q, settings.SeasonalP, settings.SeasonalQ })
        {
            if (order < 0) throw new ArgumentException($"An autoregressive or moving-average order is {order}; it must be 0 or more.");
        }

        if (settings.Period < 2 && !settings.DetectPeriod
            && (settings.SeasonalP > 0 || settings.SeasonalD > 0 || settings.SeasonalQ > 0))
        {
            throw new ArgumentException(
                $"The model has seasonal orders but SeasonalPeriod is {settings.Period}. Set SeasonalPeriod to the number of steps in one " +
                "season, at least 2, or turn AutoDetectSeasonality on.");
        }

        int infinite = Array.FindIndex(series, double.IsInfinity);
        if (infinite >= 0) throw new ArgumentException($"The value at index {infinite} is infinite. Use NaN for a missing value.", nameof(series));

        (int period, int d, int seasonalD) = ResolveOrders(series, settings.Period, settings.DetectPeriod, settings.D, settings.SeasonalD);
        var form = new SarimaxForm(settings.P, d, settings.Q, settings.SeasonalP, seasonalD, settings.SeasonalQ, period);
        (bool constant, bool linear) = TrendTerms(settings, form.D + form.SeasonalD);

        double[][] regressors = settings.TrendInState
            ? exogenous
            : TrendColumns(constant, linear, 0, series.Length).Concat(exogenous).ToArray();
        int[] intercepts = settings.TrendInState
            ? new[] { constant ? 0 : -1, linear ? 1 : -1 }.Where(power => power >= 0).ToArray()
            : Array.Empty<int>();
        SarimaxParameters parameters = SarimaxEstimation.Fit(
            form, series, regressors, intercepts, settings.MaxIterations, settings.Tolerance, cancellation);
        var trend = new List<double>();
        if (settings.TrendInState && constant) trend.Add(parameters.Intercept);
        if (settings.TrendInState && linear) trend.Add(parameters.InterceptSlope);
        return new Result(form, parameters, trend.Concat(parameters.Regression).ToArray(), constant, linear);
    }

    // A regression term that the differencing removes cannot be estimated. That contradicts the settings only where they fix the
    // differencing; where it is read off the data, the term is needed just when the data are not differenced.
    private static (bool Constant, bool Linear) TrendTerms(SarimaxSettings settings, int differences)
    {
        bool chosen = settings.D < 0 || settings.SeasonalD < 0;
        switch (settings.Trend)
        {
            case AutoRegressiveTrend.None: return (false, false);
            case AutoRegressiveTrend.Auto: return (!settings.TrendInState && differences == 0, false);
            case AutoRegressiveTrend.Constant:
                if (settings.TrendInState || differences == 0) return (true, false);
                if (chosen) return (false, false);
                throw new ArgumentException(
                    "Trend is Constant, but differencing removes a constant, so it cannot be estimated. Use ConstantAndLinear for a drift " +
                    "with one difference, or Auto.");
            default:
                if (settings.TrendInState || differences == 0) return (true, true);
                if (differences == 1) return (false, true);
                if (chosen) return (false, false);
                throw new ArgumentException(
                    $"Trend is ConstantAndLinear, but {differences} differences remove both terms, so they cannot be estimated. Use Auto or None.");
        }
    }

    internal static (int Period, int D, int SeasonalD) ResolveOrders(double[] series, int period, bool detectPeriod, int d, int seasonalD)
        => ArimaEstimation.ResolveOrders(Interpolated(series), period, detectPeriod, d, d < 0, seasonalD, seasonalD < 0);

    // The choice of orders needs every value: gaps are filled on a straight line between their neighbours.
    private static double[] Interpolated(double[] series)
    {
        var filled = (double[])series.Clone();
        int before = -1;
        for (int t = 0; t < filled.Length; t++)
        {
            if (double.IsNaN(series[t])) continue;
            for (int gap = before + 1; gap < t; gap++)
            {
                filled[gap] = before < 0 ? series[t] : series[before] + (series[t] - series[before]) * (gap - before) / (t - before);
            }

            before = t;
        }

        if (before < 0) throw new ArgumentException("Every value of the series is missing.", nameof(series));
        for (int t = before + 1; t < filled.Length; t++) filled[t] = series[before];
        return filled;
    }

    /// <summary>
    /// The regressors in the columns after the first of an input matrix.
    /// </summary>
    /// <exception cref="ArgumentException">There are too few columns, or a value is missing.</exception>
    internal static double[][] Exogenous<T>(Matrix<T> input, int count, string name)
    {
        if (count < 0) throw new ArgumentException($"ExogenousCount is {count}; it must be 0 or more.");
        if (count == 0) return Array.Empty<double[]>();
        if (input.Columns < count + 1)
        {
            throw new ArgumentException(
                $"ExogenousCount is {count}, so the input needs {count + 1} columns: the time first, then the regressors. It has {input.Columns}.", name);
        }

        var columns = new double[count][];
        for (int k = 0; k < count; k++)
        {
            columns[k] = ArimaEstimation.ToDoubles(input.GetColumn(k + 1));
            int row = Array.FindIndex(columns[k], value => double.IsNaN(value) || double.IsInfinity(value));
            if (row >= 0)
            {
                throw new ArgumentException($"The regressor in column {k + 1} is missing or infinite in row {row}. Regressors need every value.", name);
            }
        }

        return columns;
    }

    /// <summary>
    /// The predictions, and their variances, at positions counted from the first training value. Forecast times take their
    /// regressors from the rows that ask for them.
    /// </summary>
    /// <exception cref="ArgumentException">The regressors of a time before a forecast one are not in the input.</exception>
    internal (double[] Mean, double[] Variance) At(int[] positions, double[][] exogenous)
    {
        int n = _series.Length;
        int steps = positions.Length == 0 ? 0 : (int)Math.Max(0L, (long)positions.Max() - n + 1);
        ArimaEstimation.EnsureHorizon(steps);
        var future = new double[exogenous.Length][];
        if (exogenous.Length > 0 && steps > 0)
        {
            var given = new int[steps];
            for (int h = 0; h < steps; h++) given[h] = -1;
            for (int row = 0; row < positions.Length; row++) if (positions[row] >= n) given[positions[row] - n] = row;
            int missing = Array.IndexOf(given, -1);
            if (missing >= 0)
            {
                throw new ArgumentException(
                    $"A forecast {steps} steps ahead needs the regressors of every step up to it, and step {missing + 1} is not in the input.");
            }

            for (int k = 0; k < future.Length; k++) future[k] = Array.ConvertAll(given, row => exogenous[k][row]);
        }
        else
        {
            for (int k = 0; k < future.Length; k++) future[k] = Array.Empty<double>();
        }

        (double[] mean, double[] variance) = Forecast(future, steps);
        return (
            Array.ConvertAll(positions, position => position < n ? Fitted[position] : mean[position - n]),
            Array.ConvertAll(positions, position => position < n ? FittedVariance[position] : variance[position - n]));
    }
}
