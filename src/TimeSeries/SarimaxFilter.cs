namespace AiDotNet.TimeSeries;

/// <summary>
/// The Kalman filter of a fitted seasonal ARIMA model on the levels of a series: the one-step prediction of every
/// observation from those before it, and forecasts with their variances. Missing values are stepped over.
/// </summary>
/// <remarks>
/// The state is Harvey's, with the lagged levels the differencing needs in front of the ARMA part, as in statsmodels. Those
/// start with an approximately diffuse prior: mean 0 and a variance of 1e6, or 1e6 times the innovation variance if larger.
/// </remarks>
internal sealed class SarimaxFilter
{
    private const double DiffuseVariance = 1e6;

    private const int SettleInterval = 16;

    private readonly SarimaxParameters _model;
    private readonly SarimaxForm _form;
    private readonly double[] _ar, _impulse;
    private readonly int _size, _arma;
    private double[] _state;
    private readonly int[] _lags;
    private double[,] _covariance;

    // Where each element of the state is kept, in _covariance and in _state. A step shifts whole blocks of the state by one
    // place; moving these indices instead of the values keeps a long season cheap.
    private int[] _at, _stateAt;
    private int _time;

    private SarimaxFilter(SarimaxParameters model)
        : this(model, model.ArWeights(), model.MaWeights())
    {
    }

    private SarimaxFilter(SarimaxParameters model, double[] ar, double[] ma)
    {
        _model = model;
        _form = model.Form;
        _ar = ar;
        _lags = Enumerable.Range(0, _ar.Length).Where(i => _ar[i] != 0.0).ToArray();
        int r = _form.States;
        _impulse = new double[r];
        _impulse[0] = 1.0;
        for (int i = 1; i < r; i++) _impulse[i] = ma[i - 1];
        _arma = _form.Degree;
        _size = _arma + r;
        _state = new double[_size];
        _covariance = new double[_size, _size];
        _at = Enumerable.Range(0, _size).ToArray();
        _stateAt = (int[])_at.Clone();
        double diffuse = DiffuseVariance * Math.Max(1.0, model.Variance);
        for (int i = 0; i < _arma; i++) _covariance[i, i] = diffuse;
        StartStationary();
    }

    /// <summary>The one-step predictions of the observations (the regression part included), and their variances.</summary>
    internal double[] Fitted { get; private set; } = Array.Empty<double>();

    internal double[] FittedVariance { get; private set; } = Array.Empty<double>();

    /// <summary>Filters a series; <paramref name="regressors"/> are the columns the model was fitted with, as long as it.</summary>
    internal static SarimaxFilter Run(SarimaxParameters model, double[] series, double[][] regressors)
    {
        var filter = new SarimaxFilter(model) { Fitted = new double[series.Length], FittedVariance = new double[series.Length] };
        var gain = new double[filter._size];
        double variance = 0.0;

        // Between observations the covariance does not depend on the values, and it settles: from then on only the state is
        // carried forward, until a missing value disturbs it. Comparing costs as much as a step, so it is done now and then.
        bool settled = false;
        for (int t = 0; t < series.Length; t++)
        {
            double mean = (settled ? filter.Combine(filter._state, filter._stateAt) : filter.Observe(gain, out variance)) + filter.RegressionAt(regressors, t);
            filter.Fitted[t] = mean;
            filter.FittedVariance[t] = variance;
            bool observed = !double.IsNaN(series[t]) && variance > 0.0;
            if (settled && observed)
            {
                filter.MoveState(gain, (series[t] - mean) / variance);
                filter.AdvanceState();
                continue;
            }

            settled = false;
            double[,]? before = observed && t % SettleInterval == SettleInterval - 1 ? (double[,])filter._covariance.Clone() : null;
            var beforeAt = before is null ? filter._at : (int[])filter._at.Clone();
            if (observed)
            {
                filter.MoveState(gain, (series[t] - mean) / variance);
                filter.ReduceCovariance(gain, variance);
            }

            filter.AdvanceState();
            filter.AdvanceCovariance();
            settled = before is not null && filter.CovarianceEquals(before, beforeAt);
            if (settled) filter.Observe(gain, out variance);
        }

        return filter;
    }

    /// <summary>
    /// Forecasts from the end of the filtered series; <paramref name="regressors"/> hold the values at the forecast times.
    /// </summary>
    internal (double[] Mean, double[] Variance) Forecast(double[][] regressors, int steps)
    {
        var means = new double[steps];
        var variances = new double[steps];
        var gain = new double[_size];
        var ahead = (SarimaxFilter)MemberwiseClone();
        ahead._state = (double[])_state.Clone();
        ahead._covariance = (double[,])_covariance.Clone();
        ahead._at = (int[])_at.Clone();
        ahead._stateAt = (int[])_stateAt.Clone();
        for (int h = 0; h < steps; h++)
        {
            means[h] = ahead.Observe(gain, out variances[h]) + RegressionAt(regressors, h);
            ahead.AdvanceState();
            ahead.AdvanceCovariance();
        }

        return (means, variances);
    }

    /// <summary>
    /// The one-step errors of several columns at the observed times, each over its standard deviation at unit innovation
    /// variance. One row per observed time: a column for each level the differencing needs before the first time (its response
    /// to that level being 1), then the given columns.
    /// </summary>
    /// <param name="form">The orders.</param>
    /// <param name="ar">The autoregressive weights, multiplied out; they must be stationary.</param>
    /// <param name="ma">The moving-average weights, multiplied out.</param>
    /// <param name="data">The columns by row: regressors, then the series.</param>
    /// <param name="seen">For every time, whether the series has a value.</param>
    /// <param name="interceptPower">For each regressor, the state intercept it stands for (0 constant, 1 time), or -1.</param>
    /// <param name="logs">The sum of the logarithms of the variances.</param>
    internal static double[] Standardised(
        SarimaxForm form, double[] ar, double[] ma, double[] data, bool[] seen, int[] interceptPower, out double logs)
    {
        var filter = new SarimaxFilter(new SarimaxParameters(form) { Variance = 1.0 }, ar, ma);
        int levels = form.Degree, width = interceptPower.Length + 1, columns = levels + width;
        for (int i = 0; i < levels; i++) filter._covariance[i, i] = 0.0;
        int PowerOf(int column) => column < levels || column == columns - 1 ? -1 : interceptPower[column - levels];
        var states = new double[columns][];
        for (int c = 0; c < columns; c++)
        {
            states[c] = new double[filter._size];
            if (c < levels) states[c][c] = 1.0;
            else if (PowerOf(c) >= 0) filter.StartAtMean(states[c], 1.0);
        }

        var standard = new double[seen.Count(value => value) * columns];
        var gain = new double[filter._size];
        var heads = new double[columns];
        logs = 0.0;
        int row = 0;
        for (int t = 0; t < seen.Length; t++)
        {
            filter.Observe(gain, out double variance);
            if (seen[t])
            {
                logs += Math.Log(variance);
                double scale = 1.0 / Math.Sqrt(variance);
                for (int c = 0; c < columns; c++)
                {
                    bool given = c >= levels && PowerOf(c) < 0;
                    double error = (given ? data[t * width + c - levels] : 0.0) - filter.Combine(states[c], filter._stateAt);
                    // A column that is a response of the state enters the regression with its own sign, a given one with the
                    // error it leaves.
                    standard[row * columns + c] = (given ? error : -error) * scale;
                    filter.Move(states[c], gain, error / variance);
                }

                filter.ReduceCovariance(gain, variance);
                row++;
            }

            for (int c = 0; c < columns; c++) heads[c] = filter.SumLevels(states[c]);
            filter.Shift(filter._stateAt);
            for (int c = 0; c < columns; c++)
            {
                int power = PowerOf(c);
                filter.Regress(states[c], heads[c], power < 0 ? 0.0 : power == 0 ? 1.0 : t + 1.0);
            }

            filter.AdvanceCovariance();
        }

        return standard;
    }

    private double RegressionAt(double[][] regressors, int row)
    {
        double sum = 0.0;
        for (int k = 0; k < _model.Regression.Length; k++) sum += _model.Regression[k] * regressors[k][row];
        return sum;
    }

    private double InterceptAt(int time) => _model.Intercept + _model.InterceptSlope * (time + 1.0);

    // The stationary distribution of the ARMA part. The covariance of its state follows from its first column: P - T P T' = R R'
    // reads each entry off the one further down its diagonal.
    private void StartStationary()
    {
        int r = _form.States;
        double[]? first = SarimaxLikelihood.StationaryColumn(_ar, _impulse);
        if (first is null)
        {
            // Coefficients set by hand need not be stationary; there is then no such distribution, and the prior is diffuse.
            for (int i = 0; i < r; i++) _covariance[_arma + i, _arma + i] = DiffuseVariance * Math.Max(1.0, _model.Variance);
            return;
        }

        for (int i = r - 1; i >= 0; i--)
        {
            for (int j = r - 1; j >= i; j--)
            {
                double value = _ar[i] * _ar[j] * first[0] + _impulse[i] * _impulse[j];
                if (j + 1 < r) value += _ar[i] * first[j + 1] + _covariance[_arma + i + 1, _arma + j + 1] / Unit;
                if (i + 1 < r) value += _ar[j] * first[i + 1];
                _covariance[_arma + i, _arma + j] = _covariance[_arma + j, _arma + i] = value * Unit;
            }
        }

        StartAtMean(_state, InterceptAt(0));
    }

    // The mean the first intercept would keep the ARMA part at.
    private void StartAtMean(double[] state, double intercept)
    {
        double mean = intercept / (1.0 - _ar.Sum()), tail = 0.0;
        for (int i = _form.States - 1; i > 0; i--)
        {
            tail += _ar[i] * mean;
            state[_arma + i] = tail;
        }

        state[_arma] = mean;
    }

    // The innovation variance; a series fitted without error gets the smallest one that still can be divided by.
    private double Unit => _model.Variance > 0.0 ? _model.Variance : 1e-290;

    // The prediction of the next value, its variance, and P Z'.
    private double Observe(double[] gain, out double variance)
    {
        for (int i = 0; i < _size; i++)
        {
            double sum = _covariance[i, _at[_arma]];
            for (int k = 0; k < _form.D; k++) sum += _covariance[i, _at[k]];
            for (int j = 1; j <= _form.SeasonalD; j++) sum += _covariance[i, _at[_form.D + j * _form.Period - 1]];
            gain[i] = sum;
        }

        variance = Combine(gain, _at);
        return Combine(_state, _stateAt);
    }

    // Z x: the ARMA value, the differenced levels, and the values one season back.
    private double Combine(double[] x, int[] at)
    {
        double sum = x[at[_arma]];
        for (int k = 0; k < _form.D; k++) sum += x[at[k]];
        for (int j = 1; j <= _form.SeasonalD; j++) sum += x[at[_form.D + j * _form.Period - 1]];
        return sum;
    }

    private void MoveState(double[] gain, double step) => Move(_state, gain, step);

    private void Move(double[] state, double[] gain, double step)
    {
        for (int i = 0; i < _size; i++) state[_stateAt[i]] += gain[_at[i]] * step;
    }

    // What is already known has no gain, which with a long season is most of the state.
    private void ReduceCovariance(double[] gain, double variance)
    {
        int[] uncertain = Enumerable.Range(0, _size).Where(i => gain[i] != 0.0).ToArray();
        foreach (int i in uncertain)
        {
            double weight = gain[i] / variance;
            foreach (int j in uncertain) _covariance[i, j] -= weight * gain[j];
        }
    }

    private bool CovarianceEquals(double[,] other, int[] otherAt)
    {
        double tolerance = 1e-13 * Unit;
        for (int i = 0; i < _size; i++)
        {
            for (int j = 0; j < _size; j++)
            {
                if (Math.Abs(_covariance[_at[i], _at[j]] - other[otherAt[i], otherAt[j]]) > tolerance) return false;
            }
        }

        return true;
    }

    // x becomes T x. Innermost first: the seasonal differences build up from the ARMA value, the regular ones from them. The
    // order matters only while the prior does, in the first d + sD predictions.
    private void AdvanceState()
    {
        double head = SumLevels(_state);
        Shift(_stateAt);
        Regress(_state, head, InterceptAt(_time));
        _time++;
    }

    // The lagged levels take in the ARMA value, which is returned; its place is cleared for the one that comes in.
    private double SumLevels(double[] x)
    {
        int[] at = _stateAt;
        double head = x[at[_arma]], value = head;
        for (int j = _form.SeasonalD; j >= 1; j--)
        {
            int last = at[_form.D + j * _form.Period - 1];
            value = x[last] += value;
        }

        for (int k = _form.D - 1; k >= 0; k--) value = x[at[k]] += value;
        x[at[_arma]] = 0.0;
        return head;
    }

    private void Regress(double[] x, double head, double intercept)
    {
        foreach (int lag in _lags) x[_stateAt[_arma + lag]] += _ar[lag] * head;
        x[_stateAt[_arma]] += intercept;
    }

    // The ARMA elements move up one place and the lagged levels of each seasonal difference down one; the element that drops
    // out of a block makes room for the one that comes in.
    private void Shift(int[] at)
    {
        int first = at[_arma];
        Array.Copy(at, _arma + 1, at, _arma, _size - _arma - 1);
        at[_size - 1] = first;
        for (int j = 0; j < _form.SeasonalD; j++)
        {
            int offset = _form.D + j * _form.Period, last = at[offset + _form.Period - 1];
            Array.Copy(at, offset, at, offset + 1, _form.Period - 1);
            at[offset] = last;
        }
    }

    // P becomes T P T' + R R': the steps of AdvanceState on every column at once, then on every row.
    private void AdvanceCovariance()
    {
        double[,] p = _covariance;
        int arma = _at[_arma];
        var head = new double[_size];
        for (int i = 0; i < _size; i++)
        {
            head[i] = p[arma, i];
            p[arma, i] = 0.0;
        }

        var value = (double[])head.Clone();
        for (int j = _form.SeasonalD; j >= 1; j--)
        {
            int last = _at[_form.D + j * _form.Period - 1];
            for (int i = 0; i < _size; i++) value[i] = p[last, i] += value[i];
        }

        for (int k = _form.D - 1; k >= 0; k--)
        {
            int level = _at[k];
            for (int i = 0; i < _size; i++) value[i] = p[level, i] += value[i];
        }

        var before = (int[])_at.Clone();
        Shift(_at);
        foreach (int lag in _lags)
        {
            int row = _at[_arma + lag];
            double weight = _ar[lag];
            for (int i = 0; i < _size; i++) p[row, i] += weight * head[i];
        }

        for (int i = 0; i < _size; i++)
        {
            double first = p[i, arma], sum = first;
            for (int j = _form.SeasonalD; j >= 1; j--) sum = p[i, before[_form.D + j * _form.Period - 1]] += sum;
            for (int k = _form.D - 1; k >= 0; k--) sum = p[i, _at[k]] += sum;
            p[i, arma] = 0.0;
            if (first == 0.0) continue;
            foreach (int lag in _lags) p[i, _at[_arma + lag]] += _ar[lag] * first;
        }

        for (int i = 0; i < _impulse.Length; i++)
        {
            if (_impulse[i] == 0.0) continue;
            for (int j = 0; j < _impulse.Length; j++) p[_at[_arma + i], _at[_arma + j]] += Unit * _impulse[i] * _impulse[j];
        }
    }
}
