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
    private int _time;

    private SarimaxFilter(SarimaxParameters model)
    {
        _model = model;
        _form = model.Form;
        _ar = model.ArWeights();
        _lags = Enumerable.Range(0, _ar.Length).Where(i => _ar[i] != 0.0).ToArray();
        double[] ma = model.MaWeights();
        int r = _form.States;
        _impulse = new double[r];
        _impulse[0] = 1.0;
        for (int i = 1; i < r; i++) _impulse[i] = ma[i - 1];
        _arma = _form.Degree;
        _size = _arma + r;
        _state = new double[_size];
        _covariance = new double[_size, _size];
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
            double mean = (settled ? filter.Combine(filter._state) : filter.Observe(gain, out variance)) + filter.RegressionAt(regressors, t);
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
            if (observed)
            {
                filter.MoveState(gain, (series[t] - mean) / variance);
                filter.ReduceCovariance(gain, variance);
            }

            filter.AdvanceState();
            filter.AdvanceCovariance();
            settled = before is not null && filter.CovarianceEquals(before);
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
        for (int h = 0; h < steps; h++)
        {
            means[h] = ahead.Observe(gain, out variances[h]) + RegressionAt(regressors, h);
            ahead.AdvanceState();
            ahead.AdvanceCovariance();
        }

        return (means, variances);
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

        double mean = InterceptAt(0) / (1.0 - _ar.Sum()), tail = 0.0;
        for (int i = r - 1; i > 0; i--)
        {
            tail += _ar[i] * mean;
            _state[_arma + i] = tail;
        }

        _state[_arma] = mean;
    }

    // The innovation variance; a series fitted without error gets the smallest one that still can be divided by.
    private double Unit => _model.Variance > 0.0 ? _model.Variance : 1e-290;

    // The prediction of the next value, its variance, and P Z'.
    private double Observe(double[] gain, out double variance)
    {
        for (int i = 0; i < _size; i++)
        {
            double sum = _covariance[i, _arma];
            for (int k = 0; k < _form.D; k++) sum += _covariance[i, k];
            for (int j = 1; j <= _form.SeasonalD; j++) sum += _covariance[i, _form.D + j * _form.Period - 1];
            gain[i] = sum;
        }

        variance = Combine(gain);
        return Combine(_state);
    }

    // Z x: the ARMA value, the differenced levels, and the values one season back.
    private double Combine(double[] x)
    {
        double sum = x[_arma];
        for (int k = 0; k < _form.D; k++) sum += x[k];
        for (int j = 1; j <= _form.SeasonalD; j++) sum += x[_form.D + j * _form.Period - 1];
        return sum;
    }

    private void MoveState(double[] gain, double step)
    {
        for (int i = 0; i < _size; i++) _state[i] += gain[i] * step;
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

    private bool CovarianceEquals(double[,] other)
    {
        double tolerance = 1e-13 * Unit;
        for (int i = 0; i < _size; i++)
        {
            for (int j = 0; j < _size; j++)
            {
                if (Math.Abs(_covariance[i, j] - other[i, j]) > tolerance) return false;
            }
        }

        return true;
    }

    private void AdvanceState()
    {
        AdvanceVector(_state);
        _state[_arma] += InterceptAt(_time);
        _time++;
    }

    // P becomes T P T' + R R': T on every column at once, which works on whole rows, then on every row.
    private void AdvanceCovariance()
    {
        var head = new double[_size];
        int bytes = _size * sizeof(double);
        Buffer.BlockCopy(_covariance, _arma * bytes, head, 0, bytes);
        var value = (double[])head.Clone();
        for (int j = _form.SeasonalD - 1; j >= 0; j--)
        {
            int offset = _form.D + j * _form.Period, last = offset + _form.Period - 1;
            for (int i = 0; i < _size; i++) value[i] += _covariance[last, i];
            Buffer.BlockCopy(_covariance, offset * bytes, _covariance, (offset + 1) * bytes, (_form.Period - 1) * bytes);
            Buffer.BlockCopy(value, 0, _covariance, offset * bytes, bytes);
        }

        for (int k = _form.D - 1; k >= 0; k--)
        {
            for (int i = 0; i < _size; i++) value[i] = _covariance[k, i] += value[i];
        }

        Buffer.BlockCopy(_covariance, (_arma + 1) * bytes, _covariance, _arma * bytes, (_ar.Length - 1) * bytes);
        Array.Clear(_covariance, (_size - 1) * _size, _size);
        foreach (int lag in _lags)
        {
            for (int i = 0; i < _size; i++) _covariance[_arma + lag, i] += _ar[lag] * head[i];
        }

        for (int i = 0; i < _size; i++)
        {
            Buffer.BlockCopy(_covariance, i * bytes, value, 0, bytes);
            AdvanceVector(value);
            Buffer.BlockCopy(value, 0, _covariance, i * bytes, bytes);
        }

        for (int i = 0; i < _impulse.Length; i++)
        {
            if (_impulse[i] == 0.0) continue;
            for (int j = 0; j < _impulse.Length; j++) _covariance[_arma + i, _arma + j] += Unit * _impulse[i] * _impulse[j];
        }
    }

    // x becomes T x. Innermost first: the seasonal differences build up from the ARMA value, the regular ones from them. The
    // order matters only while the prior does, in the first d + sD predictions.
    private void AdvanceVector(double[] x)
    {
        double head = x[_arma], value = head;
        for (int j = _form.SeasonalD - 1; j >= 0; j--)
        {
            int offset = _form.D + j * _form.Period, last = offset + _form.Period - 1;
            value += x[last];
            Array.Copy(x, offset, x, offset + 1, _form.Period - 1);
            x[offset] = value;
        }

        for (int k = _form.D - 1; k >= 0; k--) value = x[k] += value;
        Array.Copy(x, _arma + 1, x, _arma, _ar.Length - 1);
        x[_size - 1] = 0.0;
        foreach (int lag in _lags) x[_arma + lag] += _ar[lag] * head;
    }
}
