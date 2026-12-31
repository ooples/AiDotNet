namespace AiDotNet.TimeSeries;

/// <summary>
/// The Kalman filter of a fitted seasonal ARIMA model on the levels of a series: the one-step prediction of every
/// observation from those before it, and forecasts with their variances. Missing values are stepped over.
/// </summary>
/// <remarks>
/// The state is Harvey's, with the lagged levels the differencing needs in front of the ARMA part, as in statsmodels. Those
/// start with an approximately diffuse prior: mean 0 and a variance of 1e6, or 1e6 times the innovation variance if larger.
/// Where rounding would spoil that, the filter takes the limit of an infinite variance instead.
/// </remarks>
internal sealed class SarimaxFilter
{
    private const double DiffuseVariance = 1e6;

    private const int SettleInterval = 16;

    // Stationary variance over innovation variance. The relative error of the first grows with this ratio, so its error in
    // units of the second grows with the square: about 2e-4 here, and more than the innovations themselves from 1e8 on.
    private const double LargestSpread = 1e6;

    // Prior variance over innovation variance, whose rounding error is about 2e-6 innovations here.
    private const double LargestPrior = 1e10;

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
    private readonly int[] _uncertainScratch;
    private int _time;

    private SarimaxFilter(SarimaxParameters model, double[]? ar = null, double[]? movingAverage = null)
    {
        _model = model;
        _form = model.Form;
        _ar = ar ?? model.ArWeights();
        _lags = Enumerable.Range(0, _ar.Length).Where(i => _ar[i] != 0.0).ToArray();
        double[] ma = movingAverage ?? model.MaWeights();
        int r = _form.States;
        _impulse = new double[r];
        _impulse[0] = 1.0;
        for (int i = 1; i < r; i++) _impulse[i] = ma[i - 1];
        _arma = _form.Degree;
        _size = _arma + r;
        _state = new double[_size];
        _covariance = new double[_size, _size];
        _at = new int[_size];
        _stateAt = new int[_size];
        for (int i = 0; i < _size; i++) _at[i] = _stateAt[i] = i;
        _uncertainScratch = new int[_size];
        double diffuse = DiffuseVariance * Math.Max(1.0, model.Variance);
        for (int i = 0; i < _arma; i++) _covariance[i, i] = diffuse;
        StartStationary();
    }

    // The initial levels have diffuse uncertainty. Its contribution depends only on the pattern of observed
    // rows and the differencing orders. Store a gain only when an observation identifies another initial level.
    internal static Dictionary<int, (double[] Gain, double Variance)> InitialLevels(SarimaxForm form, double[] series)
    {
        var levels = new Dictionary<int, (double[], double)>();
        if (form.Degree == 0) return levels;
        var zero = new double[form.States];
        var diffuse = new SarimaxFilter(new SarimaxParameters(form), zero, zero);
        Array.Clear(diffuse._impulse, 0, diffuse._impulse.Length);
        Array.Clear(diffuse._covariance, 0, diffuse._covariance.Length);
        for (int i = 0; i < form.Degree; i++) diffuse._covariance[i, i] = 1.0;
        var gain = new double[diffuse._size];
        for (int t = 0; t < series.Length && levels.Count < form.Degree; t++)
        {
            if (!double.IsNaN(series[t]))
            {
                diffuse.Observe(gain, out double variance);
                if (variance > 1e-10)
                {
                    levels.Add(t, ((double[])gain.Clone(), variance));
                    diffuse.ReduceCovariance(gain, variance);
                }
            }
            diffuse.AdvanceCovariance();
        }
        return levels;
    }

    // Exact diffuse Kalman filter. Whiten the response and every design column with the same innovations.
    // Missing rows advance time without conditioning. Diffuse updates identify a level but contribute no residual.
    internal static double WhitenObserved(SarimaxForm form, double[] ar, double[] ma, double[] series,
        double[][] regressors, int[] powers, Dictionary<int, (double[] Gain, double Variance)> levels, double[] output)
    {
        double logs = 0.0;
        int columns = powers.Length + 1;
        for (int c = 0; c < columns; c++)
        {
            bool response = c == powers.Length;
            int power = response ? -1 : powers[c];
            var parameters = new SarimaxParameters(form)
            {
                Variance = 1.0,
                // For a state intercept, filtering zero observations with a negative input yields the positive response.
                Intercept = power == 0 ? -1.0 : 0.0,
                InterceptSlope = power == 1 ? -1.0 : 0.0,
            };
            var filter = new SarimaxFilter(parameters, ar, ma);
            for (int i = 0; i < form.Degree; i++) filter._covariance[i, i] = 0.0;
            var gain = new double[filter._size];
            int row = 0;
            for (int t = 0; t < series.Length; t++)
            {
                if (!double.IsNaN(series[t]))
                {
                    double value = response ? series[t] : power >= 0 ? 0.0 : regressors[c][t];
                    double error = value - filter.Observe(gain, out double variance);
                    if (levels.TryGetValue(t, out var level))
                    {
                        filter.IdentifyLevel(level.Gain, level.Variance, error, gain, variance);
                        if (response) logs += Math.Log(level.Variance);
                    }
                    else
                    {
                        if (!(variance > 0.0)) return double.NaN;
                        output[row++ * columns + c] = error / Math.Sqrt(variance);
                        if (response) logs += Math.Log(variance);
                        filter.MoveState(gain, error / variance);
                        filter.ReduceCovariance(gain, variance);
                    }
                }
                filter.AdvanceState();
                filter.AdvanceCovariance();
            }
        }
        return logs;
    }

    // Conditions on an observation that settles an initial level, as the variance of that level tends to infinity.
    private void IdentifyLevel(double[] levelGain, double levelVariance, double error, double[] gain, double variance)
    {
        MoveState(levelGain, error / levelVariance);
        // Finite part of P - P Z' (Z P Z')^-1 Z P.
        for (int i = 0; i < _size; i++)
        {
            double weight = levelGain[i] / levelVariance;
            for (int j = 0; j < _size; j++)
            {
                double other = levelGain[j] / levelVariance;
                _covariance[i, j] += weight * (variance * other - gain[j]) - gain[i] * other;
            }
        }
    }

    // The filter once its start is settled, and the time of the row after that; null if the start of the prior serves, as it does in
    // statsmodels. For a series that is nearly regular it does not: the rounding errors its large variance leaves in the
    // covariance outweigh the innovations. The unknown levels are settled first. A regular series is also fitted with roots
    // next to the unit circle, whose stationary variance is just as large, so in the conditional start the next values take
    // the place of that distribution, as in a conditional likelihood.
    private static (SarimaxFilter Filter, int Next)? AfterStart(SarimaxFilter prior, SarimaxParameters model, double[] series, double[][] regressors, bool conditional)
    {
        SarimaxForm form = model.Form;
        double spread = Enumerable.Range(prior._arma, form.States).Max(i => prior._covariance[i, i]) / prior.Unit;
        bool vague = form.Degree > 0 && DiffuseVariance * Math.Max(1.0, model.Variance) / prior.Unit > LargestPrior;
        if (conditional ? spread < LargestSpread : !vague) return null;
        int last = -1;
        var levels = InitialLevels(form, series);
        if (levels.Count < form.Degree) return null;
        if (levels.Count > 0) last = levels.Keys.Max();
        if (conditional && (series.Length <= last + form.States || series.Take(last + form.States + 1).Any(double.IsNaN))) return null;

        var filter = new SarimaxFilter(model);
        for (int i = 0; i < form.Degree; i++) filter._covariance[i, i] = 0.0;
        int given = last + 1;
        if (conditional)
        {
            last += form.States;
            Array.Clear(filter._state, 0, filter._size);
        }

        var gain = new double[filter._size];
        for (int t = 0; t <= last; t++)
        {
            if (conditional && t == given)
            {
                // The levels are the values before this one, and no innovation has been seen yet.
                Array.Clear(filter._covariance, 0, filter._covariance.Length);
                filter.AddInnovation();
            }

            if (!double.IsNaN(series[t]))
            {
                double error = series[t] - filter.RegressionAt(regressors, t) - filter.Observe(gain, out double variance);
                if (levels.TryGetValue(t, out var level))
                {
                    filter.IdentifyLevel(level.Gain, level.Variance, error, gain, variance);
                }
                else if (variance > 0.0)
                {
                    // Conditioning takes a value as given, with an innovation of 0: only the value itself moves. As an
                    // innovation, the difference from the prior's mean would stay in the moving-average part, for good
                    // with a root next to the unit circle. Nothing is left unknown either way.
                    if (conditional) filter._state[filter._stateAt[filter._arma]] += error;
                    else filter.MoveState(gain, error / variance);
                    filter.ReduceCovariance(gain, variance);
                }
            }

            filter.AdvanceState();
            filter.AdvanceCovariance();
        }

        return (filter, last + 1);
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
        var starts = new[] { AfterStart(filter, model, series, regressors, conditional: false), AfterStart(filter, model, series, regressors, conditional: true) };

        // Between observations the covariance does not depend on the values, and it settles: from then on only the state is
        // carried forward, until a missing value disturbs it. Comparing costs as much as a step, so it is done now and then.
        bool settled = false;
        for (int t = 0; t < series.Length; t++)
        {
            foreach (var start in starts)
            {
                if (start is not { } known || known.Next != t) continue;
                filter = known.Filter.TakeOver(filter);
                settled = false;
            }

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

        foreach (var start in starts)
            if (start is { } last && last.Next == series.Length) filter = last.Filter.TakeOver(filter);
        return filter;
    }

    // Goes on in the place of another filter of the same series, and keeps the predictions that one has made.
    private SarimaxFilter TakeOver(SarimaxFilter earlier)
    {
        (Fitted, FittedVariance) = (earlier.Fitted, earlier.FittedVariance);
        return this;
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

    private void MoveState(double[] gain, double step)
    {
        for (int i = 0; i < _size; i++) _state[_stateAt[i]] += gain[_at[i]] * step;
    }

    // What is already known has no gain, which with a long season is most of the state.
    private void ReduceCovariance(double[] gain, double variance)
    {
        int count = 0;
        for (int i = 0; i < _size; i++)
        {
            if (gain[i] != 0.0) _uncertainScratch[count++] = i;
        }
        double invVar = 1.0 / variance;
        for (int a = 0; a < count; a++)
        {
            int i = _uncertainScratch[a];
            double weight = gain[i] * invVar;
            for (int b = 0; b < count; b++)
            {
                int j = _uncertainScratch[b];
                _covariance[i, j] -= weight * gain[j];
            }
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
        double[] x = _state;
        int[] at = _stateAt;
        double head = x[at[_arma]], value = head;
        for (int j = _form.SeasonalD; j >= 1; j--)
        {
            int last = at[_form.D + j * _form.Period - 1];
            value = x[last] += value;
        }

        for (int k = _form.D - 1; k >= 0; k--) value = x[at[k]] += value;
        x[at[_arma]] = 0.0;
        Shift(at);
        foreach (int lag in _lags) x[at[_arma + lag]] += _ar[lag] * head;
        x[at[_arma]] += InterceptAt(_time);
        _time++;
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

        AddInnovation();
    }

    private void AddInnovation()
    {
        for (int i = 0; i < _impulse.Length; i++)
        {
            if (_impulse[i] == 0.0) continue;
            for (int j = 0; j < _impulse.Length; j++) _covariance[_at[_arma + i], _at[_arma + j]] += Unit * _impulse[i] * _impulse[j];
        }
    }
}
