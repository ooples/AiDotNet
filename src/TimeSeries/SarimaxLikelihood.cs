namespace AiDotNet.TimeSeries;

/// <summary>
/// The exact Gaussian likelihood of a seasonal ARIMA model with regressors, as a function of its ARMA coefficients only:
/// the regression coefficients and the innovation variance take their best values for each set of ARMA coefficients.
/// </summary>
/// <remarks>
/// <para>
/// The differenced series is filtered with Chandrasekhar recursions (Morf, Sidhu and Kailath 1974), which cost O(states)
/// per observation, so a season of hundreds of steps stays affordable. The state form is Harvey's, as in statsmodels.
/// </para>
/// <para>
/// A missing observation is an unknown added to the regression: a column that is 1 at its time. Integrating it out turns
/// the likelihood of the completed series into the exact one of the observed values, through the determinant of those
/// columns (Gómez, Maravall and Peña 1999). Its cost grows with the square of the number of missing values.
/// </para>
/// <para>
/// With many of them the levels are filtered instead (<see cref="SarimaxFilter.Standardised"/>), which steps over a missing
/// value. The unknowns are then the d + sD levels before the first time (de Jong 1991), whatever the number of missing
/// values, and the likelihood is the same. An unknown the observed values say nothing about is left out of either form.
/// </para>
/// </remarks>
internal sealed class SarimaxLikelihood
{
    private readonly SarimaxForm _form;
    private readonly int _rows, _regressors;

    // The columns that are integrated out, which come first (missing values, or the levels before the first time), and how many
    // of them the observed values determine.
    private readonly int _unknown, _determined;

    // One row per time: the missing-value columns, the regressors, then the series, differenced; or, when the levels are
    // filtered, the regressors and the series as they are, with the times that have a value.
    private readonly double[] _data;
    private readonly bool[]? _seen;
    private readonly int _columns;

    // For each regressor, the intercept of the state equation it stands for (column = its response), or -1.
    private readonly int[] _interceptPower;

    /// <param name="form">The orders.</param>
    /// <param name="series">The series; NaN where a value is missing.</param>
    /// <param name="regressors">Columns on the scale of the series, as long as it.</param>
    /// <param name="interceptPowers">
    /// State intercepts, as SARIMAX's trend: 0 for a constant, 1 for the time index counted from 1. They follow the regressors.
    /// </param>
    /// <param name="filterLevels">Whether to filter the levels; null takes the form that costs less.</param>
    internal SarimaxLikelihood(
        SarimaxForm form, double[] series, double[][] regressors, int[] interceptPowers, bool? filterLevels = null)
    {
        _form = form;
        int[] gaps = Enumerable.Range(0, series.Length).Where(t => double.IsNaN(series[t])).ToArray();
        bool[] seen = Array.ConvertAll(series, value => !double.IsNaN(value));
        int count = series.Length - gaps.Length;
        _regressors = regressors.Length + interceptPowers.Length;
        _interceptPower = Enumerable.Repeat(-1, regressors.Length).Concat(interceptPowers).ToArray();
        int known = gaps.Length == 0 ? Math.Min(form.Degree, count) : form.KnownLevels(seen);
        Observed = count - known;
        if (filterLevels ?? FilteringCostsLess(form, gaps.Length, _regressors + 1))
        {
            _seen = seen;
            _rows = count;
            (_unknown, _determined) = (form.Degree, known);
            _columns = _unknown + _regressors + 1;
            _data = Levels(form, series, regressors, seen);
            return;
        }

        _rows = Math.Max(series.Length - form.Degree, 0);
        (_unknown, _determined) = (gaps.Length, _rows - Observed);
        _columns = _unknown + _regressors + 1;
        _data = new double[_rows * _columns];

        void Put(int column, double[] values)
        {
            double[] differenced = form.Difference(values);
            for (int t = 0; t < _rows; t++) _data[t * _columns + column] = differenced[t];
        }

        for (int k = 0; k < gaps.Length; k++)
        {
            var unit = new double[series.Length];
            unit[gaps[k]] = 1.0;
            Put(k, unit);
        }

        for (int k = 0; k < regressors.Length; k++) Put(_unknown + k, regressors[k]);
        Put(_columns - 1, Array.ConvertAll(series, value => double.IsNaN(value) ? 0.0 : value));
    }

    /// <summary>The number of observed values the likelihood is over: those left once the unknown levels are determined.</summary>
    internal int Observed { get; }

    // Multiplications per time, roughly: orthogonalising the columns, and moving each of them and the covariance on.
    private static bool FilteringCostsLess(SarimaxForm form, int missing, int columns)
    {
        double all = missing + columns, some = form.Degree + columns, size = form.Degree + form.States;
        return 4.0 * some * some + 3.0 * size * some + 4.0 * size * size + 200.0 < 4.0 * all * all + 3.0 * form.States * all;
    }

    // The regressors (without those that stand for a state intercept) and the series, by row. What differencing removes makes
    // no difference, so the size of the first observed level is taken out where there is some, for accuracy.
    private double[] Levels(SarimaxForm form, double[] series, double[][] regressors, bool[] seen)
    {
        int width = _regressors + 1, first = Array.IndexOf(seen, true);
        var data = new double[series.Length * width];
        void Put(int column, double[] values)
        {
            double origin = form.Degree > 0 && first >= 0 ? values[first] : 0.0;
            for (int t = 0; t < values.Length; t++) if (seen[t]) data[t * width + column] = values[t] - origin;
        }

        for (int k = 0; k < regressors.Length; k++) Put(k, regressors[k]);
        Put(width - 1, series);
        return data;
    }

    /// <summary>The outcome of one evaluation.</summary>
    internal struct Point
    {
        internal double LogLikelihood;
        internal double Variance;
        internal double[] Regression;
    }

    /// <summary>The state intercept's effect on the differenced series: the mean its recursion passes through.</summary>
    private double[] InterceptResponse(double[] ar, int power)
    {
        int r = ar.Length;
        double Intercept(int t) => power == 0 ? 1.0 : t + 1.0;

        // The state starts at the mean the first intercept would keep it at: m = T m + c.
        double first = Intercept(0) / (1.0 - ar.Sum());
        var mean = new double[r];
        double tail = 0.0;
        for (int i = r - 1; i > 0; i--)
        {
            tail += ar[i] * first;
            mean[i] = tail;
        }

        mean[0] = first;
        var response = new double[_rows];
        int degree = _form.Degree;
        for (int t = 0; t < _rows + degree; t++)
        {
            // The differencing consumes the first times, but the state equation has run through them.
            if (t >= degree) response[t - degree] = mean[0];
            Advance(ar, mean);
            mean[0] += Intercept(t);
        }

        return response;
    }

    // x becomes T x of Harvey's form: x_i = a_i x_0 + x_(i+1).
    private static void Advance(double[] ar, double[] x)
    {
        double head = x[0];
        int last = x.Length - 1;
        for (int i = 0; i < last; i++) x[i] = ar[i] * head + x[i + 1];
        x[last] = ar[last] * head;
    }

    /// <summary>The first column of the stationary state covariance (unit innovation variance); null without one.</summary>
    internal static double[]? StationaryColumn(double[] ar, double[] impulse)
    {
        int r = ar.Length;
        int p = r;
        while (p > 0 && ar[p - 1] == 0.0) p--;

        // Autocovariances of the pure autoregression, by the step-down recursion through its partial autocorrelations.
        int span = 2 * r + 1;
        var pure = new double[span + 1];
        pure[0] = 1.0;
        if (p > 0)
        {
            var stages = new double[p][];
            var current = new double[p];
            Array.Copy(ar, current, p);
            double variance = 1.0;
            for (int k = p - 1; k >= 0; k--)
            {
                stages[k] = current;
                double partial = current[k], rest = 1.0 - partial * partial;
                if (!(rest > 0.0)) return null;
                variance /= rest;
                var lower = new double[k];
                for (int i = 0; i < k; i++) lower[i] = (current[i] + partial * current[k - 1 - i]) / rest;
                current = lower;
            }

            pure[0] = variance;
            for (int k = 1; k <= span; k++)
            {
                double[] weights = stages[Math.Min(k, p) - 1];
                double sum = 0.0;
                for (int i = 0; i < weights.Length; i++) if (weights[i] != 0.0) sum += weights[i] * pure[k - 1 - i];
                pure[k] = sum;
            }
        }

        int[] ma = Enumerable.Range(0, r).Where(i => impulse[i] != 0.0).ToArray();
        var covariance = new double[r + 1];
        for (int h = 0; h <= r; h++)
            foreach (int i in ma)
                foreach (int j in ma)
                    covariance[h] += impulse[i] * impulse[j] * pure[Math.Abs(h + j - i)];

        int[] lags = Enumerable.Range(0, r).Where(i => ar[i] != 0.0).ToArray();
        var psi = new double[r];
        for (int h = 0; h < r; h++)
        {
            psi[h] = impulse[h];
            foreach (int lag in lags) if (lag < h) psi[h] += ar[lag] * psi[h - 1 - lag];
        }

        var column = new double[r];
        for (int i = 0; i < r; i++)
        {
            foreach (int j in lags) if (j >= i) column[i] += ar[j] * covariance[j - i + 1];
            foreach (int j in ma) if (j >= i) column[i] += impulse[j] * psi[j - i];
        }

        return column;
    }

    /// <summary>The likelihood at a stationary set of lag weights (as <see cref="SarimaxForm.Product"/> gives them).</summary>
    internal Point Evaluate(double[] ar, double[] ma)
    {
        var failed = new Point { LogLikelihood = double.NegativeInfinity, Regression = Array.Empty<double>() };
        int r = ar.Length, columns = _columns;
        if (Observed <= _regressors) return failed;
        var impulse = new double[r];
        impulse[0] = 1.0;
        for (int i = 1; i < r; i++) impulse[i] = ma[i - 1];
        double[]? gain = StationaryColumn(ar, impulse);
        if (gain is null) return failed;
        if (_seen is not null)
        {
            double[] errors = SarimaxFilter.Standardised(_form, ar, ma, _data, _seen, _interceptPower, out double sum);
            return Regress(errors, sum);
        }

        double[] data = _data;
        for (int k = 0; k < _regressors; k++)
        {
            if (_interceptPower[k] < 0) continue;
            if (ReferenceEquals(data, _data)) data = (double[])_data.Clone();
            double[] response = InterceptResponse(ar, _interceptPower[k]);
            for (int t = 0; t < _rows; t++) data[t * columns + _unknown + k] = response[t];
        }

        // Chandrasekhar: the predicted covariance starts stationary, so each update of it has rank one.
        double variance = gain[0];
        if (!(variance > 0.0)) return failed;
        Advance(ar, gain);
        var change = (double[])gain.Clone();
        double weight = -1.0 / variance, logs = 0.0, start = variance;
        bool settled = false;
        var state = new double[r * columns];
        var standard = new double[_rows * columns];
        for (int t = 0; t < _rows; t++)
        {
            double scale = 1.0 / Math.Sqrt(variance);
            logs += Math.Log(variance);
            for (int c = 0; c < columns; c++)
            {
                int offset = c * r;
                double head = state[offset], error = data[t * columns + c] - head;
                standard[t * columns + c] = error * scale;
                double step = error / variance;
                for (int i = 0; i < r - 1; i++) state[offset + i] = ar[i] * head + state[offset + i + 1] + gain[i] * step;
                state[offset + r - 1] = ar[r - 1] * head + gain[r - 1] * step;
            }

            if (settled) continue;
            double lead = change[0];
            double next = variance + lead * lead * weight;
            if (!(next > 0.0)) return failed;
            Advance(ar, change);
            double shift = weight * lead, size = 0.0;
            for (int i = 0; i < r; i++) gain[i] += change[i] * shift;
            double back = lead / next;
            for (int i = 0; i < r; i++)
            {
                change[i] -= gain[i] * back;
                size = Math.Max(size, Math.Abs(change[i]));
            }

            weight += weight * weight * lead * lead / variance;
            variance = next;
            settled = size * size * Math.Abs(weight) < 1e-17 * start;
        }

        return Regress(standard, logs);
    }

    // Least squares of the standardised series on the standardised columns, by modified Gram-Schmidt. The columns that are
    // integrated out come first, so the diagonal of the triangular factor gives their determinant on its own. One that depends
    // on those before it adds nothing the observed values can tell apart, and is left out; which ones do does not depend on the
    // coefficients, so that changes the likelihood by a constant only.
    private Point Regress(double[] z, double logs)
    {
        int columns = _columns, k = columns - 1, determined = 0;
        var failed = new Point { LogLikelihood = double.NegativeInfinity, Regression = Array.Empty<double>() };
        var upper = new double[columns, columns];
        for (int c = 0; c < columns; c++)
        {
            double before = 0.0;
            for (int t = 0; t < _rows; t++) before += z[t * columns + c] * z[t * columns + c];
            for (int pass = 0; pass < 2; pass++)
            {
                for (int j = 0; j < Math.Min(c, k); j++)
                {
                    if (upper[j, j] == 0.0) continue;
                    double dot = 0.0;
                    for (int t = 0; t < _rows; t++) dot += z[t * columns + j] * z[t * columns + c];
                    for (int t = 0; t < _rows; t++) z[t * columns + c] -= dot * z[t * columns + j];
                    upper[j, c] += dot;
                }
            }

            double sum = 0.0;
            for (int t = 0; t < _rows; t++) sum += z[t * columns + c] * z[t * columns + c];
            double norm = Math.Sqrt(sum);
            if (sum <= 1e-26 * before) norm = 0.0;
            upper[c, c] = norm;
            if (c == k) break;
            if (c == _unknown && determined != _determined) return failed;
            if (!(sum > 1e-20 * before) || before == 0.0)
            {
                if (c >= _unknown) return failed;
                upper[c, c] = 0.0;
                continue;
            }

            if (c < _unknown) determined++;
            for (int t = 0; t < _rows; t++) z[t * columns + c] /= norm;
        }

        if (_regressors == 0 && determined != _determined) return failed;
        var solution = new double[k];
        for (int j = k - 1; j >= _unknown; j--)
        {
            double sum = upper[j, k];
            for (int i = j + 1; i < k; i++) sum -= upper[j, i] * solution[i];
            solution[j] = sum / upper[j, j];
        }

        for (int j = 0; j < _unknown; j++) if (upper[j, j] > 0.0) logs += 2.0 * Math.Log(upper[j, j]);
        double variance = upper[k, k] * upper[k, k] / Observed;
        double likelihood = -0.5 * (Observed * (Math.Log(2.0 * Math.PI) + 1.0 + Math.Log(variance)) + logs);
        return new Point
        {
            // A series the regression explains without error has no likelihood to maximise: its density is unbounded.
            LogLikelihood = variance == 0.0 ? double.PositiveInfinity : double.IsNaN(likelihood) ? double.NegativeInfinity : likelihood,
            Variance = variance,
            Regression = solution.Skip(_unknown).ToArray(),
        };
    }
}
