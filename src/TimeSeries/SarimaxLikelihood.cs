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
/// With gaps the exact diffuse Kalman filter advances past unobserved rows without allocating a design column per gap.
/// </para>
/// </remarks>
internal sealed class SarimaxLikelihood
{
    private readonly SarimaxForm _form;
    private readonly int _rows, _regressors;
    private readonly Dictionary<int, (double[] Gain, double Variance)>? _levels;
    private readonly double[] _series;
    private readonly double[][] _inputs;

    // Differenced regressors and response for the complete-data fast path.
    private readonly double[] _data;
    private readonly int _columns;

    // For each regressor, the intercept of the state equation it stands for (column = its response), or -1.
    private readonly int[] _interceptPower;

    // Reusable scratch buffers for Evaluate() and StationaryColumn() to avoid per-evaluation allocations.
    private readonly double[] _impulseScratch;
    private readonly double[] _changeScratch;
    private readonly double[] _stateScratch;
    private readonly double[] _standardScratch;
    private readonly double[,] _upperScratch;
    private readonly double[] _pureScratch;
    private readonly double[] _covScratch;
    private readonly double[] _psiScratch;
    private readonly double[] _colScratch;
    private readonly int[] _maIdxScratch;
    private readonly int[] _lagIdxScratch;
    private readonly double[] _stagesFlatScratch;
    private double[]? _dataScratch;

    /// <param name="form">The orders.</param>
    /// <param name="series">The series; NaN where a value is missing.</param>
    /// <param name="regressors">Columns on the scale of the series, as long as it.</param>
    /// <param name="interceptPowers">
    /// State intercepts, as SARIMAX's trend: 0 for a constant, 1 for the time index counted from 1. They follow the regressors.
    /// </param>
    internal SarimaxLikelihood(SarimaxForm form, double[] series, double[][] regressors, int[] interceptPowers)
    {
        _form = form;
        _series = series;
        _inputs = regressors;
        _regressors = regressors.Length + interceptPowers.Length;
        _columns = _regressors + 1;
        _interceptPower = new int[_regressors];
        for (int i = 0; i < regressors.Length; i++) _interceptPower[i] = -1;
        for (int i = 0; i < interceptPowers.Length; i++) _interceptPower[regressors.Length + i] = interceptPowers[i];

        int r = form.States;
        _impulseScratch = new double[r];
        _changeScratch = new double[r];
        _stateScratch = new double[r * _columns];
        _upperScratch = new double[_columns, _columns];
        _pureScratch = new double[2 * r + 2];
        _covScratch = new double[r + 1];
        _psiScratch = new double[r];
        _colScratch = new double[r];
        _maIdxScratch = new int[r];
        _lagIdxScratch = new int[r];
        int maxArOrder = form.P + form.SeasonalP * form.Period;
        _stagesFlatScratch = maxArOrder > 0 ? new double[maxArOrder * (maxArOrder + 1) / 2] : Array.Empty<double>();

        if (Array.Exists(series, double.IsNaN))
        {
            _levels = SarimaxFilter.InitialLevels(form, series);
            int nonNaN = 0;
            for (int i = 0; i < series.Length; i++) if (!double.IsNaN(series[i])) nonNaN++;
            _rows = nonNaN - _levels.Count;
            _data = Array.Empty<double>();
            _standardScratch = new double[_rows * _columns];
            return;
        }
        _rows = Math.Max(series.Length - form.Degree, 0);
        _data = new double[_rows * _columns];
        _standardScratch = new double[_rows * _columns];

        void Put(int column, double[] values)
        {
            double[] differenced = form.Difference(values);
            for (int t = 0; t < _rows; t++) _data[t * _columns + column] = differenced[t];
        }

        for (int k = 0; k < regressors.Length; k++) Put(k, regressors[k]);
        Put(_columns - 1, series);
    }

    /// <summary>The number of observed values the likelihood is over.</summary>
    internal int Observed => _rows;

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
        var pure = new double[2 * r + 2];
        var cov = new double[r + 1];
        var psi = new double[r];
        var col = new double[r];
        var maIdx = new int[r];
        var lagIdx = new int[r];
        int p = r;
        while (p > 0 && ar[p - 1] == 0.0) p--;
        var stagesFlat = p > 0 ? new double[p * (p + 1) / 2] : Array.Empty<double>();
        return StationaryColumnCore(ar, impulse, pure, cov, psi, col, maIdx, lagIdx, stagesFlat) ? col : null;
    }

    private static bool StationaryColumnCore(
        double[] ar, double[] impulse,
        double[] pure, double[] covariance, double[] psi, double[] column,
        int[] maIdx, int[] lagIdx, double[] stagesFlat)
    {
        int r = ar.Length;
        int p = r;
        while (p > 0 && ar[p - 1] == 0.0) p--;

        // Autocovariances of the pure autoregression, by the step-down recursion through its partial autocorrelations.
        int span = 2 * r + 1;
        pure[0] = 1.0;
        if (p > 0)
        {
            // Store stage k (length k + 1) at offset k * (k + 1) / 2 in stagesFlat.
            int topOffset = (p - 1) * p / 2;
            Array.Copy(ar, 0, stagesFlat, topOffset, p);
            double variance = 1.0;
            for (int k = p - 1; k >= 0; k--)
            {
                int curOffset = k * (k + 1) / 2;
                double partial = stagesFlat[curOffset + k], rest = 1.0 - partial * partial;
                if (!(rest > 0.0)) return false;
                variance /= rest;
                if (k > 0)
                {
                    int lowerOffset = (k - 1) * k / 2;
                    double invRest = 1.0 / rest;
                    for (int i = 0; i < k; i++)
                    {
                        stagesFlat[lowerOffset + i] = (stagesFlat[curOffset + i] + partial * stagesFlat[curOffset + k - 1 - i]) * invRest;
                    }
                }
            }

            pure[0] = variance;
            for (int k = 1; k <= span; k++)
            {
                int len = Math.Min(k, p);
                int wOffset = (len - 1) * len / 2;
                double sum = 0.0;
                for (int i = 0; i < len; i++)
                {
                    double w = stagesFlat[wOffset + i];
                    if (w != 0.0) sum += w * pure[k - 1 - i];
                }
                pure[k] = sum;
            }
        }
        else
        {
            Array.Clear(pure, 1, span);
        }

        int maCount = 0;
        for (int i = 0; i < r; i++) if (impulse[i] != 0.0) maIdx[maCount++] = i;
        Array.Clear(covariance, 0, r + 1);
        for (int h = 0; h <= r; h++)
        {
            double cSum = 0.0;
            for (int a = 0; a < maCount; a++)
            {
                int i = maIdx[a];
                double impI = impulse[i];
                for (int b = 0; b < maCount; b++)
                {
                    int j = maIdx[b];
                    cSum += impI * impulse[j] * pure[Math.Abs(h + j - i)];
                }
            }
            covariance[h] = cSum;
        }

        int lagCount = 0;
        for (int i = 0; i < r; i++) if (ar[i] != 0.0) lagIdx[lagCount++] = i;
        for (int h = 0; h < r; h++)
        {
            double val = impulse[h];
            for (int a = 0; a < lagCount; a++)
            {
                int lag = lagIdx[a];
                if (lag < h) val += ar[lag] * psi[h - 1 - lag];
                else break;
            }
            psi[h] = val;
        }

        for (int i = 0; i < r; i++)
        {
            double val = 0.0;
            for (int a = 0; a < lagCount; a++)
            {
                int j = lagIdx[a];
                if (j >= i) val += ar[j] * covariance[j - i + 1];
            }
            for (int a = 0; a < maCount; a++)
            {
                int j = maIdx[a];
                if (j >= i) val += impulse[j] * psi[j - i];
            }
            column[i] = val;
        }

        return true;
    }

    /// <summary>The likelihood at a stationary set of lag weights (as <see cref="SarimaxForm.Product"/> gives them).</summary>
    internal Point Evaluate(double[] ar, double[] ma)
    {
        var failed = new Point { LogLikelihood = double.NegativeInfinity, Regression = Array.Empty<double>() };
        int r = ar.Length, columns = _columns;
        if (Observed <= _regressors) return failed;
        double[] impulse = _impulseScratch;
        impulse[0] = 1.0;
        for (int i = 1; i < r; i++) impulse[i] = ma[i - 1];
        if (!StationaryColumnCore(ar, impulse, _pureScratch, _covScratch, _psiScratch, _colScratch, _maIdxScratch, _lagIdxScratch, _stagesFlatScratch))
            return failed;
        double[] gain = _colScratch;
        if (_levels is not null)
        {
            Array.Clear(_standardScratch, 0, _standardScratch.Length);
            double determinant = SarimaxFilter.WhitenObserved(_form, ar, ma, _series, _inputs, _interceptPower, _levels, _standardScratch);
            return double.IsNaN(determinant) ? failed : Regress(_standardScratch, determinant);
        }

        double[] data = _data;
        for (int k = 0; k < _regressors; k++)
        {
            if (_interceptPower[k] < 0) continue;
            if (ReferenceEquals(data, _data))
            {
                _dataScratch ??= new double[_data.Length];
                Array.Copy(_data, _dataScratch, _data.Length);
                data = _dataScratch;
            }
            double[] response = InterceptResponse(ar, _interceptPower[k]);
            for (int t = 0; t < _rows; t++) data[t * columns + k] = response[t];
        }

        // Chandrasekhar: the predicted covariance starts stationary, so each update of it has rank one.
        double variance = gain[0];
        if (!(variance > 0.0)) return failed;
        Advance(ar, gain);
        double[] change = _changeScratch;
        Array.Copy(gain, change, r);
        double weight = -1.0 / variance, logs = 0.0, start = variance;
        bool settled = false;
        double[] state = _stateScratch;
        Array.Clear(state, 0, state.Length);
        double[] standard = _standardScratch;
        for (int t = 0; t < _rows; t++)
        {
            double invVar = 1.0 / variance;
            double scale = Math.Sqrt(invVar);
            logs += Math.Log(variance);
            int rowBase = t * columns;
            for (int c = 0; c < columns; c++)
            {
                int offset = c * r;
                double head = state[offset], error = data[rowBase + c] - head;
                standard[rowBase + c] = error * scale;
                double step = error * invVar;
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
                double absChange = Math.Abs(change[i]);
                if (absChange > size) size = absChange;
            }

            weight += weight * weight * lead * lead * invVar;
            variance = next;
            settled = size * size * Math.Abs(weight) < 1e-17 * start;
        }

        return Regress(standard, logs);
    }

    // Least squares of the standardised series on the standardised columns, by modified Gram-Schmidt.
    private Point Regress(double[] z, double logs)
    {
        int columns = _columns, k = columns - 1;
        double[,] upper = _upperScratch;
        Array.Clear(upper, 0, upper.Length);
        for (int c = 0; c < columns; c++)
        {
            double before = 0.0;
            for (int t = 0; t < _rows; t++) before += z[t * columns + c] * z[t * columns + c];
            for (int pass = 0; pass < 2; pass++)
            {
                for (int j = 0; j < Math.Min(c, k); j++)
                {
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
            if (!(sum > 1e-20 * before) || before == 0.0)
                return new Point { LogLikelihood = double.NegativeInfinity, Regression = Array.Empty<double>() };
            for (int t = 0; t < _rows; t++) z[t * columns + c] /= norm;
        }

        var solution = new double[k];
        for (int j = k - 1; j >= 0; j--)
        {
            double sum = upper[j, k];
            for (int i = j + 1; i < k; i++) sum -= upper[j, i] * solution[i];
            solution[j] = sum / upper[j, j];
        }

        double variance = upper[k, k] * upper[k, k] / Observed;
        double likelihood = -0.5 * (Observed * (Math.Log(2.0 * Math.PI) + 1.0 + Math.Log(variance)) + logs);
        return new Point
        {
            // A series the regression explains without error has no likelihood to maximise: its density is unbounded.
            LogLikelihood = variance == 0.0 ? double.PositiveInfinity : double.IsNaN(likelihood) ? double.NegativeInfinity : likelihood,
            Variance = variance,
            Regression = solution,
        };
    }
}
