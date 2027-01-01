using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>
/// Detects anomalies in time series using ARIMA model residuals.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> ARIMA (AutoRegressive Integrated Moving Average) is a classic
/// time series model. It predicts future values based on past values and errors. Points
/// where the prediction error is large are flagged as anomalies.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Fit an ARIMA(p,d,q) model to the time series
/// 2. Compute prediction residuals
/// 3. Points with large residuals (standardized) are anomalies
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Stationary time series (or made stationary via differencing)
/// - Detecting point anomalies that don't fit the temporal pattern
/// - Well-understood temporal dependencies
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - p (AR order): 2
/// - d (differencing): 1
/// - q (MA order): 2
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Box, G.E.P., Jenkins, G.M. (1970). "Time Series Analysis: Forecasting and Control."
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.Statistical)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Time Series Analysis: Forecasting and Control",
    "https://doi.org/10.1002/9781118619193",
    Year = 1970,
    Authors = "George E.P. Box, Gwilym M. Jenkins")]
public partial class ARIMADetector<T> : AnomalyDetectorBase<T>
{
    private readonly int _p;
    private readonly int _d;
    private readonly int _q;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _arCoeffs;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _maCoeffs;

    private T _mean;


    private T _residualStd;

    // The largest k^2 m (k = 1 + p + q parameters, m errors) and k m (the polishing Jacobian's doubles) Fit accepts:
    // ARIMA(5,d,5) on 3 million samples, or ARIMA(50,d,50) on 98 thousand, still fits.
    private const long MaxFitWork = 1_000_000_000L;
    private const long MaxJacobianElements = 1L << 25;

    /// <summary>
    /// Gets the AR order (p).
    /// </summary>
    public int P => _p;

    /// <summary>
    /// Gets the differencing order (d).
    /// </summary>
    public int D => _d;

    /// <summary>
    /// Gets the MA order (q).
    /// </summary>
    public int Q => _q;

    // 1: the conditional-sum-of-squares fit, whose saved level is the constant c of the one-step prediction and
    // whose errors start at time p. Checkpoints written before it carry no version: their level was the differenced
    // series' mean and their coefficients the Yule-Walker/autocorrelation ones, so their state and threshold are
    // refused on load.
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "The coefficients came from a simplified estimate that the corrected score does not use.";

    /// <summary>
    /// Creates a new ARIMA anomaly detector.
    /// </summary>
    /// <param name="p">AR (autoregressive) order. Default is 2.</param>
    /// <param name="d">Differencing order. Default is 1.</param>
    /// <param name="q">MA (moving average) order. Default is 2.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public ARIMADetector(int p = 2, int d = 1, int q = 2,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        _mean = NumOps.Zero;
        _residualStd = NumOps.Zero;
        if (p < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(p),
                "P must be non-negative. Recommended is 2.");
        }

        if (d < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(d),
                "D must be non-negative. Recommended is 1.");
        }

        if (q < 0)
        {
            throw new ArgumentOutOfRangeException(nameof(q),
                "Q must be non-negative. Recommended is 2.");
        }

        _p = p;
        _d = d;
        _q = q;
    }

    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "ARIMA expects univariate time series (1 column).",
                nameof(X));
        }

        int n = X.Rows;

        // Validate differencing order won't exhaust all samples
        int minSamplesRequired = _d + Math.Max(_p, _q) + 1;
        if (n <= _d)
        {
            throw new ArgumentException(
                $"Differencing order d={_d} requires at least {_d + 1} samples, but only {n} provided.",
                nameof(X));
        }

        if (n < minSamplesRequired)
        {
            throw new ArgumentException(
                $"ARIMA({_p},{_d},{_q}) requires at least {minSamplesRequired} samples, but only {n} provided.",
                nameof(X));
        }

        // The fit's cost grows with the parameter count k = 1 + p + q and the m = n - d - p errors: each search
        // gradient takes 2k residual passes of m (p + q) operations, and the polishing Jacobian holds k m doubles.
        // Orders far beyond what an ARIMA detector is meant for (thousands of lags) would run for hours and allocate
        // gigabytes, so they are refused before any work starts.
        long parameters = 1L + _p + _q;
        long errors = Math.Max(1L, (long)n - _d - _p);
        if (parameters * parameters * errors > MaxFitWork || parameters * errors > MaxJacobianElements)
        {
            throw new ArgumentException(
                $"ARIMA({_p},{_d},{_q}) on {n} samples is too large to fit: its {parameters} parameters over {errors} " +
                $"errors exceed the fit's work limit ({parameters}^2 x {errors} must stay at or below {MaxFitWork:N0}, " +
                $"and {parameters} x {errors} at or below {MaxJacobianElements:N0}). Use smaller orders (p and q are " +
                "usually 5 or less) or a shorter series.",
                nameof(X));
        }

        double[] w = ApplyDifferencing(Values(X), _d);

        // Conditional sum of squares (Box and Jenkins): the ARMA(p, q) with a constant on the differenced series
        // whose one-step errors e[t] = w[t] - c - sum phi_i w[t-i] - sum theta_j e[t-j], t >= p, with the
        // pre-sample errors at their expectation 0, have the least sum of squares. BFGS from the Hannan-Rissanen
        // estimate. (The previous fit took the AR part from Yule-Walker and the MA coefficients as the residuals'
        // autocorrelations, which is no estimator of them.)
        // The search runs over the level mu = c / (1 - sum phi) instead of the constant c: c and the AR
        // coefficients are nearly collinear (c moves with mu (1 - phi)), which leaves a quasi-Newton search short of
        // the minimum, while mu and phi are nearly independent. It is restarted from its own end until a restart
        // gains nothing.
        var arLags = new int[_p];
        for (int i = 0; i < _p; i++) arLags[i] = i + 1;
        var maLags = new int[_q];
        for (int i = 0; i < _q; i++) maLags[i] = i + 1;
        var start = AiDotNet.TimeSeries.ArimaEstimation.FitArma(w, arLags, maLags, constant: true);
        var x0 = new double[1 + _p + _q];
        double wSum = 0;
        for (int i = 0; i < w.Length; i++) wSum += w[i];
        x0[0] = w.Length > 0 ? wSum / w.Length : 0.0;
        Array.Copy(start.Ar, 0, x0, 1, _p);
        Array.Copy(start.Ma, 0, x0, 1 + _p, _q);
        int count = Math.Max(1, w.Length - _p);
        // Reusable buffers for the hot BFGS objective: zero per-evaluation array/LINQ allocations.
        var maBuf = new double[_q];
        var eBuf = new double[w.Length];
        // The search stays in the invertible region (statsmodels' enforce_invertibility): a non-invertible MA
        // polynomial can attain a lower conditional sum of squares on a short series, but it amplifies every later
        // prediction error geometrically, so scoring a long series would overflow. Both the BFGS search and the
        // Gauss-Newton polish accept a point only through this objective.
        Func<double[], double> objective = x =>
        {
            if (_q > 0)
            {
                Array.Copy(x, 1 + _p, maBuf, 0, _q);
                if (!AiDotNet.TimeSeries.ArimaEstimation.IsInvertibleMa(maBuf)) return double.PositiveInfinity;
            }
            ResidualsInto(w, ConstantOf(x), x, _p, _q, eBuf);
            double sum = 0;
            for (int t = _p; t < eBuf.Length; t++) sum += eBuf[t] * eBuf[t];
            return double.IsNaN(sum) || double.IsInfinity(sum) ? double.PositiveInfinity : sum / count;
        };

        double f0 = objective(x0);
        if (double.IsInfinity(f0))
        {
            Array.Clear(x0, 1, x0.Length - 1);
            f0 = objective(x0);
        }

        double[] x = x0;
        double fx = f0;
        for (int restart = 0; restart < 20; restart++)
        {
            var (next, value) = AiDotNet.TimeSeries.ArimaMaximumLikelihood.Minimize(objective, x, fx, 10000, 0.0);
            bool improved = value < fx;
            x = next;
            fx = value;
            if (!improved) break;
        }

        // Gauss-Newton on the error vector to finish: the sum of squares is flat near its minimum, so its own
        // finite-difference gradient stops the search short; the errors' Jacobian (central differences) fixes the
        // step to double precision. A step is kept only when it lowers the sum.
        x = GaussNewtonPolish(w, x, objective);

        _mean = NumOps.FromDouble(ConstantOf(x));
        var arFinal = new double[_p];
        Array.Copy(x, 1, arFinal, 0, _p);
        var maFinal = new double[_q];
        Array.Copy(x, 1 + _p, maFinal, 0, _q);
        _arCoeffs = new Vector<double>(arFinal).AsTensor().Cast<T>().ToVector();
        _maCoeffs = new Vector<double>(maFinal).AsTensor().Cast<T>().ToVector();

        // The residuals' root mean square over the times with a prediction (t >= p)
        ResidualsInto(w, ConstantOf(x), x, _p, _q, eBuf);
        double sumSquares = 0;
        for (int t = _p; t < eBuf.Length; t++) sumSquares += eBuf[t] * eBuf[t];
        double residualStdD = eBuf.Length > _p ? Math.Sqrt(sumSquares / (eBuf.Length - _p)) : 1.0;
        if (residualStdD < 1e-10) residualStdD = 1e-10;
        _residualStd = NumOps.FromDouble(residualStdD);

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    // The constant c = mu (1 - sum phi) of the search coordinates (mu, phi, theta).
    private double ConstantOf(double[] x)
    {
        double arSum = 0;
        for (int i = 0; i < _p; i++) arSum += x[1 + i];
        return x[0] * (1 - arSum);
    }

    private double[] GaussNewtonPolish(double[] w, double[] x, Func<double[], double> objective)
    {
        double fx = objective(x);
        int n = w.Length;
        int m = Math.Max(0, n - _p);
        int k = x.Length;
        var eBase = new double[n];
        var eUp = new double[n];
        var eDown = new double[n];
        var xWork = new double[k];
        var negative = new double[m];
        var columns = new double[k][];
        for (int i = 0; i < k; i++) columns[i] = new double[m];

        for (int iteration = 0; iteration < 50; iteration++)
        {
            ResidualsInto(w, ConstantOf(x), x, _p, _q, eBase);
            Array.Copy(x, xWork, k);
            for (int i = 0; i < k; i++)
            {
                double orig = x[i];
                double h = 1e-6 * Math.Max(Math.Abs(orig), 1e-2);
                double invTwoH = 1.0 / (2.0 * h);
                xWork[i] = orig + h;
                ResidualsInto(w, ConstantOf(xWork), xWork, _p, _q, eUp);
                xWork[i] = orig - h;
                ResidualsInto(w, ConstantOf(xWork), xWork, _p, _q, eDown);
                xWork[i] = orig;

                var col = columns[i];
                for (int t = 0; t < m; t++) col[t] = (eUp[_p + t] - eDown[_p + t]) * invTwoH;
            }

            for (int t = 0; t < m; t++) negative[t] = -eBase[_p + t];
            double[] step = AiDotNet.TimeSeries.ArimaEstimation.LeastSquares(columns, negative);
            var next = new double[k];
            for (int i = 0; i < k; i++) next[i] = x[i] + step[i];
            double fNext = objective(next);
            if (!(fNext < fx)) break;
            x = next;
            fx = fNext;
        }

        return x;
    }

    private static void ResidualsInto(double[] w, double constant, double[] x, int p, int q, double[] e)
    {
        int n = w.Length;
        for (int t = 0; t < p && t < n; t++) e[t] = 0.0;
        int maOffset = 1 + p;
        for (int t = p; t < n; t++)
        {
            double prediction = constant;
            for (int i = 0; i < p; i++) prediction += x[1 + i] * w[t - 1 - i];
            int maxJ = t - p;
            if (maxJ > q) maxJ = q;
            for (int j = 0; j < maxJ; j++) prediction += x[maOffset + j] * e[t - 1 - j];
            e[t] = w[t] - prediction;
        }
    }

    private static double[] Values(Matrix<T> X) => X.GetColumn(0).AsTensor().Cast<double>().ToArray();

    private static double[] ApplyDifferencing(double[] values, int d)
    {
        var result = values;
        for (int i = 0; i < d; i++)
        {
            var diffed = new double[result.Length - 1];
            for (int j = 0; j < diffed.Length; j++)
            {
                diffed[j] = result[j + 1] - result[j];
            }

            result = diffed;
        }

        return result;
    }

    // The conditional one-step errors: zero before time p, and an MA term only for the errors from time p on.
    private static double[] Residuals(double[] w, double constant, double[] ar, double[] ma)
    {
        int n = w.Length;
        int p = ar.Length;
        var e = new double[n];
        for (int t = p; t < n; t++)
        {
            double prediction = constant;
            for (int i = 0; i < p; i++) prediction += ar[i] * w[t - 1 - i];
            for (int j = 0; j < ma.Length; j++)
            {
                if (t - 1 - j >= p) prediction += ma[j] * e[t - 1 - j];
            }

            e[t] = w[t] - prediction;
        }

        return e;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != 1)
        {
            throw new ArgumentException(
                "ARIMA expects univariate time series (1 column).",
                nameof(X));
        }

        var arCoeffs = _arCoeffs;
        var maCoeffs = _maCoeffs;
        if (arCoeffs == null || maCoeffs == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        int n = X.Rows;
        double[] w = n > _d ? ApplyDifferencing(Values(X), _d) : Array.Empty<double>();
        double[] residuals = Residuals(w, NumOps.ToDouble(_mean),
            arCoeffs.AsTensor().Cast<double>().ToArray(), maCoeffs.AsTensor().Cast<double>().ToArray());

        // Standardized absolute one-step error |e| / rms(training e); a time without a prediction (the first
        // p + d) gets the moderate score 0.5.
        double scale = NumOps.ToDouble(_residualStd);
        int start = _p + _d;
        var scores = new double[n];
        for (int i = 0; i < n; i++)
        {
            scores[i] = i < start ? 0.5 : Math.Abs(residuals[i - _d]) / scale;
        }

        return new Vector<double>(scores).AsTensor().Cast<T>().ToVector();
    }
}
