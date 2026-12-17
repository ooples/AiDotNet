using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Helpers;

/// <summary>
/// Provides helper methods for time series analysis and forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used in calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <b>For Beginners:</b> Time series analysis is a technique used to analyze data points collected over time
/// to identify patterns and predict future values. This is commonly used for forecasting trends like
/// stock prices, weather patterns, or sales data.
/// </remarks>
public static class TimeSeriesHelper<T>
{
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();

    private static bool IsCpuEngine() => AiDotNetEngine.Current.GetType() == typeof(CpuEngine);

    /// <summary>
    /// Computes the differences between consecutive values in a time series.
    /// </summary>
    /// <param name="y">The original time series data.</param>
    /// <param name="d">The order of differencing (how many times to apply the difference operation).</param>
    /// <returns>The differenced time series.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Differencing helps make a time series stationary by removing trends or seasonal patterns.
    /// First-order differencing (d=1) calculates the change between consecutive values.
    /// For example, if your data is [10, 13, 15, 19], first-order differencing gives [3, 2, 4],
    /// representing how much each value increased from the previous one.
    /// </remarks>
    public static Vector<T> DifferenceSeries(Vector<T> y, int d)
    {
        if (d <= 0)
        {
            return y;
        }

        int n = y.Length;
        if (d < n && IsCpuEngine() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var output = new Vector<T>(n - d);
            if (typeof(T) == typeof(double))
            {
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));
                if (d == 1)
                {
                    int len = n - 1;
                    for (int j = 0; j < len; j++)
                    {
                        Unsafe.Add(ref dst, j) = Unsafe.Add(ref src, j + 1) - Unsafe.Add(ref src, j);
                    }
                }
                else
                {
                    int curLen = n - 1;
                    double[] scratch = ArrayPool<double>.Shared.Rent(curLen);
                    try
                    {
                        ref double buf = ref scratch[0];
                        for (int j = 0; j < curLen; j++)
                        {
                            Unsafe.Add(ref buf, j) = Unsafe.Add(ref src, j + 1) - Unsafe.Add(ref src, j);
                        }

                        for (int step = 1; step < d - 1; step++)
                        {
                            curLen--;
                            for (int j = 0; j < curLen; j++)
                            {
                                Unsafe.Add(ref buf, j) = Unsafe.Add(ref buf, j + 1) - Unsafe.Add(ref buf, j);
                            }
                        }

                        curLen--;
                        for (int j = 0; j < curLen; j++)
                        {
                            Unsafe.Add(ref dst, j) = Unsafe.Add(ref buf, j + 1) - Unsafe.Add(ref buf, j);
                        }
                    }
                    finally
                    {
                        ArrayPool<double>.Shared.Return(scratch);
                    }
                }
            }
            else
            {
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(output.AsWritableSpan()));
                if (d == 1)
                {
                    int len = n - 1;
                    for (int j = 0; j < len; j++)
                    {
                        Unsafe.Add(ref dst, j) = Unsafe.Add(ref src, j + 1) - Unsafe.Add(ref src, j);
                    }
                }
                else
                {
                    int curLen = n - 1;
                    float[] scratch = ArrayPool<float>.Shared.Rent(curLen);
                    try
                    {
                        ref float buf = ref scratch[0];
                        for (int j = 0; j < curLen; j++)
                        {
                            Unsafe.Add(ref buf, j) = Unsafe.Add(ref src, j + 1) - Unsafe.Add(ref src, j);
                        }

                        for (int step = 1; step < d - 1; step++)
                        {
                            curLen--;
                            for (int j = 0; j < curLen; j++)
                            {
                                Unsafe.Add(ref buf, j) = Unsafe.Add(ref buf, j + 1) - Unsafe.Add(ref buf, j);
                            }
                        }

                        curLen--;
                        for (int j = 0; j < curLen; j++)
                        {
                            Unsafe.Add(ref dst, j) = Unsafe.Add(ref buf, j + 1) - Unsafe.Add(ref buf, j);
                        }
                    }
                    finally
                    {
                        ArrayPool<float>.Shared.Return(scratch);
                    }
                }
            }

            return output;
        }

        var engine = AiDotNetEngine.Current;
        Vector<T> result = y;
        for (int i = 0; i < d; i++)
        {
            int length = result.Length - 1;
            result = length > 0
                ? engine.Subtract(result.GetSubVector(1, length), result.GetSubVector(0, length))
                : new Vector<T>(length);
        }

        return result;
    }

    /// <summary>
    /// Estimates the coefficients for an Autoregressive (AR) model.
    /// </summary>
    /// <param name="y">The time series data.</param>
    /// <param name="p">The order of the AR model (number of past values to consider).</param>
    /// <param name="decompositionType">The matrix decomposition method to use for solving the system.</param>
    /// <returns>The estimated AR coefficients.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> An Autoregressive (AR) model predicts future values based on past values.
    /// The parameter 'p' determines how many past values to consider. For example, with p=2,
    /// we use the previous two values to predict the next value. The coefficients tell us how much
    /// weight to give each past value in our prediction. This is like saying "tomorrow's temperature
    /// depends 70% on today's temperature and 30% on yesterday's temperature."
    /// </remarks>
    public static Vector<T> EstimateARCoefficients(Vector<T> y, int p, MatrixDecompositionType decompositionType)
    {
        int nRows = y.Length - p;

        // Under-determined system: not enough data for reliable estimation.
        // Fall back to simple correlation-based estimation.
        if (nRows < p)
        {
            var fallback = new Vector<T>(p);
            // Use simple lag-1 autocorrelation for the first coefficient, zeros for rest
            if (nRows > 0 && y.Length > 1)
            {
                var numOps = MathHelper.GetNumericOperations<T>();
                var engine = AiDotNetEngine.Current;
                var current = y.GetSubVector(1, y.Length - 1);
                var previous = y.GetSubVector(0, y.Length - 1);
                T sum = engine.DotProduct(current, previous);
                T sumSq = engine.DotProduct(previous, previous);
                if (!numOps.Equals(sumSq, numOps.Zero))
                {
                    fallback[0] = numOps.Divide(sum, sumSq);
                }
            }
            return fallback;
        }

        Matrix<T> X = BuildLagMatrix(y, p, nRows);
        Vector<T> Y = y.GetSubVector(p, nRows);

        Vector<T> coefficients;
        try
        {
            coefficients = MatrixSolutionHelper.SolveLinearSystem(X, Y, decompositionType);
        }
        catch (AiDotNet.Exceptions.MatrixFactorizationException)
        {
            // The lag matrix is rank deficient (a constant or polynomial series, or more lags than its
            // structure supports), so the least-squares problem has no unique solution and the requested
            // factorization rejects it. statsmodels' AR least squares (OLS, method "pinv") and
            // numpy.linalg.lstsq return the minimum-norm solution in that case; the SVD solve is that
            // pseudo-inverse solution.
            coefficients = new SvdDecomposition<T>(X).Solve(Y);
        }

        // Enforce stationarity: |a1| + |a2| + ... + |ap| < 1 is sufficient
        // (though not necessary) for stationarity. See: #991
        EnforceCoefficientStability(coefficients);

        return coefficients;
    }

    /// <summary>
    /// Calculates the residuals (errors) of an Autoregressive (AR) model.
    /// </summary>
    /// <param name="y">The original time series data.</param>
    /// <param name="arCoefficients">The AR model coefficients.</param>
    /// <returns>The residuals (differences between actual and predicted values).</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Residuals are the differences between what your model predicted and what actually happened.
    /// They tell you how accurate your model is. Small residuals mean your model is making good predictions.
    /// Analyzing residuals can help you improve your model or detect patterns your model missed.
    /// </remarks>
    public static Vector<T> CalculateARResiduals(Vector<T> y, Vector<T> arCoefficients)
    {
        int n = y.Length;
        int p = arCoefficients.Length;
        int outLen = n - p;
        if (outLen <= 0)
        {
            return new Vector<T>(outLen);
        }

        if (p == 0)
        {
            return y.GetSubVector(0, outLen);
        }

        if (IsCpuEngine() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            var residuals = new Vector<T>(outLen);
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref double aRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(arCoefficients.AsSpan()));
                ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(residuals.AsWritableSpan()));
                for (int r = 0; r < outLen; r++)
                {
                    int baseIdx = r + p - 1;
                    double pred = 0.0;
                    for (int j = 0; j < p; j++)
                    {
                        pred += Unsafe.Add(ref aRef, j) * Unsafe.Add(ref yRef, baseIdx - j);
                    }

                    Unsafe.Add(ref dstRef, r) = Unsafe.Add(ref yRef, baseIdx + 1) - pred;
                }
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                ref float aRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(arCoefficients.AsSpan()));
                ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(residuals.AsWritableSpan()));
                for (int r = 0; r < outLen; r++)
                {
                    int baseIdx = r + p - 1;
                    float pred = 0.0f;
                    for (int j = 0; j < p; j++)
                    {
                        pred += Unsafe.Add(ref aRef, j) * Unsafe.Add(ref yRef, baseIdx - j);
                    }

                    Unsafe.Add(ref dstRef, r) = Unsafe.Add(ref yRef, baseIdx + 1) - pred;
                }
            }

            return residuals;
        }

        // residual_r = y[p + r] - sum_j a_j * y[p + r - j - 1] = (Y - X a)_r with X the lag matrix
        var engine = AiDotNetEngine.Current;
        var observed = y.GetSubVector(p, outLen);
        var predicted = engine.MatrixVectorMultiply(BuildLagMatrix(y, p, outLen), arCoefficients);
        return engine.Subtract(observed, predicted);
    }

    /// <summary>
    /// The [rows, p] autoregressive design matrix: entry (r, j) is y[p + r - j - 1], so column j is the
    /// series shifted by j + 1 steps.
    /// </summary>
    private static Matrix<T> BuildLagMatrix(Vector<T> y, int p, int rows)
    {
        if (p == 0 || rows == 0)
        {
            return new Matrix<T>(rows, p);
        }

        var matrix = new Matrix<T>(rows, p);
        ref T srcRef = ref MemoryMarshal.GetReference(y.AsSpan());
        ref T dstRef = ref MemoryMarshal.GetReference(matrix.AsWritableSpan());
        for (int r = 0; r < rows; r++)
        {
            int srcBase = p + r - 1;
            int dstBase = r * p;
            for (int j = 0; j < p; j++)
            {
                Unsafe.Add(ref dstRef, dstBase + j) = Unsafe.Add(ref srcRef, srcBase - j);
            }
        }

        return matrix;
    }

    /// <summary>
    /// Estimates the coefficients for a Moving Average (MA) model.
    /// </summary>
    /// <param name="residuals">The residuals from a previous model (often an AR model).</param>
    /// <param name="q">The order of the MA model (number of past errors to consider).</param>
    /// <returns>The estimated MA coefficients.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> A Moving Average (MA) model predicts future values based on past prediction errors.
    /// While AR models use past actual values, MA models use past mistakes in predictions.
    /// The parameter 'q' determines how many past errors to consider. This helps capture random
    /// shocks or unexpected events in your data that might affect future values.
    /// </remarks>
    public static Vector<T> EstimateMACoefficients(Vector<T> residuals, int q)
    {
        // Lag-1..q autocorrelations, each one dot-product reduction.
        Vector<T> maCoefficients = new Vector<T>(q);
        var maDst = maCoefficients.AsWritableSpan();
        for (int i = 0; i < q; i++)
        {
            maDst[i] = CalculateAutoCorrelation(residuals, i + 1);
        }

        // Enforce invertibility: |sum| < 1 for well-defined AR(infinity) representation.
        // See: #991
        EnforceCoefficientStability(maCoefficients);

        return maCoefficients;
    }

    /// <summary>
    /// Calculates the autocorrelation function (ACF) of a time series for lags 0 through maxLag.
    /// </summary>
    /// <param name="y">The time series data.</param>
    /// <param name="maxLag">The maximum lag to calculate autocorrelation for.</param>
    /// <returns>A vector of autocorrelation values for lags 0 through maxLag.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> The autocorrelation function shows how similar a time series is to 
    /// time-shifted versions of itself. This helps identify patterns like trends or seasonality.
    /// For example, daily temperature data might show high autocorrelation at lag=24 hours,
    /// indicating a daily cycle in temperatures.
    /// </remarks>
    public static Vector<T> CalculateMultipleAutoCorrelation(Vector<T> y, int maxLag)
    {
        var acf = new Vector<T>(maxLag + 1);
        var acfDst = acf.AsWritableSpan();

        // Lag 0 is always 1.0 (perfect correlation with itself)
        acfDst[0] = _numOps.One;

        for (int lag = 1; lag <= maxLag; lag++)
        {
            acfDst[lag] = CalculateAutoCorrelation(y, lag);
        }

        return acf;
    }

    /// <summary>
    /// Calculates the autocorrelation of a time series at a specific lag.
    /// </summary>
    /// <param name="y">The time series data.</param>
    /// <param name="lag">The lag (time shift) to calculate autocorrelation for.</param>
    /// <returns>The autocorrelation value at the specified lag.</returns>
    /// <remarks>
    /// <b>For Beginners:</b> Autocorrelation measures how similar a time series is to a delayed version of itself.
    /// A high autocorrelation at lag=1 means that if today's value is high, tomorrow's value is likely to be high too.
    /// This helps identify patterns in your data. For example, temperature readings often have high autocorrelation
    /// at lag=24 hours because temperatures follow a daily cycle.
    /// </remarks>
    public static T CalculateAutoCorrelation(Vector<T> y, int lag)
    {
        int n = y.Length;
        int len = n - lag;
        if (len > 0 && lag >= 0 && IsCpuEngine() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            if (typeof(T) == typeof(double))
            {
                ref double yRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(y.AsSpan()));
                double sumD = 0.0;
                double sumSqD = 0.0;
                for (int i = 0; i < len; i++)
                {
                    double a = Unsafe.Add(ref yRef, i);
                    sumD += a * Unsafe.Add(ref yRef, i + lag);
                    sumSqD += a * a;
                }

                double resD = sumSqD > 0.0 ? sumD / sumSqD : 0.0;
                return Unsafe.As<double, T>(ref resD);
            }
            else
            {
                ref float yRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(y.AsSpan()));
                float sumF = 0.0f;
                float sumSqF = 0.0f;
                for (int i = 0; i < len; i++)
                {
                    float a = Unsafe.Add(ref yRef, i);
                    sumF += a * Unsafe.Add(ref yRef, i + lag);
                    sumSqF += a * a;
                }

                float resF = sumSqF > 0.0f ? sumF / sumSqF : 0.0f;
                return Unsafe.As<float, T>(ref resF);
            }
        }

        T sum = _numOps.Zero;
        T sumSquared = _numOps.Zero;

        if (len > 0)
        {
            var engine = AiDotNetEngine.Current;
            var head = y.GetSubVector(0, len);
            sum = engine.DotProduct(head, y.GetSubVector(lag, len));
            sumSquared = engine.DotProduct(head, head);
        }

        // Guard against division by zero (constant or zero series)
        if (!_numOps.GreaterThan(sumSquared, _numOps.Zero))
        {
            return _numOps.Zero;
        }

        return _numOps.Divide(sum, sumSquared);
    }

    /// <summary>
    /// Enforces coefficient stability by sanitizing NaN/Infinity values and scaling
    /// coefficients when their absolute sum approaches or exceeds 1.
    /// </summary>
    /// <param name="coefficients">The coefficient vector to stabilize (modified in-place).</param>
    /// <param name="triggerThreshold">Absolute sum threshold that triggers scaling (default 0.99).</param>
    /// <param name="targetSum">Target absolute sum after scaling (default 0.95, providing a stability margin).</param>
    /// <remarks>
    /// <para>
    /// The condition |c1| + |c2| + ... + |cp| &lt; 1 is a sufficient (though not necessary)
    /// condition for both AR stationarity and MA invertibility. When the sum approaches 1,
    /// the model becomes unstable and predictions diverge exponentially.
    /// </para>
    /// <para>
    /// This method first replaces NaN/Infinity coefficients with zero, then scales all
    /// coefficients proportionally if their absolute sum exceeds <paramref name="triggerThreshold"/>.
    /// </para>
    /// </remarks>
    private static void EnforceCoefficientStability(
        Vector<T> coefficients,
        double triggerThreshold = 0.99,
        double targetSum = 0.95)
    {
        if (coefficients.Length == 0)
        {
            return;
        }

        if (IsCpuEngine() && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = coefficients.Length;
            if (typeof(T) == typeof(double))
            {
                ref double cRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(coefficients.AsWritableSpan()));
                double absSumD = 0.0;
                for (int i = 0; i < n; i++)
                {
                    double v = Unsafe.Add(ref cRef, i);
                    if (double.IsNaN(v) || double.IsInfinity(v))
                    {
                        Unsafe.Add(ref cRef, i) = 0.0;
                    }
                    else
                    {
                        absSumD += Math.Abs(v);
                    }
                }

                if (absSumD >= triggerThreshold && absSumD > 0.0)
                {
                    double scale = targetSum / absSumD;
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref cRef, i) *= scale;
                    }
                }
            }
            else
            {
                ref float cRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(coefficients.AsWritableSpan()));
                double absSumD = 0.0;
                for (int i = 0; i < n; i++)
                {
                    float v = Unsafe.Add(ref cRef, i);
                    if (float.IsNaN(v) || float.IsInfinity(v))
                    {
                        Unsafe.Add(ref cRef, i) = 0.0f;
                    }
                    else
                    {
                        absSumD += Math.Abs((double)v);
                    }
                }

                if (absSumD >= triggerThreshold && absSumD > 0.0)
                {
                    float scale = (float)(targetSum / absSumD);
                    for (int i = 0; i < n; i++)
                    {
                        Unsafe.Add(ref cRef, i) *= scale;
                    }
                }
            }

            return;
        }

        // Zero the non-finite coefficients, then measure the L1 norm of what remains.
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var engine = AiDotNetEngine.Current;
        var values = Tensor<T>.FromVector(coefficients);
        var cleaned = engine.TensorWhere(engine.TensorIsFinite(values), values, new Tensor<T>(values._shape));
        // Summed in double: a narrow T such as Half overflows past 65504 before the norm is read.
        double absSum = engine.TensorSum(engine.TensorAbs(
            typeof(T) == typeof(double) ? (Tensor<double>)(object)cleaned : cleaned.Cast<double>()));

        if (absSum >= triggerThreshold && absSum > 0)
        {
            double scaleFactor = targetSum / absSum;
            cleaned = engine.TensorMultiplyScalar(cleaned, _numOps.FromDouble(scaleFactor));
        }

        cleaned.AsSpan().CopyTo(coefficients.AsWritableSpan());
    }
}
