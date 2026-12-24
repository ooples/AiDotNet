using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.CausalDiscovery;

/// <summary>Centres columns and converts fitted coefficients between their measurement scales.</summary>
internal static class CausalColumns
{
    /// <summary>
    /// Writes a centred column divided by the returned scale. Zero denotes an exactly constant column.
    /// The output can alias the input for a single column.
    /// </summary>
    internal static double Center(double[] data, int stride, int index, double[] column)
    {
        double low = data[index], high = low;
        for (int i = 1; i < column.Length; i++)
        {
            double value = data[(i * stride) + index];
            low = Math.Min(low, value);
            high = Math.Max(high, value);
        }

        if (low == high)
        {
            Array.Clear(column, 0, column.Length);
            return 0;
        }

        // Subtract the endpoint nearest zero before scaling. If the range crosses zero, subtracting
        // either endpoint could overflow, so use zero itself. The scaled samples lie in [-1, 1].
        double origin = low > 0 ? low : high < 0 ? high : 0;
        double scale = Math.Max(high - origin, origin - low);
        double sum = 0;
        for (int i = 0; i < column.Length; i++)
        {
            column[i] = (data[(i * stride) + index] - origin) / scale;
            sum += column[i];
        }
        double mean = sum / column.Length;
        for (int i = 0; i < column.Length; i++) column[i] -= mean;
        return scale;
    }

    /// <summary>Computes coefficient × targetScale / sourceScale without losing a representable result.</summary>
    internal static double RescaleCoefficient(double coefficient, double targetScale, double sourceScale)
    {
        if (coefficient == 0 || targetScale == 0) return 0;
        double ratio = targetScale / sourceScale;
        const double minNormal = 2.2250738585072014e-308;
        if (ratio >= minNormal && !double.IsInfinity(ratio)) return coefficient * ratio;

        // A ratio of two finite positive doubles can span 2098 binary exponents.
        // Moving 600 bits from each side puts even the most extreme ratio back
        // in the normal range. Apply both powers of two to the product in turn.
        double factor = Math.Pow(2, double.IsInfinity(ratio) ? 600 : -600);
        double balancedRatio = (targetScale / factor) / (sourceScale * factor);
        return (coefficient * factor) * balancedRatio * factor;
    }
}

/// <summary>
/// The correlation matrix and the column scales of a data set, from which every linear-Gaussian quantity a structure
/// search needs (partial correlations, Fisher-z p-values, residual variances, regression coefficients) follows
/// without touching the samples again.
/// </summary>
/// <remarks>
/// <para>
/// Everything is solved on the correlation scale, so no result depends on the units of a column. A constant column
/// has zero correlation with every other column. A predictor that is a linear combination of the other predictors
/// (squared multiple correlation above 1 - 1e-12) adds no information and is skipped.
/// </para>
/// <para>
/// <b>For Beginners:</b> Two variables can be related only because both follow a third. The partial correlation is
/// the relation that is left after the third variable is accounted for.
/// </para>
/// </remarks>
internal sealed class GaussianStatistics : IIndependenceTest
{
    /// <summary>Residual share of variance below which a variable counts as fully explained by the others.</summary>
    private const double RedundantShare = 1e-12;

    /// <summary>Ridge on the correlation scale that selects the minimum-norm solution for redundant predictors.</summary>
    private const double RedundantRidge = 1e-8;

    private readonly double[] _correlation;
    private readonly double[] _scale;
    private readonly Lazy<PartialCorrelationTest> _partial;
    private double[] _work = new double[16];

    /// <summary>Computes the statistics of row-major <paramref name="values"/> [samples x variables].</summary>
    /// <param name="values">The values, row by row.</param>
    /// <param name="samples">The number of rows.</param>
    /// <param name="variables">The number of columns.</param>
    /// <param name="precision">The relative rounding of the type the values come from; 2^-23 for float.</param>
    public GaussianStatistics(double[] values, int samples, int variables, double precision = 2.220446049250313e-16)
    {
        if (values.Length != samples * variables)
            throw new ArgumentException($"Expected {samples} x {variables} values, got {values.Length}.", nameof(values));

        Samples = samples;
        Variables = variables;
        _scale = new double[variables];
        _partial = new Lazy<PartialCorrelationTest>(() => new PartialCorrelationTest(values, samples, variables, precision));

        // Columns with unit sum of squares; dividing by the largest deviation first keeps the squares finite.
        var unit = new double[values.Length];
        var column = new double[samples];
        for (int j = 0; j < variables; j++)
        {
            double scale = CausalColumns.Center(values, variables, j, column);
            if (scale == 0) continue;

            double squares = 0;
            for (int i = 0; i < samples; i++)
            {
                double deviation = column[i];
                unit[i * variables + j] = deviation;
                squares += deviation * deviation;
            }

            double norm = Math.Sqrt(squares);
            for (int i = 0; i < samples; i++) unit[i * variables + j] /= norm;
            _scale[j] = scale * (norm / Math.Sqrt(samples));
        }

        var engine = AiDotNetEngine.Current;
        var columns = new Tensor<double>(unit, new[] { samples, variables });
        _correlation = engine.TensorMatMul(engine.TensorTranspose(columns), columns).ToArray();
        for (int i = 0; i < variables; i++)
        {
            _correlation[i * variables + i] = 1;
            for (int j = 0; j < i; j++)
            {
                double r = Math.Max(-1, Math.Min(1, _correlation[i * variables + j]));
                _correlation[i * variables + j] = r;
                _correlation[j * variables + i] = r;
            }
        }
    }

    /// <summary>Number of samples the statistics were computed from.</summary>
    public int Samples { get; }

    /// <summary>Number of variables (columns).</summary>
    public int Variables { get; }

    /// <summary>Whether the column never varies.</summary>
    public bool IsConstant(int variable) => _scale[variable] == 0;

    /// <summary>Pearson correlation of two columns; 0 when either is constant.</summary>
    public double Correlation(int i, int j) => _correlation[i * Variables + j];

    /// <summary>
    /// Two-sided p-value of Fisher's z-test that <paramref name="i"/> and <paramref name="j"/> are independent given
    /// the first <paramref name="count"/> entries of <paramref name="given"/>. It is 1 when there are too few samples
    /// to test, and 0 when the given variables determine one of the two: deterministic relations give no evidence of
    /// independence.
    /// </summary>
    public double FisherZPValue(int i, int j, int[] given, int count)
    {
        int degreesOfFreedom = Samples - count - 3;
        if (degreesOfFreedom <= 0) return 1;

        double r = PartialCorrelation(i, j, given, count);
        if (r == 0 && (Determines(given, count, i) || Determines(given, count, j))) return 0;

        const double largest = 1 - 2.220446049250313e-16;
        r = Math.Max(-largest, Math.Min(largest, r));
        double z = 0.5 * Math.Log((1 + r) / (1 - r));
        return StatisticalSpecialFunctions.NormalTwoSidedPValue(Math.Sqrt(degreesOfFreedom) * z);
    }

    /// <summary>
    /// The partial correlation of two columns given the first <paramref name="count"/> entries of <paramref name="given"/>; 0 when
    /// one of the two is constant or determined by them.
    /// </summary>
    public double PartialCorrelation(int i, int j, int[] given, int count)
        => _partial.Value.Test(i, j, new ArraySegment<int>(given, 0, count)).Statistic;

    /// <summary>Whether the first <paramref name="count"/> entries of <paramref name="given"/> fix the values of a column that varies.</summary>
    private bool Determines(int[] given, int count, int target)
        => count > 0 && !IsConstant(target)
            && LogResidualVariance(target, given.Take(count).ToArray()) - (2 * Math.Log(_scale[target])) <= Math.Log(RedundantShare);

    double IIndependenceTest.PValue(int i, int j, int[] given, int count) => FisherZPValue(i, j, given, count);

    /// <summary>
    /// Natural logarithm of the residual variance (divisor n) of <paramref name="target"/> regressed on
    /// <paramref name="predictors"/> and an intercept; 0 for a constant target.
    /// </summary>
    public double LogResidualVariance(int target, int[] predictors)
    {
        if (IsConstant(target)) return 0;

        int k = predictors.Length;
        var factor = Work(k * k + k);
        double share = 1;
        int response = k * k;
        for (int c = 0; c < k; c++)
        {
            double pivot = 1;
            for (int m = 0; m < c; m++) pivot -= factor[c * k + m] * factor[c * k + m];
            double inverseRoot = pivot <= RedundantShare ? 0 : 1 / Math.Sqrt(pivot);
            for (int r = c + 1; r <= k; r++)
            {
                int row = r < k ? predictors[r] : target;
                double value = Correlation(row, predictors[c]);
                for (int m = 0; m < c; m++) value -= factor[r * k + m] * factor[c * k + m];
                factor[r * k + c] = value * inverseRoot;
            }

            share -= factor[response + c] * factor[response + c];
        }

        return 2 * Math.Log(_scale[target]) + Math.Log(Math.Max(share, 2.220446049250313e-16));
    }

    /// <summary>
    /// Least-squares slopes, in the units of the data, of <paramref name="target"/> on
    /// <paramref name="predictors"/> with an intercept. Exactly collinear predictors share the effect (minimum norm).
    /// </summary>
    public double[] RegressionCoefficients(int target, int[] predictors)
    {
        int k = predictors.Length;
        var slopes = new double[k];
        if (k == 0 || IsConstant(target)) return slopes;

        if (!TrySolve(target, predictors, 0, slopes))
            TrySolve(target, predictors, RedundantRidge, slopes);

        for (int c = 0; c < k; c++)
        {
            slopes[c] = IsConstant(predictors[c]) ? 0
                : CausalColumns.RescaleCoefficient(slopes[c], _scale[target], _scale[predictors[c]]);
            if (double.IsNaN(slopes[c]) || double.IsInfinity(slopes[c]))
                throw new InvalidOperationException("The regression slope is not finite in the supplied units. Rescale the variables.");
        }
        return slopes;
    }

    /// <summary>Solves (R + ridge I) b = r by Cholesky; false when the matrix is singular.</summary>
    private bool TrySolve(int target, int[] predictors, double ridge, double[] solution)
    {
        int k = predictors.Length;
        var factor = Work(k * k);
        for (int c = 0; c < k; c++)
        {
            double pivot = 1 + ridge;
            for (int m = 0; m < c; m++) pivot -= factor[c * k + m] * factor[c * k + m];
            if (pivot <= RedundantShare) return false;

            double root = Math.Sqrt(pivot);
            factor[c * k + c] = root;
            for (int r = c + 1; r < k; r++)
            {
                double value = Correlation(predictors[r], predictors[c]);
                for (int m = 0; m < c; m++) value -= factor[r * k + m] * factor[c * k + m];
                factor[r * k + c] = value / root;
            }
        }

        for (int r = 0; r < k; r++)
        {
            double value = Correlation(predictors[r], target);
            for (int m = 0; m < r; m++) value -= factor[r * k + m] * solution[m];
            solution[r] = value / factor[r * k + r];
        }

        for (int r = k - 1; r >= 0; r--)
        {
            double value = solution[r];
            for (int m = r + 1; m < k; m++) value -= factor[m * k + r] * solution[m];
            solution[r] = value / factor[r * k + r];
        }

        return true;
    }

    private double[] Work(int length)
    {
        if (_work.Length < length) _work = new double[Math.Max(length, 2 * _work.Length)];
        return _work;
    }
}
