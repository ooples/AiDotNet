using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.CausalDiscovery;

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
    private double[] _work = new double[16];

    /// <summary>Computes the statistics of row-major <paramref name="values"/> [samples x variables].</summary>
    public GaussianStatistics(double[] values, int samples, int variables)
    {
        if (values.Length != samples * variables)
            throw new ArgumentException($"Expected {samples} x {variables} values, got {values.Length}.", nameof(values));

        Samples = samples;
        Variables = variables;
        _scale = new double[variables];

        // Columns with unit sum of squares; dividing by the largest deviation first keeps the squares finite.
        var unit = new double[values.Length];
        for (int j = 0; j < variables; j++)
        {
            double mean = 0;
            for (int i = 0; i < samples; i++) mean += values[i * variables + j] / samples;

            double largest = 0;
            for (int i = 0; i < samples; i++)
                largest = Math.Max(largest, Math.Abs(values[i * variables + j] - mean));

            // The mean of a constant column is only accurate to rounding.
            if (largest <= 1e-13 * Math.Abs(mean)) continue;

            double squares = 0;
            for (int i = 0; i < samples; i++)
            {
                double deviation = (values[i * variables + j] - mean) / largest;
                unit[i * variables + j] = deviation;
                squares += deviation * deviation;
            }

            double norm = Math.Sqrt(squares);
            for (int i = 0; i < samples; i++) unit[i * variables + j] /= norm;
            _scale[j] = largest * (norm / Math.Sqrt(samples));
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

    /// <summary>Standard deviation of a column.</summary>
    public double Scale(int variable) => _scale[variable];

    /// <summary>Whether the column never varies.</summary>
    public bool IsConstant(int variable) => _scale[variable] == 0;

    /// <summary>Pearson correlation of two columns; 0 when either is constant.</summary>
    public double Correlation(int i, int j) => _correlation[i * Variables + j];

    /// <summary>
    /// Partial correlation of <paramref name="i"/> and <paramref name="j"/> given the first
    /// <paramref name="count"/> entries of <paramref name="given"/>, or NaN when the given variables determine one of
    /// the two exactly, so that nothing is left to correlate.
    /// </summary>
    public double PartialCorrelation(int i, int j, int[] given, int count)
    {
        if (IsConstant(i) || IsConstant(j)) return 0;
        if (count == 0) return Correlation(i, j);

        // Cholesky factor of the correlation matrix ordered (given, i, j).
        int k = count + 2;
        var factor = Work(k * k);
        for (int c = 0; c <= count; c++)
        {
            int column = c < count ? given[c] : i;
            double pivot = 1;
            for (int m = 0; m < c; m++) pivot -= factor[c * k + m] * factor[c * k + m];
            bool redundant = pivot <= RedundantShare;
            if (redundant && c == count) return double.NaN;

            double inverseRoot = redundant ? 0 : 1 / Math.Sqrt(pivot);
            for (int r = c + 1; r < k; r++)
            {
                int row = r < count ? given[r] : r == count ? i : j;
                double value = Correlation(row, column);
                for (int m = 0; m < c; m++) value -= factor[r * k + m] * factor[c * k + m];
                factor[r * k + c] = value * inverseRoot;
            }
        }

        double remaining = 1;
        int last = (k - 1) * k;
        for (int m = 0; m < count; m++) remaining -= factor[last + m] * factor[last + m];
        return remaining <= RedundantShare ? double.NaN : factor[last + count] / Math.Sqrt(remaining);
    }

    /// <summary>
    /// Two-sided p-value of Fisher's z-test that <paramref name="i"/> and <paramref name="j"/> are independent given
    /// the first <paramref name="count"/> entries of <paramref name="given"/>. It is 1 when there are too few samples
    /// to test, and 0 when the partial correlation is undefined: deterministic relations give no evidence of
    /// independence.
    /// </summary>
    public double FisherZPValue(int i, int j, int[] given, int count)
    {
        int degreesOfFreedom = Samples - count - 3;
        if (degreesOfFreedom <= 0) return 1;

        double r = PartialCorrelation(i, j, given, count);
        if (double.IsNaN(r)) return 0;

        const double largest = 1 - 2.220446049250313e-16;
        r = Math.Max(-largest, Math.Min(largest, r));
        double z = 0.5 * Math.Log((1 + r) / (1 - r));
        return StatisticalSpecialFunctions.NormalTwoSidedPValue(Math.Sqrt(degreesOfFreedom) * z);
    }

    double IIndependenceTest.PValue(int i, int j, int[] given, int count) => FisherZPValue(i, j, given, count);

    /// <summary>
    /// Two-sided p-value of Student's t-test for a partial correlation of <paramref name="observations"/> samples
    /// given <paramref name="count"/> variables; 1 when there are too few samples.
    /// </summary>
    public static double StudentPValue(double partialCorrelation, int observations, int count)
    {
        int degreesOfFreedom = observations - count - 2;
        if (degreesOfFreedom < 1) return 1;
        double unexplained = 1 - partialCorrelation * partialCorrelation;
        if (unexplained <= 0) return 0;
        double t = Math.Abs(partialCorrelation) * Math.Sqrt(degreesOfFreedom / unexplained);
        return Math.Min(1, 2 * StatisticalSpecialFunctions.StudentTSurvival(t, degreesOfFreedom));
    }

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
            slopes[c] = IsConstant(predictors[c]) ? 0 : slopes[c] * (_scale[target] / _scale[predictors[c]]);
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
