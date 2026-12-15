using AiDotNet.Helpers;
using AiDotNet.Models;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AdversarialRobustness.CertifiedRobustness;

/// <summary>
/// Engine-op helpers shared by the certified defenses: class decisions and certified-accuracy summaries.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations.</typeparam>
internal static class CertificationMath<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Index of the largest entry (first one on ties).
    /// </summary>
    /// <exception cref="ArgumentException">The vector is empty: a model output without class scores names no
    /// class, and counting it as class 0 would let the smoothing votes and abstention treat it as a prediction.
    /// </exception>
    public static int ArgMax(Vector<T> values)
    {
        if (values is null)
        {
            throw new ArgumentNullException(nameof(values));
        }

        if (values.Length == 0)
        {
            throw new ArgumentException("The class-score vector is empty, so it names no class.", nameof(values));
        }

        return AiDotNetEngine.Current.TensorArgMax(values.AsTensor(), 0).ToArray()[0];
    }

    /// <summary>
    /// The largest value of T that is at most <paramref name="value"/>: a lower bound or a radius stays a valid
    /// lower bound after the conversion (round-to-nearest can move it up by half a unit in the last place).
    /// </summary>
    public static T RoundDown(double value) => RoundOutward(value, down: true);

    /// <summary>The smallest value of T that is at least <paramref name="value"/> (for upper bounds).</summary>
    public static T RoundUp(double value) => RoundOutward(value, down: false);

    [AiDotNet.Attributes.ScalarKernel("Rounds one scalar bound; the loop searches for its neighbouring value of T.")]
    private static T RoundOutward(double value, bool down)
    {
        T rounded = NumOps.FromDouble(value);
        if (double.IsNaN(value) || double.IsInfinity(value) || IsOnSide(NumOps.ToDouble(rounded), value, down))
        {
            return rounded;
        }

        // Step away from the value until the nearest T lands on the required side; the first such step is the
        // neighbouring representable value of T. The step doubles, so this ends after at most ~2100 tries.
        double step = Math.Max(Math.Abs(value) * 1e-17, double.Epsilon);
        while (true)
        {
            rounded = NumOps.FromDouble(down ? value - step : value + step);
            if (IsOnSide(NumOps.ToDouble(rounded), value, down))
            {
                return rounded;
            }

            step *= 2;
        }
    }

    private static bool IsOnSide(double converted, double value, bool down) => down ? converted <= value : converted >= value;

    /// <summary>
    /// Builds the certified-accuracy metrics from per-input counts and the radii of certified inputs.
    /// </summary>
    /// <param name="cleanCorrect">Inputs the base model classifies correctly.</param>
    /// <param name="certifiedCorrect">Inputs certified correct at the evaluation radius.</param>
    /// <param name="radius">The evaluation radius.</param>
    /// <param name="certifiedCount">Inputs that were certified at all (not abstained).</param>
    /// <param name="radii">The certified radius of every input, zero where it was not certified.</param>
    /// <remarks>
    /// The average and median run over all examples, as <see cref="CertifiedAccuracyMetrics{T}"/> documents;
    /// the certification rate is the fraction of examples that were certified.
    /// </remarks>
    public static CertifiedAccuracyMetrics<T> Summarize(
        int cleanCorrect,
        int certifiedCorrect,
        int certifiedCount,
        T radius,
        List<T> radii)
    {
        var metrics = new CertifiedAccuracyMetrics<T>
        {
            CleanAccuracy = radii.Count > 0 ? (double)cleanCorrect / radii.Count : 0.0,
            CertifiedAccuracy = radii.Count > 0 ? (double)certifiedCorrect / radii.Count : 0.0,
            CertificationRadius = radius,
            CertificationRate = radii.Count > 0 ? (double)certifiedCount / radii.Count : 0.0,
            AverageCertifiedRadius = NumOps.Zero,
            MedianCertifiedRadius = NumOps.Zero
        };

        if (radii.Count > 0)
        {
            var engine = AiDotNetEngine.Current;
            var values = new Vector<T>(radii);
            metrics.AverageCertifiedRadius = engine.Mean<T>(values);

            // Median: the middle order statistic, or the mean of the two middle ones for an even count.
            var order = engine.TensorArgsort(values.AsTensor(), 0, false);
            var sorted = engine.TensorGather(values.AsTensor(), order, 0).ToVector();
            int count = sorted.Length;
            int mid = count / 2;
            var span = sorted.AsSpan();
            metrics.MedianCertifiedRadius = count % 2 == 0
                ? NumOps.Divide(NumOps.Add(span[mid - 1], span[mid]), NumOps.FromDouble(2.0))
                : span[mid];
        }

        return metrics;
    }
}

/// <summary>
/// The statistics of randomized smoothing (Cohen et al. 2019), computed in double whatever the model's numeric
/// type: binomial bounds of counts up to <see cref="int.MaxValue"/>, and the Gaussian quantile of a probability
/// that may round to 1 in a narrow type such as Half.
/// </summary>
internal static class SmoothingStatistics
{
    /// <summary>
    /// The one-sided Clopper-Pearson lower confidence bound of a binomial proportion at level
    /// 1 - alpha = <paramref name="confidence"/> (Cohen et al. 2019, LowerConfBound).
    /// </summary>
    public static double ClopperPearsonLower(int successes, int trials, double confidence)
        => StatisticsHelper<double>.CalculateClopperPearsonLowerBound(successes, trials, confidence);

    /// <summary>The upper end of the two-sided Clopper-Pearson interval at <paramref name="confidence"/>.</summary>
    public static double ClopperPearsonUpper(int successes, int trials, double confidence)
        => StatisticsHelper<double>.CalculateClopperPearsonInterval(successes, trials, confidence).Upper;

    /// <summary>
    /// The two-sided binomial test p-value of k successes in n trials against p = 1/2 (scipy binomtest), for k
    /// at least n / 2: min(1, 2 P(X &gt;= k)), with P(X &gt;= k) = I_{1/2}(k, n - k + 1).
    /// </summary>
    public static double TwoSidedBinomialPValue(int successes, int trials)
    {
        if (trials <= 0 || successes <= 0)
        {
            return 1.0;
        }

        double upperTail = StatisticsHelper<double>.CalculateBetaCDF(0.5, successes, trials - successes + 1.0);
        return Math.Min(1.0, 2.0 * upperTail);
    }

    /// <summary>
    /// The certified L2 radius sigma * Phi^-1(p_A_lower) (Cohen et al. 2019, Theorem 1 with p_B = 1 - p_A), or 0
    /// when p_A_lower is at most 1/2.
    /// </summary>
    public static double Radius(double lowerBound, double sigma)
    {
        // A NaN bound certifies nothing, the same as one at or below 1/2.
        if (double.IsNaN(lowerBound) || lowerBound <= 0.5)
        {
            return 0.0;
        }

        return Math.Max(sigma * InverseNormal(lowerBound), 0.0);
    }

    /// <summary>
    /// The standard normal quantile Phi^-1(p) by Wichura's algorithm AS 241 (PPND16), accurate to about 1e-16.
    /// </summary>
    /// <remarks>
    /// The certified radius scales this quantile, so it must not overstate it: the rational approximation of
    /// Abramowitz and Stegun 26.2.23 errs by up to 4.5e-4, which would certify a radius the smoothed classifier
    /// does not have.
    /// </remarks>
    public static double InverseNormal(double p)
    {
        if (!(p > 0.0 && p < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be strictly between 0 and 1.");
        }

        return StatisticalSpecialFunctions.InverseNormal(p);
    }
}
