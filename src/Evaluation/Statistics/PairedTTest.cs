using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Evaluation.Statistics;

/// <summary>
/// Paired t-test: compares means of two related samples.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Use this test when you have paired observations, such as:
/// <list type="bullet">
/// <item>Before/after measurements on the same subjects</item>
/// <item>Same dataset evaluated by two different models (paired by sample)</item>
/// <item>Cross-validation fold results for two models on the same folds</item>
/// </list>
/// The test determines if there's a significant difference between the pairs.</para>
/// <para><b>Assumptions:</b>
/// <list type="bullet">
/// <item>The differences between pairs are approximately normally distributed</item>
/// <item>Pairs are independent of each other</item>
/// <item>Data is continuous (or at least ordinal with many levels)</item>
/// </list>
/// </para>
/// </remarks>
public class PairedTTest<T> : IPairedTest<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc />
    public string Name => "Paired t-test";
    /// <inheritdoc />
    public string Description => "Compares means of two related samples (e.g., same dataset, two models).";

    /// <inheritdoc />
    public StatisticalTestResult<T> Test(T[] sample1, T[] sample2, double alpha = 0.05)
    {
        if (sample1.Length != sample2.Length)
            throw new ArgumentException("Paired samples must have the same length.");
        if (sample1.Length < 2)
            throw new ArgumentException("Need at least 2 paired observations.");

        int n = sample1.Length;

        // Calculate differences
        var engine = AiDotNetEngine.Current;
        double meanDiff, sumSqDiff;
        using (new NoGradScope<T>())
        {
            var differences = engine.TensorSubtract(new Tensor<T>(sample1, new[] { n }).Cast<double>(),
                new Tensor<T>(sample2, new[] { n }).Cast<double>());
            meanDiff = engine.TensorMean(differences);
            sumSqDiff = TensorReductionHelper.SumOfSquares(engine, engine.TensorSubtractScalar(differences, meanDiff));
        }
        double stdDiff = Math.Sqrt(sumSqDiff / (n - 1));

        // Handle zero-variance case (all differences are identical)
        if (stdDiff < 1e-12)
        {
            // If mean difference is also zero, samples are identical (not significant)
            // If mean difference is non-zero but variance is zero, it's highly significant
            double pValueZeroVar = Math.Abs(meanDiff) < 1e-12 ? 1.0 : 0.0;
            return new StatisticalTestResult<T>
            {
                TestName = Name,
                Statistic = NumOps.Zero,
                PValue = NumOps.FromDouble(pValueZeroVar),
                IsSignificant = pValueZeroVar < alpha,
                Alpha = alpha,
                DegreesOfFreedom = n - 1,
                EffectSize = NumOps.Zero,
                Description = "All paired differences are identical; t-statistic undefined."
            };
        }

        // Calculate t-statistic
        double standardError = stdDiff / Math.Sqrt(n);
        double tStat = meanDiff / standardError;

        // Calculate degrees of freedom
        int df = n - 1;

        // Two-sided p-value of Student's t distribution
        double pValue = 2 * StatisticalSpecialFunctions.StudentTSurvival(Math.Abs(tStat), df);

        // Calculate Cohen's d effect size
        double cohensD = meanDiff / stdDiff;

        return new StatisticalTestResult<T>
        {
            TestName = Name,
            Statistic = NumOps.FromDouble(tStat),
            PValue = NumOps.FromDouble(pValue),
            IsSignificant = pValue < alpha,
            Alpha = alpha,
            DegreesOfFreedom = df,
            EffectSize = NumOps.FromDouble(cohensD),
            Description = $"Mean difference = {meanDiff:F4}, Cohen's d = {cohensD:F4}"
        };
    }
}
