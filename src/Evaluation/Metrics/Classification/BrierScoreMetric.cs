using AiDotNet.Evaluation.Enums;
using AiDotNet.Evaluation.Results.Core;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Evaluation.Metrics.Classification;

/// <summary>
/// Computes Brier Score: mean squared error of probability predictions.
/// </summary>
/// <remarks>
/// <para>
/// Brier Score = (1/N) * Σ(p_i - y_i)²
/// </para>
/// <para>
/// <b>For Beginners:</b> Brier score measures how close predicted probabilities are to actual outcomes.
/// <list type="bullet">
/// <item>Brier = 0: Perfect predictions (probabilities match outcomes exactly)</item>
/// <item>Brier = 0.25: Random guessing for binary classification</item>
/// <item>Brier = 1: Completely wrong (predicting 0% for all actual positives)</item>
/// </list>
/// </para>
/// <para>
/// <b>Advantages:</b> Sensitive to calibration, proper scoring rule, penalizes overconfidence.
/// </para>
/// </remarks>
public class BrierScoreMetric<T> : IProbabilisticClassificationMetric<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc />
    public string Name => "BrierScore";
    /// <inheritdoc />
    public string Category => "Classification";
    /// <inheritdoc />
    public string Description => "Mean squared error of probability predictions.";
    /// <inheritdoc />
    public MetricDirection Direction => MetricDirection.LowerIsBetter;
    /// <inheritdoc />
    public T? MinValue => NumOps.Zero;
    /// <inheritdoc />
    public T? MaxValue => NumOps.One;
    /// <inheritdoc />
    public bool RequiresProbabilities => true;
    /// <inheritdoc />
    public bool SupportsMultiClass => true;

    /// <inheritdoc />
    public T Compute(ReadOnlySpan<T> probabilities, ReadOnlySpan<T> actuals, int numClasses = 2)
    {
        if (probabilities.Length == 0) return NumOps.Zero;

        if (numClasses == 2)
        {
            if (probabilities.Length != actuals.Length)
                throw new ArgumentException("For binary, probabilities and actuals must have same length.");
            return ComputeBinaryBrier(probabilities, actuals);
        }
        else
        {
            return ComputeMultiClassBrier(probabilities, actuals, numClasses);
        }
    }

    private T ComputeBinaryBrier(ReadOnlySpan<T> probs, ReadOnlySpan<T> actuals)
    {
        var engine = AiDotNetEngine.Current;
        using var noGrad = new NoGradScope<T>();
        var diff = engine.TensorSubtract(EvaluationTensorOps<T>.ToTensor(probs).Cast<double>(), EvaluationTensorOps<T>.ToTensor(actuals).Cast<double>());
        return NumOps.FromDouble(engine.TensorMean(engine.TensorSquare(diff)));
    }

    private T ComputeMultiClassBrier(ReadOnlySpan<T> probs, ReadOnlySpan<T> actuals, int numClasses)
    {
        // Brier (1950), scikit-learn's multiclass brier_score_loss: the squared error summed over the classes and
        // averaged over the samples, so the mean over the n * numClasses cells is scaled back up by numClasses.
        var engine = AiDotNetEngine.Current;
        using var noGrad = new NoGradScope<T>();
        int n = actuals.Length;
        if (probs.Length != n * numClasses)
            throw new ArgumentException($"Expected {n * numClasses} probabilities for {n} samples and {numClasses} classes.", nameof(probs));
        var probMatrix = engine.Reshape(EvaluationTensorOps<T>.ToTensor(probs).Cast<double>(), new[] { n, numClasses });
        var labels = EvaluationTensorOps<T>.ClassIndexLabels(EvaluationTensorOps<T>.ToTensor(actuals), numClasses);
        var oneHot = EvaluationTensorOps<T>.RoundedOneHot(labels, numClasses).Cast<double>();
        return NumOps.FromDouble(numClasses * engine.TensorMean(engine.TensorSquare(engine.TensorSubtract(probMatrix, oneHot))));
    }

    /// <inheritdoc />
    public MetricWithCI<T> ComputeWithCI(ReadOnlySpan<T> probabilities, ReadOnlySpan<T> actuals,
        int numClasses = 2, ConfidenceIntervalMethod ciMethod = ConfidenceIntervalMethod.PercentileBootstrap,
        double confidenceLevel = 0.95, int bootstrapSamples = 1000, int? randomSeed = null)
    {
        if (bootstrapSamples < 2)
            throw new ArgumentOutOfRangeException(nameof(bootstrapSamples), "Bootstrap samples must be at least 2.");
        if (confidenceLevel <= 0 || confidenceLevel >= 1)
            throw new ArgumentOutOfRangeException(nameof(confidenceLevel), "Confidence level must be between 0 and 1 (exclusive).");

        // Map multiclass labels to column indices once, from the full data, so every bootstrap draw keeps the same
        // class-to-column correspondence (a draw may miss classes and could not infer the mapping on its own).
        if (numClasses > 2 && actuals.Length > 0)
        {
            actuals = EvaluationTensorOps<T>.ClassIndexLabels(EvaluationTensorOps<T>.ToTensor(actuals), numClasses).ToArray();
        }

        var value = Compute(probabilities, actuals, numClasses);
        var (lower, upper) = BootstrapCI(probabilities, actuals, numClasses, bootstrapSamples, confidenceLevel, randomSeed);
        return new MetricWithCI<T>(value, lower, upper, confidenceLevel, ciMethod, Name, Direction);
    }

    private (T, T) BootstrapCI(ReadOnlySpan<T> probs, ReadOnlySpan<T> actuals, int numClasses,
        int samples, double conf, int? seed)
    {
        int n = actuals.Length;
        if (n == 0) return (NumOps.Zero, NumOps.One);
        var random = seed.HasValue ? RandomHelper.CreateSeededRandom(seed.Value) : RandomHelper.CreateSecureRandom();
        var values = new List<T>(samples);
        var probArr = probs.ToArray();
        var actArr = actuals.ToArray();
        int probsPerSample = numClasses == 2 ? 1 : numClasses;

        for (int b = 0; b < samples; b++)
        {
            var sp = new T[n * probsPerSample];
            var sa = new T[n];
            for (int i = 0; i < n; i++)
            {
                int idx = random.Next(n);
                sa[i] = actArr[idx];
                for (int c = 0; c < probsPerSample; c++)
                    sp[i * probsPerSample + c] = probArr[idx * probsPerSample + c];
            }
            values.Add(Compute(sp, sa, numClasses));
        }
        double alpha = 1 - conf;
        int lo = Math.Max(0, (int)(alpha / 2 * samples));
        int hi = Math.Min(samples - 1, (int)((1 - alpha / 2) * samples) - 1);
        return EvaluationTensorOps<T>.OrderStatistics(values, lo, hi);
    }
}
