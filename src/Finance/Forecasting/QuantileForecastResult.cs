using System;
using System.Collections.Generic;
using System.Linq;

namespace AiDotNet.Finance.Forecasting;

/// <summary>
/// Represents the result of a probabilistic/quantile forecast from a time series foundation model.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A quantile forecast doesn't just predict a single value — it predicts
/// a range of possible values with associated probabilities. For example:
/// <list type="bullet">
/// <item>10th percentile: There's a 10% chance the actual value will be below this</item>
/// <item>50th percentile (median): The "middle" forecast — equally likely to be above or below</item>
/// <item>90th percentile: There's a 90% chance the actual value will be below this</item>
/// </list>
/// This gives you prediction intervals (confidence bands) instead of just point predictions.
/// </para>
/// <para>
/// <b>Supported Models:</b> Chronos-2, Moirai 2.0, TimesFM 2.5, Chronos-Bolt, Lag-Llama,
/// and diffusion-based models (TimeGrad, CSDI, TSDiff) that produce sample-based forecasts.
/// </para>
/// </remarks>
public class QuantileForecastResult<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets the point forecast (median or mean prediction) of shape [horizon].
    /// </summary>
    public Tensor<T> PointForecast { get; }

    /// <summary>
    /// Gets the quantile levels (e.g., [0.1, 0.25, 0.5, 0.75, 0.9]).
    /// </summary>
    public IReadOnlyList<double> QuantileLevels { get; }

    /// <summary>
    /// Gets the quantile forecasts as a dictionary mapping quantile level to forecast tensor.
    /// Each tensor has shape [horizon].
    /// </summary>
    public IReadOnlyDictionary<double, Tensor<T>> QuantileForecasts { get; }

    /// <summary>
    /// Gets the forecast horizon (number of predicted time steps).
    /// </summary>
    public int Horizon => PointForecast.Length;

    /// <summary>
    /// Creates a quantile forecast result from precomputed quantile tensors.
    /// </summary>
    /// <param name="pointForecast">The point (median/mean) forecast.</param>
    /// <param name="quantileForecasts">Mapping from quantile level to forecast tensor.</param>
    public QuantileForecastResult(Tensor<T> pointForecast, Dictionary<double, Tensor<T>> quantileForecasts)
    {
        Guard.NotNull(pointForecast);
        Guard.NotNull(quantileForecasts);

        // Defensive copy to prevent external mutation
        var copy = new Dictionary<double, Tensor<T>>(quantileForecasts.Count);
        foreach (var kvp in quantileForecasts)
        {
            if (kvp.Key < 0.0 || kvp.Key > 1.0)
                throw new ArgumentOutOfRangeException(nameof(quantileForecasts), $"Quantile level {kvp.Key} must be between 0 and 1.");
            if (kvp.Value is null)
                throw new ArgumentException($"Quantile forecast tensor for q={kvp.Key:F2} is null.", nameof(quantileForecasts));
            if (kvp.Value.Length != pointForecast.Length)
                throw new ArgumentException($"Quantile forecast for q={kvp.Key:F2} has length {kvp.Value.Length} but point forecast has length {pointForecast.Length}.", nameof(quantileForecasts));
            copy[kvp.Key] = kvp.Value;
        }

        PointForecast = pointForecast;
        QuantileForecasts = copy;
        QuantileLevels = copy.Keys.OrderBy(q => q).ToList();
    }

    /// <summary>
    /// Creates a quantile forecast result from sample trajectories.
    /// </summary>
    /// <param name="samples">List of sample trajectories, each of shape [horizon].</param>
    /// <param name="quantileLevels">Quantile levels to compute (e.g., [0.1, 0.5, 0.9]).</param>
    /// <remarks>
    /// <b>For Beginners:</b> Diffusion-based models (TimeGrad, CSDI) produce many sample
    /// trajectories. This constructor converts those samples into quantile forecasts by
    /// sorting the samples at each time step and picking the appropriate percentiles.
    /// </remarks>
    public QuantileForecastResult(IReadOnlyList<Tensor<T>> samples, double[] quantileLevels)
    {
        Guard.NotNull(samples);
        Guard.NotNull(quantileLevels);

        if (quantileLevels.Length == 0)
            throw new ArgumentException("At least one quantile level is required.", nameof(quantileLevels));

        // Validate quantile levels are in (0, 1) and distinct
        var seen = new HashSet<double>();
        for (int i = 0; i < quantileLevels.Length; i++)
        {
            if (quantileLevels[i] <= 0.0 || quantileLevels[i] >= 1.0)
                throw new ArgumentOutOfRangeException(nameof(quantileLevels),
                    $"Quantile level {quantileLevels[i]} at index {i} must be in (0, 1).");
            if (!seen.Add(quantileLevels[i]))
                throw new ArgumentException(
                    $"Duplicate quantile level {quantileLevels[i]} at index {i}.", nameof(quantileLevels));
        }

        if (samples.Count == 0)
            throw new ArgumentException("At least one sample is required.", nameof(samples));

        int horizon = samples[0].Length;
        for (int i = 1; i < samples.Count; i++)
        {
            if (samples[i].Length != horizon)
                throw new ArgumentException($"All samples must have equal length. Sample 0 has length {horizon}, but sample {i} has length {samples[i].Length}.", nameof(samples));
        }
        int numSamples = samples.Count;

        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var rows = new Tensor<T>[numSamples];
        for (int s = 0; s < numSamples; s++)
            rows[s] = engine.Reshape(samples[s].Contiguous(), new[] { horizon });
        var grid = engine.TensorStack(rows, 0);

        // Compute point forecast as mean of samples
        PointForecast = engine.TensorDivideScalar(engine.ReduceSum(grid, new[] { 0 }, false), NumOps.FromDouble(numSamples));

        var qForecasts = new Dictionary<double, Tensor<T>>();
        if (horizon == 0)
        {
            foreach (double q in quantileLevels)
            {
                qForecasts[q] = new Tensor<T>(new[] { 0 });
            }
        }
        else if (engine.TensorCountNonzero(engine.TensorIsNan(grid)) > 0)
        {
            // NaN sorts first under the default double ordering; preserve that exact placement
            // via bulk double conversion without per-element tensor/NumOps access.
            double[] gridDoubles = AiDotNet.Helpers.ConversionsHelper.ToDoubles<T>(grid.Contiguous().AsSpan());
            var qBuffers = new Dictionary<double, double[]>(quantileLevels.Length);
            foreach (double q in quantileLevels)
            {
                qBuffers[q] = new double[horizon];
            }

            var values = new double[numSamples];
            for (int t = 0; t < horizon; t++)
            {
                for (int s = 0; s < numSamples; s++)
                    values[s] = gridDoubles[s * horizon + t];
                Array.Sort(values);

                foreach (double q in quantileLevels)
                {
                    int idx = (int)Math.Floor(q * (numSamples - 1));
                    idx = Math.Max(0, Math.Min(idx, numSamples - 1));
                    qBuffers[q][t] = values[idx];
                }
            }

            var qShape = new[] { horizon };
            foreach (double q in quantileLevels)
            {
                qForecasts[q] = new Tensor<T>(AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(qBuffers[q]), qShape);
            }
        }
        else
        {
            // Sort the samples at every step once; quantile q reads sorted row floor(q * (n - 1)).
            var sorted = engine.TensorSort(grid, 0, false).Values;
            foreach (double q in quantileLevels)
            {
                int idx = (int)Math.Floor(q * (numSamples - 1));
                idx = Math.Max(0, Math.Min(idx, numSamples - 1));
                qForecasts[q] = engine.Reshape(engine.TensorNarrow(sorted, 0, idx, 1), new[] { horizon }).Clone();
            }
        }

        QuantileForecasts = qForecasts;
        QuantileLevels = quantileLevels.OrderBy(q => q).ToList();
    }

    /// <summary>
    /// Gets the prediction interval at the specified confidence level.
    /// </summary>
    /// <param name="confidenceLevel">Confidence level (e.g., 0.9 for 90% interval).</param>
    /// <returns>Tuple of (lower bound tensor, upper bound tensor) each of shape [horizon].</returns>
    /// <remarks>
    /// <b>For Beginners:</b> A 90% prediction interval means there's roughly a 90% chance
    /// the actual value falls within [lower, upper] at each time step.
    /// </remarks>
    public (Tensor<T> Lower, Tensor<T> Upper) GetPredictionInterval(double confidenceLevel = 0.9)
    {
        if (confidenceLevel <= 0.0 || confidenceLevel >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(confidenceLevel), confidenceLevel, "Confidence level must be between 0 and 1 (exclusive).");

        double lowerQ = (1.0 - confidenceLevel) / 2.0;
        double upperQ = 1.0 - lowerQ;

        var lower = GetClosestQuantile(lowerQ);
        var upper = GetClosestQuantile(upperQ);

        return (lower, upper);
    }

    private Tensor<T> GetClosestQuantile(double target)
    {
        double bestDist = double.MaxValue;
        Tensor<T>? bestTensor = null;

        foreach (var kvp in QuantileForecasts)
        {
            double dist = Math.Abs(kvp.Key - target);
            if (dist < bestDist)
            {
                bestDist = dist;
                bestTensor = kvp.Value;
            }
        }

        return bestTensor ?? PointForecast;
    }
}
