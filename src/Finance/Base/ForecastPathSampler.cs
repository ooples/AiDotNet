using AiDotNet.Models.Options;

namespace AiDotNet.Finance.Base;

/// <summary>
/// Quantile forecasts of any length from a model that forecasts quantile levels over a fixed horizon.
/// </summary>
/// <remarks>
/// Up to the horizon these are the model's own quantiles. Past it, futures are drawn one step at a time: a value from the
/// model's forecast for the next step, then the model again with that value in its history. So a step depends on the ones
/// before it exactly as the model says, with no assumed correlation. Within the horizon each future keeps its rank among
/// the others and takes its value from the model's own quantiles for that step, so the forecast has no jump where the
/// drawn futures take over.
/// </remarks>
internal static class ForecastPathSampler
{
    /// <summary>Forecasts the next step's levels, <c>[paths][levels]</c>, for each path's values drawn so far.</summary>
    /// <param name="drawn">The drawn values, <c>[paths][steps]</c>, that continue the history.</param>
    public delegate double[][] NextStep(ReadOnlyMemory<double>[] drawn);

    /// <param name="own">The model's quantiles over its horizon, <c>[horizon][levels]</c>.</param>
    /// <param name="levels">The model's levels, ascending.</param>
    /// <param name="requested">The position in <paramref name="levels"/> of each level to return.</param>
    /// <param name="steps">The number of steps to forecast.</param>
    /// <param name="sampling">The settings.</param>
    /// <param name="next">The model's one-step forecast.</param>
    /// <returns><c>[steps][requested]</c>.</returns>
    public static double[][] Forecast(
        double[][] own, double[] levels, int[] requested, int steps, ForecastSamplingOptions sampling, NextStep next)
    {
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), steps, "At least one step must be forecast.");
        sampling.Validate();
        var result = new double[steps][];
        for (int step = 0; step < Math.Min(steps, own.Length); step++)
            result[step] = Array.ConvertAll(requested, level => own[step][level]);
        if (steps <= own.Length) return result;

        var distribution = new ForecastQuantileFunction(levels, sampling);
        var random = sampling.Seed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        int count = sampling.Samples ?? 1000;
        var paths = new double[count][];
        for (int path = 0; path < count; path++) paths[path] = new double[steps];

        for (int step = 0; step < steps; step++)
        {
            double[] uniforms = Uniforms(count, random);
            var drawn = new double[count];
            if (step == 0)
            {
                // Every future starts from the same history, so they share one forecast.
                drawn = distribution.Values(own[0], uniforms);
            }
            else
            {
                for (int start = 0; start < count; start += sampling.MaxPathsPerBatch)
                {
                    int size = Math.Min(sampling.MaxPathsPerBatch, count - start);
                    var prefixes = new ReadOnlyMemory<double>[size];
                    for (int i = 0; i < size; i++)
                        prefixes[i] = new ReadOnlyMemory<double>(paths[start + i], 0, step);
                    double[][] forecasts = next(prefixes);
                    for (int i = 0; i < size; i++)
                        drawn[start + i] = distribution.Values(forecasts[i], new[] { uniforms[start + i] })[0];
                }

                if (step < own.Length)
                {
                    var order = Enumerable.Range(0, count).ToArray();
                    Array.Sort((double[])drawn.Clone(), order);
                    double[] values = distribution.Values(
                        own[step], Enumerable.Range(0, count).Select(rank => (rank + 0.5) / count).ToArray());
                    for (int rank = 0; rank < count; rank++) drawn[order[rank]] = values[rank];
                }
            }

            for (int path = 0; path < count; path++)
                paths[path][step] = drawn[path];

            if (step < own.Length) continue;
            Array.Sort(drawn);
            result[step] = Array.ConvertAll(requested, level => Empirical(drawn, levels[level]));
        }

        return result;
    }

    // One draw from each of `count` equal slices of (0, 1), in random order: each is uniform on its own, and together they
    // cover the distribution evenly, which steadies the quantiles.
    private static double[] Uniforms(int count, Random random)
    {
        var uniforms = new double[count];
        for (int i = 0; i < count; i++)
        {
            double value = (i + random.NextDouble()) / count;
            uniforms[i] = Math.Min(Math.Max(value, 1e-12), 1 - 1e-12);
        }

        for (int i = count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (uniforms[i], uniforms[j]) = (uniforms[j], uniforms[i]);
        }

        return uniforms;
    }

    /// <summary>The value at a level of sorted values, linearly between neighbours.</summary>
    public static double Empirical(double[] sorted, double level)
    {
        double position = level * (sorted.Length - 1);
        int below = (int)position;
        if (below + 1 >= sorted.Length) return sorted[sorted.Length - 1];
        return sorted[below] + (position - below) * (sorted[below + 1] - sorted[below]);
    }
}
