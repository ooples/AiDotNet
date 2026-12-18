using AiDotNet.Enums;

namespace AiDotNet.AutoML;

internal static class AutoMLParameterSampler
{
    public static Dictionary<string, object> Sample(Random random, IReadOnlyDictionary<string, ParameterRange> searchSpace)
    {
        if (random is null)
        {
            throw new ArgumentNullException(nameof(random));
        }

        if (searchSpace is null)
        {
            throw new ArgumentNullException(nameof(searchSpace));
        }

        var sample = new Dictionary<string, object>(StringComparer.Ordinal);

        foreach (var (name, range) in searchSpace)
        {
            Validate(name, range);
            sample[name] = SampleSingle(random, range);
        }

        return sample;
    }

    private static object SampleSingle(Random random, ParameterRange range)
    {
        switch (range.Type)
        {
            case ParameterType.Boolean:
                return random.NextDouble() >= 0.5;

            case ParameterType.Categorical:
                if (range.CategoricalValues is null || range.CategoricalValues.Count == 0)
                {
                    return range.DefaultValue ?? string.Empty;
                }

                return range.CategoricalValues[random.Next(range.CategoricalValues.Count)];

            case ParameterType.Integer:
                return SampleInteger(random, range);

            case ParameterType.Float:
            case ParameterType.Continuous:
                return SampleDouble(random, range);

            default:
                return range.DefaultValue ?? string.Empty;
        }
    }

    /// <summary>
    /// Validates a numeric range the way Optuna's distributions do: a step cannot be combined with
    /// log-scale sampling (Optuna: "The parameter `step` is not supported when `log` is true."),
    /// and log-scale bounds must be positive.
    /// </summary>
    internal static void Validate(string name, ParameterRange range)
    {
        if (range is null)
        {
            throw new ArgumentNullException(nameof(range), $"Parameter range '{name}' is null.");
        }

        bool numeric = range.Type == ParameterType.Integer || range.Type == ParameterType.Float || range.Type == ParameterType.Continuous;
        if (!numeric)
        {
            return;
        }

        if (range.Step.HasValue && !(range.Step.Value > 0))
        {
            throw new ArgumentException($"Parameter '{name}': Step must be positive.", nameof(range));
        }

        if (!range.UseLogScale)
        {
            return;
        }

        bool stepIsTrivial = range.Type == ParameterType.Integer && range.Step.HasValue && Math.Abs(range.Step.Value - 1.0) < 1e-12;
        if (range.Step.HasValue && !stepIsTrivial)
        {
            throw new ArgumentException(
                $"Parameter '{name}': Step is not supported when UseLogScale is true.", nameof(range));
        }

        double min = range.MinValue is null ? 0.0 : Convert.ToDouble(range.MinValue);
        double max = range.MaxValue is null ? min + 1.0 : Convert.ToDouble(range.MaxValue);
        double low = Math.Min(min, max);
        if (range.Type == ParameterType.Integer ? low < 1 : low <= 0)
        {
            throw new ArgumentException(
                $"Parameter '{name}': log-scale sampling requires MinValue {(range.Type == ParameterType.Integer ? ">= 1" : "> 0")}.",
                nameof(range));
        }
    }

    /// <summary>
    /// Snaps a value to the grid <c>min + k * step</c>, with <c>k</c> rounded to the nearest
    /// integer and clamped to <c>[0, floor((max - min) / step)]</c>, so the result is always
    /// on the grid and inside <c>[min, max]</c> (Optuna's stepped FloatDistribution semantics).
    /// </summary>
    internal static double SnapToGrid(double value, double min, double max, double step)
    {
        if (max < min)
        {
            (min, max) = (max, min);
        }

        double maxIndex = Math.Floor(((max - min) / step) + 1e-9);
        double k = Math.Floor(((value - min) / step) + 0.5);
        k = Math.Max(0.0, Math.Min(maxIndex, k));
        return Math.Min(max, min + (k * step));
    }

    private static int SampleInteger(Random random, ParameterRange range)
    {
        int min = range.MinValue is null ? 0 : Convert.ToInt32(range.MinValue);
        int max = range.MaxValue is null ? min + 1 : Convert.ToInt32(range.MaxValue);

        if (max < min)
        {
            (min, max) = (max, min);
        }

        if (min == max)
        {
            return min;
        }

        if (range.UseLogScale)
        {
            // Optuna suggest_int(log=True): u ~ U[log(low - 0.5), log(high + 0.5)],
            // value = round(exp(u)) clipped to [low, high] (each integer gets the log-width of its
            // rounding cell).
            double logLow = Math.Log(min - 0.5);
            double logHigh = Math.Log(max + 0.5);
            double u = logLow + ((logHigh - logLow) * random.NextDouble());
            double rounded = Math.Round(Math.Exp(u));
            return (int)Math.Max(min, Math.Min(max, rounded));
        }

        if (range.Step.HasValue && range.Step.Value > 0)
        {
            int step = Math.Max(1, (int)Math.Round(range.Step.Value));
            int count = ((max - min) / step) + 1;
            int idx = random.Next(count);
            return min + (idx * step);
        }

        return random.Next(min, max + 1);
    }

    private static double SampleDouble(Random random, ParameterRange range)
    {
        double min = range.MinValue is null ? 0.0 : Convert.ToDouble(range.MinValue);
        double max = range.MaxValue is null ? min + 1.0 : Convert.ToDouble(range.MaxValue);

        if (max < min)
        {
            (min, max) = (max, min);
        }

        if (Math.Abs(max - min) < double.Epsilon)
        {
            return min;
        }

        if (range.UseLogScale)
        {
            double logMin = Math.Log(min);
            double logMax = Math.Log(max);
            double value = logMin + ((logMax - logMin) * random.NextDouble());
            return Math.Max(min, Math.Min(max, Math.Exp(value)));
        }

        if (range.Step.HasValue && range.Step.Value > 0)
        {
            // Uniform over the grid points min + k*step, k = 0..floor((max-min)/step)
            // (Optuna widens the bounds by half a step and rounds, which is equivalent).
            double step = range.Step.Value;
            // The grid index stays a double: a fine step over a wide range has more points than an int holds.
            double maxIndex = Math.Floor(((max - min) / step) + 1e-9);
            double index = Math.Min(Math.Floor(random.NextDouble() * (maxIndex + 1.0)), maxIndex);
            return Math.Min(max, min + (index * step));
        }

        return min + ((max - min) * random.NextDouble());
    }
}
