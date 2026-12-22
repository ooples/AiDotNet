namespace AiDotNet.TimeSeries;

/// <summary>
/// The distribution of the values a GARCH model forecasts, around their conditional mean.
/// </summary>
/// <remarks>
/// One step ahead it is normal. Further ahead the variance depends on shocks that have not happened yet, which gives it
/// heavier tails than a normal distribution. The paths of the variance are therefore simulated, always with the same seed,
/// and the normal distributions they lead to are averaged; every path counts together with its mirror image, so the
/// distribution is symmetric about the mean.
/// </remarks>
internal sealed class GarchForecastDistribution
{
    private const int Paths = 10_000;

    // Per step ahead and path: the variance of the step's own shock, and what the earlier shocks added to the value.
    private readonly double[][] _variances;
    private readonly double[][] _carried;

    /// <param name="omega">The constant of the variance equation.</param>
    /// <param name="alpha">The weights of the past squared shocks, the latest first.</param>
    /// <param name="beta">The weights of the past variances, the latest first.</param>
    /// <param name="shocks">The shocks up to now, the latest last.</param>
    /// <param name="variances">Their variances.</param>
    /// <param name="response">What a unit shock adds to the value 0, 1, ... steps later; the first entry is 1.</param>
    /// <param name="seed">The seed of the simulated shocks.</param>
    internal GarchForecastDistribution(
        double omega, double[] alpha, double[] beta, double[] shocks, double[] variances, double[] response, int seed)
    {
        int steps = response.Length;
        _variances = new double[steps][];
        _carried = new double[steps][];
        bool remembers = response.Skip(1).Any(weight => weight != 0.0);
        var simulated = new double[steps][];
        var random = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        for (int h = 0; h < steps; h++)
        {
            var variance = Enumerable.Repeat(omega, Paths).ToArray();
            for (int i = 0; i < alpha.Length; i++)
            {
                Accumulate(variance, alpha[i], h - 1 - i, simulated, shocks, square: true);
            }

            for (int j = 0; j < beta.Length; j++)
            {
                Accumulate(variance, beta[j], h - 1 - j, _variances, variances, square: false);
            }

            var carried = new double[remembers ? Paths : 0];
            for (int back = 1; remembers && back <= h; back++)
            {
                double[] shock = simulated[h - back];
                for (int path = 0; path < Paths; path++) carried[path] += response[back] * shock[path];
            }

            _variances[h] = variance;
            _carried[h] = carried;
            if (h == steps - 1) break;

            simulated[h] = new double[Paths];
            for (int path = 0; path < Paths; path++) simulated[h][path] = Math.Sqrt(variance[path]) * NormalDistribution.Sample(random);
        }
    }

    // Adds the weighted value (or its square) at a time: a simulated one from time 0 on, an observed one before it.
    private static void Accumulate(double[] target, double weight, int time, double[][] simulated, double[] observed, bool square)
    {
        if (time < 0)
        {
            int index = observed.Length + time;
            if (index < 0) return;
            double value = weight * (square ? observed[index] * observed[index] : observed[index]);
            for (int path = 0; path < target.Length; path++) target[path] += value;
            return;
        }

        double[] values = simulated[time];
        for (int path = 0; path < target.Length; path++)
        {
            target[path] += weight * (square ? values[path] * values[path] : values[path]);
        }
    }

    /// <summary>The deviation from the mean that a value stays below with the given probability.</summary>
    /// <param name="step">The step ahead, 0 for the next value.</param>
    /// <param name="probability">The probability, between 0 and 1.</param>
    internal double Quantile(int step, double probability)
    {
        double[] variance = _variances[step], carried = _carried[step];
        double normal = NormalDistribution.Quantile(probability);
        if (step == 0) return normal * Math.Sqrt(variance[0]);
        if (probability == 0.5) return 0.0;
        if (probability < 0.5) return -Quantile(step, 1.0 - probability);

        // Newton's method on the averaged distribution function, kept inside a bracket.
        double spread = Math.Sqrt(variance.Average() + (carried.Length > 0 ? carried.Average(value => value * value) : 0.0));
        double low = 0.0, high = double.PositiveInfinity, value = normal * spread;
        for (int iteration = 0; iteration < 200; iteration++)
        {
            (double cumulative, double density) = At(variance, carried, value);
            if (cumulative < probability) low = value;
            else high = value;

            double next = value - ((cumulative - probability) / density);
            if (!(next > low && next < high)) next = double.IsInfinity(high) ? value + spread : 0.5 * (low + high);
            bool settled = Math.Abs(next - value) <= 1e-10 * spread;
            value = next;
            if (settled) break;
        }

        return value;
    }

    private static (double Cumulative, double Density) At(double[] variance, double[] carried, double value)
    {
        double cumulative = 0.0, density = 0.0;
        for (int path = 0; path < variance.Length; path++)
        {
            double deviation = Math.Sqrt(variance[path]);
            double shift = carried.Length > 0 ? carried[path] : 0.0;
            double below = (value - shift) / deviation;
            double probability = NormalDistribution.Cumulative(below), height = Math.Exp(-0.5 * below * below);
            if (shift != 0.0)
            {
                double mirrored = (value + shift) / deviation;
                probability = 0.5 * (probability + NormalDistribution.Cumulative(mirrored));
                height = 0.5 * (height + Math.Exp(-0.5 * mirrored * mirrored));
            }

            cumulative += probability;
            density += height / deviation;
        }

        return (cumulative / variance.Length, density / (variance.Length * Math.Sqrt(2.0 * Math.PI)));
    }
}
