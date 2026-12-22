namespace AiDotNet.AnomalyDetection.Statistical;

/// <summary>
/// The distribution of Dixon's ratio Q = (largest - second largest) / (largest - smallest) in a normal sample.
/// </summary>
/// <remarks>
/// With x the largest value and v the range, the other n - 2 values must lie between x - v and x - r v, so
/// P(Q &gt; r) = n (n - 1) times the double integral of phi(x) phi(x - v) [Phi(x - r v) - Phi(x - v)]^(n - 2).
/// The integrals use composite 16-point Gauss-Legendre rules.
/// </remarks>
internal static class DixonQDistribution
{
    private static readonly double[] HalfNodes =
    {
        0.0950125098376374, 0.2816035507792589, 0.4580167776572274, 0.6178762444026438,
        0.7554044083550030, 0.8656312023878318, 0.9445750230732326, 0.9894009349916499,
    };

    private static readonly double[] HalfWeights =
    {
        0.1894506104550685, 0.1826034150449236, 0.1691565193950025, 0.1495959888165767,
        0.1246289712555339, 0.0951585116824928, 0.0622535239386479, 0.0271524594117541,
    };

    /// <summary>The value that Q exceeds at one end or the other with probability <paramref name="alpha"/>.</summary>
    internal static double TwoSidedCriticalValue(int n, double alpha)
    {
        double low = 0.0;
        double high = 1.0;
        for (int i = 0; i < 60 && high - low > 1e-12; i++)
        {
            double middle = 0.5 * (low + high);
            if (2.0 * UpperTail(n, middle) > alpha) low = middle;
            else high = middle;
        }

        return 0.5 * (low + high);
    }

    /// <summary>P(Q &gt; r) for the largest value.</summary>
    internal static double UpperTail(int n, double r)
    {
        var (x, xWeights) = Rule(-8.0, 10.0, 12);
        var (v, vWeights) = Rule(0.0, 18.0, 12);
        double total = 0.0;
        for (int i = 0; i < x.Length; i++)
        {
            double inner = 0.0;
            for (int j = 0; j < v.Length; j++)
            {
                double between = NormalCdf(x[i] - r * v[j]) - NormalCdf(x[i] - v[j]);
                if (between > 0.0)
                {
                    inner += vWeights[j] * NormalDensity(x[i] - v[j]) * Math.Pow(between, n - 2);
                }
            }

            total += xWeights[i] * NormalDensity(x[i]) * inner;
        }

        return n * (n - 1.0) * total;
    }

    private static double NormalDensity(double z) => Math.Exp(-0.5 * z * z) / Math.Sqrt(2.0 * Math.PI);

    private static double NormalCdf(double z) => StandardNormal.Cdf(z);

    private static readonly AiDotNet.Distributions.NormalDistribution<double> StandardNormal =
        new AiDotNet.Distributions.NormalDistribution<double>(0.0, 1.0);

    private static (double[] Nodes, double[] Weights) Rule(double from, double to, int panels)
    {
        int half = HalfNodes.Length;
        var nodes = new double[panels * 2 * half];
        var weights = new double[nodes.Length];
        double radius = 0.5 * (to - from) / panels;
        int next = 0;
        for (int p = 0; p < panels; p++)
        {
            double centre = from + (2 * p + 1) * radius;
            for (int i = 0; i < half; i++)
            {
                nodes[next] = centre - radius * HalfNodes[i];
                weights[next++] = radius * HalfWeights[i];
                nodes[next] = centre + radius * HalfNodes[i];
                weights[next++] = radius * HalfWeights[i];
            }
        }

        return (nodes, weights);
    }
}
