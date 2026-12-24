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
    // The integration over the largest value and the range: outside these limits the normal density is below 1e-14. With 12
    // panels of 16 nodes the tail is accurate to 1e-12 for up to 200 rows.
    private const double LowestMaximum = -8.0;
    private const double HighestMaximum = 10.0;
    private const double LargestRange = 18.0;
    private const int Panels = 12;

    // The cutoff is bisected on [0, 1] to this width, which takes 40 of the steps
    private const double CutoffTolerance = 1e-12;
    private const int BisectionSteps = 60;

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
        for (int i = 0; i < BisectionSteps && high - low > CutoffTolerance; i++)
        {
            double middle = 0.5 * (low + high);
            // Both end gaps exceed r together only if they fit into the range, r < 1/2; such samples count once
            double both = middle < 0.5 ? UpperTail(n, middle, bothEnds: true) : 0.0;
            if (2.0 * UpperTail(n, middle) - both > alpha) low = middle;
            else high = middle;
        }

        return 0.5 * (low + high);
    }

    /// <summary>P(Q &gt; r) for the largest value, or for the largest and the smallest value together.</summary>
    internal static double UpperTail(int n, double r, bool bothEnds = false)
    {
        var (x, xWeights) = Rule(LowestMaximum, HighestMaximum, Panels);
        var (v, vWeights) = Rule(0.0, LargestRange, Panels);
        double total = 0.0;
        for (int i = 0; i < x.Length; i++)
        {
            double inner = 0.0;
            for (int j = 0; j < v.Length; j++)
            {
                // The other values lie between the smallest one, or its gap, and the gap below the largest one
                double lowest = bothEnds ? x[i] - (1.0 - r) * v[j] : x[i] - v[j];
                double between = NormalCdf(x[i] - r * v[j]) - NormalCdf(lowest);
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
