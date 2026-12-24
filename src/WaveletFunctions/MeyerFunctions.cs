namespace AiDotNet.WaveletFunctions;

/// <summary>
/// The Meyer wavelet and its filter, computed from their Fourier transforms.
/// </summary>
internal static class MeyerFunctions
{
    private const int HalfLength = 128;

    // The wavelet falls like the fifth power of the distance and is below 1e-16 from here on.
    private const double Negligible = 1e4;

    private static readonly (double[] Nodes, double[] Weights) Rule = GaussLegendre(16);

    private static readonly double[] Taps = Enumerable.Range(1 - HalfLength, 2 * HalfLength).Select(Tap).ToArray();

    /// <summary>
    /// A copy of the low-pass filter with the indices -127 to 128.
    /// </summary>
    internal static double[] Filter() => (double[])Taps.Clone();

    /// <summary>
    /// The frequency response of the low-pass filter: sqrt(2) up to pi / 3, zero from 2 pi / 3 on.
    /// </summary>
    internal static double Response(double frequency)
        => Math.Sqrt(2.0) * Math.Cos(Math.PI / 2.0 * Step(3.0 * Math.Abs(frequency) / Math.PI - 1.0));

    /// <summary>
    /// The wavelet at <paramref name="x"/>: the integral of its spectrum, which is not zero from 2 pi / 3 to 8 pi / 3.
    /// </summary>
    internal static double Wavelet(double x)
    {
        double distance = Math.Abs(x - 0.5);
        if (distance > Negligible) return 0.0;

        const double third = 2.0 * Math.PI / 3.0;
        return (Integral(w => Math.Sin(Math.PI / 2.0 * Step(w / third - 1.0)), third, 2.0 * third, distance)
            + Integral(w => Math.Cos(Math.PI / 2.0 * Step(w / (2.0 * third) - 1.0)), 2.0 * third, 4.0 * third, distance)) / Math.PI;
    }

    private static double Tap(int k)
    {
        double flat = k == 0 ? Math.PI / 3.0 : Math.Sin(k * Math.PI / 3.0) / k;
        return (Math.Sqrt(2.0) * flat + Integral(Response, Math.PI / 3.0, 2.0 * Math.PI / 3.0, k)) / Math.PI;
    }

    /// <summary>
    /// The smooth step from 0 to 1 with nu(v) + nu(1 - v) = 1.
    /// </summary>
    private static double Step(double v)
    {
        if (v <= 0.0) return 0.0;
        return v >= 1.0 ? 1.0 : v * v * v * v * (35.0 + v * (-84.0 + v * (70.0 - 20.0 * v)));
    }

    /// <summary>
    /// The integral of f(w) cos(w t) from <paramref name="from"/> to <paramref name="to"/>, over pieces of at most half a wave.
    /// </summary>
    private static double Integral(Func<double, double> f, double from, double to, double t)
    {
        int pieces = 4 + (int)((to - from) * Math.Abs(t) / Math.PI);
        double half = (to - from) / (2.0 * pieces), sum = 0.0;
        for (int piece = 0; piece < pieces; piece++)
        {
            double middle = from + (2 * piece + 1) * half;
            for (int i = 0; i < Rule.Nodes.Length; i++)
            {
                double w = middle + half * Rule.Nodes[i];
                sum += Rule.Weights[i] * f(w) * Math.Cos(w * t);
            }
        }

        return half * sum;
    }

    /// <summary>
    /// The Gauss-Legendre rule: the roots of the Legendre polynomial by Newton's method.
    /// </summary>
    private static (double[] Nodes, double[] Weights) GaussLegendre(int count)
    {
        var nodes = new double[count];
        var weights = new double[count];
        for (int i = 0; i < count; i++)
        {
            double x = Math.Cos(Math.PI * (i + 0.75) / (count + 0.5)), slope = 0.0;
            for (int step = 0; step < 20; step++)
            {
                double previous = 1.0, value = x;
                for (int n = 2; n <= count; n++) (previous, value) = (value, ((2 * n - 1) * x * value - (n - 1) * previous) / n);
                slope = count * (previous - x * value) / (1.0 - x * x);
                x -= value / slope;
            }

            nodes[i] = x;
            weights[i] = 2.0 / ((1.0 - x * x) * slope * slope);
        }

        return (nodes, weights);
    }
}
