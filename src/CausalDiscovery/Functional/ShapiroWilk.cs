using AiDotNet.Helpers;

namespace AiDotNet.CausalDiscovery.Functional;

/// <summary>The Shapiro-Wilk test of normality in the approximation of Royston (1995), algorithm AS R94.</summary>
internal static class ShapiroWilk
{
    private static readonly double[] LastWeight = { 0, 0.221157, -0.147981, -2.07119, 4.434685, -2.706056 };
    private static readonly double[] SecondWeight = { 0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633 };
    private static readonly double[] SmallGamma = { -2.273, 0.459 };
    private static readonly double[] SmallMean = { 0.544, -0.39978, 0.025054, -6.714e-4 };
    private static readonly double[] SmallSpread = { 1.3822, -0.77857, 0.062767, -0.0020322 };
    private static readonly double[] LargeMean = { -1.5861, -0.31082, -0.083751, 0.0038915 };
    private static readonly double[] LargeSpread = { -0.4803, -0.082676, 0.0030302 };

    /// <summary>The p-value of the hypothesis that the values are normal; 1 when they are constant.</summary>
    public static double PValue(double[] values)
    {
        int n = values.Length;
        if (n < 3) throw new ArgumentException($"The Shapiro-Wilk test needs at least 3 samples, got {n}.", nameof(values));
        var sorted = (double[])values.Clone();
        Array.Sort(sorted);
        double range = sorted[n - 1] - sorted[0];
        if (!(range > 0)) return 1;

        var weights = Weights(n);
        double mean = 0;
        for (int i = 0; i < n; i++) mean += (sorted[i] - sorted[0]) / range / n;
        double weightSquares = 0, squares = 0, products = 0;
        for (int i = 0; i < n; i++)
        {
            int fromEnd = Math.Min(i, n - 1 - i);
            double weight = i == n - 1 - i ? 0 : i < n - 1 - i ? -weights[fromEnd] : weights[fromEnd];
            double value = ((sorted[i] - sorted[0]) / range) - mean;
            weightSquares += weight * weight;
            squares += value * value;
            products += weight * value;
        }

        // 1 - W, written so that it stays accurate when W is close to 1.
        double root = Math.Sqrt(weightSquares * squares);
        double remainder = (root - products) * (root + products) / (weightSquares * squares);
        if (n == 3)
            return Math.Max(0, 6 / Math.PI * (Math.Asin(Math.Sqrt(1 - remainder)) - Math.Asin(Math.Sqrt(0.75))));
        if (!(remainder > 0)) return 1;

        double score = Math.Log(remainder), logSize = Math.Log(n), centre, spread;
        if (n <= 11)
        {
            double gamma = Polynomial(SmallGamma, n);
            if (score >= gamma) return 0;
            score = -Math.Log(gamma - score);
            centre = Polynomial(SmallMean, n);
            spread = Math.Exp(Polynomial(SmallSpread, n));
        }
        else
        {
            centre = Polynomial(LargeMean, logSize);
            spread = Math.Exp(Polynomial(LargeSpread, logSize));
        }

        return StatisticalSpecialFunctions.NormalSurvival((score - centre) / spread);
    }

    /// <summary>The weights of the largest values, largest first.</summary>
    private static double[] Weights(int n)
    {
        int half = n / 2;
        var weights = new double[half];
        if (n == 3)
        {
            weights[0] = Math.Sqrt(0.5);
            return weights;
        }

        double squares = 0;
        for (int i = 0; i < half; i++)
        {
            weights[i] = -StatisticalSpecialFunctions.InverseNormal((i + 1 - 0.375) / (n + 0.25));
            squares += 2 * weights[i] * weights[i];
        }

        double root = Math.Sqrt(squares), size = 1 / Math.Sqrt(n);
        double first = Polynomial(LastWeight, size) + (weights[0] / root);
        int start = 1;
        double divisor;
        if (n > 5)
        {
            double second = Polynomial(SecondWeight, size) + (weights[1] / root);
            divisor = Math.Sqrt((squares - (2 * weights[0] * weights[0]) - (2 * weights[1] * weights[1]))
                / (1 - (2 * first * first) - (2 * second * second)));
            weights[1] = second;
            start = 2;
        }
        else
        {
            divisor = Math.Sqrt((squares - (2 * weights[0] * weights[0])) / (1 - (2 * first * first)));
        }

        weights[0] = first;
        for (int i = start; i < half; i++) weights[i] /= divisor;
        return weights;
    }

    private static double Polynomial(double[] coefficients, double x)
    {
        double value = 0;
        for (int k = coefficients.Length - 1; k >= 0; k--) value = (value * x) + coefficients[k];
        return value;
    }
}
