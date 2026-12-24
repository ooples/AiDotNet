namespace AiDotNet.TimeSeries;

/// <summary>The Box-Cox power transform and the maximum likelihood estimate of its exponent.</summary>
internal static class BoxCoxTransform
{
    internal static double Forward(double value, double lambda)
        => lambda == 0.0 ? Math.Log(value) : ExpMinusOne(lambda * Math.Log(value)) / lambda;

    /// <summary>The inverse; not a number for a value no positive number transforms to.</summary>
    internal static double Inverse(double value, double lambda)
        => lambda == 0.0 ? Math.Exp(value) : Math.Exp(LogOnePlus(lambda * value) / lambda);

    // e^x - 1 and log(1 + x) without losing the digits of a small x, which .NET Framework has no functions for (Kahan's
    // forms: the rounding of the first result cancels in the quotient).
    private static double ExpMinusOne(double x)
    {
        double power = Math.Exp(x);
        if (Math.Abs(x) > 0.5) return power - 1.0;
        return power == 1.0 ? x : (power - 1.0) * (x / Math.Log(power));
    }

    private static double LogOnePlus(double x)
    {
        double sum = 1.0 + x;
        if (Math.Abs(x) > 0.5) return Math.Log(sum);
        return sum == 1.0 ? x : Math.Log(sum) * (x / (sum - 1.0));
    }

    internal static double[] Forward(double[] values, double lambda) => Array.ConvertAll(values, v => Forward(v, lambda));

    internal static double[] Inverse(double[] values, double lambda) => Array.ConvertAll(values, v => Inverse(v, lambda));

    /// <summary>
    /// The exponent that maximises the likelihood of the transformed values being normal: (λ - 1) Σ log y - n/2 log var(y_λ),
    /// the function <c>scipy.stats.boxcox</c> maximises.
    /// </summary>
    internal static double EstimateLambda(double[] values)
    {
        int n = values.Length;
        double[] logs = Array.ConvertAll(values, Math.Log);
        double meanLog = logs.Average();
        double NegativeLikelihood(double lambda)
        {
            // y^λ scaled by the geometric mean, so a large exponent neither overflows nor loses the variance.
            double mean = 0.0;
            var transformed = new double[n];
            for (int i = 0; i < n; i++)
            {
                double centred = logs[i] - meanLog;
                double product = lambda * centred;
                transformed[i] = Math.Abs(product) < 1e-8 ? centred * (1.0 + product / 2.0) : (Math.Exp(product) - 1.0) / lambda;
                mean += transformed[i] / n;
            }

            double variance = 0.0;
            foreach (double value in transformed) variance += (value - mean) * (value - mean) / n;
            // With y = g·u (g the geometric mean) the Jacobian terms cancel: only the variance of (u^λ - 1) / λ is left.
            return variance > 0.0 && !double.IsInfinity(variance) ? 0.5 * n * Math.Log(variance) : double.PositiveInfinity;
        }

        // Walk downhill in unit steps to bracket the peak of the likelihood, then narrow it by golden section.
        double centre = 1.0, atCentre = NegativeLikelihood(centre);
        double direction = NegativeLikelihood(0.0) < NegativeLikelihood(2.0) ? -1.0 : 1.0;
        for (int k = 0; k < 100; k++)
        {
            double next = NegativeLikelihood(centre + direction);
            if (!(next < atCentre)) break;
            (centre, atCentre) = (centre + direction, next);
        }

        double low = centre - 1.0, high = centre + 1.0;
        double ratio = (Math.Sqrt(5.0) - 1.0) / 2.0;
        double a = high - ratio * (high - low), b = low + ratio * (high - low);
        double fa = NegativeLikelihood(a), fb = NegativeLikelihood(b);
        while (high - low > 1e-9)
        {
            if (fa < fb)
            {
                (high, b, fb) = (b, a, fa);
                a = high - ratio * (high - low);
                fa = NegativeLikelihood(a);
            }
            else
            {
                (low, a, fa) = (a, b, fb);
                b = low + ratio * (high - low);
                fb = NegativeLikelihood(b);
            }
        }

        return (low + high) / 2.0;
    }
}
