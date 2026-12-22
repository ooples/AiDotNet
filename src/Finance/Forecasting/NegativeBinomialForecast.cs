using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.Finance.Forecasting;

/// <summary>
/// The negative binomial forecast distribution in the parameters PyTorch uses: a total count r and the logit of the
/// success probability p, with mean r x p / (1 - p). Its likelihood is
/// <see cref="ForecastQuantiles{T}.NegativeBinomialLogProbability"/>.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal static class NegativeBinomialForecast<T>
{
    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// The total count and logits of a distribution given by its mean and its dispersion alpha, whose variance is
    /// mean + alpha x mean^2: r = 1 / alpha and logit = log(alpha x mean).
    /// </summary>
    public static (Tensor<T> TotalCount, Tensor<T> Logits) FromMeanAndDispersion(Tensor<T> mean, Tensor<T> dispersion)
        => (Engine.TensorReciprocal(dispersion), Engine.TensorLog(Engine.TensorMultiply(dispersion, mean)));

    /// <summary>The mean r x p / (1 - p) = r x exp(logit) of every entry.</summary>
    public static Tensor<T> Mean(Tensor<T> totalCount, Tensor<T> logits)
        => Engine.TensorMultiply(totalCount, Engine.TensorExp(logits));

    /// <summary>
    /// The exact quantiles of every entry at the requested levels, [...] to [..., levels]: the smallest count whose
    /// cumulative probability reaches the level.
    /// </summary>
    public static Tensor<T> Quantiles(Tensor<T> totalCount, Tensor<T> logits, double[] quantiles)
    {
        using var noGrad = new NoGradScope<T>();
        var counts = totalCount.Contiguous().Cast<double>().ToArray();
        var logOdds = logits.Contiguous().Cast<double>().ToArray();
        int levels = quantiles.Length;
        var values = new double[counts.Length * levels];
        for (int i = 0; i < counts.Length; i++)
            for (int q = 0; q < levels; q++)
                values[i * levels + q] = Quantile(counts[i], logOdds[i], quantiles[q]);
        return new Tensor<double>(values, totalCount.Shape.ToArray().Concat(new[] { levels }).ToArray()).Cast<T>();
    }

    /// <summary>The smallest count k with P(X &lt;= k) at or above <paramref name="level"/>.</summary>
    internal static double Quantile(double totalCount, double logit, double level)
    {
        if (double.IsNaN(totalCount) || double.IsNaN(logit)) return double.NaN;
        if (Cumulative(0, totalCount, logit) >= level) return 0;

        // Double an upper bound until it covers the level, then bisect (low is always below the level).
        double low = 0, high = 1;
        while (high < double.MaxValue / 4 && Cumulative(high, totalCount, logit) < level)
        {
            low = high;
            high *= 2;
        }

        while (high - low > 1)
        {
            double middle = Math.Floor(low + (high - low) / 2);
            if (middle <= low || middle >= high) break;   // Counts this large are not consecutive doubles.
            if (Cumulative(middle, totalCount, logit) >= level) high = middle;
            else low = middle;
        }

        return high;
    }

    /// <summary>P(X &lt;= k) = I_{1 - p}(r, k + 1), the regularized incomplete beta function.</summary>
    internal static double Cumulative(double k, double totalCount, double logit)
        => StatisticalSpecialFunctions.RegularizedIncompleteBeta(
            totalCount, k + 1, 1.0 / (1.0 + Math.Exp(logit)), 1.0 / (1.0 + Math.Exp(-logit)));
}
