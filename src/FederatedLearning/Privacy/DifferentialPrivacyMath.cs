namespace AiDotNet.FederatedLearning.Privacy;

/// <summary>
/// The formulas shared by the differential-privacy mechanisms and accountants. All of them are in double.
/// </summary>
internal static class DifferentialPrivacyMath
{
    /// <summary>|x| up to which the normal distribution function is summed as a series; beyond it the tail fraction is used.</summary>
    private const double SeriesLimit = 2.5;

    private const int TailTerms = 200;

    private static readonly double InverseSqrtTwoPi = 1.0 / Math.Sqrt(2.0 * Math.PI);

    /// <summary>The default Rényi orders, the grid used by Google's dp-accounting.</summary>
    internal static readonly double[] DefaultRdpOrders = CreateDefaultRdpOrders();

    private static double[] CreateDefaultRdpOrders()
    {
        var orders = new List<double>();
        for (int i = 1; i < 100; i++) orders.Add(1.0 + i / 10.0);
        for (int order = 11; order < 64; order++) orders.Add(order);
        orders.AddRange(new double[] { 64, 128, 256, 512, 1024 });
        return orders.ToArray();
    }

    /// <summary>Whether <paramref name="value"/> is positive and finite (false for NaN).</summary>
    internal static bool IsPositiveFinite(double value) => value > 0.0 && !double.IsInfinity(value);

    /// <summary>
    /// The delta of the Gaussian mechanism at <paramref name="epsilon"/>, where <paramref name="mu"/> is the L2 sensitivity
    /// divided by the noise standard deviation: Phi(mu/2 - eps/mu) - e^eps Phi(-mu/2 - eps/mu) (Balle and Wang 2018, Theorem 8).
    /// </summary>
    internal static double GaussianDelta(double epsilon, double mu)
    {
        if (mu <= 0.0) return 0.0;
        double first = NormalCdf(mu / 2.0 - epsilon / mu);
        double second = Math.Exp(epsilon + LogNormalCdf(-mu / 2.0 - epsilon / mu));
        return Math.Max(0.0, first - second);
    }

    /// <summary>
    /// The smallest noise standard deviation per unit of L2 sensitivity that makes the Gaussian mechanism
    /// (<paramref name="epsilon"/>, <paramref name="delta"/>)-differentially private (the analytic Gaussian mechanism of
    /// Balle and Wang 2018). It holds for every positive epsilon; the textbook sqrt(2 ln(1.25/delta))/epsilon is proven
    /// only for epsilon below 1.
    /// </summary>
    internal static double GaussianNoiseMultiplier(double epsilon, double delta)
    {
        ValidateEpsilon(epsilon, nameof(epsilon));
        ValidateDelta(delta, nameof(delta));

        double high = 1.0;
        while (GaussianDelta(epsilon, 1.0 / high) > delta) high *= 2.0;
        double low = high / 2.0;
        while (GaussianDelta(epsilon, 1.0 / low) <= delta)
        {
            high = low;
            low /= 2.0;
        }

        // The upper end always satisfies the bound, so it is the one returned.
        for (int i = 0; i < 200 && high - low > 1e-13 * high; i++)
        {
            double middle = 0.5 * (low + high);
            if (GaussianDelta(epsilon, 1.0 / middle) > delta) low = middle;
            else high = middle;
        }

        return high;
    }

    /// <summary>
    /// The epsilon at <paramref name="delta"/> of a mechanism with the given Rényi divergence bounds: the minimum over the
    /// orders of rdp + ln((a-1)/a) - (ln delta + ln a)/(a-1) (Canonne, Kamath and Steinke 2020, Proposition 12).
    /// </summary>
    internal static double EpsilonFromRdp(IReadOnlyList<double> orders, IReadOnlyList<double> rdp, double delta)
    {
        double best = double.PositiveInfinity;
        for (int i = 0; i < orders.Count; i++)
        {
            best = Math.Min(best, rdp[i] + RdpConversionTerm(orders[i], delta));
        }

        return Math.Max(0.0, best);
    }

    /// <summary>What <see cref="EpsilonFromRdp"/> adds to the Rényi bound of one order.</summary>
    internal static double RdpConversionTerm(double order, double delta) =>
        Math.Log((order - 1.0) / order) - (Math.Log(delta) + Math.Log(order)) / (order - 1.0);

    /// <summary>
    /// The central epsilon after shuffling the reports of <paramref name="clients"/> clients that each satisfy pure
    /// <paramref name="localEpsilon"/>-local differential privacy (Feldman, McMillan and Talwar 2021, Theorem 3.1). The
    /// theorem needs localEpsilon at most ln(n / (16 ln(2/delta))); outside that range the local epsilon itself is returned,
    /// which always holds.
    /// </summary>
    internal static double ShuffledEpsilon(double localEpsilon, long clients, double delta)
    {
        if (clients < 2 || delta <= 0.0) return localEpsilon;
        if (localEpsilon > Math.Log(clients / (16.0 * Math.Log(2.0 / delta)))) return localEpsilon;

        double e = Math.Exp(localEpsilon);
        double inner = 8.0 * Math.Sqrt(e * Math.Log(4.0 / delta)) / Math.Sqrt(clients) + 8.0 * e / clients;
        return Math.Min(localEpsilon, Math.Log(1.0 + (e - 1.0) / (e + 1.0) * inner));
    }

    /// <summary>
    /// The delta each client may spend locally so that the shuffled reports have at most <paramref name="slack"/> extra
    /// delta: slack / ((e^eps + 1)(1 + e^-localEpsilon / 2) n) (Feldman, McMillan and Talwar 2021, Theorem 3.8).
    /// </summary>
    internal static double ShuffleLocalDelta(double localEpsilon, double centralEpsilon, long clients, double slack) =>
        slack / ((Math.Exp(centralEpsilon) + 1.0) * (1.0 + Math.Exp(-localEpsilon) / 2.0) * clients);

    /// <summary>
    /// One shuffled round with total <paramref name="delta"/>: half of it pays for the shuffling bound and half for the local
    /// deltas. Without amplification a client may spend the whole delta, because its own report is then the only bound used.
    /// </summary>
    internal static (double CentralEpsilon, double LocalDelta) ShuffledRound(double localEpsilon, long clients, double delta)
    {
        double central = ShuffledEpsilon(localEpsilon, clients, delta / 2.0);
        return (central, central < localEpsilon ? ShuffleLocalDelta(localEpsilon, central, clients, delta / 2.0) : delta);
    }

    internal static void ValidateEpsilon(double epsilon, string name)
    {
        if (!IsPositiveFinite(epsilon))
        {
            throw new ArgumentOutOfRangeException(name, "Epsilon must be positive and finite.");
        }
    }

    internal static void ValidateDelta(double delta, string name)
    {
        if (!(delta > 0.0 && delta < 1.0))
        {
            throw new ArgumentOutOfRangeException(name, "Delta must be in (0, 1).");
        }
    }

    internal static double NormalCdf(double x)
    {
        if (x < -SeriesLimit) return NormalUpperTail(-x);
        if (x > SeriesLimit) return 1.0 - NormalUpperTail(x);

        // Phi(x) = 1/2 + phi(x) (x + x^3/3 + x^5/(3*5) + ...)
        double term = x;
        double sum = x;
        for (int k = 3; Math.Abs(term) > 1e-18 * Math.Abs(sum); k += 2)
        {
            term *= x * x / k;
            sum += term;
        }

        return 0.5 + InverseSqrtTwoPi * Math.Exp(-0.5 * x * x) * sum;
    }

    /// <summary>ln Phi(x), finite where Phi(x) itself underflows.</summary>
    internal static double LogNormalCdf(double x) =>
        x < -SeriesLimit
            ? -0.5 * x * x + Math.Log(InverseSqrtTwoPi * TailRatio(-x))
            : Math.Log(NormalCdf(x));

    private static double NormalUpperTail(double x) => InverseSqrtTwoPi * Math.Exp(-0.5 * x * x) * TailRatio(x);

    /// <summary>(1 - Phi(x)) / phi(x) as the continued fraction 1/(x + 1/(x + 2/(x + 3/(x + ...)))).</summary>
    private static double TailRatio(double x)
    {
        double fraction = x;
        for (int k = TailTerms; k >= 1; k--) fraction = x + k / fraction;
        return 1.0 / fraction;
    }
}
