namespace AiDotNet.Helpers;

/// <summary>
/// Double-precision special functions shared by the statistics helpers, the probability distributions and
/// the kernels: log-gamma, erf/erfc, the normal quantile, the regularized incomplete gamma and beta functions,
/// their inverses, the Student t quantile and the modified Bessel function of the second kind.
/// </summary>
/// <remarks>
/// Every routine here is accurate to close to double precision (about 1e-14 relative or better over the
/// ranges the library uses), so p-values, quantiles and intervals built on them agree with SciPy.
/// </remarks>
internal static class StatisticalSpecialFunctions
{
    private const double SqrtPi = 1.7724538509055160273;
    private const double HalfLogTwoPi = 0.91893853320467274178;

    private static readonly double[] LanczosCoefficients =
    {
        0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
        -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
        1.5056327351493116e-7
    };

    /// <summary>log Γ(x) for x &gt; 0 (Lanczos, g = 7, n = 9), with the reflection formula below 1/2.</summary>
    public static double LogGamma(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        if (x <= 0.0 && Math.Floor(x) == x)
        {
            return double.PositiveInfinity;
        }

        if (x < 0.5)
        {
            return Math.Log(Math.PI / Math.Abs(Math.Sin(Math.PI * x))) - LogGamma(1.0 - x);
        }

        x -= 1.0;
        double a = LanczosCoefficients[0];
        double t = x + 7.5;
        for (int i = 1; i < LanczosCoefficients.Length; i++)
        {
            a += LanczosCoefficients[i] / (x + i);
        }

        return HalfLogTwoPi + (x + 0.5) * Math.Log(t) - t + Math.Log(a);
    }

    /// <summary>The derivative of log Γ(x) for x &gt; 0: the recurrence up to 10, then the asymptotic series.</summary>
    public static double Digamma(double x)
    {
        if (!(x > 0.0)) return double.NaN;
        double shift = 0.0;
        for (; x < 10.0; x += 1.0) shift -= 1.0 / x;
        double square = 1.0 / (x * x);
        double series = square * (1.0 / 12 - square * (1.0 / 120 - square * (1.0 / 252 - square * (1.0 / 240
            - square * (1.0 / 132 - square * (691.0 / 32760 - square / 12))))));
        return shift + Math.Log(x) - 0.5 / x - series;
    }

    /// <summary>log B(a, b).</summary>
    public static double LogBeta(double a, double b)
    {
        double small = Math.Min(a, b);
        double large = Math.Max(a, b);
        if (large > 1e6 && large > 1e6 * small)
        {
            // a + b rounds toward the larger argument, so LogGamma(large) - LogGamma(small + large) is taken from
            // Stirling's series instead: -small ln(large) - small (small - 1) / (2 large) + O(small^3 / large^2).
            return LogGamma(small) - small * Math.Log(large) - small * (small - 1.0) / (2.0 * large);
        }

        return LogGamma(a) + LogGamma(b) - LogGamma(a + b);
    }

    /// <summary>ln(1 + x), accurate when |x| is small.</summary>
    public static double Log1p(double x)
    {
        if (Math.Abs(x) < 1e-4)
        {
            return x * (1.0 - x * (0.5 - x * (1.0 / 3.0 - x * 0.25)));
        }

        return Math.Log(1.0 + x);
    }

    // ln(1 + t) - t without cancellation for small |t|.
    private static double Log1pMinus(double t)
    {
        if (Math.Abs(t) < 0.25)
        {
            double sum = 0.0;
            double power = t * t;
            for (int k = 2; k < 200; k++)
            {
                double term = (k % 2 == 0 ? -power : power) / k;
                sum += term;
                if (Math.Abs(term) < 1e-17 * Math.Abs(sum))
                {
                    break;
                }

                power *= t;
            }

            return sum;
        }

        return Math.Log(1.0 + t) - t;
    }

    /// <summary>The error function, accurate to double precision.</summary>
    public static double Erf(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        double ax = Math.Abs(x);
        double value = ax < 2.0 ? ErfSeries(ax) : 1.0 - Erfc(ax);
        return x < 0 ? -value : value;
    }

    /// <summary>The complementary error function 1 - erf(x), accurate in relative terms in the upper tail.</summary>
    public static double Erfc(double x)
    {
        if (double.IsNaN(x))
        {
            return double.NaN;
        }

        if (x < 0.0)
        {
            return 2.0 - Erfc(-x);
        }

        if (x < 2.0)
        {
            return 1.0 - ErfSeries(x);
        }

        if (x > 27.3)
        {
            return 0.0;
        }

        // erfc(x) = exp(-x^2) / sqrt(pi) / (x + (1/2)/(x + 1/(x + (3/2)/(x + ...)))), modified Lentz.
        const double tiny = 1e-300;
        double f = x;
        double c = x;
        double d = 0.0;
        for (int j = 1; j < 5000; j++)
        {
            double aj = 0.5 * j;
            d = x + aj * d;
            if (Math.Abs(d) < tiny) d = tiny;
            c = x + aj / c;
            if (Math.Abs(c) < tiny) c = tiny;
            d = 1.0 / d;
            double delta = c * d;
            f *= delta;
            if (Math.Abs(delta - 1.0) < 1e-16)
            {
                break;
            }
        }

        return Math.Exp(-x * x) / (SqrtPi * f);
    }

    // erf(x) = 2/sqrt(pi) exp(-x^2) sum_n 2^n x^(2n+1) / (1*3*...*(2n+1)): every term is positive, so the
    // sum carries no cancellation for 0 <= x < 2.
    private static double ErfSeries(double x)
    {
        double x2 = x * x;
        double term = x;
        double sum = x;
        for (int n = 0; n < 500; n++)
        {
            term *= 2.0 * x2 / (2 * n + 3);
            sum += term;
            if (term < 1e-17 * sum)
            {
                break;
            }
        }

        return 2.0 / SqrtPi * Math.Exp(-x2) * sum;
    }

    /// <summary>The standard normal CDF Φ(z), computed from erfc so the lower tail keeps its relative accuracy.</summary>
    public static double NormalCdf(double z) => 0.5 * Erfc(-z / Math.Sqrt(2.0));

    /// <summary>The standard normal upper tail 1 - Φ(z).</summary>
    public static double NormalSurvival(double z) => 0.5 * Erfc(z / Math.Sqrt(2.0));

    /// <summary>The two-sided normal p-value P(|Z| &gt;= |z|).</summary>
    public static double NormalTwoSidedPValue(double z) => Erfc(Math.Abs(z) / Math.Sqrt(2.0));

    /// <summary>
    /// The standard normal quantile Φ⁻¹(p) by Wichura's algorithm AS 241 (PPND16), accurate to about 1e-16.
    /// Returns -∞ for p = 0 and +∞ for p = 1.
    /// </summary>
    public static double InverseNormal(double p)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        }

        if (p == 0.0) return double.NegativeInfinity;
        if (p == 1.0) return double.PositiveInfinity;

        double q = p - 0.5;
        if (Math.Abs(q) <= 0.425)
        {
            double r = 0.180625 - q * q;
            return q * (((((((2509.0809287301226727 * r + 33430.575583588128105) * r + 67265.770927008700853) * r
                        + 45921.953931549871457) * r + 13731.693765509461125) * r + 1971.5909503065514427) * r
                        + 133.14166789178437745) * r + 3.387132872796366608)
                / (((((((5226.495278852545925 * r + 28729.085735721942674) * r + 39307.89580009271061) * r
                        + 21213.794301586595867) * r + 5394.1960214247511077) * r + 687.1870074920579083) * r
                        + 42.313330701600911252) * r + 1.0);
        }

        double tail = q < 0 ? p : 1.0 - p;
        double s = Math.Sqrt(-Math.Log(tail));
        double value;
        if (s <= 5.0)
        {
            s -= 1.6;
            value = (((((((7.7454501427834140764e-4 * s + 0.0227238449892691845833) * s + 0.24178072517745061177) * s
                        + 1.27045825245236838258) * s + 3.64784832476320460504) * s + 5.7694972214606914055) * s
                        + 4.6303378461565452959) * s + 1.42343711074968357734)
                / (((((((1.05075007164441684324e-9 * s + 5.475938084995344946e-4) * s + 0.0151986665636164571966) * s
                        + 0.14810397642748007459) * s + 0.68976733498510000455) * s + 1.6763848301838038494) * s
                        + 2.05319162663775882187) * s + 1.0);
        }
        else
        {
            s -= 5.0;
            value = (((((((2.01033439929228813265e-7 * s + 2.71155556874348757815e-5) * s + 0.0012426609473880784386) * s
                        + 0.026532189526576123093) * s + 0.29656057182850489123) * s + 1.7848265399172913358) * s
                        + 5.4637849111641143699) * s + 6.6579046435011037772)
                / (((((((2.04426310338993978564e-15 * s + 1.4215117583164458887e-7) * s + 1.8463183175100546818e-5) * s
                        + 7.868691311456132591e-4) * s + 0.0148753612908506148525) * s + 0.13692988092273580531) * s
                        + 0.59983220655588793769) * s + 1.0);
        }

        return q < 0 ? -value : value;
    }

    /// <summary>The regularized lower incomplete gamma function P(a, x).</summary>
    public static double RegularizedGammaP(double a, double x)
    {
        if (double.IsNaN(a) || double.IsNaN(x)) return double.NaN;
        if (x <= 0.0) return 0.0;
        if (double.IsPositiveInfinity(x)) return 1.0;
        return x < a + 1.0 ? GammaSeries(a, x) : 1.0 - GammaContinuedFraction(a, x);
    }

    /// <summary>The regularized upper incomplete gamma function Q(a, x) = 1 - P(a, x).</summary>
    public static double RegularizedGammaQ(double a, double x)
    {
        if (double.IsNaN(a) || double.IsNaN(x)) return double.NaN;
        if (x <= 0.0) return 1.0;
        if (double.IsPositiveInfinity(x)) return 0.0;
        return x < a + 1.0 ? 1.0 - GammaSeries(a, x) : GammaContinuedFraction(a, x);
    }

    // Both expansions need on the order of sqrt(a) terms near x = a, so the budget grows with a.
    private static int GammaIterationBudget(double a) => 1000 + (int)Math.Min(1e8, 50.0 * Math.Sqrt(Math.Max(a, 1.0)));

    // ln(x^a e^-x / Γ(a)). For large a the terms a ln x, x and ln Γ(a) are each far larger than their sum, so the
    // prefix is regrouped as a (ln(1 + t) - t) + ln(a)/2 - ln(2π)/2 - stirling(a) with t = (x - a) / a.
    private static double LogGammaPrefix(double a, double x)
    {
        // From a = 100 the first omitted Stirling term, 1/(1680 a^7), is below 1e-17.
        if (a < 100.0)
        {
            return -x + a * Math.Log(x) - LogGamma(a);
        }

        double inv = 1.0 / a;
        double inv2 = inv * inv;
        double stirling = inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 / 1260.0));
        return a * Log1pMinus((x - a) / a) + 0.5 * Math.Log(a) - HalfLogTwoPi - stirling;
    }

    private static double GammaSeries(double a, double x)
    {
        int budget = GammaIterationBudget(a);
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 0; ; n++)
        {
            if (n >= budget)
            {
                throw new InvalidOperationException("Incomplete gamma series did not converge.");
            }

            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (Math.Abs(del) < Math.Abs(sum) * 1e-16)
            {
                break;
            }
        }

        // x^a e^-x / Γ(a + 1) * a * sum: the series is sum_n x^n / (a (a+1) ... (a+n)).
        return sum * Math.Exp(LogGammaPrefix(a, x));
    }

    private static double GammaContinuedFraction(double a, double x)
    {
        const double tiny = 1e-300;
        int budget = GammaIterationBudget(a);
        double b = x + 1.0 - a;
        double c = 1.0 / tiny;
        double d = 1.0 / b;
        double h = d;
        for (int i = 1; ; i++)
        {
            if (i >= budget)
            {
                throw new InvalidOperationException("Incomplete gamma continued fraction did not converge.");
            }

            double an = -i * (i - a);
            b += 2.0;
            d = an * d + b;
            if (Math.Abs(d) < tiny) d = tiny;
            c = b + an / c;
            if (Math.Abs(c) < tiny) c = tiny;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.Abs(del - 1.0) < 1e-16)
            {
                break;
            }
        }

        return Math.Exp(LogGammaPrefix(a, x)) * h;
    }

    /// <summary>The regularized incomplete beta function I_x(a, b).</summary>
    public static double RegularizedIncompleteBeta(double a, double b, double x) =>
        RegularizedIncompleteBeta(a, b, x, 1.0 - x);

    /// <summary>
    /// I_x(a, b) with the complement y = 1 - x supplied separately, so callers that know y more accurately
    /// than 1 - x (for example x = ν / (ν + t²)) keep that precision.
    /// </summary>
    public static double RegularizedIncompleteBeta(double a, double b, double x, double y)
    {
        if (double.IsNaN(a) || double.IsNaN(b) || double.IsNaN(x) || double.IsNaN(y)) return double.NaN;
        if (x <= 0.0) return 0.0;
        if (y <= 0.0) return 1.0;
        if (x < (a + 1.0) / (a + b + 2.0))
        {
            return BetaFront(a, b, x, y) * BetaContinuedFraction(a, b, x) / a;
        }

        return 1.0 - BetaFront(b, a, y, x) * BetaContinuedFraction(b, a, y) / b;
    }

    /// <summary>The upper tail 1 - I_x(a, b) = I_y(b, a), evaluated without cancellation.</summary>
    public static double RegularizedIncompleteBetaComplement(double a, double b, double x, double y) =>
        RegularizedIncompleteBeta(b, a, y, x);

    // x^a y^b / B(a, b), with ln x and ln y taken from whichever of x, y is the accurate small value, so
    // y = 1 - x rounding to 1 does not drop b ln(1 - x) when b is huge.
    private static double BetaFront(double a, double b, double x, double y) =>
        Math.Exp(a * LogOf(x, y) + b * LogOf(y, x) - LogBeta(a, b));

    private static double LogOf(double value, double complement) =>
        value <= 0.5 ? Math.Log(value) : Log1p(-complement);

    private static double BetaContinuedFraction(double a, double b, double x)
    {
        const double tiny = 1e-300;
        double qab = a + b;
        double qap = a + 1.0;
        double qam = a - 1.0;
        double c = 1.0;
        double d = 1.0 - qab * x / qap;
        if (Math.Abs(d) < tiny) d = tiny;
        d = 1.0 / d;
        double h = d;
        for (int m = 1; m < 100000; m++)
        {
            int m2 = 2 * m;
            double aa = m * (b - m) * x / ((qam + m2) * (a + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < tiny) d = tiny;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < tiny) c = tiny;
            d = 1.0 / d;
            h *= d * c;
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
            d = 1.0 + aa * d;
            if (Math.Abs(d) < tiny) d = tiny;
            c = 1.0 + aa / c;
            if (Math.Abs(c) < tiny) c = tiny;
            d = 1.0 / d;
            double del = d * c;
            h *= del;
            if (Math.Abs(del - 1.0) < 1e-16)
            {
                break;
            }
        }

        return h;
    }

    /// <summary>The upper tail P(T &gt; t) of Student's t with <paramref name="df"/> degrees of freedom.</summary>
    public static double StudentTSurvival(double t, double df)
    {
        if (double.IsNaN(t)) return double.NaN;
        if (double.IsPositiveInfinity(t)) return 0.0;
        if (double.IsNegativeInfinity(t)) return 1.0;
        double t2 = t * t;
        double x = df / (df + t2);
        double y = t2 / (df + t2);
        double half = 0.5 * RegularizedIncompleteBeta(0.5 * df, 0.5, x, y);
        return t >= 0 ? half : 1.0 - half;
    }

    /// <summary>The density of the standard Student t distribution.</summary>
    public static double StudentTPdf(double t, double df) =>
        Math.Exp(LogGamma(0.5 * (df + 1.0)) - LogGamma(0.5 * df) - 0.5 * Math.Log(df * Math.PI)
                 - 0.5 * (df + 1.0) * Math.Log(1.0 + t * t / df));

    /// <summary>The Student t quantile (SciPy <c>t.ppf</c>), exact closed forms for df 1 and 2.</summary>
    public static double InverseStudentT(double p, double df)
    {
        if (double.IsNaN(p) || p < 0.0 || p > 1.0)
        {
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        }

        if (!(df > 0.0))
        {
            throw new ArgumentOutOfRangeException(nameof(df), "Degrees of freedom must be positive.");
        }

        if (p == 0.0) return double.NegativeInfinity;
        if (p == 1.0) return double.PositiveInfinity;
        if (p == 0.5) return 0.0;

        if (df == 1.0)
        {
            // Centered form near the median; in the tails the cotangent of the tail probability itself, so p - 0.5
            // rounding to -0.5 does not collapse distinct small probabilities.
            if (p < 0.25) return -1.0 / Math.Tan(Math.PI * p);
            if (p > 0.75) return 1.0 / Math.Tan(Math.PI * (1.0 - p));
            return Math.Tan(Math.PI * (p - 0.5));
        }

        if (df == 2.0)
        {
            return (2.0 * p - 1.0) / Math.Sqrt(2.0 * p * (1.0 - p));
        }

        double q = Math.Min(p, 1.0 - p);
        double sign = p < 0.5 ? -1.0 : 1.0;

        // Starting point: Cornish-Fisher expansion of t in powers of 1/df (Hill 1970, Abramowitz-Stegun 26.7.5).
        double z = -InverseNormal(q);
        double z2 = z * z;
        double g1 = (z2 + 1.0) * z / 4.0;
        double g2 = ((5.0 * z2 + 16.0) * z2 + 3.0) * z / 96.0;
        double g3 = (((3.0 * z2 + 19.0) * z2 + 17.0) * z2 - 15.0) * z / 384.0;
        double g4 = ((((79.0 * z2 + 776.0) * z2 + 1482.0) * z2 - 1920.0) * z2 - 945.0) * z / 92160.0;
        double start = z + g1 / df + g2 / (df * df) + g3 / (df * df * df) + g4 / (df * df * df * df);
        if (!(start > 0.0) || double.IsInfinity(start))
        {
            start = Math.Max(z, 1e-3);
        }

        double t = SolveUpperTail(
            u => StudentTSurvival(u, df),
            u => StudentTPdf(u, df),
            q,
            start,
            0.0,
            double.PositiveInfinity);
        return sign * t;
    }

    /// <summary>The inverse of P(a, x) in x (the quantile of a unit-rate gamma distribution with shape a).</summary>
    public static double InverseRegularizedGammaP(double a, double p)
    {
        if (double.IsNaN(p) || double.IsNaN(a)) return double.NaN;
        if (p <= 0.0) return 0.0;
        if (p >= 1.0) return double.PositiveInfinity;

        double logGammaA = LogGamma(a);
        Func<double, double> pdf = x => x <= 0.0 ? 0.0 : Math.Exp((a - 1.0) * Math.Log(x) - x - logGammaA);

        // Wilson-Hilferty start, replaced by the lower-tail power law P(a, x) ~ x^a / Γ(a + 1) when it is unusable.
        double z = InverseNormal(p);
        double wh = a * Math.Pow(1.0 - 1.0 / (9.0 * a) + z / (3.0 * Math.Sqrt(a)), 3.0);
        double powerLaw = Math.Exp((Math.Log(p) + LogGamma(a + 1.0)) / a);
        double start = wh > 0.0 && !double.IsNaN(wh) ? wh : powerLaw;
        if (p < 0.5 && powerLaw < start)
        {
            start = Math.Max(powerLaw, double.Epsilon);
        }

        if (!(start > 0.0) || double.IsInfinity(start))
        {
            start = a;
        }

        return p <= 0.5
            ? SolveLowerTail(x => RegularizedGammaP(a, x), pdf, p, start, 0.0, double.PositiveInfinity)
            : SolveUpperTail(x => RegularizedGammaQ(a, x), pdf, 1.0 - p, start, 0.0, double.PositiveInfinity);
    }

    /// <summary>The inverse of I_x(a, b) in x (the quantile of a Beta(a, b) distribution).</summary>
    public static double InverseRegularizedIncompleteBeta(double a, double b, double p)
    {
        if (double.IsNaN(p) || double.IsNaN(a) || double.IsNaN(b)) return double.NaN;
        if (p <= 0.0) return 0.0;
        if (p >= 1.0) return 1.0;

        double logBeta = LogBeta(a, b);
        Func<double, double> pdf = x => x <= 0.0 || x >= 1.0
            ? 0.0
            : Math.Exp((a - 1.0) * Math.Log(x) + (b - 1.0) * Log1p(-x) - logBeta);

        double mean = a / (a + b);
        double start;
        if (p <= 0.5)
        {
            // Lower-tail power law: I_x(a, b) ~ x^a / (a B(a, b)).
            start = Math.Exp((Math.Log(p) + Math.Log(a) + logBeta) / a);
            if (!(start > 0.0) || start >= mean) start = Math.Max(Math.Min(start, mean), double.Epsilon);
            return SolveLowerTail(x => RegularizedIncompleteBeta(a, b, x), pdf, p, start, 0.0, 1.0);
        }

        // Upper-tail power law: 1 - I_x(a, b) ~ (1 - x)^b / (b B(a, b)).
        double q = 1.0 - p;
        double oneMinus = Math.Exp((Math.Log(q) + Math.Log(b) + logBeta) / b);
        start = 1.0 - oneMinus;
        if (!(start < 1.0) || start <= mean) start = Math.Min(Math.Max(start, mean), 1.0 - 1e-16);
        return SolveUpperTail(x => RegularizedIncompleteBetaComplement(a, b, x, 1.0 - x), pdf, q, start, 0.0, 1.0);
    }

    // Solves F(x) = target for an increasing CDF F, by Newton on log F (so tiny targets converge in relative
    // terms) with a bracket that falls back to bisection.
    private static double SolveLowerTail(Func<double, double> cdf, Func<double, double> pdf, double target,
        double start, double lo, double hi)
    {
        double logTarget = Math.Log(target);
        double x = start;
        for (int iter = 0; iter < 400; iter++)
        {
            double f = cdf(x);
            if (f == target) return x;
            if (f < target) lo = x; else hi = x;

            double density = pdf(x);
            double next = double.NaN;
            if (f > 0.0 && density > 0.0)
            {
                next = x - (Math.Log(f) - logTarget) * f / density;
            }

            next = KeepInBracket(next, x, lo, hi);
            if (Math.Abs(next - x) <= 1e-15 * Math.Abs(next))
            {
                return next;
            }

            x = next;
        }

        return x;
    }

    // Solves G(x) = target for a decreasing survival function G, by Newton on log G with a bisection bracket.
    private static double SolveUpperTail(Func<double, double> survival, Func<double, double> pdf, double target,
        double start, double lo, double hi)
    {
        double logTarget = Math.Log(target);
        double x = start;
        for (int iter = 0; iter < 400; iter++)
        {
            double g = survival(x);
            if (g == target) return x;
            if (g > target) lo = x; else hi = x;

            double density = pdf(x);
            double next = double.NaN;
            if (g > 0.0 && density > 0.0)
            {
                next = x + (Math.Log(g) - logTarget) * g / density;
            }

            next = KeepInBracket(next, x, lo, hi);
            if (Math.Abs(next - x) <= 1e-15 * Math.Abs(next))
            {
                return next;
            }

            x = next;
        }

        return x;
    }

    private static double KeepInBracket(double next, double x, double lo, double hi)
    {
        if (!double.IsNaN(next) && next > lo && next < hi)
        {
            return next;
        }

        if (double.IsPositiveInfinity(hi))
        {
            return Math.Max(2.0 * x, 1.0);
        }

        if (lo <= 0.0)
        {
            return hi / 16.0;
        }

        return hi / lo > 4.0 ? Math.Sqrt(lo * hi) : 0.5 * (lo + hi);
    }

    /// <summary>
    /// ln K_ν(x), the log of the modified Bessel function of the second kind, for x &gt; 0 and any real ν, from
    /// K_ν(x) = ∫₀^∞ exp(-x cosh t) cosh(ν t) dt. The integrand is analytic in a strip around the real axis and
    /// decays double-exponentially, so the trapezoidal rule converges geometrically; the step is tied to the width
    /// of the integrand's peak and halved until two estimates agree. Working relative to the peak keeps the result
    /// finite where K_ν itself overflows (small x, large ν) or underflows (large x).
    /// </summary>
    public static double LogBesselK(double nu, double x)
    {
        if (double.IsNaN(nu) || double.IsNaN(x) || x < 0.0)
        {
            return double.NaN;
        }

        if (x == 0.0)
        {
            return double.PositiveInfinity;
        }

        nu = Math.Abs(nu);

        // Peak of -x cosh t + ν t at sinh t = ν / x; its curvature x cosh t sets the peak width.
        double ratio = nu / x;
        double peak = Math.Log(ratio + Math.Sqrt(ratio * ratio + 1.0));
        double peakLog = LogBesselIntegrand(nu, x, peak);
        double curvature = x * Math.Sqrt(1.0 + ratio * ratio);
        double h = Math.Min(0.1, 0.5 / Math.Sqrt(curvature));

        // The peak-normalized integrals are compared, not their logs: ln K can be in the thousands, where a
        // relative test on the log would accept a large relative error in K.
        double previous = double.NaN;
        for (int refinement = 0; refinement < 30; refinement++)
        {
            double integral = TrapezoidBesselSum(nu, x, h, peak, peakLog) * h;
            if (!double.IsNaN(previous) && Math.Abs(integral - previous) <= 1e-14 * integral)
            {
                return peakLog + Math.Log(integral);
            }

            previous = integral;
            h *= 0.5;
        }

        return peakLog + Math.Log(previous);
    }

    // ln(exp(-x cosh t) cosh(ν t)).
    private static double LogBesselIntegrand(double nu, double x, double t) =>
        -x * Math.Cosh(t) + nu * t + Math.Log(0.5 * (1.0 + Math.Exp(-2.0 * nu * t)));

    // Sum over the grid t = k h, k >= 0 (half weight at 0), of the integrand divided by its peak value. Terms after
    // the peak stop once they fall below e^-45 of the peak; the comparison is in log space so it cannot underflow.
    private static double TrapezoidBesselSum(double nu, double x, double h, double peak, double peakLog)
    {
        double sum = 0.5 * Math.Exp(LogBesselIntegrand(nu, x, 0.0) - peakLog);
        for (long k = 1; k < 100000000; k++)
        {
            double t = k * h;
            double relative = LogBesselIntegrand(nu, x, t) - peakLog;
            sum += Math.Exp(relative);
            if (t > peak && relative < -45.0)
            {
                break;
            }
        }

        return sum;
    }
}
