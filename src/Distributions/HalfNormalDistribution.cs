namespace AiDotNet.Distributions;

/// <summary>
/// Represents a half-normal probability distribution: the absolute value of a normal variable with mean 0.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PDF: f(x) = sqrt(2 / π) / σ * exp(-x² / (2σ²)) for x ≥ 0
/// </para>
/// <para>
/// <b>For Beginners:</b> Use it for a number that can't be negative and is probably not much larger than sigma, such as the
/// size of a measurement error. Values above 3 sigma are very unlikely.
/// </para>
/// </remarks>
public class HalfNormalDistribution<T> : DistributionBase<T>
{
    private T _sigma;

    /// <summary>
    /// Initializes a new instance of the distribution.
    /// </summary>
    /// <param name="sigma">The sigma, above 0. Larger values allow larger numbers.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="sigma"/> isn't a finite number above 0.</exception>
    public HalfNormalDistribution(T sigma)
    {
        _sigma = Checked(sigma, nameof(sigma));
    }

    private static T Checked(T value, string name)
    {
        double number = NumOps.ToDouble(value);
        return number > 0.0 && !double.IsInfinity(number)
            ? value
            : throw new ArgumentOutOfRangeException(name, "Sigma must be a finite number above 0.");
    }

    private double Sigma => NumOps.ToDouble(_sigma);

    /// <inheritdoc/>
    public override int NumParameters => 1;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _sigma });
        set
        {
            if (value.Length != 1)
                throw new ArgumentException("The distribution has exactly 1 parameter.", nameof(value));
            _sigma = Checked(value[0], nameof(value));
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => ["sigma"];

    /// <inheritdoc/>
    public override T Mean => NumOps.FromDouble(Sigma * Math.Sqrt(2.0 / Math.PI));

    /// <inheritdoc/>
    public override T Variance => NumOps.FromDouble(Sigma * Sigma * (1.0 - 2.0 / Math.PI));

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        if (NumOps.Compare(x, Zero) < 0) return Zero;
        double ratio = NumOps.ToDouble(x) / Sigma;
        return NumOps.FromDouble(Math.Sqrt(2.0 / Math.PI) / Sigma * Math.Exp(-0.5 * ratio * ratio));
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        if (NumOps.Compare(x, Zero) < 0) return NumOps.MinValue;
        double ratio = NumOps.ToDouble(x) / Sigma;
        return NumOps.FromDouble(0.5 * Math.Log(2.0 / Math.PI) - Math.Log(Sigma) - 0.5 * ratio * ratio);
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        if (NumOps.Compare(x, Zero) <= 0) return Zero;
        return NumOps.FromDouble(Erf(NumOps.ToDouble(x) / Sigma / Math.Sqrt(2.0)));
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double share = NumOps.ToDouble(p);
        if (!(share >= 0.0 && share <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (share == 0.0) return Zero;
        if (share == 1.0) return NumOps.MaxValue;

        double ratio = StandardNormalInverseCdf(0.5 + 0.5 * share);
        // Adding 0.5 rounds away digits of a small share; one Newton step brings them back.
        if (share < 0.5) ratio -= (Erf(ratio / Math.Sqrt(2.0)) - share) / (Math.Sqrt(2.0 / Math.PI) * Math.Exp(-0.5 * ratio * ratio));
        return NumOps.FromDouble(Sigma * ratio);
    }

    /// <inheritdoc/>
    public override Vector<T> GradLogPdf(T x)
    {
        double ratio = NumOps.ToDouble(x) / Sigma;
        return new Vector<T>(new[] { NumOps.FromDouble((ratio * ratio - 1.0) / Sigma) });
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        // Fisher information for σ: 2 / σ²
        return new Matrix<T>(new T[,] { { NumOps.FromDouble(2.0 / (Sigma * Sigma)) } });
    }

    /// <inheritdoc/>
    public override IParametricDistribution<T> Clone() => new HalfNormalDistribution<T>(_sigma);

    /// <inheritdoc/>
    public override T Sample(Random random) => NumOps.FromDouble(Sigma * Math.Abs(BoxMullerNormal(random)));
}
