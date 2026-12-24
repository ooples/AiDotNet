namespace AiDotNet.Distributions;

/// <summary>
/// Represents a half-Cauchy probability distribution: the absolute value of a Cauchy variable with median 0.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// PDF: f(x) = 2 / (π s (1 + x² / s²)) for x ≥ 0
/// </para>
/// <para>
/// <b>For Beginners:</b> Use it for a number that can't be negative, is about as large as the scale, but might also be much
/// larger. Half of the values lie below the scale, and very large ones do happen.
/// </para>
/// </remarks>
public class HalfCauchyDistribution<T> : DistributionBase<T>
{
    private T _scale;

    /// <summary>
    /// Initializes a new instance of the distribution.
    /// </summary>
    /// <param name="scale">The scale, above 0. Larger values allow larger numbers.</param>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="scale"/> isn't a finite number above 0.</exception>
    public HalfCauchyDistribution(T scale)
    {
        _scale = Checked(scale, nameof(scale));
    }

    private static T Checked(T value, string name)
    {
        double number = NumOps.ToDouble(value);
        return number > 0.0 && !double.IsInfinity(number)
            ? value
            : throw new ArgumentOutOfRangeException(name, "Scale must be a finite number above 0.");
    }

    private double Scale => NumOps.ToDouble(_scale);

    /// <inheritdoc/>
    public override int NumParameters => 1;

    /// <inheritdoc/>
    public override Vector<T> Parameters
    {
        get => new Vector<T>(new[] { _scale });
        set
        {
            if (value.Length != 1)
                throw new ArgumentException("The distribution has exactly 1 parameter.", nameof(value));
            _scale = Checked(value[0], nameof(value));
        }
    }

    /// <inheritdoc/>
    public override string[] ParameterNames => ["scale"];

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">Always, because the mean is infinite.</exception>
    public override T Mean => throw new InvalidOperationException("The mean of a half-Cauchy distribution is infinite.");

    /// <inheritdoc/>
    /// <exception cref="InvalidOperationException">Always, because the variance is infinite.</exception>
    public override T Variance => throw new InvalidOperationException("The variance of a half-Cauchy distribution is infinite.");

    /// <inheritdoc/>
    public override T Pdf(T x)
    {
        if (NumOps.Compare(x, Zero) < 0) return Zero;
        double ratio = NumOps.ToDouble(x) / Scale;
        return NumOps.FromDouble(2.0 / (Math.PI * Scale * (1.0 + ratio * ratio)));
    }

    /// <inheritdoc/>
    public override T LogPdf(T x)
    {
        if (NumOps.Compare(x, Zero) < 0) return NumOps.MinValue;
        double ratio = NumOps.ToDouble(x) / Scale;
        return NumOps.FromDouble(Math.Log(2.0 / Math.PI) - Math.Log(Scale) - (ratio > 1e8 ? 2.0 * Math.Log(ratio) : Math.Log(1.0 + ratio * ratio)));
    }

    /// <inheritdoc/>
    public override T Cdf(T x)
    {
        if (NumOps.Compare(x, Zero) <= 0) return Zero;
        return NumOps.FromDouble(2.0 / Math.PI * Math.Atan(NumOps.ToDouble(x) / Scale));
    }

    /// <inheritdoc/>
    public override T InverseCdf(T p)
    {
        double share = NumOps.ToDouble(p);
        if (!(share >= 0.0 && share <= 1.0))
            throw new ArgumentOutOfRangeException(nameof(p), "Probability must be in [0, 1].");
        if (share == 0.0) return Zero;
        if (share == 1.0) return NumOps.MaxValue;
        return NumOps.FromDouble(Scale * Math.Tan(0.5 * Math.PI * share));
    }

    /// <inheritdoc/>
    public override Vector<T> GradLogPdf(T x)
    {
        double ratio = NumOps.ToDouble(x) / Scale;
        return new Vector<T>(new[] { NumOps.FromDouble((1.0 - 2.0 / (1.0 + ratio * ratio)) / Scale) });
    }

    /// <inheritdoc/>
    public override Matrix<T> FisherInformation()
    {
        // Fisher information for the scale s: 1 / (2 s²)
        return new Matrix<T>(new T[,] { { NumOps.FromDouble(0.5 / (Scale * Scale)) } });
    }

    /// <inheritdoc/>
    public override IParametricDistribution<T> Clone() => new HalfCauchyDistribution<T>(_scale);

    /// <inheritdoc/>
    public override T Sample(Random random) => NumOps.FromDouble(Scale * Math.Tan(0.5 * Math.PI * random.NextDouble()));
}
