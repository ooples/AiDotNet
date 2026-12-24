namespace AiDotNet.Kernels;

/// <summary>
/// Implements the spectral delta kernel, the mean of cosines at given frequencies.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The kernel is k(x, y) = mean over s of cos(2 pi z_s . (x - y) / length scale) for the frequency vectors z_s, as
/// <c>SpectralDeltaKernel</c> in GPyTorch. Any stationary kernel is such a mean over the frequencies of its spectrum (Bochner's
/// theorem), so enough of them can imitate it.
/// </para>
/// <para>
/// <b>For Beginners:</b> Use this kernel when you know the cycles in your data, for example a day and a week. Unlike
/// <see cref="SpectralMixtureKernel{T}"/>, whose cycles fade with distance, these repeat forever.
/// </para>
/// </remarks>
public class SpectralDeltaKernel<T> : IKernelFunction<T>, IColumnKernel<T>
{
    private readonly Matrix<T> _frequencies;
    private readonly double _lengthScale;
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new spectral delta kernel.
    /// </summary>
    /// <param name="frequencies">The frequencies: a row for each cosine and a column for each feature. The frequency is 1 / the
    /// length of the cycle.</param>
    /// <param name="lengthScale">The vectors are divided by it. Default is 1.0.</param>
    /// <exception cref="ArgumentException">There is no frequency.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="lengthScale"/> isn't a finite number above 0.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For hourly data with a daily and a weekly cycle and one feature, the hour, use the frequencies 1/24
    /// and 1/168 in two rows.
    /// </para>
    /// </remarks>
    public SpectralDeltaKernel(Matrix<T> frequencies, double lengthScale = 1.0)
    {
        if (frequencies is null) throw new ArgumentNullException(nameof(frequencies));
        if (frequencies.Rows == 0 || frequencies.Columns == 0)
            throw new ArgumentException("Must have at least one frequency and one feature.", nameof(frequencies));

        _frequencies = frequencies.Clone();
        _lengthScale = KernelArguments.Positive(lengthScale, nameof(lengthScale));
        _numOps = MathHelper.GetNumericOperations<T>();
    }

    /// <inheritdoc/>
    IKernelFunction<T> IColumnKernel<T>.SelectColumns(int[] active, int inputFeatures)
    {
        KernelColumnSelection.RequireFullWidth(this, _frequencies.Columns, active, inputFeatures);
        return new SpectralDeltaKernel<T>(InputFeatureSelection.Columns(Tensor<T>.FromMatrix(_frequencies), active).ToMatrix(), _lengthScale);
    }

    /// <summary>
    /// Calculates the spectral delta kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>A value from -1 to 1; 1 for equal vectors.</returns>
    /// <exception cref="ArgumentException">The vectors don't have a value for each feature.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Two points a whole number of all cycles apart give 1.
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        if (x1.Length != _frequencies.Columns || x2.Length != _frequencies.Columns)
            throw new ArgumentException($"The kernel has frequencies for {_frequencies.Columns} features, but the vectors have {x1.Length} and {x2.Length}.");

        var engine = AiDotNetEngine.Current;
        var difference = engine.Multiply(engine.Subtract(x1, x2), _numOps.FromDouble(2.0 * Math.PI / _lengthScale));
        var cosines = engine.Cos(_frequencies.Multiply(difference));
        return _numOps.Divide(engine.Sum(cosines), _numOps.FromDouble(_frequencies.Rows));
    }
}
