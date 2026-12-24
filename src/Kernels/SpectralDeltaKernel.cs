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
public class SpectralDeltaKernel<T> : ITrainableKernel<T>, IColumnKernel<T>
{
    private readonly Matrix<T> _frequencies;
    private readonly double[][] _rows;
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
        _rows = Enumerable.Range(0, frequencies.Rows).Select(row => KernelArguments.Doubles(frequencies.GetRow(row))).ToArray();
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

    /// <summary>The places of the frequencies above 0. The others stay as given.</summary>
    private IEnumerable<(int Row, int Column)> LearnedFrequencies()
        => from row in Enumerable.Range(0, _frequencies.Rows)
           from column in Enumerable.Range(0, _frequencies.Columns)
           where _rows[row][column] > 0.0
           select (row, column);

    private SpectralDeltaKernel<T> With(IReadOnlyList<double> values)
    {
        double[][] rows = Array.ConvertAll(_rows, row => (double[])row.Clone());
        int next = 0;
        foreach ((int row, int column) in LearnedFrequencies()) rows[row][column] = values[next++];
        return new SpectralDeltaKernel<T>(
            Matrix<T>.FromRowVectors(rows.Select(row => new Vector<T>(row.Select(_numOps.FromDouble))).ToArray()), values[next]);
    }

    /// <inheritdoc/>
    public IReadOnlyList<KernelParameter> Parameters => LearnedFrequencies()
        .Select(place => KernelArguments.Learned($"Frequency{place.Row + 1}.{place.Column + 1}", _rows[place.Row][place.Column]))
        .Append(KernelArguments.Learned("LengthScale", _lengthScale)).ToArray();

    /// <inheritdoc/>
    public ITrainableKernel<T> WithParameters(IReadOnlyList<double> values)
    {
        KernelArguments.RequireValues(values, LearnedFrequencies().Count() + 1);
        return With(values);
    }

    /// <inheritdoc/>
    public void AddGradients(Vector<T> x1, Vector<T> x2, T weight, double[] gradients)
    {
        KernelArguments.RequirePair(x1, x2, gradients, LearnedFrequencies().Count() + 1);
        int features = _frequencies.Columns, next = 0;
        if (x1.Length != features)
            throw new ArgumentException($"The kernel has frequencies for {features} features, but the vectors have {x1.Length}.");
        double factor = _numOps.ToDouble(weight) / _frequencies.Rows;
        double[] steps = Array.ConvertAll(KernelArguments.Differences(x1, x2), difference => 2.0 * Math.PI * difference / _lengthScale);
        foreach (double[] row in _rows)
        {
            double angle = row.Zip(steps, (frequency, step) => frequency * step).Sum();
            double sine = factor * Math.Sin(angle);
            for (int d = 0; d < features; d++)
            {
                if (row[d] > 0.0) gradients[next++] -= sine * steps[d];
            }

            gradients[gradients.Length - 1] += sine * angle / _lengthScale;
        }
    }
}
