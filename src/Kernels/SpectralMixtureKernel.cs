namespace AiDotNet.Kernels;

/// <summary>
/// Implements the Spectral Mixture (SM) kernel for discovering and exploiting patterns in data.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The Spectral Mixture kernel is a highly flexible kernel that can learn
/// complex patterns from data, including multiple periodicities at different scales.
///
/// Key idea: Any stationary kernel can be expressed as a mixture of cosine functions
/// (this is Bochner's theorem). The SM kernel makes this explicit by parameterizing
/// a mixture of Gaussians in the frequency domain.
///
/// In mathematical terms:
/// k(τ) = Σᵢ wᵢ × exp(-2π²τ²σᵢ²) × cos(2πτμᵢ)
///
/// Where:
/// - τ = x - x' is the difference between points. With several features each component is the product over the features, as in
///   Wilson and Adams (2013), equation 12
/// - wᵢ is the weight (importance) of component i
/// - μᵢ is the frequency (how fast the pattern repeats)
/// - σᵢ is the bandwidth (how wide the peak is in frequency domain)
/// </para>
/// <para>
/// Why use Spectral Mixture?
///
/// 1. **Pattern Discovery**: Automatically finds periodicities in data
/// 2. **Multiple Scales**: Can capture patterns at different frequencies
/// 3. **Interpretability**: Components correspond to different pattern types
/// 4. **Flexibility**: Can approximate any stationary kernel
///
/// Examples:
/// - Stock prices: Daily, weekly, monthly, yearly patterns
/// - Weather data: Daily and seasonal cycles
/// - Audio signals: Multiple frequency components
/// </para>
/// </remarks>
public class SpectralMixtureKernel<T> : ITrainableKernel<T>, IColumnKernel<T>
{
    /// <summary>
    /// The weights for each mixture component.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Weights control how important each frequency component is.
    /// Higher weight = that pattern is more prominent in the data.
    /// Weights are typically initialized uniformly and learned during training.
    /// </para>
    /// </remarks>
    private readonly double[] _weights;

    /// <summary>
    /// The frequencies (means) for each mixture component.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Frequencies determine how fast each pattern repeats.
    ///
    /// Period = 1 / frequency:
    /// - μ = 1.0 → Pattern repeats every 1 unit of x
    /// - μ = 0.1 → Pattern repeats every 10 units of x
    /// - μ = 7.0 → Pattern repeats every ~0.14 units of x (7 cycles per unit)
    ///
    /// After training, inspect these to see what periodicities were discovered.
    /// </para>
    /// </remarks>
    private readonly double[] _frequencies;

    /// <summary>
    /// The bandwidths (length scales) for each mixture component.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Bandwidths control how "sharp" each frequency peak is.
    ///
    /// - Small bandwidth: Very specific frequency (narrow peak)
    /// - Large bandwidth: Broad range of frequencies (wide peak)
    ///
    /// In the time domain, this affects how quickly the pattern decays:
    /// - Large bandwidth → Fast decay → Pattern only matters locally
    /// - Small bandwidth → Slow decay → Pattern persists over long distances
    /// </para>
    /// </remarks>
    private readonly double[] _bandwidths;

    /// <summary>
    /// The frequencies and bandwidths of each component (rows) for each feature (columns), or null when all features share them.
    /// </summary>
    private readonly Matrix<T>? _means;
    private readonly Matrix<T>? _scales;

    /// <summary>
    /// The number of mixture components.
    /// </summary>
    private readonly int _numComponents;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a new Spectral Mixture kernel with specified parameters.
    /// </summary>
    /// <param name="weights">The weights for each component.</param>
    /// <param name="frequencies">The frequencies (means) for each component.</param>
    /// <param name="bandwidths">The bandwidths (variances) for each component.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a Spectral Mixture kernel with explicit parameters.
    ///
    /// The number of components determines model complexity:
    /// - 1 component: Equivalent to scaled RBF with periodic modulation
    /// - 2-3 components: Can capture a couple of distinct patterns
    /// - 5-10 components: Can model complex multi-scale patterns
    ///
    /// Example for daily + weekly patterns:
    /// var kernel = new SpectralMixtureKernel&lt;double&gt;(
    ///     weights: new[] { 1.0, 1.0 },
    ///     frequencies: new[] { 1.0/24, 1.0/168 }, // 24 hours, 168 hours
    ///     bandwidths: new[] { 0.1, 0.1 }
    /// );
    /// </para>
    /// </remarks>
    public SpectralMixtureKernel(double[] weights, double[] frequencies, double[] bandwidths)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (frequencies is null) throw new ArgumentNullException(nameof(frequencies));
        if (bandwidths is null) throw new ArgumentNullException(nameof(bandwidths));

        if (weights.Length == 0)
            throw new ArgumentException("Must have at least one component.", nameof(weights));
        if (weights.Length != frequencies.Length || weights.Length != bandwidths.Length)
            throw new ArgumentException("All parameter arrays must have the same length.");

        for (int i = 0; i < weights.Length; i++)
        {
            if (weights[i] <= 0)
                throw new ArgumentException("Weights must be positive.", nameof(weights));
            if (bandwidths[i] <= 0)
                throw new ArgumentException("Bandwidths must be positive.", nameof(bandwidths));
        }

        _weights = (double[])weights.Clone();
        _frequencies = (double[])frequencies.Clone();
        _bandwidths = (double[])bandwidths.Clone();
        _numComponents = weights.Length;
        _numOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Initializes a new Spectral Mixture kernel with a frequency and a bandwidth for each feature.
    /// </summary>
    /// <param name="weights">The weight of each component.</param>
    /// <param name="means">The frequencies: a row for each component and a column for each feature.</param>
    /// <param name="scales">The bandwidths, in the same form.</param>
    /// <exception cref="ArgumentException">The sizes don't match, or a weight or bandwidth isn't above 0.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this when the features have different cycles or units, for example the hour of the day and the
    /// temperature.
    /// </para>
    /// </remarks>
    public SpectralMixtureKernel(Vector<T> weights, Matrix<T> means, Matrix<T> scales)
    {
        if (weights is null) throw new ArgumentNullException(nameof(weights));
        if (means is null) throw new ArgumentNullException(nameof(means));
        if (scales is null) throw new ArgumentNullException(nameof(scales));
        if (weights.Length == 0 || means.Columns == 0)
            throw new ArgumentException("Must have at least one component and one feature.", nameof(weights));
        if (means.Rows != weights.Length || scales.Rows != weights.Length || scales.Columns != means.Columns)
            throw new ArgumentException("The means and the scales need a row for each weight and a column for each feature.", nameof(means));

        _numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        if (!_numOps.GreaterThan(engine.TensorMinValue(weights.AsTensor()), _numOps.Zero))
            throw new ArgumentException("Weights must be positive.", nameof(weights));
        if (!_numOps.GreaterThan(engine.TensorMinValue(Tensor<T>.FromMatrix(scales)), _numOps.Zero))
            throw new ArgumentException("Bandwidths must be positive.", nameof(scales));

        _means = means.Clone();
        _scales = scales.Clone();
        _numComponents = weights.Length;
        _weights = Array.ConvertAll(weights.ToArray(), _numOps.ToDouble);
        _frequencies = RowByRow(means);
        _bandwidths = RowByRow(scales);
    }

    private double[] RowByRow(Matrix<T> values)
        => Enumerable.Range(0, values.Rows).SelectMany(row => values.GetRow(row).ToArray()).Select(_numOps.ToDouble).ToArray();

    /// <inheritdoc/>
    IKernelFunction<T> IColumnKernel<T>.SelectColumns(int[] active, int inputFeatures)
    {
        if (_means is null || _scales is null) return this;
        KernelColumnSelection.RequireFullWidth(this, _means.Columns, active, inputFeatures);
        return new SpectralMixtureKernel<T>(
            new Vector<T>(Array.ConvertAll(_weights, _numOps.FromDouble)),
            InputFeatureSelection.Columns(Tensor<T>.FromMatrix(_means), active).ToMatrix(),
            InputFeatureSelection.Columns(Tensor<T>.FromMatrix(_scales), active).ToMatrix());
    }

    /// <summary>
    /// Initializes a new Spectral Mixture kernel with default initialization.
    /// </summary>
    /// <param name="numComponents">The number of mixture components.</param>
    /// <param name="maxFrequency">The maximum frequency to consider. Default is 1.0.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a Spectral Mixture kernel with random initialization.
    ///
    /// The frequencies are initialized uniformly across the range [0, maxFrequency].
    /// Use hyperparameter optimization to learn the best values from your data.
    ///
    /// Choosing numComponents:
    /// - Start with 5-10 for most problems
    /// - Increase if you expect many different patterns
    /// - Each component adds ~3 hyperparameters to optimize
    /// </para>
    /// </remarks>
    public SpectralMixtureKernel(int numComponents, double maxFrequency = 1.0)
    {
        if (numComponents < 1)
            throw new ArgumentException("Must have at least one component.", nameof(numComponents));
        if (maxFrequency <= 0)
            throw new ArgumentException("Max frequency must be positive.", nameof(maxFrequency));

        _numComponents = numComponents;
        _weights = new double[numComponents];
        _frequencies = new double[numComponents];
        _bandwidths = new double[numComponents];

        var rand = RandomHelper.CreateSeededRandom(42);

        for (int i = 0; i < numComponents; i++)
        {
            _weights[i] = 1.0 / numComponents; // Uniform weights
            _frequencies[i] = (i + 0.5) * maxFrequency / numComponents; // Spread across range
            _bandwidths[i] = maxFrequency / (2.0 * numComponents) + rand.NextDouble() * 0.1;
        }

        _numOps = MathHelper.GetNumericOperations<T>();
    }

    /// <summary>
    /// Calculates the Spectral Mixture kernel value between two vectors.
    /// </summary>
    /// <param name="x1">The first vector.</param>
    /// <param name="x2">The second vector.</param>
    /// <returns>The kernel value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Computes similarity considering multiple frequency patterns.
    ///
    /// The calculation for each dimension d:
    /// For each component q:
    ///   - Compute τ = x1[d] - x2[d] (the distance)
    ///   - Envelope: exp(-2π²τ²σ_q²) - controls decay with distance
    ///   - Oscillation: cos(2πτμ_q) - creates the periodic pattern
    ///   - Component contribution: w_q × envelope × oscillation
    ///
    /// The features of a component are multiplied, and the components are added up.
    ///
    /// This creates rich patterns:
    /// - Multiple periodicities (different μ values)
    /// - Different decay rates (different σ values)
    /// - Different importance levels (different w values)
    /// </para>
    /// </remarks>
    public T Calculate(Vector<T> x1, Vector<T> x2)
    {
        if (x1.Length != x2.Length)
            throw new ArgumentException("Vectors must have the same length.");

        // Spectral Mixture kernel: k(x,x') = Σ_q w_q * Π_d [exp(-2π²τ_d²σ_q²) * cos(2πτ_d*μ_q)]
        // Sum over mixture components, product over dimensions (separable kernel)
        var componentValues = new Vector<T>(Enumerable.Range(0, _numComponents)
            .Select(q => WeightedComponent(x1, x2, q)));

        return AiDotNetEngine.Current.Sum(componentValues);
    }

    /// <summary>
    /// w_q * Π_d exp(-2π²τ_d²σ_q²) cos(2πτ_d μ_q) for mixture component q.
    /// </summary>
    private T WeightedComponent(Vector<T> x1, Vector<T> x2, int q)
    {
        T component = _means is not null && _scales is not null
            ? SeparableComponent(x1, x2, _means.GetRow(q), _scales.GetRow(q))
            : SeparableComponent(x1, x2, _frequencies[q], _bandwidths[q]);
        return _numOps.Multiply(_numOps.FromDouble(_weights[q]), component);
    }

    /// <summary>
    /// Π_d exp(-2π²τ_d²σ_d²) cos(2πτ_d μ_d) with a frequency and a bandwidth for each feature.
    /// </summary>
    private T SeparableComponent(Vector<T> x1, Vector<T> x2, Vector<T> frequencies, Vector<T> bandwidths)
    {
        if (x1.Length != frequencies.Length)
            throw new ArgumentException($"The kernel has frequencies for {frequencies.Length} features, but the vectors have {x1.Length}.");
        var engine = AiDotNetEngine.Current;
        var tau = engine.Multiply(engine.Subtract(x1, x2), _numOps.FromDouble(2.0 * Math.PI));
        var spread = engine.Multiply(tau, bandwidths);
        var envelope = engine.Exp(engine.Multiply(engine.Multiply(spread, spread), _numOps.FromDouble(-0.5)));
        return engine.Product(engine.Multiply(envelope, engine.Cos(engine.Multiply(tau, frequencies))));
    }

    /// <summary>
    /// Π_d exp(-2π²τ_d²σ²) cos(2πτ_d μ) with τ = x1 - x2, computed with engine ops.
    /// </summary>
    private static T SeparableComponent(Vector<T> x1, Vector<T> x2, double frequency, double bandwidth)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var engine = AiDotNetEngine.Current;
        var tau = engine.Subtract(x1, x2);

        // Envelope: exp(-2π²τ²σ²)
        var envelope = engine.Exp(engine.Multiply(engine.Multiply(tau, tau),
            numOps.FromDouble(-2.0 * Math.PI * Math.PI * bandwidth * bandwidth)));

        // Oscillation: cos(2πτμ)
        var oscillation = engine.Cos(engine.Multiply(tau, numOps.FromDouble(2.0 * Math.PI * frequency)));

        return engine.Product(engine.Multiply(envelope, oscillation));
    }

    /// <summary>
    /// Gets the number of mixture components.
    /// </summary>
    public int NumComponents => _numComponents;

    /// <summary>
    /// Gets a copy of the component weights.
    /// </summary>
    /// <returns>The weights array.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After fitting, large weights indicate important patterns.
    /// Components with very small weights contribute little and could be removed.
    /// </para>
    /// </remarks>
    public double[] GetWeights() => (double[])_weights.Clone();

    /// <summary>
    /// Gets a copy of the component frequencies.
    /// </summary>
    /// <returns>One frequency for each component, or one for each component and feature, component by component.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After fitting, these show the periodicities found in your data.
    /// Period = 1/frequency tells you the length of each cycle.
    /// </para>
    /// </remarks>
    public double[] GetFrequencies() => (double[])_frequencies.Clone();

    /// <summary>
    /// Gets a copy of the component bandwidths.
    /// </summary>
    /// <returns>One bandwidth for each component, or one for each component and feature, component by component.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After fitting, these show how localized each pattern is.
    /// Smaller bandwidths mean the pattern decays more slowly.
    /// </para>
    /// </remarks>
    public double[] GetBandwidths() => (double[])_bandwidths.Clone();

    /// <summary>
    /// Estimates initial frequencies from data using spectral analysis.
    /// </summary>
    /// <param name="data">Time series data to analyze.</param>
    /// <returns>Array of estimated dominant frequencies.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This helps initialize frequencies to good starting values
    /// by looking at the data's frequency content.
    ///
    /// The method uses a simple periodogram (squared Fourier transform) to find
    /// which frequencies have the most power in your data.
    ///
    /// Usage:
    /// var freqs = SpectralMixtureKernel&lt;double&gt;.EstimateFrequencies(myData, 5);
    /// var kernel = new SpectralMixtureKernel&lt;double&gt;(weights, freqs, bandwidths);
    /// </para>
    /// </remarks>
    public static double[] EstimateFrequencies(double[] data, int numFrequencies)
    {
        if (data is null || data.Length == 0)
            throw new ArgumentException("Data cannot be null or empty.", nameof(data));
        if (numFrequencies < 1)
            throw new ArgumentException("Must request at least one frequency.", nameof(numFrequencies));

        int n = data.Length;

        // Center the data
        double mean = 0;
        for (int i = 0; i < n; i++)
        {
            mean += data[i];
        }
        mean /= n;

        var centered = new double[n];
        for (int i = 0; i < n; i++)
        {
            centered[i] = data[i] - mean;
        }

        // Compute periodogram using DFT
        int numFreqs = n / 2;
        var power = new double[numFreqs];
        var frequencies = new double[numFreqs];

        for (int k = 1; k < numFreqs; k++)
        {
            double freq = (double)k / n;
            frequencies[k] = freq;

            double realPart = 0;
            double imagPart = 0;

            for (int t = 0; t < n; t++)
            {
                double angle = 2.0 * Math.PI * k * t / n;
                realPart += centered[t] * Math.Cos(angle);
                imagPart -= centered[t] * Math.Sin(angle);
            }

            power[k] = (realPart * realPart + imagPart * imagPart) / n;
        }

        // Find top frequencies
        var indices = new int[numFreqs];
        for (int i = 0; i < numFreqs; i++)
        {
            indices[i] = i;
        }

        // Sort by power (descending)
        Array.Sort(power, indices);
        Array.Reverse(power);
        Array.Reverse(indices);

        // Return top frequencies (skip DC component at index 0)
        var result = new double[Math.Min(numFrequencies, numFreqs - 1)];
        int resultIdx = 0;
        for (int i = 0; i < numFreqs && resultIdx < result.Length; i++)
        {
            if (indices[i] > 0) // Skip DC
            {
                result[resultIdx++] = (double)indices[i] / n;
            }
        }

        return result;
    }

    /// <summary>The places of the frequencies above 0. The others stay as given.</summary>
    private IEnumerable<int> LearnedFrequencies() => Enumerable.Range(0, _frequencies.Length).Where(i => _frequencies[i] > 0.0);

    private string Place(int i) => _means is null ? $"{i + 1}" : $"{i / _means.Columns + 1}.{i % _means.Columns + 1}";

    private SpectralMixtureKernel<T> With(IReadOnlyList<double> values)
    {
        double[] weights = values.Take(_numComponents).ToArray(), frequencies = GetFrequencies();
        int next = _numComponents;
        foreach (int i in LearnedFrequencies()) frequencies[i] = values[next++];
        double[] bandwidths = values.Skip(next).ToArray();
        if (_means is null) return new SpectralMixtureKernel<T>(weights, frequencies, bandwidths);

        int features = _means.Columns;
        Matrix<T> Rows(double[] list) => Matrix<T>.FromRowVectors(Enumerable.Range(0, _numComponents)
            .Select(q => new Vector<T>(list.Skip(q * features).Take(features).Select(_numOps.FromDouble))).ToArray());
        return new SpectralMixtureKernel<T>(new Vector<T>(weights.Select(_numOps.FromDouble)), Rows(frequencies), Rows(bandwidths));
    }

    /// <inheritdoc/>
    public IReadOnlyList<KernelParameter> Parameters => _weights.Select((weight, q) => KernelArguments.Learned($"Weight{q + 1}", weight))
        .Concat(LearnedFrequencies().Select(i => KernelArguments.Learned("Frequency" + Place(i), _frequencies[i])))
        .Concat(_bandwidths.Select((bandwidth, i) => KernelArguments.Learned("Bandwidth" + Place(i), bandwidth))).ToArray();

    /// <inheritdoc/>
    public ITrainableKernel<T> WithParameters(IReadOnlyList<double> values)
    {
        KernelArguments.RequireValues(values, _weights.Length + LearnedFrequencies().Count() + _bandwidths.Length);
        return With(values);
    }

    /// <inheritdoc/>
    public void AddGradients(Vector<T> x1, Vector<T> x2, T weight, double[] gradients)
    {
        KernelArguments.RequirePair(x1, x2, gradients, _weights.Length + LearnedFrequencies().Count() + _bandwidths.Length);
        int features = x1.Length, perFeature = _means is null ? 0 : 1, width = _means?.Columns ?? 1;
        if (perFeature == 1 && features != width)
            throw new ArgumentException($"The kernel has frequencies for {width} features, but the vectors have {features}.");
        int firstBandwidth = gradients.Length - _bandwidths.Length, next = _numComponents;
        var places = new int[_frequencies.Length];
        for (int i = 0; i < places.Length; i++) places[i] = _frequencies[i] > 0.0 ? next++ : -1;

        double factor = _numOps.ToDouble(weight);
        var factors = new double[features];
        double[] steps = Array.ConvertAll(KernelArguments.Differences(x1, x2), difference => 2.0 * Math.PI * difference);
        for (int q = 0; q < _numComponents; q++)
        {
            for (int d = 0; d < features; d++)
            {
                int i = q * width + perFeature * d;
                double step = steps[d], spread = step * _bandwidths[i];
                factors[d] = Math.Exp(-0.5 * spread * spread) * Math.Cos(step * _frequencies[i]);
            }

            double[] others = KernelArguments.ProductsOfOthers(factors);
            gradients[q] += factor * factors.Aggregate(1.0, (product, value) => product * value);
            for (int d = 0; d < features; d++)
            {
                int i = q * width + perFeature * d;
                double step = steps[d], spread = step * _bandwidths[i];
                double scale = factor * _weights[q] * others[d];
                if (places[i] >= 0) gradients[places[i]] -= scale * Math.Exp(-0.5 * spread * spread) * Math.Sin(step * _frequencies[i]) * step;
                gradients[firstBandwidth + i] -= scale * factors[d] * spread * step;
            }
        }
    }
}
