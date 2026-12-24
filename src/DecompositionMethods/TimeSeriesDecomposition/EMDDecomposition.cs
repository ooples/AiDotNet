global using AiDotNet.Interpolation;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TimeSeries;

namespace AiDotNet.DecompositionMethods.TimeSeriesDecomposition;

/// <summary>
/// Implements the Empirical Mode Decomposition (EMD) method for time series analysis.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// EMD finds oscillations of different speed in the data itself, without choosing waves in advance. What is left after the last
/// oscillation is the trend. Of the oscillations, the slower half (rounded down) makes up the seasonal part and the faster ones
/// the residual. The three parts add up to the series.
/// </para>
/// <para>
/// <b>For Beginners:</b> Think of a slowly rising sea with long waves and ripples on them. EMD first takes away the ripples, then
/// the waves, and what remains is the level of the sea. <see cref="IntrinsicModeFunctions"/> gives each of them.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.TimeSeriesModel)]
[ModelCategory(ModelCategory.SignalProcessing)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Vector<>), typeof(Vector<>))]
[ResearchPaper("The empirical mode decomposition and the Hilbert spectrum for nonlinear and non-stationary time series analysis", "https://doi.org/10.1098/rspa.1998.0193", Year = 1998, Authors = "Norden E. Huang, Zheng Shen, Steven R. Long, Manli C. Wu, Hsing H. Shih, Quanan Zheng, Nai-Chyuan Yen, Chi Chao Tung, Henry H. Liu")]
public class EMDDecomposition<T> : TimeSeriesDecompositionBase<T>
{
    private readonly EMDDecompositionOptions<T> _options;
    private readonly double[][]? _noise;

    /// <summary>
    /// Decomposes a series.
    /// </summary>
    /// <param name="timeSeries">The series, at least 3 observations without a missing value.</param>
    /// <param name="options">The settings. Null uses the defaults.</param>
    /// <exception cref="ArgumentException">A setting does not fit the series, or a value is missing or infinite.</exception>
    /// <remarks>
    /// <para><b>For Beginners:</b> The decomposition is ready when the object is created. Read the single oscillations from
    /// <see cref="IntrinsicModeFunctions"/>.</para>
    /// </remarks>
    public EMDDecomposition(Vector<T> timeSeries, EMDDecompositionOptions<T>? options = null)
        : this(timeSeries, options, null)
    {
    }

    /// <summary>For tests: with the noise of the ensemble variants given, one row for each copy, of standard deviation 1.</summary>
    internal EMDDecomposition(Vector<T> timeSeries, EMDDecompositionOptions<T>? options, double[][]? noise)
        : base(timeSeries)
    {
        _options = options is null ? new EMDDecompositionOptions<T>() : new EMDDecompositionOptions<T>(options);
        _options.Validate();
        _noise = noise;
        Decompose();
    }

    // The other series of the multivariate variant belong to the times of the configured series.
    internal override ITimeSeriesDecomposition<T>? OnSeries(Vector<T> series)
    {
        if (_options.MultivariateSeries is { } channels && channels.Rows != series.Length)
        {
            throw new ArgumentException("Multivariate EMD needs one row of channels for every observation.", nameof(series));
        }
        return new EMDDecomposition<T>(series, _options);
    }

    /// <summary>
    /// Gets the oscillations found in the series, the fastest first.
    /// </summary>
    /// <value>Series of the original length. They and the trend add up to the original series. The list is empty for a series
    /// without oscillations.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The first one is mostly noise; later ones are slower waves.</para>
    /// </remarks>
    public IReadOnlyList<Vector<T>> IntrinsicModeFunctions { get; private set; } = Array.Empty<Vector<T>>();

    /// <summary>
    /// Gets the oscillations of all series, for the multivariate variant.
    /// </summary>
    /// <value>One matrix for each oscillation, the fastest first, with one row for each time. The first column belongs to the main
    /// series, the others to <see cref="EMDDecompositionOptions{T}.MultivariateSeries"/>. Empty for the other variants.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> One matrix shows how the same oscillation appears in each of the series.</para>
    /// </remarks>
    public IReadOnlyList<Matrix<T>> MultivariateIntrinsicModeFunctions { get; private set; } = Array.Empty<Matrix<T>>();

    /// <inheritdoc/>
    protected override void Decompose()
    {
        double[] series = CompleteSeries(0);
        int n = series.Length;
        if (n < 3)
        {
            throw new ArgumentException($"EMD needs at least 3 observations, but the series has {n}.");
        }

        (List<double[]> modes, double[] trend) = _options.Algorithm == EMDAlgorithmType.Multivariate ? Multivariate(series) : Univariate(series);
        double[] Sum(IEnumerable<double[]> parts)
        {
            var sum = new double[n];
            foreach (double[] part in parts)
            {
                for (int t = 0; t < n; t++) sum[t] += part[t];
            }

            return sum;
        }

        int slow = modes.Count / 2;
        AddComponents(trend, Sum(modes.Skip(modes.Count - slow)), Sum(modes.Take(modes.Count - slow)));
        IntrinsicModeFunctions = modes.Select(ArimaEstimation.ToVector<T>).ToArray();
    }

    private (List<double[]> Modes, double[] Trend) Univariate(double[] series)
    {
        double size = EmpiricalModes.Deviation(series);
        if (size <= 1e-15 * series.Max(Math.Abs)) return (new List<double[]>(), series);

        // The limits of the method are meant for a series of standard deviation 1.
        double[] scaled = series.Select(v => v / size).ToArray();
        bool complete = _options.Algorithm == EMDAlgorithmType.CompleteEnsemble;
        var method = new EmpiricalModes
        {
            Envelope = _options.Envelope,
            ModeAverage = _options.ModeAverage,
            MaxSifting = _options.MaxSiftingIterations,
            EnergyRatio = _options.EnergyRatioThreshold,
            StandardDeviation = _options.StandardDeviationThreshold,
            ScaledVariance = _options.ScaledVarianceThreshold,
            Range = complete ? 0.001 : _options.RangeThreshold ?? 0.001,
            TotalPower = complete ? 0.005 : _options.TotalPowerThreshold ?? 0.005,
        };
        int most = _options.MaxImf ?? int.MaxValue;
        (List<double[]> modes, double[] rest) = _options.Algorithm switch
        {
            EMDAlgorithmType.Standard => method.Standard(scaled, most),
            EMDAlgorithmType.Ensemble => method.Ensemble(scaled, Noise(series.Length, (_options.NoiseWidth ?? 0.05) * (scaled.Max() - scaled.Min())), most),
            EMDAlgorithmType.CompleteEnsemble => method.CompleteEnsemble(
                scaled, Noise(series.Length, 1.0), _options.NoiseWidth ?? 0.005, _options.RangeThreshold ?? 0.01, _options.TotalPowerThreshold ?? 0.05, most),
            _ => throw new NotSupportedException($"The EMD variant {_options.Algorithm} does not exist."),
        };
        return (modes.Select(mode => mode.Select(v => v * size).ToArray()).ToList(), rest.Select(v => v * size).ToArray());
    }

    private double[][] Noise(int length, double scale)
    {
        if (_noise is not null) return _noise.Select(row => row.Select(v => v * scale).ToArray()).ToArray();
        Random random = _options.Seed is int seed ? RandomHelper.CreateSeededRandom(seed) : RandomHelper.CreateSecureRandom();
        double Normal() => Math.Sqrt(-2.0 * Math.Log(1.0 - random.NextDouble())) * Math.Cos(2.0 * Math.PI * random.NextDouble());
        return Enumerable.Range(0, _options.EnsembleSize).Select(_ => Enumerable.Range(0, length).Select(_ => scale * Normal()).ToArray()).ToArray();
    }

    private (List<double[]> Modes, double[] Trend) Multivariate(double[] series)
    {
        Matrix<T> others = _options.MultivariateSeries ?? throw new InvalidOperationException("The multivariate variant has no other series.");
        if (others.Rows != series.Length || others.Columns == 0)
        {
            throw new ArgumentException($"MultivariateSeries must have one row for each of the {series.Length} observations and at least one column, but is {others.Rows} x {others.Columns}.");
        }

        double[][] channels = new[] { series }.Concat(Enumerable.Range(0, others.Columns).Select(c => ArimaEstimation.ToDoubles(others.GetColumn(c)))).ToArray();
        if (channels.Any(channel => channel.Any(v => double.IsNaN(v) || double.IsInfinity(v))))
        {
            throw new ArgumentException("MultivariateSeries has a missing or infinite value.");
        }

        // Each series is divided by its standard deviation, so that its unit does not matter.
        // Centre before projecting. Even a constant companion can otherwise absorb the changing
        // part of a smaller channel in floating-point addition. Only the trend carries the level.
        var sizes = new double[channels.Length];
        var centred = new double[channels.Length][];
        for (int c = 0; c < channels.Length; c++)
        {
            double low = channels[c].Min(), high = channels[c].Max();
            double midpoint = low < 0.0 && high > 0.0 ? low / 2.0 + high / 2.0 : low + (high - low) / 2.0;
            centred[c] = channels[c].Select(v => v - midpoint).ToArray();
            double deviation = EmpiricalModes.Deviation(centred[c]);
            // A channel that only rounding keeps from being constant has no oscillation. Dividing by its deviation would blow
            // the rounding up to the size of the other channels.
            bool constant = deviation <= 1e-15 * Math.Max(Math.Abs(low), Math.Abs(high));
            sizes[c] = constant ? 1.0 : deviation;
            for (int t = 0; t < series.Length; t++) centred[c][t] = constant ? 0.0 : centred[c][t] / sizes[c];
        }
        var (modes, _) = MultivariateModes.Decompose(centred,
            _options.Envelope, _options.MaxSiftingIterations, _options.MaxImf ?? int.MaxValue, _options.RangeThreshold ?? 0.001);
        double[][][] scaled = modes.Select(mode => mode.Select((channel, c) => channel.Select(v => v * sizes[c]).ToArray()).ToArray()).ToArray();
        MultivariateIntrinsicModeFunctions = scaled.Select(mode => Matrix<T>.FromColumns(mode.Select(ArimaEstimation.ToVector<T>).ToArray())).ToArray();
        // Adding the midpoint back cannot recover small differences lost when centering large ranges.
        // Subtract the restored main-channel modes directly from the original observations.
        var main = scaled.Select(mode => mode[0]).ToList();
        var trend = new double[series.Length];
        for (int t = 0; t < series.Length; t++)
        {
            double oscillation = 0.0;
            foreach (var mode in main) oscillation += mode[t];
            trend[t] = series[t] - oscillation;
        }
        return (main, trend);
    }
}
