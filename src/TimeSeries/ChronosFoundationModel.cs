using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.TimeSeries;

/// <summary>
/// Implements Chronos-T5 (Ansari et al. 2024), a language model over tokenized time series, for probabilistic
/// forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Chronos scales a series by the mean absolute value of its context and quantizes each scaled value into one of
/// NumTokens − 2 uniform bins on [−15, 15] (§3.1); a T5 encoder-decoder reads the context's tokens and is trained to
/// predict the future's with the cross-entropy (§3.2). A forecast samples token paths autoregressively and maps them
/// back to values; the point forecast is the median of the samples (§5). The tokenizer, the sampling and the training
/// follow the official chronos-forecasting code, and the model matches it and Hugging Face's T5 to 1e-12.
/// </para>
/// <para>
/// The defaults are Chronos-T5 (Small) with the paper's training recipe (§5.2): AdamW with weight decay 0.01, the
/// learning rate 0.001 annealed linearly to zero over 200K steps of 256 windows each, and the transformers defaults for
/// everything else. Training on a single series is far shorter in practice; set TrainingSteps and BatchSize in
/// <see cref="ChronosOptions{T}.T5"/>, or load
/// a released checkpoint with <see cref="LoadPretrainedWeights"/> after building the model with
/// <see cref="ChronosOptions{T}.FromPretrainedConfig"/>.
/// </para>
/// <para><b>For Beginners:</b> Chronos turns numbers into "words" (bins) and uses a language model to predict the next
/// words. Sampling many possible continuations and taking their median gives the forecast; their spread gives its
/// uncertainty.</para>
/// </remarks>
/// <example>
/// <code>
/// var history = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var options = ChronosOptions&lt;double&gt;.FromPretrainedConfig("chronos-t5-small/config.json");
/// var model = new ChronosFoundationModel&lt;double&gt;(options);
/// model.LoadPretrainedWeights("chronos-t5-small/model.safetensors");
/// Vector&lt;double&gt; forecast = model.Forecast(history, 24);
/// </code>
/// </example>
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Chronos: Learning the Language of Time Series", "https://arxiv.org/abs/2403.07815", Year = 2024, Authors = "Abdul Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, Huibin Shen, Oleksandr Shchur, Syama Sundar Rangapuram, Sebastian Pineda Arango, Shubham Kapoor, Jasper Zschiegner, Danielle C. Maddix, Hao Wang, Michael W. Mahoney, Kari Torkkola, Andrew Gordon Wilson, Michael Bohlke-Schneider, Yuyang Wang")]
public partial class ChronosFoundationModel<T> : TimeSeriesModelBase<T>
{
    private readonly ChronosOptions<T> _options;
    private static readonly INumericOperations<T> _numOps = MathHelper.GetNumericOperations<T>();
    private readonly List<NeuralNetworks.Layers.LayerBase<T>> _layers = new();
    private readonly ChronosT5<T> _core;
    private readonly Random _random;
    [AiDotNet.Attributes.FittedParameter(InputSized = true)]
    private Vector<T> _trainingSeries = Vector<T>.Empty();

    /// <summary>
    /// Initializes a new Chronos-T5 model, randomly initialized as the official training does.
    /// </summary>
    public ChronosFoundationModel(ChronosOptions<T>? options = null)
        : base(new ChronosOptions<T>(options ?? new ChronosOptions<T>()))
    {
        // The model holds its own copy, so later edits to the caller's options reach neither it nor its clones.
        _options = (ChronosOptions<T>)Options;
        _core = new ChronosT5<T>(Engine, _layers, _options.T5, _options.DropoutRate);
        _core.InitializeLikeReference(RandomHelper.CreateSeededRandom(SeedOr(42)));
        _random = RandomHelper.CreateSeededRandom(SeedOr(1042));
    }

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        for (int i = 0; i < _layers.Count; i++)
            RegisterParameterComponent($"chronos.layer{i}", _layers[i]);
    }

    /// <summary>Loads a released Chronos-T5 checkpoint's <c>model.safetensors</c>; build the model with
    /// <see cref="ChronosOptions{T}.FromPretrainedConfig"/> of the same checkpoint.</summary>
    public void LoadPretrainedWeights(string path)
    {
        _core.LoadPretrainedWeights(path);
        if (_trainingSeries.Length == 0) IsTrained = true;
    }

    /// <summary>
    /// Trains on the series <paramref name="y"/> (the input carries only its time index) with the official recipe:
    /// random windows of the series, missing-value augmentation, and AdamW on the token cross-entropy (see
    /// <see cref="ChronosT5Settings"/>). MaxTrainingTimeSeconds, when set, ends training early.
    /// </summary>
    protected override void TrainCore(Matrix<T> x, Vector<T> y)
    {
        _trainingSeries = y.Clone();
        ModelParameters = new Vector<T>(1);
        ModelParameters[0] = _numOps.FromDouble(y.Length);
        // The model is trained on the series less its fitted trend (TimeSeriesRegressionOptions.Trend;
        // None leaves the series as it is): tokens are values on the context's own scale, and a forecast
        // sampled from them carried a rising series on at about twice its slope.
        double[] series = RemoveFittedTrend(ArimaEstimation.ToDoubles(y));
        bool timeBounded = _options.MaxTrainingTimeSeconds > 0;
        _core.Train(series, _random, TrainingCancellationToken, timeBounded,
            (step, loss) => ReportEpoch(step, _core.Settings.TrainingSteps, _numOps.FromDouble(loss)));
    }

    private double[] History(Vector<T> history)
    {
        if (history is null) throw new ArgumentNullException(nameof(history));
        if (history.Length == 0) throw new ArgumentException("Chronos needs at least one observed value to forecast from.", nameof(history));

        // A history ends where training ended, or runs past it when it is longer: the trend of its times comes
        // out before it is tokenised (Paths puts that of the forecast times back).
        return WithoutTrend(history, EndOf(history.Length));
    }

    // The sampled paths of the steps after a history, with the trend of their times put back.
    private double[][] Paths(Vector<T> history, int steps)
    {
        double[][] paths = _core.SamplePaths(History(history), steps, Sampler());
        foreach (double[] path in paths)
        {
            for (int h = 0; h < path.Length; h++) path[h] += TrendOffsetAt(EndOf(history.Length) + h);
        }

        return paths;
    }

    // The median path after a history that is already in the model's own terms, in the same terms.
    private double[] MedianSteps(double[] detrended, int steps)
    {
        double[][] paths = _core.SamplePaths(detrended, steps, Sampler());
        var medians = new double[steps];
        for (int h = 0; h < steps; h++)
        {
            int step = h;
            medians[h] = ChronosT5<T>.Median(paths.Select(p => p[step]));
        }

        return medians;
    }

    // Each forecast draws from a sampler seeded by Options.Seed, so the same call returns the same forecast.
    private Random Sampler() => RandomHelper.CreateSeededRandom(SeedOr(7));

    /// <summary>
    /// The NumSamples sample paths of the <paramref name="steps"/> values after <paramref name="history"/> (the
    /// official pipeline's <c>predict</c>), one row per sample.
    /// </summary>
    public Matrix<T> SampleForecasts(Vector<T> history, int steps)
    {
        var paths = Paths(history, steps);
        var raw = new double[paths.Length * steps];
        for (int s = 0; s < paths.Length; s++)
            Array.Copy(paths[s], 0, raw, s * steps, steps);
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(raw), new[] { paths.Length, steps }).ToMatrix();
    }

    /// <summary>The point forecast of the <paramref name="steps"/> values after <paramref name="history"/>: the median
    /// of the sample paths at each step.</summary>
    public override Vector<T> Forecast(Vector<T> history, int steps)
    {
        var paths = Paths(history, steps);
        var forecast = new double[steps];
        for (int h = 0; h < steps; h++)
        {
            int step = h;
            forecast[h] = ChronosT5<T>.Median(paths.Select(p => p[step]));
        }

        return Rounded(forecast);
    }

    /// <summary>
    /// The given quantiles of the sample paths at each of the <paramref name="steps"/> forecast steps (torch.quantile's
    /// linear interpolation, as the official <c>predict_quantiles</c>).
    /// </summary>
    public Dictionary<double, Vector<T>> ForecastWithQuantiles(Vector<T> history, double[] quantiles, int steps)
    {
        if (quantiles is null || quantiles.Length == 0) throw new ArgumentException("Give at least one quantile.", nameof(quantiles));
        if (quantiles.Any(q => !(q >= 0 && q <= 1))) throw new ArgumentException("Quantiles must be in [0, 1].", nameof(quantiles));
        var paths = Paths(history, steps);
        var result = new Dictionary<double, Vector<T>>();
        foreach (double q in quantiles)
        {
            var raw = new double[steps];
            for (int h = 0; h < steps; h++) raw[h] = ChronosT5<T>.Quantile(paths.Select(p => p[h]), q);
            result[q] = new Vector<T>(ConversionsHelper.FromDoubles<T>(raw));
        }
        return result;
    }

    /// <summary>
    /// Predicts the series. A one-column time index is answered with forecasts: with as many rows as the training
    /// series, the one-step forecast of each observation from the observations before it (up to ContextLength);
    /// otherwise the forecasts of the steps after the training series. Any other input is a matrix of contexts, each
    /// row forecast one step.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (TryForecastTimeIndexInDouble(input, _trainingSeries, _core.Settings.ContextLength, window => MedianSteps(window, 1)[0], out var forecasts,
                MedianSteps, extendShortHistory: false))
            return forecasts;
        return TimeSeriesEngineOps<T>.PredictRows(input, PredictSingle);
    }

    /// <summary>The one-step point forecast after the context <paramref name="input"/>.</summary>
    public override T PredictSingle(Vector<T> input)
    {
        // A window on its own ends where training ended (or where it ends itself, when it is longer).
        if (input is null) throw new ArgumentNullException(nameof(input));
        int end = Math.Max(_trainingSeries.Length, input.Length);
        return WithTrend(MedianSteps(WithoutTrend(input, end), 1), end)[0];
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = "Chronos-T5",
            Description = "Chronos-T5: a T5 language model over mean-scaled, uniformly binned time series tokens",
            Complexity = ParameterCount,
            FeatureCount = 1,
            AdditionalInfo = new Dictionary<string, object>
            {
                { "ContextLength", _core.Settings.ContextLength },
                { "PredictionLength", _core.Settings.PredictionLength },
                { "NumTokens", _core.Settings.NumTokens },
                { "ModelDim", _core.Settings.ModelDim },
                { "NumLayers", _core.Settings.NumLayers },
                { "NumSamples", _core.Settings.NumSamples }
            }
        };
    }

    /// <inheritdoc/>
    protected override IFullModel<T, Matrix<T>, Vector<T>> CreateInstance()
        => new ChronosFoundationModel<T>(new ChronosOptions<T>(_options));

    /// <inheritdoc />
    /// <remarks>The network's parameters are saved by the base through the registered layers; this adds the
    /// training series.</remarks>
    protected override void SerializeCore(BinaryWriter writer)
    {
        writer.Write(_trainingSeries.Length);
        foreach (double v in ConversionsHelper.ToDoubles<T>(_trainingSeries.AsSpan())) writer.Write(v);
    }

    /// <inheritdoc />
    protected override void DeserializeCore(BinaryReader reader)
    {
        int length = reader.ReadInt32();
        var raw = new double[length];
        for (int i = 0; i < length; i++) raw[i] = reader.ReadDouble();
        _trainingSeries = new Vector<T>(ConversionsHelper.FromDoubles<T>(raw));
    }
}

/// <summary>
/// Options for <see cref="ChronosFoundationModel{T}"/>: the time-series settings, the dropout rate and the
/// <see cref="T5"/> settings, whose defaults are Chronos-T5 (Small) and the paper's training recipe (Ansari et al. 2024,
/// section 5.2).
/// </summary>
public class ChronosOptions<T> : TimeSeriesRegressionOptions<T>
{
    private ChronosT5Settings _t5 = new();

    /// <summary>The network's sizes and its tokenizer, decoding and training settings.</summary>
    /// <value>A non-null configuration with the Chronos-T5 Small defaults.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use these settings to choose how much history to read, how many steps
    /// to predict, and how large a network to train. Each model copies these settings when constructed.
    /// Later edits apply only to models you build after those edits.</para>
    /// </remarks>
    /// <exception cref="ArgumentNullException">Thrown when set to null.</exception>
    public ChronosT5Settings T5
    {
        get => _t5;
        set => _t5 = value ?? throw new ArgumentNullException(nameof(value));
    }

    /// <summary>T5's dropout rate (the released configurations' 0.1).</summary>
    public double DropoutRate { get; set; } = 0.1;

    /// <summary>Initializes the options with the defaults.</summary>
    public ChronosOptions() { }

    /// <summary>Copies <paramref name="other"/>, its <see cref="T5"/> settings included.</summary>
    public ChronosOptions(ChronosOptions<T> other)
        : base(other)
    {
        _t5 = new ChronosT5Settings(other.T5);
        DropoutRate = other.DropoutRate;
    }

    /// <summary>The options of a released checkpoint, read from its <c>config.json</c>; the training settings keep
    /// their defaults.</summary>
    public static ChronosOptions<T> FromPretrainedConfig(string configJsonPath)
    {
        var (settings, dropoutRate) = ChronosT5<T>.ReadConfiguration(File.ReadAllText(configJsonPath));
        return new ChronosOptions<T> { T5 = settings, DropoutRate = dropoutRate };
    }
}
