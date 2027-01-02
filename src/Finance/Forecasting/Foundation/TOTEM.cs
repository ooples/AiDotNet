using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Validation;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.LearningRateSchedulers;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// TOTEM — TOkenized Time Series EMbeddings via VQ-VAE.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TOTEM learns discrete tokenized representations for time series via VQ-VAE,
/// enabling the use of discrete token-based methods (like LLMs) on continuous time series data.
/// It uses an encoder-decoder architecture with vector quantization bottleneck.
/// </para>
/// <para><b>For Beginners:</b> TOTEM converts continuous time series data into discrete tokens
/// (like words in a vocabulary), making it possible to use language model techniques on
/// numerical data. Think of it as creating a "dictionary" of common time series patterns:
/// each chunk of data gets matched to its closest dictionary entry, creating a compact
/// representation that language-style models can process.</para>
/// <para>
/// <b>Reference:</b> Talukder et al., "TOTEM: TOkenized Time Series EMbeddings for General Time Series Analysis", 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TOTEM model for tokenized time series embeddings via VQ-VAE
/// // Converts continuous time series to discrete tokens for language-model-style processing
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with VQ-VAE encoder-decoder and vector quantization
/// var model = new TOTEM&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TOTEM&lt;double&gt;(architecture, "totem.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("TOTEM: TOkenized Time Series EMbeddings for General Time Series Analysis", "https://arxiv.org/abs/2402.16412", Year = 2024, Authors = "Sabera Talukder, Yisong Yue, Georgia Gkioxari")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-4,
                Schedule = LearningRateSchedulerType.OneCycle,
                Source = "Talukder et al. 2024, Sec. 4: training uses Adam with a base learning rate of "
                        + "0.0001 and a one-cycle learning rate scheduler. The 0.001 elsewhere in the "
                        + "paper trains the VQVAE tokenizer rather than this model.")]
public partial class TOTEM<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    // The tokenizer: a convolutional VQ-VAE whose encoder shortens the series four times.
    private const int Compression = 4;
    private readonly List<ILayer<T>> _encoderLayers = [];
    private readonly List<ILayer<T>> _decoderLayers = [];

    // The forecaster: the projection of the tokens, their positions and the transformer, and a head that reads all tokens.
    private readonly List<ILayer<T>> _transformerLayers = [];
    private ILayer<T>? _forecastHead;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TOTEMOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _hiddenDimension;
    private int _numLayers;
    private int _codebookSize;
    private int _codebookDimension;
    private int _numCodebooks;

    // VQ codebook: [numCodebooks x codebookSize x codebookDimension]
    [AiDotNet.Attributes.TrainableParameter]
    private Tensor<T>? _codebooks;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => 1;
    /// <inheritdoc/>
    public override int PatchSize => 1;
    /// <inheritdoc/>
    public override int Stride => 1;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TOTEM model using a pretrained ONNX model.
    /// </summary>
    public TOTEM(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TOTEMOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new HuberLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TOTEMOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        CopyOptionsToFields(options);
        _optimizer = optimizer ?? CreateForecastingOptimizer(options);
        SetBaseTrainOptimizer(_optimizer);
        _lossFunction = lossFunction ?? new HuberLoss<T>();

    }

    /// <summary>
    /// Creates a TOTEM model in native mode for training or fine-tuning.
    /// </summary>
    public TOTEM(
        NeuralNetworkArchitecture<T> architecture,
        TOTEMOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new HuberLoss<T>(), 1.0)
    {
        options ??= new TOTEMOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        CopyOptionsToFields(options);
        _optimizer = optimizer ?? CreateForecastingOptimizer(options);
        SetBaseTrainOptimizer(_optimizer);
        _lossFunction = lossFunction ?? new HuberLoss<T>();

        InitializeLayers();
    }

    private void CopyOptionsToFields(TOTEMOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.NumLayers, nameof(options.NumLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.CodebookSize, nameof(options.CodebookSize));
        Guard.Positive(options.CodebookDimension, nameof(options.CodebookDimension));
        Guard.Positive(options.NumCodebooks, nameof(options.NumCodebooks));
        Guard.Positive(options.TotalTrainingSteps, nameof(options.TotalTrainingSteps));
        if (double.IsNaN(options.LearningRate) || double.IsInfinity(options.LearningRate) || options.LearningRate <= 0.0)
            throw new ArgumentOutOfRangeException(nameof(options.LearningRate), "Learning rate must be finite and positive.");
        if (double.IsNaN(options.DropoutRate) || double.IsInfinity(options.DropoutRate) ||
            options.DropoutRate < 0.0 || options.DropoutRate >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(options.DropoutRate), "Dropout rate must be finite and in [0, 1).");
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _codebookSize = options.CodebookSize;
        _codebookDimension = options.CodebookDimension;
        _numCodebooks = options.NumCodebooks;
        InitializeCodebooks();
    }
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateForecastingOptimizer(
        TOTEMOptions<T> options)
    {
        return PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = options.LearningRate,
                    Beta1 = 0.9,
                    Beta2 = 0.999,
                    Epsilon = 1e-8,
                    UseAdaptiveLearningRate = false,
                    UseAdaptiveBetas = false,
                    UseAMSGrad = false,
                    EnableGradientClipping = false,
                    LearningRateScheduler = new OneCycleLRScheduler(
                        maxLearningRate: options.LearningRate,
                        totalSteps: options.TotalTrainingSteps),
                    SchedulerStepMode = SchedulerStepMode.StepPerBatch,
                }));
    }

    /// <summary>
    /// Initializes the VQ codebook embeddings with random values from N(0, 1/dim).
    /// </summary>
    private void InitializeCodebooks()
    {
        _codebooks = new Tensor<T>(new[] { _numCodebooks, _codebookSize, _codebookDimension });
        // Honour the deterministic init scope the layers use. The codebook is a raw tensor rather than
        // a layer, so it bypassed that scope entirely and always drew from CreateSecureRandom: the
        // codebook differed on every construction even when the caller had pinned an init seed. Most
        // draws train fine — TOTEM passes on its own — but some send the parameter L2 to NaN on the
        // very first step, which made it fail only when it shared a worker with other classes.
        // Falls back to the secure generator in production, where no scope is active.
        // options.Seed comes first: the scope alone left two models built with the same Seed with different
        // codebooks whenever no scope was armed (#3004).
        int? initSeed = _options.Seed.HasValue
            ? unchecked(_options.Seed.Value * 31 + 7919)
            : AiDotNet.NeuralNetworks.Layers.LayerInitializationSeedScope.NextSeedOrNull() ?? UsedSeed;
        var rand = initSeed.HasValue
            ? RandomHelper.CreateSeededRandom(initSeed.Value)
            : RandomHelper.CreateSecureRandom();
        SeededNoiseTensors.WriteStandardNormal(_codebooks.AsWritableSpan(), rand, 1.0 / Math.Sqrt(_codebookDimension));
    }
    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTOTEMLayers(Architecture, _options, TokenCount));
            ExtractLayerReferences();
        }
    }

    private void ExtractLayerReferences()
    {
        _encoderLayers.Clear();
        _decoderLayers.Clear();
        _transformerLayers.Clear();
        _forecastHead = null;
        // Layers of the architecture's own are bound by role too when they are this layout (LayerHelper's public
        // factory emits it); any other layers run as a chain.
        if (Architecture.Layers is { Count: > 0 } && !IsNativeLayout(Layers)) return;

        _encoderLayers.AddRange(Layers.Take(EncoderLayerCount));
        _decoderLayers.AddRange(Layers.Skip(EncoderLayerCount).Take(DecoderLayerCount));
        _transformerLayers.AddRange(Layers.Skip(EncoderLayerCount + DecoderLayerCount)
            .Take(Layers.Count - EncoderLayerCount - DecoderLayerCount - 1));
        _forecastHead = Layers[Layers.Count - 1];
    }

    // The order of CreateDefaultTOTEMLayers: 3 convolutions, 2 residual blocks of 2 and the projection; 1 convolution,
    // 2 residual blocks and 2 transposed convolutions; the forecaster; the head.
    private const int EncoderLayerCount = 8, DecoderLayerCount = 7;

    /// <summary>Whether <paramref name="layers"/> are laid out as <c>LayerHelper.CreateDefaultTOTEMLayers</c> makes them.</summary>
    private static bool IsNativeLayout(IReadOnlyList<ILayer<T>> layers)
    {
        int forecaster = EncoderLayerCount + DecoderLayerCount;
        // The projection, the positional encoding and the head at least.
        if (layers.Count < forecaster + 3) return false;
        for (int i = 0; i < forecaster - 2; i++)
            if (layers[i] is not Conv1DLayer<T>) return false;
        if (layers[forecaster - 2] is not Conv1DTransposeLayer<T> || layers[forecaster - 1] is not Conv1DTransposeLayer<T>)
            return false;
        if (layers[forecaster] is not DenseLayer<T> || layers[forecaster + 1] is not PositionalEncodingLayer<T>)
            return false;
        for (int i = forecaster + 2; i < layers.Count - 1; i++)
            if (layers[i] is not TransformerEncoderLayer<T> and not DropoutLayer<T>) return false;
        return layers[layers.Count - 1] is DenseLayer<T>;
    }

    // The native forward tokenizes, runs the forecaster on the tokens and flattens them for the head, so the layers are
    // not a chain; activations are recorded from a real forecast. Layers run as a chain only when they are not bound.
    private protected override bool ForwardIsLayerChain => _forecastHead is null;

    // The tokens of one window, whose length is rounded up to a multiple of the compression.
    private int TokenCount => (_contextLength + Compression - 1) / Compression;

    /// <inheritdoc/>
    private protected override void ValidateCheckpointBeforeRestore(Stream source)
    {
        base.ValidateCheckpointBeforeRestore(source);
        var (architectureLayers, layers) = ReadSavedLayers(source);
        if (architectureLayers <= 0 && layers.Count > 0 && layers[0].TypeName == typeof(DenseLayer<>).Name)
            throw new InvalidDataException(
                "This TOTEM was saved by an earlier version of AiDotNet, whose tokenizer was never trained and whose forecast "
                + "did not depend on the order of the values. Its weights can't be used; train the model again.");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// The default layers have their sizes from the start and do not form a chain, so there is nothing to resolve from the
    /// architecture's input.
    /// </summary>
    protected override int[]? TryGetArchitectureInputShape()
        => _encoderLayers.Count > 0 ? null : base.TryGetArchitectureInputShape();

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
        => _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);

    /// <inheritdoc/>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => ForecastRows(input);

    /// <summary>
    /// The forecast loss plus the tokenizer's own loss, in one step.
    /// </summary>
    /// <remarks>
    /// Talukder et al. 2024 train the tokenizer first, at a learning rate of 0.001, and freeze it. <c>Train</c> has no such
    /// stage, so both parts learn together with the model's optimizer. As in the paper, the forecast loss never reaches the
    /// tokenizer: the forecaster reads the tokens without a gradient.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode || _forecastHead is null) return null;
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { input, target }, data =>
            {
                var forecast = ForecastRows(data[0]);
                var loss = LossFunction.ComputeTapeLoss(forecast, Engine.Reshape(data[1], forecast._shape));
                return Engine.TensorAdd(Engine.Reshape(loss, new[] { 1 }), TokenizerLoss(data[0]));
            })
            {
                Optimizer = _optimizer,
            },
        };
    }

    // Both losses are means over the rows, so micro-batches add up to the whole batch.
    private protected override bool AccumulatesDeclaredObjective => _useNativeMode && _forecastHead is not null;

    /// <summary>
    /// The VQ-VAE loss of van den Oord et al. 2017: the reconstruction, the codebook moving to the encoder's vectors, and
    /// 0.25 times the encoder committing to the codebook.
    /// </summary>
    private Tensor<T> TokenizerLoss(Tensor<T> input)
    {
        var series = NormalizedRows(input, out _, out _);
        var encoded = Encode(series);
        var codes = NearestCodes(encoded);
        var decoded = Decode(StraightThrough(encoded, codes));
        var commitment = SquaredError(encoded, Engine.StopGradient(codes));
        return Engine.TensorAdd(
            Engine.TensorAdd(SquaredError(decoded, series), SquaredError(codes, Engine.StopGradient(encoded))),
            Engine.TensorMultiplyScalar(commitment, NumOps.FromDouble(0.25)));
    }

    private Tensor<T> SquaredError(Tensor<T> a, Tensor<T> b)
    {
        var difference = Engine.TensorSubtract(a, b);
        var squares = Engine.Reshape(Engine.TensorMultiply(difference, difference), new[] { 1, a.Length });
        return Engine.ReduceMean(squares, new[] { 1 }, keepDims: false);
    }

    /// <inheritdoc/>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(
        IReadOnlyList<Tensor<T>> parameters)
    {
        // Every part trains; the losses decide which part each of them reaches.
        return parameters;
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TOTEM" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "CodebookSize", _codebookSize },
                { "NumCodebooks", _numCodebooks },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", ParameterCount }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not null && quantiles.Length > 0)
            throw new NotSupportedException("TOTEM does not support quantile forecasting. Pass null for point forecasts.");

        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        var predictions = new List<Tensor<T>>();
        var currentInput = input;
        int stepsRemaining = steps;

        while (stepsRemaining > 0)
        {
            var prediction = Forecast(currentInput, null);
            predictions.Add(prediction);
            int stepsUsed = Math.Min(_forecastHorizon, stepsRemaining);
            stepsRemaining -= stepsUsed;

            if (stepsRemaining > 0)
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);
        return metrics;
    }

    /// <inheritdoc/>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        => NormalizeInstanceReversibly(input, DefaultRevInEpsilon, out _, out _);

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["CodebookSize"] = NumOps.FromDouble(_codebookSize),
            ["NumCodebooks"] = NumOps.FromDouble(_numCodebooks),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    // One series gives [horizon], a batch [batch, horizon].
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var forecast = ForecastRows(input);
        return forecast.Shape[0] == 1 ? Engine.Reshape(forecast, new[] { forecast.Length }) : forecast;
    }

    /// <summary>The forecast [rows, horizon] of every window, each on its own level and scale.</summary>
    private Tensor<T> ForecastRows(Tensor<T> input)
    {
        MarkTrainingForwardOutsideOwnStep();
        EnsureLayerRandomSeedsWired();
        var series = NormalizedRows(input, out var mean, out var std);
        int rows = series.Shape[0];
        Tensor<T> hidden;
        if (_forecastHead is not { } head)
        {
            // Layers of the architecture's own run one after the other over [rows, steps, 1].
            hidden = Engine.Reshape(series, new[] { rows, series.Shape[1], 1 });
            foreach (var layer in Layers) hidden = layer.Forward(hidden);
            return DenormalizeInstance(Engine.Reshape(hidden, new[] { rows, hidden.Length / rows }), mean, std);
        }

        // The tokenizer is a fixed input of the forecaster.
        hidden = Engine.StopGradient(NearestCodes(Encode(series)));
        foreach (var layer in _transformerLayers) hidden = layer.Forward(hidden);

        // The head reads the tokens in their order; an average over them would forget it.
        return DenormalizeInstance(head.Forward(Engine.Reshape(hidden, new[] { rows, hidden.Length / rows })), mean, std);
    }

    /// <summary>The windows as [rows, steps], normalized per row and as long as the tokenizer needs.</summary>
    private Tensor<T> NormalizedRows(Tensor<T> input, out Tensor<T> mean, out Tensor<T> std)
    {
        // [steps] and [steps, 1] are one series; [rows, steps] and [rows, steps, 1] are a batch.
        int rows = input.Rank <= 1 || (input.Rank == 2 && input.Shape[1] == 1) ? 1 : input.Shape[0];
        int steps = input.Length / rows;
        var series = NormalizeInstanceReversibly(Engine.Reshape(input, new[] { rows, steps }), out mean, out std);

        // Only the newest values count; a shorter window continues its first value into the past.
        int wanted = TokenCount * Compression;
        if (steps > wanted) return Engine.TensorNarrow(series, 1, steps - wanted, wanted);
        if (steps == wanted) return series;
        var first = Engine.TensorBroadcastTo(Engine.TensorNarrow(series, 1, 0, 1), new[] { rows, wanted - steps });
        return Engine.TensorConcatenate(new[] { first, series }, 1);
    }

    // [rows, steps] to [rows, tokens, codebooks * width].
    private Tensor<T> Encode(Tensor<T> series)
    {
        var x = Engine.Reshape(series, new[] { series.Shape[0], 1, series.Shape[1] });
        for (int i = 0; i < 3; i++) x = _encoderLayers[i].Forward(x);
        x = _encoderLayers[7].Forward(Residual(x, _encoderLayers, 3));
        return Engine.TensorPermute(x, new[] { 0, 2, 1 });
    }

    // [rows, tokens, codebooks * width] back to [rows, steps].
    private Tensor<T> Decode(Tensor<T> codes)
    {
        var x = _decoderLayers[0].Forward(Engine.TensorPermute(codes, new[] { 0, 2, 1 }));
        x = _decoderLayers[6].Forward(_decoderLayers[5].Forward(Residual(x, _decoderLayers, 1)));
        return Engine.Reshape(x, new[] { x.Shape[0], x.Shape[2] });
    }

    // Two blocks x + conv(relu(conv(relu(x)))) and a last relu; the first convolution of a block ends with its relu.
    private Tensor<T> Residual(Tensor<T> x, List<ILayer<T>> layers, int first)
    {
        for (int block = 0; block < 2; block++)
            x = Engine.TensorAdd(x, layers[first + 2 * block + 1].Forward(layers[first + 2 * block].Forward(Engine.ReLU(x))));
        return Engine.ReLU(x);
    }

    // The value of the codes, with the gradient handed to the encoder as if they were its own vectors.
    private Tensor<T> StraightThrough(Tensor<T> encoded, Tensor<T> codes)
        => Engine.TensorAdd(encoded, Engine.StopGradient(Engine.TensorSubtract(codes, encoded)));

    /// <summary>
    /// Replaces every token's vector by the nearest entry of each codebook. The result has a gradient to the entries only.
    /// </summary>
    private Tensor<T> NearestCodes(Tensor<T> encoded)
    {
        if (_codebooks is null) InitializeCodebooks();
        var codebooks = _codebooks ?? throw new InvalidOperationException("The codebooks are missing.");
        int positions = encoded.Length / (_numCodebooks * _codebookDimension);
        var head = Engine.Reshape(encoded, new[] { positions, _numCodebooks, 1, _codebookDimension });
        var diff = Engine.TensorSubtract(head, Engine.Reshape(codebooks, new[] { 1, _numCodebooks, _codebookSize, _codebookDimension }));
        var distances = Engine.ReduceSum(Engine.TensorMultiply(diff, diff), new[] { 3 }, keepDims: false);

        // Nearest entry as a one-hot over the codebookSize axis (the first of equal distances, as an argmin picks), so
        // the selection is engine ops a compiled training step traces instead of indices it would have to read.
        var closeness = Engine.TensorNegate(distances);
        var nearest = Engine.ReduceMax(closeness, new[] { 2 }, keepDims: true, out _);
        var hits = Engine.TensorEquals(closeness, Engine.TensorBroadcastTo(nearest, distances._shape));
        var oneHot = Engine.StopGradient(Engine.TensorMultiply(hits, Engine.TensorEquals(Engine.TensorCumSum(hits, 2), NumOps.One)));

        // [codebooks, positions, entries] x [codebooks, entries, width], back to the tokens' own order.
        var codes = Engine.TensorPermute(
            Engine.TensorBatchMatMul(Engine.TensorPermute(oneHot, new[] { 1, 0, 2 }), codebooks), new[] { 1, 0, 2 });
        return Engine.Reshape(codes, encoded._shape);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        int features = input.Rank > 2 ? input.Shape[2] : 1;

        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));

        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData, new[] { batchSize, seqLen, features });

        string inputName = OnnxSession.InputMetadata.Keys.FirstOrDefault() ?? "input";
        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var output = new Tensor<T>(outputShape);

        int totalElements = 1;
        foreach (var dim in outputShape) totalElements *= dim;

        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, Math.Min(totalElements, output.Length)), output.Data.Span.Slice(0, Math.Min(totalElements, output.Length)));

        return output;
    }

    #endregion
}
