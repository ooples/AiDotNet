using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// TimesNet (Temporal 2D-Variation Modeling) neural network for time series analysis.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// TimesNet transforms 1D time series into 2D tensors based on automatically discovered
/// periods, then applies 2D convolutions to capture both intra-period and inter-period
/// variations. This approach is particularly effective for time series with multiple
/// periodic patterns.
/// </para>
/// <para>
/// <b>For Beginners:</b> TimesNet thinks about time series data like a calendar:
/// - Instead of just seeing days in a row (1D), it arranges them into weeks and months (2D)
/// - This makes it easy to see patterns like "every Monday sales drop" or "end of month peaks"
/// - It automatically discovers what time scales matter most (daily, weekly, quarterly, etc.)
///
/// Key innovations:
/// - <b>Period Discovery:</b> Uses FFT to automatically find dominant periods
/// - <b>2D Transformation:</b> Reshapes 1D time series into 2D based on periods
/// - <b>Inception Module:</b> Multi-scale convolutions capture patterns at different granularities
/// </para>
/// <para>
/// <b>Reference:</b> Wu et al., "TimesNet: Temporal 2D-Variation Modeling for General
/// Time Series Analysis", ICLR 2023. https://arxiv.org/abs/2210.02186
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TimesNet for time series analysis with 2D temporal variation modeling
/// // Transforms 1D series into 2D based on discovered periods, then applies 2D convolutions
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputSize: 7, outputSize: 7); // 7 series in, the same 7 series forecast 24 steps ahead
///
/// // Training mode with FFT-based period discovery and inception convolutions
/// var model = new TimesNet&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimesNet&lt;double&gt;(architecture, "timesnet_electricity.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TimesNet: Temporal 2D-Variation Modeling for General Time Series Analysis", "https://arxiv.org/abs/2210.02186", Year = 2023, Authors = "Haixu Wu, Tengge Hu, Yong Liu, Hang Zhou, Jianmin Wang, Mingsheng Long")]
[PaperOptimizer(OptimizerKind.Adam, Beta1 = 0.9, Beta2 = 0.999, ReferenceBatchSize = 32, LearningRate = 1e-4,
                Schedule = LearningRateSchedulerType.Exponential, DecayRate = 0.5,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Provenance = RecipeProvenance.Stated,
                Source = "Wu et al. 2023, Table 7, long-term forecasting: Adam with (0.9, 0.999), rate 1e-4, batch size 32, 10 epochs. The official run.py halves the rate after every epoch (lradj type1).")]
public partial class TimesNet<T> : ForecastingModelBase<T>
{
    private const double RevINEpsilon = 1e-5;

    private readonly bool _useNativeMode;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TimesNetOptions<T> _options;

    // True when the layers are the architecture's own.
    private bool _customLayers;

    private int _sequenceLength;
    private int _predictionHorizon;
    private int _numFeatures;

    [Scratch]
    private Tensor<T>? _instanceMean;

    [Scratch]
    private Tensor<T>? _instanceStd;

    #region IForecastingModel Properties

    // 1: computes as the published network. Files of 0.236.1 and before hold weights of another one.
    private protected override int NetworkVersion => 1;

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _predictionHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    /// <remarks>TimesNet reads single time steps, not patches.</remarks>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    /// <remarks>False: every variable enters every channel of the network.</remarks>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// The history <c>[batch, SequenceLength, variables]</c>, with the covariates after the variables when there are any.
    /// </summary>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => _options is { NumCovariates: > 0 }
            ? base.GetInputShapeConstraint() with { ExactAxisSizes = new[] { 0, SequenceLength, NumFeatures + _options.NumCovariates } }
            : base.GetInputShapeConstraint();

    #endregion

    #region Constructors

    /// <summary>Creates a TimesNet that forecasts with a pretrained ONNX model.</summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// The ONNX model gets the history as it is: the official network standardizes each window itself. Of an output longer than
    /// <see cref="PredictionHorizon"/> the last steps are the forecast.
    /// </para>
    /// <para><b>For Beginners:</b> Use this constructor to forecast with a model trained elsewhere, for example in PyTorch.</para>
    /// </remarks>
    public TimesNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimesNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), options?.GradientClipNorm ?? 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _options = Checked(options);
        Options = _options;
        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        _sequenceLength = _options.SequenceLength;
        _predictionHorizon = _options.PredictionHorizon;
        _numFeatures = _options.NumFeatures;

        InferenceSession? session = null;
        try
        {
            session = new InferenceSession(onnxModelPath);
            OnnxSession = session;
            _optimizer = optimizer ?? CreateForecastOptimizer(
                _options.LearningRate, _options.GradientClipNorm, _options.Epochs, _options.BatchSize);
            _lossFunction = lossFunction ?? _options.LossFunction ?? new MeanSquaredErrorLoss<T>();
            InitializeLayers();
        }
        catch
        {
            session?.Dispose();
            throw;
        }
    }

    /// <summary>Creates a TimesNet to train.</summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model; the defaults are the paper's.</param>
    /// <param name="optimizer">Optional optimizer. Unset: Adam at the options' rate, halved after every epoch.</param>
    /// <param name="lossFunction">Optional loss function. Unset: the options' loss, else the mean squared error.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train TimesNet on your own data. It finds the strongest periods of the
    /// series, such as a day or a week, and reads how the values change within a period and from one period to the next.
    /// </para>
    /// </remarks>
    public TimesNet(
        NeuralNetworkArchitecture<T> architecture,
        TimesNetOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), options?.GradientClipNorm ?? 0.0)
    {
        _options = Checked(options);
        Options = _options;
        _useNativeMode = true;
        _sequenceLength = _options.SequenceLength;
        _predictionHorizon = _options.PredictionHorizon;
        _numFeatures = _options.NumFeatures;
        _optimizer = optimizer ?? CreateForecastOptimizer(
            _options.LearningRate, _options.GradientClipNorm, _options.Epochs, _options.BatchSize);
        _lossFunction = lossFunction ?? _options.LossFunction ?? new MeanSquaredErrorLoss<T>();
        InitializeLayers();
    }

    private static TimesNetOptions<T> Checked(TimesNetOptions<T>? options)
    {
        options ??= new TimesNetOptions<T>();
        var errors = options.Validate();
        if (errors.Count > 0) throw new ArgumentException(string.Join(" ", errors), nameof(options));
        return options;
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Builds the network of the reference: the embedding, a linear map over time that adds the steps to forecast, the
    /// TimesBlocks with one normalization they share, and a linear map to the variables.
    /// </summary>
    /// <remarks>
    /// Layers from the architecture replace all of these. They run one after another on
    /// <c>[batch, SequenceLength, variables + covariates]</c> and must end with at least <see cref="PredictionHorizon"/> steps
    /// of <c>[batch, steps, variables]</c>, of which the last are the forecast.
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            _customLayers = true;
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (_useNativeMode)
        {
            int width = _options.EffectiveModelDimension, total = _sequenceLength + _predictionHorizon;
            var random = RandomHelper.CreateSeededRandom(InitializationSeed);
            Layers.Add(new TimesNetEmbeddingLayer<T>(_numFeatures, _options.NumCovariates, width));
            // Also at rate 0, so the first weights of a seed do not depend on the rate.
            Layers.Add(new DropoutLayer<T>(_options.Dropout));
            var extension = new DenseLayer<T>(total, activationFunction: null);
            Layers.Add(extension);
            for (int i = 0; i < _options.NumLayers; i++)
                Layers.Add(new TimesBlockLayer<T>(
                    width, _options.FeedForwardDimension ?? width, _options.TopK, (_options.ConvKernelSize + 1) / 2));
            Layers.Add(new LayerNormalizationLayer<T>(width, 1e-5));
            var projection = new DenseLayer<T>(_numFeatures, activationFunction: null);
            Layers.Add(projection);
            InitializeLikeTorchLinear(extension, _sequenceLength, total, random);
            InitializeLikeTorchLinear(projection, width, _numFeatures, random);
        }
    }

    /// <inheritdoc/>
    protected override int[]? TryGetArchitectureInputShape() => null;

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    /// <remarks>False with an ONNX model, which only forecasts.</remarks>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// The periods come from each batch's values and set the shapes of the convolutions, so one step cannot be compiled for
    /// the next batch.
    /// </summary>
    protected override bool SupportsFusedCompiledTraining => false;

    /// <summary>The output of every layer for this input. The shared normalization has one entry for each TimesBlock.</summary>
    /// <param name="input">The history, as for a forecast.</param>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        var activations = new Dictionary<string, Tensor<T>>();
        Forward(input, activations);
        return activations;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "TimesNet" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "ModelDimension", _options.EffectiveModelDimension },
                { "NumLayers", _options.NumLayers },
                { "TopK", _options.TopK },
                { "ConvKernelSize", _options.ConvKernelSize },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region Forecasting

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        return _useNativeMode ? Forward(historicalData, null) : LastSteps(ForecastOnnx(historicalData));
    }

    /// <summary>Standardizes each variable of each window over time, unless the options turn it off.</summary>
    /// <param name="input">The windows, <c>[batch, time, variables]</c>.</param>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) =>
        _options.UseInstanceNormalization ? ApplyRevIN(input, normalize: true) : input;

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["ModelDimension"] = NumOps.FromDouble(_options.EffectiveModelDimension),
            ["NumLayers"] = NumOps.FromDouble(_options.NumLayers),
            ["TopK"] = NumOps.FromDouble(_options.TopK),
            ["ConvKernelSize"] = NumOps.FromDouble(_options.ConvKernelSize)
        };
    }

    private Tensor<T> Forward(Tensor<T> input, Dictionary<string, Tensor<T>>? activations)
    {
        int covariates = _options.NumCovariates, columns = _numFeatures + covariates, last = input.Rank - 1;
        if (input.Rank == 2 && columns == 1 && input.Shape[1] == _sequenceLength)
        {
            // One series in each row.
            var rows = Forward(Engine.Reshape(input, new[] { input.Shape[0], _sequenceLength, 1 }), activations);
            return Engine.Reshape(rows, new[] { input.Shape[0], _predictionHorizon });
        }

        if (input.Rank is not (2 or 3) || input.Shape[last] != columns || input.Shape[last - 1] != _sequenceLength)
            throw new ArgumentException(
                $"TimesNet takes [batch, {_sequenceLength}, {columns}]: {_numFeatures} variables, then {covariates} covariates. " +
                $"It got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, _sequenceLength, columns }) : input;
        int batch = x.Shape[0];

        // Only the variables are standardized; the covariates enter as they are.
        var current = covariates > 0 ? Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, _sequenceLength, _numFeatures }) : x;
        if (_options.UseInstanceNormalization) current = ApplyRevIN(current, normalize: true);
        if (covariates > 0)
            current = Engine.TensorConcatenate(
                new[] { current, Engine.TensorSlice(x, new[] { 0, 0, _numFeatures }, new[] { batch, _sequenceLength, covariates }) }, 2);

        int recorded = 0;
        Tensor<T> Run(ILayer<T> layer, Tensor<T> value)
        {
            var output = layer.Forward(value);
            if (activations is not null) activations[$"Layer_{recorded++}_{layer.GetType().Name}"] = output.Clone();
            return output;
        }

        if (_customLayers)
        {
            foreach (var layer in Layers) current = Run(layer, current);
        }
        else
        {
            int blocks = Layers.Count - 5;
            ILayer<T> norm = Layers[3 + blocks];
            current = Run(Layers[1], Run(Layers[0], current));
            // The linear map works on time: SequenceLength steps in, SequenceLength + PredictionHorizon steps out.
            current = Engine.TensorPermute(Run(Layers[2], Engine.TensorPermute(current, new[] { 0, 2, 1 })), new[] { 0, 2, 1 });
            for (int i = 0; i < blocks; i++) current = Run(norm, Run(Layers[3 + i], current));
            current = Run(Layers[4 + blocks], current);
        }

        current = LastSteps(current);
        if (_options.UseInstanceNormalization) current = ApplyRevIN(current, normalize: false);
        return input.Rank == 2 ? Engine.Reshape(current, new[] { _predictionHorizon, _numFeatures }) : current;
    }

    private Tensor<T> LastSteps(Tensor<T> output)
    {
        if (output.Rank != 3 || output.Shape[1] < _predictionHorizon || output.Shape[2] != _numFeatures)
            throw new InvalidOperationException(
                $"TimesNet's layers must return [batch, at least {_predictionHorizon} steps, {_numFeatures}]; they returned " +
                $"[{string.Join(", ", output.Shape.ToArray())}].");
        int extra = output.Shape[1] - _predictionHorizon;
        return extra == 0
            ? output
            : Engine.TensorSlice(output, new[] { 0, extra, 0 }, new[] { output.Shape[0], _predictionHorizon, _numFeatures });
    }

    /// <summary>Standardizes the windows, or scales a forecast back with the statistics of the last standardized ones.</summary>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
        if (normalize)
        {
            // The statistics are constants for the way back, as in the reference (detach).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var normalized = NormalizePerInstanceFeatureOnTape(input, input.Shape[input.Rank - 1], RevINEpsilon, out var mean, out var std);
            _instanceMean = mean;
            _instanceStd = std;
            return normalized;
        }

        return _instanceMean is null || _instanceStd is null
            ? input
            : DenormalizePerInstanceFeature(input, _instanceMean, _instanceStd);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        var inputData = new float[input.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Length), inputData.AsSpan(0, input.Length));

        var onnxInput = new OnnxTensors.DenseTensor<float>(inputData, input._shape);
        var inputMeta = OnnxSession.InputMetadata;
        string inputName = inputMeta.Keys.First();

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor(inputName, onnxInput)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(outputShape, new Vector<T>(outputData));
    }

    #endregion

    /// <inheritdoc/>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxSession?.Dispose();
        }

        base.Dispose(disposing);
    }
}
