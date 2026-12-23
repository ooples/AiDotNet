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
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// FEDformer (Frequency Enhanced Decomposed Transformer) for long-term time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// FEDformer achieves linear complexity O(N) by performing attention in the frequency domain
/// using Fourier or Wavelet transforms. It also decomposes time series into trend and seasonal
/// components for better interpretability and forecasting accuracy.
/// </para>
/// <para>
/// <b>For Beginners:</b> FEDformer is like analyzing music by frequencies instead of individual
/// notes. Standard transformers look at every time step (expensive), but FEDformer converts to
/// frequency domain where patterns are simpler and operations are faster.
///
/// Key innovations:
/// - <b>Frequency Attention:</b> Uses Fourier/Wavelet transforms for O(N) complexity
/// - <b>Decomposition:</b> Separates trend (overall direction) from seasonal (repeating patterns)
/// - <b>Random Mode Selection:</b> Keeps only important frequencies for efficiency
/// </para>
/// <para>
/// <b>Reference:</b> Zhou et al., "FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting",
/// ICML 2022. https://arxiv.org/abs/2201.12740
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a FEDformer for long-term forecasting with frequency-domain attention
/// // Achieves O(N) complexity via Fourier/Wavelet transforms instead of O(N^2) attention
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with frequency-enhanced decomposed attention
/// var model = new FEDformer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new FEDformer&lt;double&gt;(architecture, "fedformer_etth2.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting", "https://arxiv.org/abs/2201.12740", Year = 2022, Authors = "Tian Zhou, Ziqing Ma, Qingsong Wen, Xue Wang, Liang Sun, Rong Jin")]
[PaperOptimizer(OptimizerKind.Adam, ReferenceBatchSize = 32, LearningRate = 1e-4,
                Schedule = LearningRateSchedulerType.Exponential, DecayRate = 0.5,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Provenance = RecipeProvenance.Stated,
                Source = "Zhou et al. 2022, App. on implementation: Adam, learning rate 1e-4, batch size 32, 10 epochs. The official run.py halves the rate after every epoch (lradj type1).")]
public partial class FEDformer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    // The paper's network (null when the architecture supplies its own layers).
    private FedformerNetwork<T>? _network;

    /// <summary>
    /// Instance normalization mean (for RevIN).
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceMean;

    /// <summary>
    /// Instance normalization standard deviation (for RevIN).
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceStd;

    #endregion

    #region Shared Fields

    /// <summary>
    /// The optimizer for training.
    /// </summary>
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;

    /// <summary>
    /// The loss function for training.
    /// </summary>
    private readonly ILossFunction<T> _lossFunction;
    private readonly FEDformerOptions<T> _options;

    /// <summary>
    /// The input sequence length.
    /// </summary>
    private int _sequenceLength;

    /// <summary>
    /// The prediction horizon.
    /// </summary>
    private int _predictionHorizon;

    /// <summary>
    /// The number of input features.
    /// </summary>
    private int _numFeatures;

    // True when the layers are the architecture's own.
    private bool _customLayers;

    #endregion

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
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> FEDformer doesn't use patches - it operates on the full sequence
    /// in the frequency domain. This property returns 0.
    /// </para>
    /// </remarks>
    public override int PatchSize => 0;

    /// <inheritdoc/>
    public override int Stride => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> FEDformer processes all channels together to capture cross-variable
    /// dependencies, so channels are not independent.
    /// </para>
    /// </remarks>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// The history <c>[batch, SequenceLength, variables]</c>, or with covariates the history and the steps to forecast,
    /// <c>[batch, SequenceLength + PredictionHorizon, variables + covariates]</c>.
    /// </remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => _options is { NumCovariates: > 0 }
            ? base.GetInputShapeConstraint() with
            {
                ExactAxisSizes = new[] { 0, SequenceLength + PredictionHorizon, NumFeatures + _options.NumCovariates },
            }
            : base.GetInputShapeConstraint();

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a FEDformer network using a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained FEDformer model
    /// in ONNX format. ONNX models can be trained in Python/PyTorch and used directly in C#.
    /// </para>
    /// </remarks>
    public FEDformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        FEDformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(),
               options?.GradientClipNorm ?? 0.0)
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
            _optimizer = optimizer ?? CreatePaperOptimizer();
            _lossFunction = lossFunction ?? _options.LossFunction ?? new MeanSquaredErrorLoss<T>();
            InitializeLayers();
        }
        catch
        {
            session?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates a FEDformer that can be trained.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration. Its own layers, when it has any, replace the
    /// paper's network: they receive the input as it is described at <see cref="GetInputShapeConstraint"/> and must return
    /// <c>[batch, steps, variables]</c> with at least <see cref="PredictionHorizon"/> steps, of which the last are used.</param>
    /// <param name="optimizer">The optimizer; null trains as the reference code does, with the values of the options.</param>
    /// <param name="lossFunction">The loss; null uses the options' loss, or the mean squared error.</param>
    /// <param name="options">The options; null uses the defaults of the reference code.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The two settings that matter most are the number of frequencies to keep
    /// (<see cref="FEDformerOptions{T}.NumModes"/>: more is more exact but slower) and the window sizes of the trend
    /// (<see cref="FEDformerOptions{T}.MovingAverageKernels"/>: larger is smoother).
    /// </para>
    /// </remarks>
    public FEDformer(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        FEDformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(),
               options?.GradientClipNorm ?? 0.0)
    {
        _options = Checked(options);
        Options = _options;
        _useNativeMode = true;
        _sequenceLength = _options.SequenceLength;
        _predictionHorizon = _options.PredictionHorizon;
        _numFeatures = _options.NumFeatures;
        _optimizer = optimizer ?? CreatePaperOptimizer();
        _lossFunction = lossFunction ?? _options.LossFunction ?? new MeanSquaredErrorLoss<T>();

        InitializeLayers();
    }

    private static FEDformerOptions<T> Checked(FEDformerOptions<T>? options)
    {
        options ??= new FEDformerOptions<T>();
        var errors = options.Validate();
        if (errors.Count > 0) throw new ArgumentException(string.Join(" ", errors), nameof(options));
        return options;
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for FEDformer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This sets up FEDformer's architecture:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Input Embedding:</b> Projects input features to model dimension</item>
    /// <item><b>Encoder Stack:</b> Processes input with frequency-enhanced attention and decomposition</item>
    /// <item><b>Decoder Stack:</b> Generates predictions using encoder output</item>
    /// <item><b>Output Projection:</b> Maps to final forecast values</item>
    /// </list>
    /// </para>
    /// <para>
    /// The decomposition block separates trend (moving average) from seasonal components
    /// at each layer, making the model more interpretable.
    /// </para>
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
            BuildPaperNetwork();
        }
    }


    /// <summary>
    /// Builds FEDformer as the official code does (Zhou et al. 2022; MAZiqing/FEDformer); see
    /// <see cref="FedformerNetwork{T}"/>. Its first weights come from the model's seed.
    /// </summary>
    private void BuildPaperNetwork()
    {
        var outer = LayerInitializationSeedScope.CaptureScope();
        try
        {
            LayerInitializationSeedScope.ResumeSequence(RandomHelper.CreateSeededRandom(InitializationSeed));
            _network = new FedformerNetwork<T>(_options.NetworkConfig(), _options.MovingAverageKernels);
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(outer);
        }

        Layers.Add(_network);
    }

    /// <summary>
    /// Loads a state dict of the official FEDformer (MAZiqing/FEDformer, either version) of this configuration.
    /// </summary>
    /// <param name="read">Returns the values of the named tensor, row-major, given its reference name and this model's
    /// shape for it. Complex weights are read as '&lt;name&gt;.real' and '&lt;name&gt;.imag'.</param>
    /// <returns>The names read. The calendar ('timeF') embeddings are read when the model has covariates; weights the
    /// reference creates but never uses have no counterpart.</returns>
    public IReadOnlyCollection<string> LoadReferenceWeights(Func<string, int[], double[]> read)
    {
        if (read is null) throw new ArgumentNullException(nameof(read));
        return LoadReferenceWeights(AiDotNet.ModelLoading.TorchTensorSource.From(read));
    }

    /// <summary>Loads the official FEDformer's state dict straight from <paramref name="source"/> into the weights.</summary>
    internal IReadOnlyCollection<string> LoadReferenceWeights(AiDotNet.ModelLoading.TorchTensorSource source)
    {
        var network = _network ?? throw new InvalidOperationException(
            "Only FEDformer's own network loads reference weights; this one was built from custom layers.");
        var names = new List<string>();
        foreach (var (name, tensor) in network.NamedTensors)
        {
            source.CopyTo(name, tensor.Shape.ToArray(), tensor);
            Engine.InvalidatePersistentTensor(tensor);
            names.Add(name);
        }
        return names;
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Makes a prediction using the input tensor.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, sequence_length, num_features]; see
    /// <see cref="FEDformerOptions{T}.NumCovariates"/> for its shape with covariates.</param>
    /// <returns>Output tensor of shape [batch_size, prediction_horizon, num_features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Give FEDformer your historical data and it returns predictions.
    /// The frequency-domain processing makes this fast even for long sequences.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Forecast(input);
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer() => CreateForecastOptimizer(
        _options.LearningRate, _options.GradientClipNorm, _options.Epochs, _options.BatchSize);

    /// <summary>
    /// Training-mode forward: calls <see cref="Forward"/> directly so
    /// the frequency-enhanced attention runs under its training-mode
    /// behavior (e.g. mode-selection dropout). Default path would hit
    /// <c>ForecastNative</c>, which switches to inference mode.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, GetModelMetadata performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "FEDformer" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "NumFeatures", _numFeatures },
                { "NumEncoderLayers", _options.NumEncoderLayers },
                { "NumDecoderLayers", _options.NumDecoderLayers },
                { "NumModes", _options.NumModes },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the FEDformer architecture be reused later.
    /// </para>
    /// </remarks>


    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the FEDformer architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, Forecast produces predictions from input data. This is the main inference step of the FEDformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> input, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        return _useNativeMode ? ForecastNative(input, quantiles) : ForecastOnnx(input);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (!_options.UseInstanceNormalization)
            return input;

        return ApplyRevIN(input, normalize: true);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the FEDformer architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["NumFeatures"] = NumOps.FromDouble(_numFeatures),
            ["NumModes"] = NumOps.FromDouble(_options.NumModes),
            ["ParameterCount"] = NumOps.FromDouble(GetParameterCount())
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the FEDformer network.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass in FEDformer involves:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>RevIN:</b> Normalize input to handle distribution shift</item>
    /// <item><b>Embedding:</b> Project to model dimension</item>
    /// <item><b>Encoder:</b> Process with frequency-enhanced attention + decomposition</item>
    /// <item><b>Decoder:</b> Generate predictions using encoder output</item>
    /// <item><b>Reverse RevIN:</b> Scale back to original range</item>
    /// </list>
    /// </para>
    /// <para>
    /// The decomposition blocks separate trend from seasonal components at each layer,
    /// making predictions more stable and interpretable.
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        int covariates = _options.NumCovariates, columns = _numFeatures + covariates, last = input.Rank - 1;
        int steps = _sequenceLength + (covariates > 0 ? _predictionHorizon : 0);
        if (input.Rank == 2 && columns == 1 && input.Shape[1] == _sequenceLength)
        {
            // One series in each row.
            var rows = Forward(Engine.Reshape(input, new[] { input.Shape[0], _sequenceLength, 1 }));
            return Engine.Reshape(rows, new[] { input.Shape[0], _predictionHorizon });
        }

        if (input.Rank is not (2 or 3) || input.Shape[last] != columns || input.Shape[last - 1] != steps)
            throw new ArgumentException(
                $"FEDformer takes [batch, {steps}, {columns}]: {_numFeatures} variables, then {covariates} covariates" +
                (covariates > 0 ? $", over {_sequenceLength} past steps and the {_predictionHorizon} steps to forecast" : "") +
                $". It got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var current = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, steps, columns }) : input;
        if (_options.UseInstanceNormalization) current = Standardize(current, covariates);
        if (_customLayers)
        {
            foreach (var layer in Layers) current = layer.Forward(current);
            current = LastSteps(current);
        }
        else
        {
            current = (_network ?? throw new InvalidOperationException("FEDformer's network is not built.")).Forward(current);
        }

        if (_options.UseInstanceNormalization) current = ApplyRevIN(current, normalize: false);
        return input.Rank == 2 ? Engine.Reshape(current, new[] { _predictionHorizon, _numFeatures }) : current;
    }

    // Only the history of the variables is standardized; the covariates enter as they are, and the variables' values in the
    // steps to forecast are not read.
    private Tensor<T> Standardize(Tensor<T> x, int covariates)
    {
        if (covariates == 0) return ApplyRevIN(x, normalize: true);
        int batch = x.Shape[0];
        var history = ApplyRevIN(
            Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, _sequenceLength, _numFeatures }), normalize: true);
        var padded = Engine.TensorConcatenate(
            new[] { history, new Tensor<T>(new[] { batch, _predictionHorizon, _numFeatures }) }, 1);
        return Engine.TensorConcatenate(
            new[] { padded, Engine.TensorSlice(x, new[] { 0, 0, _numFeatures }, new[] { batch, x.Shape[1], covariates }) }, 2);
    }

    // The architecture's own layers may return more steps than the horizon, such as a decoder's start token.
    private Tensor<T> LastSteps(Tensor<T> output)
    {
        if (output.Rank != 3 || output.Shape[1] < _predictionHorizon || output.Shape[2] != _numFeatures)
            throw new InvalidOperationException(
                $"FEDformer's layers must return [batch, at least {_predictionHorizon} steps, {_numFeatures}]; they returned " +
                $"[{string.Join(", ", output.Shape.ToArray())}].");
        int extra = output.Shape[1] - _predictionHorizon;
        return extra == 0
            ? output
            : Engine.TensorSlice(output, new[] { 0, extra, 0 }, new[] { output.Shape[0], _predictionHorizon, _numFeatures });
    }

    /// <summary>
    /// Forecasts using native layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ForecastNative produces predictions from input data. This is the main inference step of the FEDformer architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(input);
    }

    /// <summary>
    /// Forecasts using ONNX model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, ForecastOnnx produces predictions from input data. This is the main inference step of the FEDformer architecture.
    /// </para>
    /// </remarks>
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

    #region Helper Methods

    /// <summary>
    /// Standardizes each variable of each window over time (RevIN), or scales a forecast back with the statistics of the last
    /// standardized windows.
    /// </summary>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
        if (normalize)
        {
            // The statistics are constants for the way back, as in the RevIN reference (detach).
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

    /// <summary>Added to each variance before the square root (the RevIN reference's eps).</summary>
    private const double RevINEpsilon = 1e-5;

    #endregion

    #region IDisposable

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the FEDformer model, Dispose performs a supporting step in the workflow. It keeps the FEDformer architecture pipeline consistent.
    /// </para>
    /// </remarks>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxSession?.Dispose();
        }
        base.Dispose(disposing);
    }

    #endregion
}


