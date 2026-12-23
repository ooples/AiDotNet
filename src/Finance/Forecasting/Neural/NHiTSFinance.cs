using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// N-HiTS (Neural Hierarchical Interpolation for Time Series) model for financial forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// N-HiTS improves upon N-BEATS by incorporating hierarchical interpolation and multi-rate
/// signal sampling. It achieves better accuracy on long-horizon forecasting while being
/// more parameter-efficient through its stack-specific pooling approach.
/// </para>
/// <para>
/// <b>For Beginners:</b> N-HiTS works like having multiple "zoom levels" on your time series:
/// - One level looks at fine details (hourly patterns)
/// - Another looks at medium patterns (daily patterns)
/// - Another looks at the big picture (weekly/monthly trends)
///
/// Each level (stack) samples the data at different rates:
/// - High-frequency stack: Processes data at full resolution
/// - Medium-frequency stack: Downsamples by 4x (averages 4 points into 1)
/// - Low-frequency stack: Downsamples by 8x
///
/// This multi-scale approach helps N-HiTS:
/// - Be more efficient (fewer parameters than N-BEATS)
/// - Handle long horizons better
/// - Capture patterns at different time scales
/// </para>
/// <para>
/// <b>Reference:</b> Challu et al., "N-HiTS: Neural Hierarchical Interpolation for Time Series
/// Forecasting", AAAI 2023. https://arxiv.org/abs/2201.12886
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new NHiTSFinance&lt;double&gt;(architecture);
/// var onnxModel = new NHiTSFinance&lt;double&gt;(architecture, "nhits.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("N-HiTS: Neural Hierarchical Interpolation for Time Series Forecasting", "https://arxiv.org/abs/2201.12886", Year = 2023, Authors = "Cristian Challu, Kin G. Olivares, Boris N. Oreshkin, Federico Garza Ramirez, Max Mergenthaler Canseco, Artur Dubrawski")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 1e-3, ReferenceBatchSize = 256,
                Source = "Challu et al. 2023, Sec. 4: trained with the ADAM optimizer and MAE loss at a "
                        + "batch size of 256 and an initial learning rate of 1e-3, halved three times "
                        + "across the training procedure. No schedule is declared because the paper "
                        + "gives neither the interval nor the points at which the halving occurs.")]
public partial class NHiTSFinance<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private bool _useNativeMode;

    #endregion


    #region Native Mode Fields

    /// <summary>
    /// The layers of every block, by stack: its hidden layers, then the backcast and the knots layer.
    /// </summary>
    private readonly List<List<List<ILayer<T>>>> _stackBlocks = [];

    /// <summary>
    /// A layer applied to the summed forecast: only for custom layers that end with one more than the blocks need.
    /// </summary>
    private ILayer<T>? _outputProjection;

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
    private readonly NHiTSOptions<T> _options;

    /// <summary>
    /// The lookback window size.
    /// </summary>
    private int _lookbackWindow;

    /// <summary>
    /// The forecast horizon.
    /// </summary>
    private int _forecastHorizon;

    /// <summary>
    /// Number of stacks.
    /// </summary>
    private int _numStacks;

    /// <summary>
    /// Number of blocks per stack.
    /// </summary>
    private int _numBlocksPerStack;

    /// <summary>
    /// Size of hidden layers.
    /// </summary>
    private int _hiddenSize;

    /// <summary>
    /// Number of hidden layers per block.
    /// </summary>
    private int _numHiddenLayers;

    /// <summary>
    /// Pooling kernel sizes for each stack.
    /// </summary>
    private int[] _poolingKernelSizes;

    /// <summary>
    /// The forecast steps one knot of each stack covers, or null to use the pooling kernels.
    /// </summary>
    private int[]? _frequencyDownsampling;

    /// <summary>
    /// Pooling modes for each stack.
    /// </summary>
    private NHiTSPoolingMode[] _poolingModes;

    /// <summary>
    /// Interpolation modes for each stack.
    /// </summary>
    private NHiTSInterpolationMode[] _interpolationModes;

    /// <summary>
    /// Dropout rate for regularization.
    /// </summary>
    private double _dropout;

    #endregion

    #region IForecastingModel Properties

    // 1: computes as the published network. Files of 0.236.1 and before hold weights of another one.
    private protected override int NetworkVersion => 1;

    /// <inheritdoc/>
    public override int SequenceLength => _lookbackWindow;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => 1; // N-HiTS works on univariate series

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <summary>One series: <c>[batch, LookbackWindow]</c> or <c>[batch, LookbackWindow, 1]</c>.</summary>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => _lookbackWindow < 1
            ? base.GetInputShapeConstraint()
            : new ModelInputShapeConstraint(MinimumRank: 2, MinimumElementCount: 0, MaximumRank: 3,
                ExactAxisSizes: new[] { 0, _lookbackWindow, 1 });

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an N-HiTS network using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, NHiTSFinance sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public NHiTSFinance(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NHiTSOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new NHiTSOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer ?? CreateDefaultOptimizer(options);
        _lossFunction = lossFunction ?? options.LossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numStacks = options.NumStacks;
        _numBlocksPerStack = options.NumBlocksPerStack;
        _hiddenSize = options.HiddenLayerSize;
        _numHiddenLayers = options.NumHiddenLayers;
        _poolingKernelSizes = options.PoolingKernelSizes;
        _frequencyDownsampling = options.FrequencyDownsampling;
        _poolingModes = options.PoolingModes;
        _interpolationModes = options.InterpolationModes;
        _dropout = options.DropoutRate;
    }

    /// <summary>
    /// Creates an N-HiTS network in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new N-HiTS model.
    /// N-HiTS excels at:
    /// - Long-horizon forecasting (predicting many steps ahead)
    /// - Multi-scale pattern recognition
    /// - Parameter efficiency compared to N-BEATS
    /// </para>
    /// </remarks>
    public NHiTSFinance(
        NeuralNetworkArchitecture<T> architecture,
        NHiTSOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0)
    {
        options ??= new NHiTSOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateDefaultOptimizer(options);
        _lossFunction = lossFunction ?? options.LossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numStacks = options.NumStacks;
        _numBlocksPerStack = options.NumBlocksPerStack;
        _hiddenSize = options.HiddenLayerSize;
        _numHiddenLayers = options.NumHiddenLayers;
        _poolingKernelSizes = options.PoolingKernelSizes;
        _frequencyDownsampling = options.FrequencyDownsampling;
        _poolingModes = options.PoolingModes;
        _interpolationModes = options.InterpolationModes;
        _dropout = options.DropoutRate;

        InitializeLayers();
    }

    #endregion

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer(
        NHiTSOptions<T> options)
    {
        return PaperOptimizerFactory.VerifyHandBuilt(this,
            new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
                this,
                new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
                {
                    InitialLearningRate = options.LearningRate,
                    MaxIterations = options.Epochs,
                    BatchSize = options.BatchSize,
                    UseAdaptiveLearningRate = false,
                    UseAdaptiveBetas = false,
                    EnableGradientClipping = false,
                }));
    }

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for N-HiTS.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> N-HiTS builds on N-BEATS with key differences:
    /// - Each stack operates at a different time resolution
    /// - Pooling reduces input resolution before processing
    /// - Interpolation expands output back to target resolution
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultNHiTSLayers(
                _lookbackWindow, _forecastHorizon, _numStacks, _numBlocksPerStack, _hiddenSize, _numHiddenLayers, _dropout,
                _poolingKernelSizes, _frequencyDownsampling));

            ExtractLayerReferences();
            InitializeLikeReference();
        }
    }

    // The layers start as the reference's do: nn.Linear's default (its "lecun_normal" choice leaves that in place).
    private void InitializeLikeReference()
    {
        var random = RandomHelper.CreateSeededRandom(InitializationSeed);
        for (int stack = 0; stack < _stackBlocks.Count; stack++)
        {
            int kernel = _poolingKernelSizes[stack], stepsPerKnot = _frequencyDownsampling?[stack] ?? kernel;
            foreach (var block in _stackBlocks[stack])
            {
                int inputs = 1 + (_lookbackWindow - 1) / kernel;
                for (int i = 0; i < block.Count - 2; i++)
                {
                    if (block[i] is not DenseLayer<T>) continue;
                    InitializeLikeTorchLinear(block[i], inputs, _hiddenSize, random);
                    inputs = _hiddenSize;
                }

                InitializeLikeTorchLinear(block[block.Count - 2], inputs, _lookbackWindow, random);
                InitializeLikeTorchLinear(block[block.Count - 1], inputs, Math.Max(1, _forecastHorizon / stepsPerKnot), random);
            }
        }
    }

    // Hidden layers, each followed by dropout when there is any, then the backcast and the knots layer.
    private int LayersPerBlock => (_dropout > 0 ? 2 : 1) * _numHiddenLayers + 2;

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ExtractLayerReferences performs a supporting step in the workflow. It keeps the NHiTSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        int idx = 0;
        _stackBlocks.Clear();

        for (int stack = 0; stack < _numStacks; stack++)
        {
            var stackBlockList = new List<List<ILayer<T>>>();
            for (int block = 0; block < _numBlocksPerStack; block++)
            {
                stackBlockList.Add(Layers.Skip(idx).Take(LayersPerBlock).ToList());
                idx += LayersPerBlock;
            }
            _stackBlocks.Add(stackBlockList);
        }

        _outputProjection = idx < Layers.Count ? Layers[idx] : null;
    }

    /// <summary>Groups the restored layers by the restored sizes: the instance loaded into may have been built with others.</summary>
    private protected override void OnDeserialized()
    {
        base.OnDeserialized();
        if (Layers.Count > 0) ExtractLayerReferences();
    }

    /// <summary>
    /// Validates that custom layers meet N-HiTS architectural requirements.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ValidateCustomLayers checks inputs and configuration. This protects the NHiTSFinance architecture from mismatches and errors.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        int needed = _numStacks * _numBlocksPerStack * LayersPerBlock;
        if (layers.Count != needed && layers.Count != needed + 1)
        {
            throw new ArgumentException(
                $"N-HiTS with {_numStacks} stacks of {_numBlocksPerStack} blocks takes {needed} layers ({LayersPerBlock - 2} hidden" +
                $"{(_dropout > 0 ? " and dropout" : string.Empty)}, a backcast and a knots layer per block), and optionally one more " +
                $"applied to the forecast; got {layers.Count}.", nameof(layers));
        }
    }

    /// <summary>
    /// Validates the N-HiTS options.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ValidateOptions checks inputs and configuration. This protects the NHiTSFinance architecture from mismatches and errors.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(NHiTSOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.NumStacks < 1)
            errors.Add("NumStacks must be at least 1.");
        if (options.NumBlocksPerStack < 1)
            errors.Add("NumBlocksPerStack must be at least 1.");
        if (options.HiddenLayerSize < 1)
            errors.Add("HiddenLayerSize must be at least 1.");
        if (options.NumHiddenLayers < 1)
            errors.Add("NumHiddenLayers must be at least 1.");
        if (!(options.DropoutRate >= 0.0 && options.DropoutRate < 1.0))
            errors.Add("DropoutRate must lie in [0, 1).");
        if (options.PoolingKernelSizes is null || options.PoolingKernelSizes.Length < options.NumStacks
            || options.PoolingKernelSizes.Any(k => k < 1))
            errors.Add("PoolingKernelSizes must hold a size of at least 1 for each stack.");
        if (options.FrequencyDownsampling is { } downsampling && (downsampling.Length < options.NumStacks || downsampling.Any(k => k < 1)))
            errors.Add("FrequencyDownsampling must hold a number of at least 1 for each stack, or be null.");
        if (options.PoolingModes is null || options.PoolingModes.Length < options.NumStacks
            || options.PoolingModes.Any(m => !Enum.IsDefined(typeof(NHiTSPoolingMode), m)))
            errors.Add("PoolingModes must hold a defined mode for each stack.");
        if (options.InterpolationModes is null || options.InterpolationModes.Length < options.NumStacks
            || options.InterpolationModes.Any(m => !Enum.IsDefined(typeof(NHiTSInterpolationMode), m)))
            errors.Add("InterpolationModes must hold a defined mode for each stack.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, Predict produces predictions from input data. This is the main inference step of the NHiTSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        // N-HiTS (Challu et al. 2022 §3.2) is defined over rank-2 [B, T]
        // (univariate lookback window). When a caller hands us a single-sample
        // rank-1 [T], promote to [1, T] for the pooling tape (which slices on
        // axis 1), then squeeze the unit batch axis off the [1, H] forecast
        // back to rank-1 [H] so the per-sample inference contract holds.
        // Mirror the MobileNetV3 / Mask2Former rank-promotion pattern.
        bool promoted = input.Rank == 1;
        var processed = promoted ? PromoteToBatchedTensor(input) : input;
        var output = _useNativeMode ? InInferenceMode(() => ForecastNative(processed)) : ForecastOnnx(processed);
        if (promoted && output.Rank > 1 && output.Shape[0] == 1)
        {
            var squeezed = new int[output.Rank - 1];
            for (int i = 0; i < squeezed.Length; i++) squeezed[i] = output.Shape[i + 1];
            output = output.Reshape(squeezed);
        }
        return output;
    }

    /// <inheritdoc/>
    /// <remarks>A single series and its horizon are batched.</remarks>
    protected override (Tensor<T> Input, Tensor<T>? Target) PrepareTrainingPair(Tensor<T> input, Tensor<T>? target, long draw)
        => (input.Rank == 1 ? PromoteToBatchedTensor(input) : input,
            target is not null && target.Rank == 1 ? PromoteToBatchedTensor(target) : target);
    /// <inheritdoc />
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <summary>
    /// The forward pass of training and forecasting: every block pools what the blocks before it left of the window,
    /// explains part of it and forecasts a few knots, which are interpolated over the horizon. The forecast is the last
    /// observed value plus the sum of the blocks' forecasts, as in the reference.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        var residual = FoldUnitFeatureAxis(input);
        // The level: each block forecasts a departure from the last observed value.
        var totalForecast = Engine.TensorTile(
            Engine.TensorNarrow(residual, 1, _lookbackWindow - 1, 1), new[] { 1, _forecastHorizon });

        for (int stack = 0; stack < _stackBlocks.Count; stack++)
        {
            foreach (var block in _stackBlocks[stack])
            {
                var current = Pool(residual, _poolingKernelSizes[stack], _poolingModes[stack]);
                int heads = block.Count - 2;
                for (int i = 0; i < heads; i++) current = block[i].Forward(current);

                var backcast = block[heads].Forward(current);
                var knots = block[heads + 1].Forward(current);
                residual = Engine.TensorSubtract(residual, backcast);
                totalForecast = Engine.TensorAdd(
                    totalForecast, InterpolateToLengthTape(knots, _forecastHorizon, _interpolationModes[stack]));
            }
        }

        return _outputProjection is null ? totalForecast : _outputProjection.Forward(totalForecast);
    }

    /// <summary>
    /// The windows as [batch, lookback]: a flat window gets a batch axis, and a trailing axis of one feature is dropped.
    /// </summary>
    /// <exception cref="ArgumentException">There are several features, or the window has another length.</exception>
    private Tensor<T> FoldUnitFeatureAxis(Tensor<T> input)
    {
        if (input.Rank == 3 && input.Shape[2] != 1)
        {
            throw new ArgumentException(
                "N-HiTS models a univariate series, so a rank-3 input must carry a single feature; " +
                $"got [{string.Join(", ", input.Shape)}]. Forecast each series separately.",
                nameof(input));
        }

        int length = input.Rank == 1 ? input.Shape[0] : input.Shape[1];
        if (input.Rank > 3 || length != _lookbackWindow)
        {
            throw new ArgumentException(
                $"N-HiTS reads windows of {_lookbackWindow} values, [batch, {_lookbackWindow}] or [batch, {_lookbackWindow}, 1]; " +
                $"got [{string.Join(", ", input.Shape)}].", nameof(input));
        }

        return input.Rank == 2 ? input : Engine.Reshape(input, new[] { input.Length / length, length });
    }

    /// <summary>
    /// Max or average pooling with stride = kernel, counted back from the newest value: when the kernel doesn't divide
    /// the window, the oldest values make a shorter window of their own (the reference pools the time-reversed window
    /// with <c>ceil_mode</c>).
    /// </summary>
    private Tensor<T> Pool(Tensor<T> input, int kernel, NHiTSPoolingMode mode)
    {
        if (kernel <= 1) return input;

        int batch = input.Shape[0], length = input.Shape[1];
        int full = length / kernel, oldest = length % kernel;
        Tensor<T> Windows(int start, int count, int size)
        {
            var windows = Engine.Reshape(Engine.TensorNarrow(input, 1, start, count * size), new[] { batch, count, size });
            return mode == NHiTSPoolingMode.MaxPool
                ? Engine.ReduceMax(windows, new[] { 2 }, keepDims: false, out _)
                : Engine.ReduceMean(windows, new[] { 2 }, keepDims: false);
        }

        if (oldest == 0) return Windows(0, full, kernel);
        var partial = Windows(0, 1, oldest);
        return full == 0 ? partial : Engine.TensorConcatenate(new[] { partial, Windows(oldest, full, kernel) }, axis: 1);
    }

    /// <summary>
    /// Tape-aware interpolation of the knots <paramref name="coeffs"/> to <paramref name="targetLength"/> steps in the
    /// stack's <see cref="NHiTSInterpolationMode"/>, as a sparse gather: each output step is the weighted sum of its two
    /// (linear) or four (cubic) neighbouring knots, so storage and work grow linearly with the window and horizon.
    /// The gather and weighted sum are Engine ops, so training differentiates through it; prediction runs the same path.
    /// </summary>
    private Tensor<T> InterpolateToLengthTape(Tensor<T> coeffs, int targetLength, NHiTSInterpolationMode mode)
    {
        int batchSize = coeffs.Shape[0];
        int coeffLen = coeffs.Shape.Length > 1 ? coeffs.Shape[1] : coeffs.Length / batchSize;
        if (coeffLen == targetLength)
            return coeffs;

        // torch F.interpolate (align_corners=False), as neuralforecast's N-HiTS calls it: output t samples the knots at
        // (t + 0.5) * coeffLen / targetLength - 0.5. Linear clamps that to 0 and blends the two neighbours; cubic uses
        // the four neighbours with torch's cubic-convolution weights (A = -0.75), indices clamped to the ends and the
        // weights of clamped repeats accumulated on one tap.
        var (indices, weightsD, taps) = AiDotNet.TimeSeries.NHiTSStackTensor<T>.InterpolationTaps(coeffLen, targetLength, mode);
        var tapIndices = new Tensor<int>(new[] { targetLength * taps }, new Vector<int>(indices));
        var tapWeights = new Tensor<T>(new[] { 1, targetLength, taps },
            new Vector<T>(AiDotNet.Helpers.ConversionsHelper.FromDoubles<T>(weightsD)));

        // Shape the knots [batch, coeffLen] (Engine.Reshape keeps the tape live), gather each step's taps into
        // [batch, targetLength, taps] and sum their weighted values to [batch, targetLength].
        var coeffsMat = coeffs.Rank == 2
            ? coeffs
            : Engine.Reshape(coeffs, new[] { batchSize, coeffLen });
        var gathered = Engine.Reshape(Engine.TensorIndexSelect(coeffsMat, tapIndices, 1), new[] { batchSize, targetLength, taps });
        return Engine.ReduceSum(Engine.TensorMultiply(gathered, tapWeights), new[] { 2 }, keepDims: false);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, GetModelMetadata performs a supporting step in the workflow. It keeps the NHiTSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "N-HiTS" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "NumStacks", _numStacks },
                { "NumBlocksPerStack", _numBlocksPerStack },
                { "HiddenSize", _hiddenSize },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <summary>
    /// Writes N-HiTS-specific configuration during serialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the NHiTSFinance architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads N-HiTS-specific configuration during deserialization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the NHiTSFinance architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, Forecast produces predictions from input data. This is the main inference step of the NHiTSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the NHiTSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the NHiTSFinance architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumStacks"] = NumOps.FromDouble(_numStacks),
            ["HiddenSize"] = NumOps.FromDouble(_hiddenSize),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ForecastNative produces predictions from input data. This is the main inference step of the NHiTSFinance architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return ForwardNativeForTraining(input);
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ForecastOnnx produces predictions from input data. This is the main inference step of the NHiTSFinance architecture.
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

    #region IDisposable

    /// <summary>
    /// Releases resources used by the N-HiTS model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, Dispose performs a supporting step in the workflow. It keeps the NHiTSFinance architecture pipeline consistent.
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

