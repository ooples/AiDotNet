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
    /// Groups of layers for each stack, organized by resolution level.
    /// </summary>
    private readonly List<List<List<ILayer<T>>>> _stackBlocks = [];

    /// <summary>
    /// Final output projection layer.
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

    /// <inheritdoc/>
    public override int SequenceLength => _lookbackWindow;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => 1; // N-HiTS works on univariate series

    /// <inheritdoc/>
    public override int PatchSize => 1;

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
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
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
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numStacks = options.NumStacks;
        _numBlocksPerStack = options.NumBlocksPerStack;
        _hiddenSize = options.HiddenLayerSize;
        _numHiddenLayers = options.NumHiddenLayers;
        _poolingKernelSizes = options.PoolingKernelSizes;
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
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new NHiTSOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateDefaultOptimizer(options);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numStacks = options.NumStacks;
        _numBlocksPerStack = options.NumBlocksPerStack;
        _hiddenSize = options.HiddenLayerSize;
        _numHiddenLayers = options.NumHiddenLayers;
        _poolingKernelSizes = options.PoolingKernelSizes;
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
                    InitialLearningRate = options.LearningRate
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
                Architecture, _lookbackWindow, _forecastHorizon, _numStacks,
                _numBlocksPerStack, _hiddenSize, _numHiddenLayers, _dropout));

            ExtractLayerReferences();
        }
    }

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
            int layersPerBlock = _numHiddenLayers + 2; // hidden + dropout + backcast + forecast
            if (_dropout > 0)
                layersPerBlock += _numHiddenLayers - 1; // Additional dropout layers

            for (int block = 0; block < _numBlocksPerStack; block++)
            {
                var blockLayers = new List<ILayer<T>>();
                for (int i = 0; i < layersPerBlock && idx < Layers.Count - 1; i++)
                {
                    blockLayers.Add(Layers[idx++]);
                }
                stackBlockList.Add(blockLayers);
            }
            _stackBlocks.Add(stackBlockList);
        }

        if (idx < Layers.Count)
            _outputProjection = Layers[idx];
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
        if (layers.Count < 3)
        {
            throw new ArgumentException(
                "N-HiTS requires at least 3 layers: hidden, backcast, and forecast.",
                nameof(layers));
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
    /// Training-mode forward: replays the N-HiTS pipeline (pool →
    /// block → coefficients → interpolate → residual subtract/forecast
    /// add) but through <see cref="ApplyPoolingTape"/> and
    /// <see cref="InterpolateToLengthTape"/>, which use
    /// <c>Engine.ReduceMean</c> / <c>Engine.TensorMatMul</c> instead of
    /// the tape-breaking <c>Data.Span</c> loops in their inference-
    /// time counterparts. With this override the tape can propagate
    /// gradients into every block's backcast and forecast heads.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        var residual = FoldUnitFeatureAxis(input);
        int batchSize = residual.Shape[0];
        // totalForecast starts as a zero tensor. It isn't a tape
        // variable, but TensorAdd below makes the result tape-aware on
        // first add because the `forecast` operand is tape-tracked.
        Tensor<T>? totalForecast = null;

        for (int stackIdx = 0; stackIdx < _stackBlocks.Count; stackIdx++)
        {
            int kernelSize = stackIdx < _poolingKernelSizes.Length ?
                _poolingKernelSizes[stackIdx] : 1;

            foreach (var blockLayers in _stackBlocks[stackIdx])
            {
                if (blockLayers.Count == 0) continue;

                var pooledInput = ApplyPoolingTape(residual, kernelSize);

                var current = pooledInput;
                int numHidden = blockLayers.Count - 2;

                for (int i = 0; i < numHidden && i < blockLayers.Count; i++)
                    current = blockLayers[i].Forward(current);

                Tensor<T>? backcastCoeffs = null;
                if (numHidden < blockLayers.Count)
                    backcastCoeffs = blockLayers[numHidden].Forward(current);

                Tensor<T>? forecastCoeffs = null;
                if (numHidden + 1 < blockLayers.Count)
                    forecastCoeffs = blockLayers[numHidden + 1].Forward(current);

                if (backcastCoeffs is not null)
                {
                    var backcast = InterpolateToLengthTape(backcastCoeffs, _lookbackWindow);
                    // Align rank when element counts match but shapes differ
                    // (e.g. residual [1, 8] vs backcast [1, 8, 1] when the
                    // interpolator adds a trailing singleton). Engine.Reshape
                    // is tape-recorded so backward flows through.
                    if (!residual._shape.SequenceEqual(backcast._shape) && residual.Length == backcast.Length)
                        backcast = Engine.Reshape(backcast, residual._shape);
                    residual = Engine.TensorSubtract(residual, backcast);
                }

                if (forecastCoeffs is not null)
                {
                    var forecast = InterpolateToLengthTape(forecastCoeffs, _forecastHorizon);
                    if (totalForecast is null)
                    {
                        totalForecast = forecast;
                    }
                    else
                    {
                        if (!totalForecast._shape.SequenceEqual(forecast._shape) && totalForecast.Length == forecast.Length)
                            forecast = Engine.Reshape(forecast, totalForecast._shape);
                        totalForecast = Engine.TensorAdd(totalForecast, forecast);
                    }
                }
            }
        }

        totalForecast ??= new Tensor<T>(new[] { batchSize, _forecastHorizon });
        if (_outputProjection is not null)
            totalForecast = _outputProjection.Forward(totalForecast);
        return totalForecast;
    }

    /// <summary>
    /// Folds the trailing feature axis of a conforming [batch, time, 1] input onto [batch, time].
    /// </summary>
    /// <remarks>
    /// N-HiTS is defined over a univariate lookback window (Challu et al. 2022 section 3.2), which
    /// is why <see cref="NumFeatures"/> is fixed at 1 and both forward paths document a
    /// [batch, lookback_window] input. The pooling helpers fold that unit axis away as a side
    /// effect of the reshape they perform - but only when the stack actually pools, so the stack
    /// whose kernel size is 1 passed the third axis straight through and every dense layer below
    /// it read the feature width as 1 rather than as the lookback window, producing
    /// [batch, time, coefficients] where the interpolator requires [batch, coefficients]. Fold it
    /// once, up front, so every stack sees the same geometry. Engine.Reshape keeps the tape live.
    /// </remarks>
    private Tensor<T> FoldUnitFeatureAxis(Tensor<T> input)
    {
        if (input.Rank != 3)
        {
            return input;
        }

        if (input.Shape[2] != 1)
        {
            throw new ArgumentException(
                "N-HiTS models a univariate series, so a rank-3 input must carry a single feature; " +
                $"got [{string.Join(", ", input.Shape)}]. Forecast each series separately.",
                nameof(input));
        }

        return Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1] });
    }

    /// <summary>
    /// Tape-aware average pooling. Trims the last-axis length to a
    /// multiple of <paramref name="kernelSize"/> via
    /// <see cref="IEngine.TensorNarrow"/>, reshapes to pull out the
    /// kernel dimension, and <see cref="IEngine.ReduceMean"/>s along
    /// it. Equivalent math to <see cref="ApplyPooling"/> — which uses
    /// <c>.Data.Span</c> loops and severs the gradient tape.
    /// </summary>
    private Tensor<T> ApplyPoolingTape(Tensor<T> input, int kernelSize)
    {
        if (kernelSize <= 1)
            return input;

        int batchSize = input.Shape[0];
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length / batchSize;
        int pooledLen = Math.Max(1, seqLen / kernelSize);
        // Same windows as ApplyPooling: when the sequence is shorter than the kernel, the single
        // window averages the whole (shorter) sequence.
        int windowLen = seqLen < kernelSize ? seqLen : kernelSize;
        int keptLen = pooledLen * windowLen;

        var working = input;
        if (keptLen != seqLen)
        {
            // Trim the trailing (seqLen % kernelSize) elements so the reshape splits cleanly,
            // exactly as ApplyPooling ignores the incomplete trailing window. TensorNarrow is
            // tape-recorded, so the gradient scatters back to the kept positions.
            working = Engine.TensorNarrow(working, 1, 0, keptLen);
        }

        // Reshape [batch, keptLen] → [batch, pooledLen, windowLen], mean over axis 2.
        var reshaped = Engine.Reshape(working, new[] { batchSize, pooledLen, windowLen });
        var pooled = Engine.ReduceMean(reshaped, new[] { 2 }, keepDims: false);
        return pooled;
    }

    /// <summary>
    /// Tape-aware linear interpolation from <paramref name="coeffs"/>
    /// of length <c>coeffLen</c> to a target length. Builds a fixed
    /// interpolation matrix <c>W ∈ R^(coeffLen × targetLength)</c> —
    /// each output position pulls two coefficients with weights
    /// <c>(1-frac, frac)</c> — and multiplies
    /// <c>coeffs @ W</c> via <see cref="IEngine.TensorMatMul"/>. The
    /// result is <c>[batch, targetLength]</c> and the matmul keeps
    /// the tape connected, unlike
    /// <see cref="InterpolateToLength"/>'s <c>.Data.Span</c> path.
    /// </summary>
    private Tensor<T> InterpolateToLengthTape(Tensor<T> coeffs, int targetLength)
    {
        int batchSize = coeffs.Shape[0];
        int coeffLen = coeffs.Shape.Length > 1 ? coeffs.Shape[1] : coeffs.Length / batchSize;
        if (coeffLen == targetLength)
            return coeffs;

        var weights = new T[coeffLen * targetLength];
        for (int t = 0; t < targetLength; t++)
        {
            double pos = (double)t / targetLength * coeffLen;
            int idx0 = (int)pos;
            int idx1 = Math.Min(idx0 + 1, coeffLen - 1);
            double frac = pos - idx0;
            // Column t of W (layout row-major as [coeffLen, targetLength]).
            weights[idx0 * targetLength + t] = NumOps.FromDouble(1.0 - frac);
            if (idx1 != idx0)
                weights[idx1 * targetLength + t] = NumOps.Add(
                    weights[idx1 * targetLength + t],
                    NumOps.FromDouble(frac));
        }
        var wMat = new Tensor<T>(new[] { coeffLen, targetLength }, new Vector<T>(weights));

        // Ensure coeffs is shaped [batch, coeffLen] so the matmul
        // produces [batch, targetLength]. Use Engine.Reshape to keep
        // the tape live.
        var coeffsMat = coeffs.Rank == 2
            ? coeffs
            : Engine.Reshape(coeffs, new[] { batchSize, coeffLen });
        return Engine.TensorMatMul(coeffsMat, wMat);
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
        return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the NHiTSFinance architecture.
    /// </para>
    /// </remarks>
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
            {
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
            }
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, Evaluate performs a supporting step in the workflow. It keeps the NHiTSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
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
    /// Performs the forward pass through the N-HiTS network.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch, lookback_window].</param>
    /// <returns>Output tensor of shape [batch, forecast_horizon].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> N-HiTS forward pass is similar to N-BEATS but with multi-scale processing:
    /// 1. Each stack first pools the input to its operating resolution
    /// 2. Blocks process the pooled input
    /// 3. Outputs are interpolated back to full resolution
    /// 4. All forecasts are summed
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        var residual = FoldUnitFeatureAxis(input);
        var totalForecast = new Tensor<T>(new[] { residual.Shape[0], _forecastHorizon });

        for (int stackIdx = 0; stackIdx < _stackBlocks.Count; stackIdx++)
        {
            int kernelSize = stackIdx < _poolingKernelSizes.Length ?
                _poolingKernelSizes[stackIdx] : 1;

            foreach (var blockLayers in _stackBlocks[stackIdx])
            {
                if (blockLayers.Count == 0) continue;

                // Pool input to stack's resolution (updated per block to reflect residuals)
                var pooledInput = ApplyPooling(residual, kernelSize);

                // Forward through block layers
                var current = pooledInput;
                int numHidden = blockLayers.Count - 2;

                for (int i = 0; i < numHidden && i < blockLayers.Count; i++)
                {
                    current = blockLayers[i].Forward(current);
                }

                // Get backcast coefficients
                Tensor<T>? backcastCoeffs = null;
                if (numHidden < blockLayers.Count)
                {
                    backcastCoeffs = blockLayers[numHidden].Forward(current);
                }

                // Get forecast coefficients
                Tensor<T>? forecastCoeffs = null;
                if (numHidden + 1 < blockLayers.Count)
                {
                    forecastCoeffs = blockLayers[numHidden + 1].Forward(current);
                }

                // Interpolate backcast and forecast to full resolution
                if (backcastCoeffs is not null)
                {
                    var backcast = InterpolateToLength(backcastCoeffs, _lookbackWindow);
                    residual = SubtractTensors(residual, backcast);
                }

                if (forecastCoeffs is not null)
                {
                    var forecast = InterpolateToLength(forecastCoeffs, _forecastHorizon);
                    totalForecast = AddTensors(totalForecast, forecast);
                }
            }
        }

        if (_outputProjection is not null)
        {
            totalForecast = _outputProjection.Forward(totalForecast);
        }

        return totalForecast;
    }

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
        return Forward(input);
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

    #region Helper Methods

    /// <summary>
    /// Applies pooling to reduce input resolution.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="kernelSize">Pooling kernel size.</param>
    /// <returns>Pooled tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Pooling reduces the length of the input by combining
    /// multiple values into one. With kernel size 4, every 4 values become 1.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyPooling(Tensor<T> input, int kernelSize)
    {
        if (kernelSize <= 1)
            return input;

        int batchSize = input.Shape[0];
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length / batchSize;
        int pooledLen = Math.Max(1, seqLen / kernelSize);

        if (batchSize > 0 && seqLen >= kernelSize && batchSize * seqLen <= input.Length)
        {
            // Every window is full here: the mean of each kernelSize run along the sequence (detached).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var rows = Engine.Reshape(
                Engine.TensorNarrow(Engine.Reshape(input.Contiguous(), new[] { input.Length }), 0, 0, batchSize * seqLen).Contiguous(),
                new[] { batchSize, seqLen });
            var windows = Engine.Reshape(
                Engine.TensorNarrow(rows, 1, 0, pooledLen * kernelSize).Contiguous(), new[] { batchSize, pooledLen, kernelSize });
            return Engine.TensorDivideScalar(Engine.ReduceSum(windows, new[] { 2 }, false), NumOps.FromDouble(kernelSize));
        }

        var pooled = new Tensor<T>(new[] { batchSize, pooledLen });

        for (int b = 0; b < batchSize; b++)
        {
            for (int p = 0; p < pooledLen; p++)
            {
                // Average pooling
                T sum = NumOps.Zero;
                int count = 0;
                for (int k = 0; k < kernelSize && p * kernelSize + k < seqLen; k++)
                {
                    int srcIdx = b * seqLen + p * kernelSize + k;
                    if (srcIdx < input.Length)
                    {
                        sum = NumOps.Add(sum, input.Data.Span[srcIdx]);
                        count++;
                    }
                }
                int dstIdx = b * pooledLen + p;
                if (dstIdx < pooled.Length && count > 0)
                {
                    pooled.Data.Span[dstIdx] = NumOps.Divide(sum, NumOps.FromDouble(count));
                }
            }
        }

        return pooled;
    }

    /// <summary>
    /// Interpolates coefficients to target length.
    /// </summary>
    /// <param name="coeffs">Coefficient tensor.</param>
    /// <param name="targetLength">Target output length.</param>
    /// <returns>Interpolated tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Interpolation expands the coefficients back to the
    /// original resolution by estimating values between known points.
    /// </para>
    /// </remarks>
    private Tensor<T> InterpolateToLength(Tensor<T> coeffs, int targetLength)
    {
        int batchSize = coeffs.Shape[0];
        int coeffLen = coeffs.Shape.Length > 1 ? coeffs.Shape[1] : coeffs.Length / batchSize;

        if (coeffLen == targetLength)
            return coeffs;

        if (coeffLen > 0 && targetLength > 0 && batchSize > 0 && coeffs.Length >= batchSize * coeffLen)
        {
            // Linear interpolation at pos = t / targetLength * coeffLen between floor(pos) and the next
            // (clamped) coefficient, for every batch row at once.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var lower = new int[targetLength];
            var upper = new int[targetLength];
            for (int t = 0; t < targetLength; t++)
            {
                lower[t] = (int)((double)t / targetLength * coeffLen);
                upper[t] = Math.Min(lower[t] + 1, coeffLen - 1);
            }

            var rows = Engine.Reshape(
                Engine.TensorNarrow(Engine.Reshape(coeffs.Contiguous(), new[] { coeffs.Length }), 0, 0, batchSize * coeffLen),
                new[] { batchSize, coeffLen });
            var lowerIndex = new Tensor<int>(new[] { targetLength }, new Vector<int>(lower));
            var position = Engine.TensorMultiplyScalar(
                Engine.TensorDivideScalar(Engine.TensorArange<T>(0, targetLength, 1), NumOps.FromDouble(targetLength)),
                NumOps.FromDouble(coeffLen));
            var frac = Engine.TensorSubtract(position, lowerIndex.Cast<T>());
            var shape = new[] { batchSize, targetLength };
            var fracGrid = Engine.TensorBroadcastTo(Engine.Reshape(frac, new[] { 1, targetLength }), shape);
            var keepGrid = Engine.TensorSubtract(Engine.TensorFullLike(fracGrid, NumOps.One), fracGrid);
            var val0 = Engine.TensorIndexSelect(rows, lowerIndex, 1);
            var val1 = Engine.TensorIndexSelect(rows, new Tensor<int>(new[] { targetLength }, new Vector<int>(upper)), 1);
            return Engine.TensorAdd(Engine.TensorMultiply(val0, keepGrid), Engine.TensorMultiply(val1, fracGrid));
        }

        var result = new Tensor<T>(new[] { batchSize, targetLength });

        for (int b = 0; b < batchSize; b++)
        {
            for (int t = 0; t < targetLength; t++)
            {
                // Linear interpolation
                double pos = (double)t / targetLength * coeffLen;
                int idx0 = (int)pos;
                int idx1 = Math.Min(idx0 + 1, coeffLen - 1);
                double frac = pos - idx0;

                int src0 = b * coeffLen + idx0;
                int src1 = b * coeffLen + idx1;
                int dst = b * targetLength + t;

                if (src0 < coeffs.Length && src1 < coeffs.Length && dst < result.Length)
                {
                    T val0 = coeffs.Data.Span[src0];
                    T val1 = coeffs.Data.Span[src1];
                    T interpolated = NumOps.Add(
                        NumOps.Multiply(val0, NumOps.FromDouble(1 - frac)),
                        NumOps.Multiply(val1, NumOps.FromDouble(frac)));
                    result.Data.Span[dst] = interpolated;
                }
            }
        }

        return result;
    }

    /// <summary>
    /// Subtracts two tensors element-wise.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, SubtractTensors performs a supporting step in the workflow. It keeps the NHiTSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> SubtractTensors(Tensor<T> a, Tensor<T> b)
    {
        if (a.Length != b.Length)
        {
            // Subtract over the shared prefix, keep a's tail; a detached result shaped like a, as before.
            int minLen = Math.Min(a.Length, b.Length);
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            if (minLen == 0)
                return a.Clone();
            var aFlat = Engine.Reshape(a.Contiguous(), new[] { a.Length });
            var bFlat = Engine.Reshape(b.Contiguous(), new[] { b.Length });
            var head = Engine.TensorSubtract(Engine.TensorNarrow(aFlat, 0, 0, minLen), Engine.TensorNarrow(bFlat, 0, 0, minLen));
            var combined = minLen == a.Length
                ? head
                : Engine.TensorConcatenate(new[] { head, Engine.TensorNarrow(aFlat, 0, minLen, a.Length - minLen) }, 0);
            return Engine.Reshape(combined, a._shape);
        }

        // Equal element count but possibly different ranks (e.g. [1, 8, 1] vs [1, 8])
        // — reshape b to a's shape before delegating to the engine, which requires
        // strictly matching shapes rather than just matching element counts.
        if (!a._shape.SequenceEqual(b._shape))
            b = Engine.Reshape(b, a._shape);

        return Engine.TensorSubtract(a, b);
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, AddTensors performs a supporting step in the workflow. It keeps the NHiTSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        if (a.Length != b.Length)
        {
            // Add over the shared prefix, keep a's tail; a detached result shaped like a, as before.
            int minLen = Math.Min(a.Length, b.Length);
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            if (minLen == 0)
                return a.Clone();
            var aFlat = Engine.Reshape(a.Contiguous(), new[] { a.Length });
            var bFlat = Engine.Reshape(b.Contiguous(), new[] { b.Length });
            var head = Engine.TensorAdd(Engine.TensorNarrow(aFlat, 0, 0, minLen), Engine.TensorNarrow(bFlat, 0, 0, minLen));
            var summed = minLen == a.Length
                ? head
                : Engine.TensorConcatenate(new[] { head, Engine.TensorNarrow(aFlat, 0, minLen, a.Length - minLen) }, 0);
            return Engine.Reshape(summed, a._shape);
        }

        if (!a._shape.SequenceEqual(b._shape))
            b = Engine.Reshape(b, a._shape);

        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// Shifts input by incorporating recent predictions.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ShiftInputWithPredictions produces predictions from input data. This is the main inference step of the NHiTSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> prediction, int stepsUsed)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length / batchSize;
        int steps = Math.Min(stepsUsed, seqLen);

        var shifted = new Tensor<T>(input._shape);

        for (int b = 0; b < batchSize; b++)
        {
            for (int t = 0; t < seqLen - steps; t++)
            {
                int srcIdx = b * seqLen + t + steps;
                int dstIdx = b * seqLen + t;
                if (srcIdx < input.Length && dstIdx < shifted.Length)
                    shifted.Data.Span[dstIdx] = input.Data.Span[srcIdx];
            }

            for (int t = seqLen - steps; t < seqLen; t++)
            {
                int predIdx = b * steps + (t - (seqLen - steps));
                int dstIdx = b * seqLen + t;
                if (predIdx < prediction.Length && dstIdx < shifted.Length)
                    shifted.Data.Span[dstIdx] = prediction.Data.Span[predIdx];
            }
        }

        return shifted;
    }

    /// <summary>
    /// Concatenates multiple predictions into a single tensor.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NHiTSFinance model, ConcatenatePredictions produces predictions from input data. This is the main inference step of the NHiTSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions.Count == 0)
            return new Tensor<T>(new[] { 1, totalSteps });

        int batchSize = predictions[0].Shape[0];
        if (batchSize > 0 && totalSteps > 0 && predictions.TrueForAll(p => (p.Shape.Length > 1 ? p.Shape[1] : p.Length / batchSize) * batchSize <= p.Length))
        {
            // Row b takes the leading steps of each prediction's row b (rows are (p.Shape.Length > 1 ? p.Shape[1] : p.Length / batchSize) long), then zeros (detached).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var parts = new List<Tensor<T>>();
            int filled = 0;
            foreach (var p in predictions)
            {
                int rowLength = (p.Shape.Length > 1 ? p.Shape[1] : p.Length / batchSize);
                int take = Math.Min(rowLength, totalSteps - filled);
                if (take <= 0)
                    continue;
                var rows = Engine.Reshape(
                    Engine.TensorNarrow(Engine.Reshape(p.Contiguous(), new[] { p.Length }), 0, 0, batchSize * rowLength).Contiguous(),
                    new[] { batchSize, rowLength });
                parts.Add(Engine.TensorSlice(rows, new[] { 0, 0 }, new[] { batchSize, take }));
                filled += take;
            }
            if (filled < totalSteps)
                parts.Add(new Tensor<T>(new[] { batchSize, totalSteps - filled }));
            return parts.Count == 1 ? parts[0].Contiguous() : Engine.TensorConcatenate(parts.ToArray(), 1);
        }

        var result = new Tensor<T>(new[] { batchSize, totalSteps });
        int currentStep = 0;

        foreach (var pred in predictions)
        {
            int predSteps = pred.Shape.Length > 1 ? pred.Shape[1] : pred.Length / batchSize;
            int stepsToCopy = Math.Min(predSteps, totalSteps - currentStep);

            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < stepsToCopy; t++)
                {
                    int srcIdx = b * predSteps + t;
                    int dstIdx = b * totalSteps + currentStep + t;
                    if (srcIdx < pred.Length && dstIdx < result.Length)
                        result.Data.Span[dstIdx] = pred.Data.Span[srcIdx];
                }
            }

            currentStep += stepsToCopy;
            if (currentStep >= totalSteps)
                break;
        }

        return result;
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

