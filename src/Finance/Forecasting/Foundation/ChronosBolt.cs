using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Validation;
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
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Chronos-Bolt — Fast Non-Autoregressive Time Series Forecasting from the Chronos Family.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Chronos-Bolt uses an encoder-decoder architecture with direct quantile forecasting
/// (non-autoregressive), making it significantly faster than autoregressive Chronos v1/v2.
/// The encoder processes the input context and the decoder directly outputs all forecast
/// quantiles in a single forward pass without iterative generation.
/// </para>
/// <para><b>For Beginners:</b> Chronos-Bolt is a faster version of the Chronos time series
/// forecasting model from Amazon. While the original Chronos generates predictions one step
/// at a time (like writing a sentence word by word), Chronos-Bolt outputs all predictions at
/// once (like writing the whole sentence in one go). This makes it much faster while still
/// providing probabilistic forecasts that tell you the range of likely future values.</para>
/// <para>
/// <b>Reference:</b> Part of Amazon Chronos family, Nov 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Chronos-Bolt for fast non-autoregressive time series forecasting
/// // Outputs all forecast quantiles in a single forward pass instead of iterative generation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with direct quantile forecasting
/// var model = new ChronosBolt&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new ChronosBolt&lt;double&gt;(architecture, "chronos_bolt.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Chronos: Learning the Language of Time Series", "https://arxiv.org/abs/2403.07815", Year = 2024, Authors = "Abdul Fatir Ansari, Lorenzo Stella, Caner Turkmen, Xiyuan Zhang, Pedro Mercado, Huibin Shen, Oleksandr Shchur, Syama Sundar Rangapuram, Sebastian Pineda Arango, Shubham Kapoor, Jasper Zschiegner, Danielle C. Maddix, Hao Wang, Michael W. Mahoney, Kari Torkkola, Andrew Gordon Wilson, Michael Bohlke-Schneider, Yuyang Wang")]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 0.001, WeightDecay = 0.01,
                Schedule = LearningRateSchedulerType.Polynomial, DecayRate = 1.0,
                MinLearningRate = 0,
                Source = "Ansari et al. 2024, Sec. 5.1: AdamW with weight decay 0.01, the learning rate annealed linearly from 0.001 to 0 over 200K training steps. Linear annealing is the polynomial schedule with power 1.")]
public partial class ChronosBolt<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    private readonly List<ILayer<T>> _encoderLayers = [];
    private readonly List<ILayer<T>> _decoderLayers = [];
    private ILayer<T>? _patchEmbedding;
    private ILayer<T>? _quantileHead;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    /// <summary>Whether the caller passed a loss, which is then added to the published one.</summary>
    private readonly bool _hasCustomLoss;
    private readonly ChronosBoltOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _encoderHiddenDim;
    private int _decoderHiddenDim;
    private int _numEncoderLayers;
    private int _numDecoderLayers;
    private int _numHeads;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private int _numQuantiles;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => 1;
    /// <inheritdoc/>
    public override int PatchSize => _patchLength;
    /// <inheritdoc/>
    public override int Stride => _patchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => true;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _modelSize;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a Chronos-Bolt model using a pretrained ONNX model.
    /// </summary>
    public ChronosBolt(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ChronosBoltOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new ChronosBoltOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer(_options.LearningRate);
        _hasCustomLoss = lossFunction is not null;

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a Chronos-Bolt model in native mode.
    /// </summary>
    public ChronosBolt(
        NeuralNetworkArchitecture<T> architecture,
        ChronosBoltOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new ChronosBoltOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // Adam with a short linear LR warmup. This optimizer is wired into training via the
        // GetOrCreateBaseOptimizer override below (without that override base.Train used the base
        // DEFAULT optimizer and ignored this field entirely). Without warmup the first few full-LR
        // Adam steps on this deep encoder-decoder overshoot and DRIVE THE LOSS UP (1.8 -> 8.2 over
        // the 3 steps Training_ShouldReduceLoss runs); the warmup keeps those steps tiny, then reaches
        // full LR so longer runs (memorization = 100 iters) still learn. The schedule is configurable via
        // ChronosBoltOptions (WarmupSteps/TotalSteps/LearningRate/EndLearningRate) — size TotalSteps to the
        // real run length, since LR clamps to EndLearningRate after it (defaults preserve prior behavior).
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = options.LearningRate,
                LearningRateScheduler = new AiDotNet.LearningRateSchedulers.LinearWarmupScheduler(
                    baseLearningRate: options.LearningRate, warmupSteps: options.WarmupSteps,
                    totalSteps: options.TotalSteps,
                    warmupInitLr: 1e-6,
                    decayMode: AiDotNet.LearningRateSchedulers.LinearWarmupScheduler.DecayMode.Cosine,
                    endLr: options.EndLearningRate),
                SchedulerStepMode = AiDotNet.LearningRateSchedulers.SchedulerStepMode.StepPerBatch,
            });
        _hasCustomLoss = lossFunction is not null;

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    /// <summary>
    /// Routes tape-based training (NeuralNetworkBase.Train) through the model's own Adam+warmup
    /// optimizer. Without this override base.Train uses the base default optimizer and the
    /// constructor-supplied <see cref="_optimizer"/> (and its warmup) is silently ignored.
    /// </summary>
    protected override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateBaseOptimizer()
        => _optimizer;

    private void CopyOptionsToFields(ChronosBoltOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.EncoderHiddenDim, nameof(options.EncoderHiddenDim));
        Guard.Positive(options.DecoderHiddenDim, nameof(options.DecoderHiddenDim));
        Guard.Positive(options.NumEncoderLayers, nameof(options.NumEncoderLayers));
        Guard.Positive(options.NumDecoderLayers, nameof(options.NumDecoderLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.NumQuantiles, nameof(options.NumQuantiles));

        if (options.DropoutRate < 0.0 || options.DropoutRate >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), $"DropoutRate must be in [0, 1) but was {options.DropoutRate}.");

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _encoderHiddenDim = options.EncoderHiddenDim;
        _decoderHiddenDim = options.DecoderHiddenDim;
        _numEncoderLayers = options.NumEncoderLayers;
        _numDecoderLayers = options.NumDecoderLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _numQuantiles = options.NumQuantiles;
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultChronosBoltLayers(
                _contextLength, _forecastHorizon, _patchLength,
                _encoderHiddenDim, _decoderHiddenDim,
                _numEncoderLayers, _numDecoderLayers, _numHeads,
                _numQuantiles, _dropout));
            ExtractLayerReferences();
        }
    }

    private void ExtractLayerReferences()
    {
        int idx = 0;

        if (idx < Layers.Count)
            _patchEmbedding = Layers[idx++];

        _encoderLayers.Clear();
        for (int i = 0; i < _numEncoderLayers && idx < Layers.Count; i++)
            _encoderLayers.Add(Layers[idx++]);

        _decoderLayers.Clear();
        for (int i = 0; i < _numDecoderLayers && idx < Layers.Count; i++)
            _decoderLayers.Add(Layers[idx++]);

        if (idx < Layers.Count)
            _quantileHead = Layers[idx++];
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // Force eval mode so the DropoutLayers emitted by the helper (when
        // options.DropoutRate > 0) are bypassed and repeated Predict calls
        // return bit-identical outputs. Without this, Predict_ShouldBeDeterministic
        // fails because dropout masks are resampled per forward pass.
        SetTrainingMode(false);
        return ForecastCore(input, null);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Override so the training-mode flag PROPAGATES to every sub-layer (and to
    /// nested sub-layers inside <see cref="TransformerEncoderLayer{T}"/> /
    /// <see cref="TransformerDecoderLayer{T}"/>, each of which owns its own
    /// <c>_norm</c> / <c>_attention</c> / <c>_feedForward</c> components).
    /// The default <see cref="NeuralNetworkBase{T}.SetTrainingMode"/> only flips
    /// the network-level flag, so <see cref="DropoutLayer{T}"/> sub-layers
    /// continue applying random masks during <see cref="Predict"/>, breaking
    /// determinism (<c>Predict_ShouldBeDeterministic</c> / <c>Clone_ShouldProduceIdenticalOutput</c>).
    /// </remarks>
    public override void SetTrainingMode(bool isTraining)
    {
        base.SetTrainingMode(isTraining);
        foreach (var layer in Layers)
            layer.SetTrainingMode(isTraining);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The default <see cref="NeuralNetworkBase{T}.GetNamedLayerActivations"/>
    /// iterates <c>Layers</c> sequentially, but Chronos-Bolt's T5 stack is NOT
    /// a plain sequential chain — encoder output feeds the decoder's
    /// cross-attention. We also need to add a batch axis to rank-1 inputs (the
    /// helper-emitted <see cref="ReshapeLayer{T}"/> expects
    /// <c>[batch, contextLength]</c> and fails on raw <c>[contextLength]</c>
    /// because it would interpret the single axis as batch size). Override to
    /// route through the same orchestration as
    /// <see cref="NormalizedQuantiles"/> and capture per-layer activations along the
    /// way.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        SetTrainingMode(false);
        var activations = new Dictionary<string, Tensor<T>>();
        var current = ApplyInstanceNormalization(input);
        if (current.Rank == 1)
            current = current.Reshape(new[] { 1, current.Length });

        // Find decoder boundary.
        int firstDecoderIdx = -1;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is TransformerDecoderLayer<T>) { firstDecoderIdx = i; break; }
        }
        if (firstDecoderIdx < 0)
        {
            for (int i = 0; i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
                activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
            }
            return activations;
        }

        int seedDenseIdx = firstDecoderIdx - 1;
        while (seedDenseIdx >= 0 && Layers[seedDenseIdx] is not DenseLayer<T>) seedDenseIdx--;

        // Encoder side.
        for (int i = 0; i < seedDenseIdx; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }
        var encoderOutput = current;

        int patchAxis = encoderOutput.Rank - 2;
        var pooled = Engine.ReduceMean(encoderOutput, new[] { patchAxis }, keepDims: false);
        var seed = Layers[seedDenseIdx].Forward(pooled);
        activations[$"Layer_{seedDenseIdx}_{Layers[seedDenseIdx].GetType().Name}"] = seed.Clone();

        int decoderHiddenDim = _decoderHiddenDim;
        int forecastHorizon = _forecastHorizon;
        if (seed.Rank == 2)
            seed = Engine.Reshape(seed, new[] { seed.Shape[0], forecastHorizon, decoderHiddenDim });
        else if (seed.Rank == 1 && seed.Length == forecastHorizon * decoderHiddenDim)
            seed = Engine.Reshape(seed, new[] { forecastHorizon, decoderHiddenDim });
        current = seed;

        for (int i = firstDecoderIdx; i < Layers.Count; i++)
        {
            var layer = Layers[i];
            current = layer is TransformerDecoderLayer<T> decLayer
                ? decLayer.Forward(current, encoderOutput)
                : layer.Forward(current);
            activations[$"Layer_{i}_{layer.GetType().Name}"] = current.Clone();
        }
        return activations;
    }

    /// <summary>
    /// Training-mode forward: the median, in the shape <see cref="Predict"/> returns. Training itself uses the loss on all
    /// quantile levels (<see cref="DefineTrainingObjectives"/>).
    /// </summary>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");
        return PointForecast(input, OriginalScaleQuantiles(input));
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
                { "NetworkType", "ChronosBolt" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "EncoderHiddenDim", _encoderHiddenDim },
                { "DecoderHiddenDim", _decoderHiddenDim },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumDecoderLayers", _numDecoderLayers },
                { "NumQuantiles", _numQuantiles },
                { "ModelSize", _modelSize.ToString() },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    /// <inheritdoc/>


    /// <inheritdoc/>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// The point forecast is the median: <c>[H]</c> for a context <c>[L]</c>, <c>[B, H]</c> for a batch. Quantiles are
    /// <c>[B, H, Q]</c>. Levels between the trained ones are interpolated and levels outside them take the outermost one, as
    /// in the published pipeline. Values are in the input's scale.
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        if (quantiles is { Length: > 0 }) ForecastQuantiles<T>.ValidateLevels(quantiles);
        var levels = OriginalScaleQuantiles(historicalData);
        return quantiles is { Length: > 0 }
            ? ForecastQuantiles<T>.InterpolateTrained(levels, quantiles)
            : PointForecast(historicalData, levels);
    }

    /// <summary>[batch, horizon, NumQuantiles] quantiles at the levels k / (NumQuantiles + 1), in the input's scale.</summary>
    private Tensor<T> OriginalScaleQuantiles(Tensor<T> input)
    {
        if (_useNativeMode)
        {
            var normalized = NormalizedQuantiles(input, out var loc, out var scale);
            return DenormalizeOutput(normalized, loc, scale);
        }

        return AsQuantiles(ForecastOnnx(input), input.Rank == 1 ? 1 : input.Shape[0]);
    }

    private Tensor<T> AsQuantiles(Tensor<T> output, int batch)
    {
        if (output.Length != batch * _forecastHorizon * _numQuantiles)
            throw new InvalidOperationException(
                $"ChronosBolt's quantile head produced {output.Length} values for {batch} series; expected {batch} x {_forecastHorizon} x {_numQuantiles}.");
        return Engine.Reshape(output, new[] { batch, _forecastHorizon, _numQuantiles });
    }

    /// <summary>
    /// The published point forecast, the median: [batch, horizon], or [horizon] for a single unbatched series. An even
    /// number of levels has no 0.5 level, so its median is halfway between the two middle ones.
    /// </summary>
    private Tensor<T> PointForecast(Tensor<T> input, Tensor<T> levels)
    {
        var middle = Engine.TensorNarrow(levels, 2, (_numQuantiles - 1) / 2, 2 - _numQuantiles % 2);
        var median = Engine.ReduceMean(middle, new[] { 2 }, keepDims: false);
        return input.Rank == 1 ? Engine.Reshape(median, new[] { _forecastHorizon }) : median;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The published loss: twice the pinball loss between the head's quantiles and the target, both normalized with the
    /// context's mean and scale, averaged over the levels, summed over the horizon and averaged over the batch. A loss
    /// passed to the constructor is added, on the median in the input's scale.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        // A target of another shape gets the standard step and its error.
        if (!_useNativeMode || target.Length != batch * _forecastHorizon) return null;
        return new[]
        {
            new Training.TrainingObjective<T>(new[] { input, target }, data => TrainingLoss(data[0], data[1])) { Optimizer = _optimizer }
        };
    }

    private Tensor<T> TrainingLoss(Tensor<T> input, Tensor<T> target)
    {
        var predicted = NormalizedQuantiles(input, out var loc, out var scale);
        var actual = Engine.Reshape(target, new[] { predicted.Shape[0], _forecastHorizon });
        var normalized = Engine.TensorDivide(Engine.TensorSubtract(actual, loc), scale);
        var pinball = ForecastQuantiles<T>.PinballLoss(predicted, normalized, ForecastQuantiles<T>.EvenLevels(_numQuantiles));
        var loss = Engine.TensorMultiplyScalar(
            Engine.ReduceMean(pinball, new[] { 0, 1, 2 }, keepDims: false), NumOps.FromDouble(2.0 * _forecastHorizon));
        if (!_hasCustomLoss) return loss;

        var median = PointForecast(actual, DenormalizeOutput(predicted, loc, scale));
        var custom = LossFunction.ComputeTapeLoss(median, actual);
        return Engine.TensorAdd(custom, Engine.Reshape(loss, custom._shape));
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        // Chronos-Bolt is non-autoregressive: direct multi-step output, truncated to the requested steps per row.
        var fullForecast = Forecast(input, null);
        int horizon = fullForecast.Shape[fullForecast.Rank - 1];
        if (steps >= horizon) return fullForecast;
        if (steps < 1) throw new ArgumentOutOfRangeException(nameof(steps), "The number of steps must be positive.");
        return fullForecast.Rank == 1
            ? Engine.TensorSlice(fullForecast, new[] { 0 }, new[] { steps })
            : Engine.TensorSlice(fullForecast, new[] { 0, 0 }, new[] { fullForecast.Shape[0], steps });
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        return new Dictionary<string, T> { ["MSE"] = mse, ["MAE"] = mae, ["RMSE"] = NumOps.Sqrt(mse) };
    }

    /// <inheritdoc/>
    /// <remarks>Chronos-Bolt's own InstanceNorm; see <see cref="NormalizeContext"/>.</remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) => NormalizeContext(input, out _, out _);

    /// <summary>The floor Chronos-Bolt's InstanceNorm uses for a constant context (<c>|loc| + eps</c>).</summary>
    private const double InstanceNormEpsilon = 1e-5;

    /// <summary>
    /// Chronos-Bolt's InstanceNorm (amazon-science/chronos-forecasting, <c>chronos_bolt.py</c>), per series:
    /// <c>loc = mean(context)</c>, <c>scale = sqrt(mean((context - loc)^2))</c>, replaced by <c>|loc| + eps</c> where it
    /// is zero, and the context mapped to <c>(context - loc) / scale</c>. The reference's NaN handling (nanmean) is not
    /// reproduced: the context here carries no missing values.
    /// </summary>
    /// <param name="input">The context <c>[L]</c>, <c>[B, L]</c> or <c>[B, L, 1]</c>.</param>
    /// <param name="loc">Receives the per-series location, <c>[B, 1]</c>.</param>
    /// <param name="scale">Receives the per-series scale, <c>[B, 1]</c>.</param>
    /// <returns>The normalized context in the input's shape, connected to the tape.</returns>
    private Tensor<T> NormalizeContext(Tensor<T> input, out Tensor<T> loc, out Tensor<T> scale)
    {
        int batch = input.Rank > 1 ? input.Shape[0] : 1;
        int length = batch > 0 ? input.Length / batch : 0;
        if (length <= 0) throw new ArgumentException("ChronosBolt needs a non-empty context.", nameof(input));

        var axis = new[] { 1 };
        var flat = Engine.Reshape(input.Contiguous(), new[] { batch, length });
        loc = Engine.ReduceMean(flat, axis, keepDims: true);
        var centered = Engine.TensorSubtract(flat, loc);
        var rms = Engine.TensorSqrt(Engine.ReduceMean(Engine.TensorMultiply(centered, centered), axis, keepDims: true));
        scale = Engine.TensorWhere(
            Engine.TensorEquals(rms, NumOps.Zero),
            Engine.TensorAddScalar(Engine.TensorAbs(loc), NumOps.FromDouble(InstanceNormEpsilon)),
            rms);
        return Engine.Reshape(Engine.TensorDivide(centered, scale), input.Shape.ToArray());
    }

    /// <summary>
    /// InstanceNorm's inverse, <c>x * scale + loc</c>, broadcast over every non-batch axis of the head's output
    /// <c>[B, ...]</c>.
    /// </summary>
    private Tensor<T> DenormalizeOutput(Tensor<T> output, Tensor<T> loc, Tensor<T> scale)
    {
        int batch = loc.Shape[0];
        if (output.Rank < 1 || output.Shape[0] != batch)
            throw new InvalidOperationException(
                $"ChronosBolt's output [{string.Join(", ", output.Shape.ToArray())}] has no batch axis of {batch} to de-normalize.");
        var statShape = new int[output.Rank];
        statShape[0] = batch;
        for (int i = 1; i < statShape.Length; i++) statShape[i] = 1;
        var shape = output.Shape.ToArray();
        var scaleFull = Engine.TensorBroadcastTo(Engine.Reshape(scale, statShape), shape);
        var locFull = Engine.TensorBroadcastTo(Engine.Reshape(loc, statShape), shape);
        return Engine.TensorAdd(Engine.TensorMultiply(output.Contiguous(), scaleFull), locFull);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumQuantiles"] = NumOps.FromDouble(_numQuantiles),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward

    private Tensor<T> NormalizedQuantiles(Tensor<T> input, out Tensor<T> loc, out Tensor<T> scale)
    {
        // Chronos-Bolt T5-style forward (Ansari et al., 2024):
        //
        //   1. Normalize + reshape input into patches
        //   2. Patch-embed each patch to encoderHiddenDim
        //   3. Encoder stack (self-attention across patches + FFN)
        //   4. Mean-pool encoder output over the patch axis → summary vector
        //   5. Decoder seed: project summary to a forecastHorizon-long sequence
        //   6. Decoder stack with CROSS-ATTENTION to encoder output
        //   7. Per-position quantile head
        //
        // The Layers list is emitted by CreateDefaultChronosBoltLayers in
        // order: Reshape, Dense(patch), N × TransformerEncoderLayer (+ dropout),
        // Dense(seed), N × TransformerDecoderLayer (+ dropout), Dense(head).
        // We dispatch them explicitly so the decoder can receive the encoder
        // output as its cross-attention key/value.
        //
        // As in the reference, the context is instance-normalized (NormalizeContext). The training loss compares the
        // head's output with the target normalized the same way; a forecast maps it back with x * scale + loc.
        var current = NormalizeContext(input, out loc, out scale);
        if (current.Rank == 1) current = Engine.Reshape(current, new[] { 1, current.Length });

        // Find the decoder boundary by scanning for the first
        // TransformerDecoderLayer — everything before it is the encoder side
        // (including patch embedding and the bridge DenseLayer), everything
        // from it onward is decoder + head.
        int firstDecoderIdx = -1;
        for (int i = 0; i < Layers.Count; i++)
        {
            if (Layers[i] is TransformerDecoderLayer<T>)
            {
                firstDecoderIdx = i;
                break;
            }
        }

        if (firstDecoderIdx < 0)
        {
            // Helper didn't emit a decoder (degenerate architecture) — fall
            // back to sequential.
            foreach (var layer in Layers) current = layer.Forward(current);
            return AsQuantiles(current, loc.Shape[0]);
        }

        // Encoder side: Reshape → Dense (patch) → encoder blocks → terminates
        // at the TransformerEncoderLayer + optional Dropout. The bridge Dense
        // (encoderHiddenDim → forecastHorizon·decoderHiddenDim) is the last
        // encoder-side layer before the decoder block starts.
        // Walk everything up to (but not including) the last Dense before the
        // first decoder layer — that Dense is the seed projection and needs a
        // pooled input. Identify it as `Layers[firstDecoderIdx - k]` where k
        // skips over intervening Dropouts.
        int seedDenseIdx = firstDecoderIdx - 1;
        while (seedDenseIdx >= 0 && Layers[seedDenseIdx] is not DenseLayer<T>)
            seedDenseIdx--;
        if (seedDenseIdx < 0)
            throw new InvalidOperationException("ChronosBolt layer stack missing encoder→decoder seed DenseLayer.");

        // 1–3: run patch embed + encoder stack (everything up to seed Dense).
        for (int i = 0; i < seedDenseIdx; i++)
            current = Layers[i].Forward(current);

        // At this point `current` is [B, numPatches, encoderHiddenDim] (or
        // [numPatches, encoderHiddenDim] when batch is 1 without a leading
        // batch axis).
        var encoderOutput = current;

        // 4: mean-pool encoder output over the patch axis (axis = Rank-2).
        int patchAxis = encoderOutput.Rank - 2;
        var pooled = Engine.ReduceMean(encoderOutput, new[] { patchAxis }, keepDims: false);

        // 5: decoder seed from pooled summary.
        var seed = Layers[seedDenseIdx].Forward(pooled);
        // Reshape seed from [B, forecastHorizon·decoderHiddenDim] to
        // [B, forecastHorizon, decoderHiddenDim]. Fall back to a rank-2 shape
        // when the leading batch dim isn't present.
        int decoderHiddenDim = _decoderHiddenDim;
        int forecastHorizon = _forecastHorizon;
        if (seed.Rank == 2)
            seed = Engine.Reshape(seed, new[] { seed.Shape[0], forecastHorizon, decoderHiddenDim });
        else if (seed.Rank == 1 && seed.Length == forecastHorizon * decoderHiddenDim)
            seed = Engine.Reshape(seed, new[] { forecastHorizon, decoderHiddenDim });

        current = seed;

        // 6: decoder layers with explicit cross-attention call —
        // Forward(decoder_input, encoder_output). Dropouts interleave; run
        // them single-input via Forward(x).
        for (int i = firstDecoderIdx; i < Layers.Count; i++)
        {
            var layer = Layers[i];
            if (layer is TransformerDecoderLayer<T> decLayer)
                current = decLayer.Forward(current, encoderOutput);
            else
                current = layer.Forward(current);
        }

        return AsQuantiles(current, loc.Shape[0]);
    }

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null) throw new InvalidOperationException("ONNX session is not initialized.");
        int batchSize = input.Rank > 1 ? input.Shape[0] : 1;
        int seqLen = input.Rank > 1 ? input.Shape[1] : input.Length;
        int features = input.Rank > 2 ? input.Shape[2] : 1;
        var inputData = new float[batchSize * seqLen * features];
        NumOps.ToFloatSpan(input.AsSpan().Slice(0, Math.Min(input.Length, inputData.Length)), inputData.AsSpan(0, Math.Min(input.Length, inputData.Length)));
        var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, new[] { batchSize, seqLen, features });
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("input", inputTensor) };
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

    #region Parameter Estimation

    private new int GetParameterCount()
    {
        int numPatches = _contextLength / _patchLength;
        long total = (long)_patchLength * _encoderHiddenDim + _encoderHiddenDim;

        // Encoder layers
        long perEncLayer = 4L * _encoderHiddenDim * _encoderHiddenDim + 4 * _encoderHiddenDim;
        perEncLayer += 2L * _encoderHiddenDim * (_encoderHiddenDim * 4) + _encoderHiddenDim + _encoderHiddenDim * 4;
        perEncLayer += 4L * _encoderHiddenDim;
        total += perEncLayer * _numEncoderLayers;

        // Decoder layers
        long perDecLayer = 4L * _decoderHiddenDim * _decoderHiddenDim + 4 * _decoderHiddenDim;
        perDecLayer += 4L * _decoderHiddenDim * _encoderHiddenDim; // cross-attention
        perDecLayer += 2L * _decoderHiddenDim * (_decoderHiddenDim * 4) + _decoderHiddenDim + _decoderHiddenDim * 4;
        perDecLayer += 6L * _decoderHiddenDim; // 3 layer norms
        total += perDecLayer * _numDecoderLayers;

        // Quantile head
        total += (long)_decoderHiddenDim * _forecastHorizon * _numQuantiles;

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
