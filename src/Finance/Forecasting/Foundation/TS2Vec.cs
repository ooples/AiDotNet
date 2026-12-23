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
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Helpers;
using AiDotNet.TimeSeries;
using AiDotNet.Validation;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// TS2Vec — Contrastive Learning of Universal Time Series Representations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TS2Vec projects each time step (all variables together), masks random steps of that projection while training,
/// and encodes it with a stack of dilated convolutions. Two overlapping crops of every series are encoded; at each
/// time scale, the same step in both crops is pulled together, and pushed away from the other steps of the series
/// (temporal contrast) and from the same step of the other series in the batch (instance contrast).
/// </para>
/// <para>
/// A forecast is a linear map of the last time step's representation. As in the paper, only the contrastive losses
/// train the encoder and only the forecast error trains the linear map; here both happen in the same training step.
/// </para>
/// <para><b>For Beginners:</b> TS2Vec creates a universal "fingerprint" for time series data
/// at any time scale. It works by showing the model two different views of the same data
/// (like seeing a city from two angles) and training it to recognize they represent the same
/// thing. The resulting representations can be used for forecasting, classification, or
/// anomaly detection without task-specific retraining.</para>
/// <para>
/// <b>Reference:</b> Yue et al., "TS2Vec: Towards Universal Representation of Time Series", AAAI 2022.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TS2Vec model for universal time series representation learning
/// // Hierarchical contrastive learning produces contextual representations at any granularity
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with dilated CNN encoder and contrastive objectives
/// var model = new TS2Vec&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TS2Vec&lt;double&gt;(architecture, "ts2vec.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("TS2Vec: Towards Universal Representation of Time Series", "https://arxiv.org/abs/2106.10466", Year = 2022, Authors = "Zhihan Yue, Yujing Wang, Juanyong Duan, Tianmeng Yang, Congrui Huang, Yunhai Tong, Bixiong Xu")]
public partial class TS2Vec<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TS2VecOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _numFeatures = 1;
    private int _hiddenDimension;
    private int _outputDimension;
    private int _numLayers;
    private double _dropout;
    private double _temporalContrastiveWeight;
    private double _instanceContrastiveWeight;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;
    /// <inheritdoc/>
    public override int PatchSize => 1;
    /// <inheritdoc/>
    public override int Stride => 1;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => _numFeatures == 1;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TS2Vec model using a pretrained ONNX model.
    /// </summary>
    public TS2Vec(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TS2VecOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TS2VecOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? CreateDefaultOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a TS2Vec model in native mode for training or fine-tuning.
    /// </summary>
    public TS2Vec(
        NeuralNetworkArchitecture<T> architecture,
        TS2VecOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0)
    {
        options ??= new TS2VecOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateDefaultOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(TS2VecOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.NumFeatures, nameof(options.NumFeatures));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.OutputDimension, nameof(options.OutputDimension));
        Guard.InRange(options.NumLayers, 0, LayerHelper<T>.MaxTS2VecBlocks, nameof(options.NumLayers));
        Guard.NonNegative(options.TemporalContrastiveWeight, nameof(options.TemporalContrastiveWeight));
        Guard.NonNegative(options.InstanceContrastiveWeight, nameof(options.InstanceContrastiveWeight));
        _contextLength = options.ContextLength;
        _numFeatures = options.NumFeatures;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _outputDimension = options.OutputDimension;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _temporalContrastiveWeight = options.TemporalContrastiveWeight;
        _instanceContrastiveWeight = options.InstanceContrastiveWeight;
    }

    // The official training: AdamW with a learning rate of 1e-3 and its default weight decay of 0.01.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 1e-3, WeightDecay = 0.01, EnableGradientClipping = false });

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            int expected = HeadIndex + 1;
            if (Architecture.Layers.Count != expected)
                throw new ArgumentException(
                    $"TS2Vec with {_numLayers} hidden blocks needs {expected} layers (the step projection, two convolutions per "
                    + $"block and three for the output block, the dropout when DropoutRate is above 0, and the forecast head) but got {Architecture.Layers.Count}.");
            Layers.AddRange(Architecture.Layers);
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTS2VecLayers(
                _contextLength, _forecastHorizon * _numFeatures, _hiddenDimension,
                _outputDimension, _numLayers, _dropout));
        }
    }

    // Layers holds, in order: the step projection, two convolutions per hidden block, the output block's two
    // convolutions and its residual projection, the dropout (when there is one) and the forecast head.
    private int DropoutIndex => 1 + 2 * _numLayers + 3;

    private int HeadIndex => DropoutIndex + (_dropout > 0 ? 1 : 0);

    /// <inheritdoc/>
    /// <remarks>
    /// The convolutions are sized when they are built. The step projection reads one time step and the head one
    /// representation, neither of which the walk over the architecture's input shape would give them.
    /// </remarks>
    protected override void ResolveLazyLayerShapes()
    {
        if (!_useNativeMode || LayerShapesResolved || Layers.Count == 0) return;
        (Layers[0] as LayerBase<T>)?.ResolveShapesOnly(new[] { _numFeatures });
        (Layers[HeadIndex] as LayerBase<T>)?.ResolveShapesOnly(new[] { _outputDimension });
        MarkLayerShapesResolved();
    }

    /// <inheritdoc/>
    /// <remarks>TS2Vec adds residuals between its layers and swaps the time and channel axes around them.</remarks>
    private protected override bool ForwardIsLayerChain => false;

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);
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
                { "NetworkType", "TS2Vec" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "NumFeatures", _numFeatures },
                { "HiddenDimension", _hiddenDimension },
                { "OutputDimension", _outputDimension },
                { "NumLayers", _numLayers },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        return _useNativeMode ? ForwardNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        var predictions = new List<Tensor<T>>();
        var currentInput = _numFeatures > 1 ? AsSeriesBatch(input, _contextLength, _numFeatures) : input;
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
        => NormalizePerInstanceFeatureOnTape(
            AsSeriesBatch(input, _contextLength, _numFeatures), _numFeatures, DefaultRevInEpsilon, out _, out _);

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["OutputDimension"] = NumOps.FromDouble(_outputDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var forecast = ForecastFromSeries(AsSeriesBatch(input, _contextLength, _numFeatures), trainEncoder: true);
        if (_numFeatures > 1) return forecast;
        return Engine.Reshape(
            forecast, input.Rank == 1 ? new[] { _forecastHorizon } : new[] { forecast.Shape[0], _forecastHorizon });
    }

    /// <summary>[batch, steps, features] to its [batch, horizon, features] forecast on the input's scale.</summary>
    /// <param name="series">The context windows.</param>
    /// <param name="trainEncoder">False to stop the forecast error at the linear head, as the paper trains it.</param>
    private Tensor<T> ForecastFromSeries(Tensor<T> series, bool trainEncoder)
    {
        var normalized = NormalizePerInstanceFeatureOnTape(series, _numFeatures, DefaultRevInEpsilon, out var mean, out var std);
        // The last step's representation sees nothing after it, so it summarizes the whole context (Sec. 4.2).
        var last = LastTimeStep(Encode(normalized, stepMask: null));
        var forecast = Layers[HeadIndex].Forward(trainEncoder ? last : Engine.StopGradient(last));
        return DenormalizePerInstanceFeature(
            Engine.Reshape(forecast, new[] { series.Shape[0], _forecastHorizon, _numFeatures }), mean, std);
    }

    /// <summary>
    /// The encoder: [batch, steps, features] to [batch, steps, OutputDimension], one representation per time step.
    /// </summary>
    /// <param name="series">The normalized series, of any length.</param>
    /// <param name="stepMask">[batch, steps, 1] with 0 for the steps whose projection is hidden, or null for none. The
    /// contrastive views pass one; they also get the dropout on the representation.</param>
    private Tensor<T> Encode(Tensor<T> series, Tensor<T>? stepMask)
    {
        var latent = Layers[0].Forward(series);
        if (stepMask is not null) latent = Engine.TensorMultiply(latent, stepMask);
        var hidden = Engine.TensorPermute(latent, new[] { 0, 2, 1 }).Contiguous();

        // Block i: GELU, convolution, GELU, convolution, both dilated by 2^i, plus the residual. Only the output block
        // changes the width, so only it projects its residual.
        for (int block = 0; block <= _numLayers; block++)
        {
            int first = 1 + 2 * block;
            var residual = block == _numLayers ? Layers[first + 2].Forward(hidden) : hidden;
            var convolved = Layers[first].Forward(Engine.GELU(hidden));
            convolved = Layers[first + 1].Forward(Engine.GELU(convolved));
            hidden = Engine.TensorAdd(convolved, residual);
        }

        if (stepMask is not null && _dropout > 0) hidden = Layers[DropoutIndex].Forward(hidden);
        return Engine.TensorPermute(hidden, new[] { 0, 2, 1 }).Contiguous();
    }

    #endregion

    #region Training

    // One stream of crops and masks for the model's life: seeded from the options when a seed is set.
    private Random TrainingRandom => _trainingRandom ??= _options.Seed.HasValue
        ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
        : RandomHelper.CreateSecureRandom();

    private Random? _trainingRandom;

    /// <inheritdoc/>
    /// <remarks>
    /// The hierarchical contrastive loss trains the encoder and the caller's loss on the forecast trains the head. The
    /// crops and masks are drawn here and travel as the step's data, so a compiled plan replays each step's own draws.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        var series = AsSeriesBatch(input, _contextLength, _numFeatures);
        int batch = series.Shape[0];
        int horizonWidth = _forecastHorizon * _numFeatures;
        if (target.Length != batch * horizonWidth)
            throw new ArgumentException(
                $"TS2Vec forecasts {_forecastHorizon} steps of {_numFeatures} features for each of the {batch} series, but the "
                + $"target is [{string.Join(", ", target._shape)}].", nameof(target));

        var data = new List<Tensor<T>> { series, Engine.Reshape(target.Contiguous(), new[] { batch, horizonWidth }) };

        // One series alone has no other series to contrast with, and one step no other step.
        bool contrast = _contextLength > 1
            && (_temporalContrastiveWeight > 0 || (_instanceContrastiveWeight > 0 && batch > 1));
        if (contrast) AddContrastiveViews(series, data);

        Tensor<T> Loss(IReadOnlyList<Tensor<T>> step)
        {
            var forecast = Engine.Reshape(ForecastFromSeries(step[0], trainEncoder: false), new[] { batch, horizonWidth });
            var forecastLoss = LossFunction.ComputeTapeLoss(forecast, step[1]);
            if (!contrast) return forecastLoss;

            int overlap = step[6].Shape[0];
            var first = Encode(step[2], step[3]);
            var second = Encode(step[4], step[5]);
            var contrastive = HierarchicalContrastiveLoss(
                Engine.TensorNarrow(first, 1, first.Shape[1] - overlap, overlap).Contiguous(),
                Engine.TensorNarrow(second, 1, 0, overlap).Contiguous());
            return Engine.TensorAdd(forecastLoss, Engine.Reshape(contrastive, forecastLoss._shape));
        }

        return new[]
        {
            new Training.TrainingObjective<T>(data, Loss)
            {
                Parameters = () => Training.TapeTrainingStep<T>.CollectParameters(
                    contrast ? Layers : new List<ILayer<T>> { Layers[HeadIndex] }),
            },
        };
    }

    /// <summary>
    /// Draws the two overlapping crops of every series and their step masks (Sec. 3.2) and adds them to the step's data:
    /// first crop, its mask, second crop, its mask, and a vector as long as the overlap. The first crop ends where the
    /// overlap ends and the second starts where it starts.
    /// </summary>
    private void AddContrastiveViews(Tensor<T> windows, List<Tensor<T>> data)
    {
        using var noGrad = new NoGradScope<T>();
        var random = TrainingRandom;
        int batch = windows.Shape[0], steps = _contextLength;
        var series = NormalizePerInstanceFeatureOnTape(windows, _numFeatures, DefaultRevInEpsilon, out _, out _).Contiguous();

        int overlap = random.Next(2, steps + 1);
        int left = random.Next(steps - overlap + 1);
        int right = left + overlap;
        int outerLeft = random.Next(left + 1);
        int outerRight = random.Next(right, steps + 1);

        // Each series is read at its own shift of the same crops.
        var shifts = new int[batch];
        for (int b = 0; b < batch; b++) shifts[b] = random.Next(-outerLeft, steps - outerRight + 1);

        data.Add(CropEachSeries(series, shifts, outerLeft, right - outerLeft));
        data.Add(RandomStepMask(random, batch, right - outerLeft));
        data.Add(CropEachSeries(series, shifts, left, outerRight - left));
        data.Add(RandomStepMask(random, batch, outerRight - left));
        // The overlap decides how many scales the loss has. As a shape in the data it is part of the compiled plan's key.
        data.Add(new Tensor<T>(new[] { overlap }));
    }

    private Tensor<T> CropEachSeries(Tensor<T> series, int[] shifts, int start, int length)
    {
        int batch = series.Shape[0], steps = series.Shape[1], features = series.Shape[2];
        var crops = new Tensor<T>(new[] { batch, length, features });
        for (int b = 0; b < batch; b++)
            series.AsSpan().Slice((b * steps + shifts[b] + start) * features, length * features)
                .CopyTo(crops.Data.Span.Slice(b * length * features, length * features));
        return crops;
    }

    // Each step is kept with probability one half.
    private static Tensor<T> RandomStepMask(Random random, int batch, int steps)
    {
        var keep = new double[batch * steps];
        for (int i = 0; i < keep.Length; i++) keep[i] = random.Next(2);
        return new Tensor<T>(new[] { batch, steps, 1 }, ArimaEstimation.ToVector<T>(keep));
    }

    /// <summary>
    /// The hierarchical contrastive loss of two views' representations of the same steps, [batch, steps, width] (Sec.
    /// 3.3, Algorithm 1): both contrasts at every time scale, max-pooling two steps into one in between, averaged over
    /// the scales.
    /// </summary>
    private Tensor<T> HierarchicalContrastiveLoss(Tensor<T> first, Tensor<T> second)
    {
        int batch = first.Shape[0];
        var terms = new List<Tensor<T>>();
        int scales = 0;
        T instanceWeight = NumOps.FromDouble(_instanceContrastiveWeight);
        T temporalWeight = NumOps.FromDouble(_temporalContrastiveWeight);
        while (true)
        {
            int steps = first.Shape[1];
            if (_instanceContrastiveWeight > 0 && batch > 1)
            {
                var perStep = Engine.TensorPermute(
                    Engine.TensorConcatenate(new[] { first, second }, 0), new[] { 1, 0, 2 }).Contiguous();
                terms.Add(Engine.TensorMultiplyScalar(ContrastPairs(perStep), instanceWeight));
            }

            if (_temporalContrastiveWeight > 0 && steps > 1)
            {
                var perSeries = Engine.TensorConcatenate(new[] { first, second }, 1);
                terms.Add(Engine.TensorMultiplyScalar(ContrastPairs(perSeries), temporalWeight));
            }

            scales++;
            if (steps == 1) break;
            first = HalveSteps(first);
            second = HalveSteps(second);
        }

        var total = terms[0];
        for (int i = 1; i < terms.Count; i++) total = Engine.TensorAdd(total, terms[i]);
        return Engine.TensorMultiplyScalar(total, NumOps.FromDouble(1.0 / scales));
    }

    // Max pooling of width and stride 2 over the steps; an odd last step is dropped.
    private Tensor<T> HalveSteps(Tensor<T> representations)
    {
        int batch = representations.Shape[0], half = representations.Shape[1] / 2, width = representations.Shape[2];
        var pairs = Engine.Reshape(
            Engine.TensorNarrow(representations, 1, 0, 2 * half).Contiguous(), new[] { batch, half, 2, width });
        return Engine.ReduceMax(pairs, new[] { 2 }, keepDims: false);
    }

    /// <summary>
    /// [groups, 2n, width], where rows i and i + n are the two views of the same thing: the mean cross-entropy of picking
    /// a row's other view among all the other rows of its group, by dot product.
    /// </summary>
    private Tensor<T> ContrastPairs(Tensor<T> rows)
    {
        int groups = rows.Shape[0], count = rows.Shape[1], pairs = count / 2;
        var itself = new double[count * count];
        var otherView = new double[count * count];
        for (int i = 0; i < count; i++)
        {
            itself[i * count + i] = -1e9;
            otherView[i * count + (i + pairs) % count] = -1.0 / ((double)groups * count);
        }

        var similarity = Engine.TensorBatchMatMul(rows, Engine.TensorPermute(rows, new[] { 0, 2, 1 }).Contiguous());
        var withoutItself = Engine.TensorAdd(
            similarity, new Tensor<T>(new[] { 1, count, count }, ArimaEstimation.ToVector<T>(itself)));
        return Engine.ReduceSum(
            Engine.TensorMultiply(
                Engine.TensorLogSoftmax(withoutItself, axis: 2),
                new Tensor<T>(new[] { 1, count, count }, ArimaEstimation.ToVector<T>(otherView))),
            new[] { 0, 1, 2 }, keepDims: false);
    }

    #endregion

    #region ONNX

    /// <inheritdoc />
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession == null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        int batchSize = input.Shape[0];
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length;
        int features = input.Shape.Length > 2 ? input.Shape[2] : 1;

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
