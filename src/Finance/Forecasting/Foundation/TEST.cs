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
/// TEST — Text Prototype Aligned Embedding to Activate LLM's Ability for Time Series.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TEST generates text-prototype-aligned embeddings for time series by leveraging pretrained
/// language model knowledge. It translates seasonal/trend patterns into text descriptions
/// and aligns time series embeddings to these text prototypes via contrastive learning.
/// </para>
/// <para>
/// Training adds the paper's text-prototype-aligned contrast (Eq. 3) to the forecast loss: each patch embedding is drawn
/// toward the prototypes, and its coordinates on the prototype axes are contrasted with those of an augmented view and of
/// other patches (see <see cref="TESTOptions{T}.AlignmentWeight"/>).
/// </para>
/// <para><b>For Beginners:</b> TEST bridges the gap between language models and time series
/// by creating text descriptions of temporal patterns (like "rising trend with weekly
/// seasonality") and teaching the model to align numerical patterns with these descriptions.
/// This lets a language model understand time series without converting numbers to text,
/// combining the best of both worlds.</para>
/// <para>
/// <b>Reference:</b> Sun et al., "TEST: Text Prototype Aligned Embedding to Activate LLM's Ability for Time Series", 2024.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TEST model that aligns time series embeddings with text prototypes
/// // Bridges language models and time series via contrastive learning on pattern descriptions
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with text-prototype alignment
/// var model = new TEST&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TEST&lt;double&gt;(architecture, "test_model.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("TEST: Text Prototype Aligned Embedding for Time Series", "https://arxiv.org/abs/2308.08241")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001, Beta1 = 0.9, Beta2 = 0.999,
                Provenance = RecipeProvenance.Stated,
                Source = "Sun et al. 2023, Sec. 4: Adam with a learning rate of 0.001 and decay rates "
                        + "of (0.9, 0.999). The paper notes explicitly that no hyperparameter "
                        + "optimization was performed on the encoder hyperparameters.")]
public partial class TEST<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TESTOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _textEmbeddingDimension;
    private int _numLayers;
    private int _numHeads;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private int _numPrototypes;
    private double _alignmentWeight;

    // Draws the augmented view of every training step; seeded from Options.Seed when it is set.
    private readonly Random _trainingRandom = RandomHelper.CreateSecureRandom();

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
    /// <inheritdoc/>
    public override FoundationModelSize ModelSize => _modelSize;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a TEST model using a pretrained ONNX model.
    /// </summary>
    public TEST(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TESTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TESTOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a TEST model in native mode for training or fine-tuning.
    /// </summary>
    public TEST(
        NeuralNetworkArchitecture<T> architecture,
        TESTOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TESTOptions<T>();
        _options = options;
        Options = _options;
        if (options.Seed.HasValue) _trainingRandom = RandomHelper.CreateSeededRandom(options.Seed.Value);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(TESTOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.TextEmbeddingDimension, nameof(options.TextEmbeddingDimension));
        Guard.Positive(options.NumLayers, nameof(options.NumLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        Guard.Positive(options.NumPrototypes, nameof(options.NumPrototypes));
        if (options.AlignmentWeight < 0 || double.IsNaN(options.AlignmentWeight) || double.IsInfinity(options.AlignmentWeight))
            throw new ArgumentOutOfRangeException(nameof(options), "AlignmentWeight must be finite and non-negative.");

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _textEmbeddingDimension = options.TextEmbeddingDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _numPrototypes = options.NumPrototypes;
        _alignmentWeight = options.AlignmentWeight;
    }

    #endregion

    #region Initialization

    /// <inheritdoc/>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultTESTLayers(
                _contextLength, _forecastHorizon, _patchLength,
                _hiddenDimension, _textEmbeddingDimension, _numLayers, _numHeads,
                _numPrototypes, _dropout));
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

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
                { "NetworkType", "TEST" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "TextEmbeddingDimension", _textEmbeddingDimension },
                { "NumLayers", _numLayers },
                { "NumPrototypes", _numPrototypes },
                { "AlignmentWeight", _alignmentWeight },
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
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not null && quantiles.Length > 0)
            throw new NotSupportedException("TEST does not support quantile forecasting. Pass null for point forecasts.");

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
        => NormalizeInstanceReversibly(input, out _, out _);

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["PatchLength"] = NumOps.FromDouble(_patchLength),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumPrototypes"] = NumOps.FromDouble(_numPrototypes),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Text-Prototype Alignment

    /// <inheritdoc/>
    /// <remarks>
    /// The forecast loss plus <see cref="TESTOptions{T}.AlignmentWeight"/> times the text-prototype-aligned contrast of
    /// Sun et al. 2023 (Sec. 3.3, Eq. 3). The window's normalization and its augmented view are computed before the step
    /// and travel in its data, so a compiled plan replays each step on its own window and draws. With a zero weight, or
    /// with custom layers that hold no prototype bank, only the forecast loss is trained.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> expectedOutput)
    {
        int bank = Layers.FindIndex(layer => layer is PrototypeAlignmentLayer<T>);
        if (!_useNativeMode || _alignmentWeight <= 0 || bank < 0 || Layers[bank] is not PrototypeAlignmentLayer<T> prototypes) return null;

        Tensor<T> window;
        Vector<T> mean, std;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            window = NormalizeInstanceReversibly(input, out mean, out std).Contiguous();
        int batch = mean.Length;
        window = Engine.Reshape(window, new[] { batch, window.Length / batch });
        var loss = LossFunction;
        return new[]
        {
            new Training.TrainingObjective<T>(
                new[]
                {
                    window, expectedOutput, AugmentedView(window), new Tensor<T>(new[] { batch, 1 }, mean), new Tensor<T>(new[] { batch, 1 }, std),
                },
                data =>
                {
                    var embedding = RunLayers(data[0], 0, bank);
                    var forecast = RunLayers(embedding, bank, Layers.Count);
                    forecast = Engine.Reshape(forecast, new[] { batch, forecast.Length / batch });
                    forecast = Engine.TensorAdd(
                        Engine.TensorMultiply(forecast, Engine.TensorBroadcastTo(data[4], forecast.Shape.ToArray())),
                        Engine.TensorBroadcastTo(data[3], forecast.Shape.ToArray()));
                    if (forecast.Length == data[1].Length) forecast = Engine.Reshape(forecast, data[1].Shape.ToArray());
                    var supervised = Engine.Reshape(loss.ComputeTapeLoss(forecast, data[1]), new[] { 1 });
                    var alignment = TextPrototypeLoss(Engine, Tokens(embedding), Tokens(RunLayers(data[2], 0, bank)),
                        prototypes.GetTrainableParameters()[0]);
                    return Engine.TensorAdd(supervised, Engine.TensorMultiplyScalar(alignment, NumOps.FromDouble(_alignmentWeight)));
                }),
        };
    }

    private Tensor<T> RunLayers(Tensor<T> x, int from, int to)
    {
        for (int i = from; i < to; i++) x = Layers[i].Forward(x);
        return x;
    }

    // Every patch embedding of the batch as a row: the paper's minibatch of instances.
    private Tensor<T> Tokens(Tensor<T> embedding)
    {
        int width = embedding.Shape[embedding.Rank - 1];
        return Engine.Reshape(embedding, new[] { embedding.Length / width, width });
    }

    /// <summary>
    /// Eq. 3 for patch embeddings <c>[N, M]</c>, those of their augmented view and the text prototypes <c>[P, M]</c>, as
    /// means over the prototypes: minus the cosine similarity of embeddings and prototypes, plus the feature-wise contrast
    /// (Eq. 2) of the feature matrix <c>m = e · tpᵀ</c>, whose P columns are the embeddings' coordinates on the
    /// prototype axes. A column is drawn to its own column in the augmented view and away from its column over other
    /// patches (each row's negative is the next patch, which does not overlap it) and from every other column.
    /// </summary>
    /// <remarks>The prototypes are the pivots the encoder is moved toward, fixed embeddings in the paper, so this loss
    /// gives them no gradient. The paper names a temperature but states no value; the similarities are used as they are
    /// (temperature 1).</remarks>
    internal static Tensor<T> TextPrototypeLoss(IEngine engine, Tensor<T> embeddings, Tensor<T> augmented, Tensor<T> prototypes)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        var pivots = engine.TensorTranspose(engine.StopGradient(prototypes));                                   // [M, P]
        int rows = embeddings.Shape[0], features = pivots.Shape[1];
        Tensor<T> Unit(Tensor<T> x, int axis) => engine.TensorDivide(x, engine.TensorBroadcastTo(
            engine.TensorSqrt(engine.TensorAddScalar(engine.ReduceSum(engine.TensorSquare(x), new[] { axis }, true), ops.FromDouble(1e-12))),
            x.Shape.ToArray()));
        var similarity = engine.TensorMatMul(Unit(embeddings, 1), Unit(pivots, 0));                             // [N, P]
        var coordinates = engine.TensorMatMul(embeddings, pivots);                                              // [N, P]
        var others = rows == 1 ? coordinates : engine.TensorConcatenate(new[]
        {
            engine.TensorNarrow(coordinates, 0, 1, rows - 1), engine.TensorNarrow(coordinates, 0, 0, 1),
        }, 0);
        var anchor = Unit(coordinates, 0);
        var positive = Unit(engine.TensorMatMul(augmented, pivots), 0);
        var negative = Unit(others, 0);
        var toPositive = engine.ReduceSum(engine.TensorMultiply(anchor, positive), new[] { 0 }, false);          // [P]
        var toNegative = engine.ReduceSum(engine.TensorMultiply(anchor, negative), new[] { 0 }, false);          // [P]
        // Cosines are at most 1, so the exponentials need no shift. One pair of [P, P] matrices for the uniformity term.
        var columns = engine.TensorTranspose(anchor);
        var spread = engine.TensorLog(engine.ReduceSum(engine.TensorExp(engine.TensorConcatenate(new[]
        {
            engine.TensorMatMul(columns, positive), engine.TensorMatMul(columns, negative),
        }, 1)), new[] { 1 }, false));                                                                            // [P]
        var difference = engine.TensorSubtract(toNegative, toPositive);
        var uniformity = engine.TensorSubtract(spread, toPositive);
        var contrast = engine.TensorDivideScalar(
            engine.ReduceSum(engine.TensorAdd(difference, uniformity), new[] { 0 }, false), ops.FromDouble(features));
        return engine.TensorSubtract(engine.Reshape(contrast, new[] { 1 }),
            engine.Reshape(engine.ReduceMean(similarity, new[] { 0, 1 }, false), new[] { 1 }));
    }

    /// <summary>
    /// The positive instances of Sec. 3.1: each patch of the normalized window <c>[B, steps]</c> is replaced, with equal
    /// probability, by its weak augmentation (scaled and jittered) or its strong one (cut into segments that are shuffled,
    /// and jittered).
    /// </summary>
    /// <remarks>The paper gives no magnitudes; these are the defaults of Um et al. 2017 ("Data Augmentation of Wearable
    /// Sensor Data"), which introduced the transforms: jitter 0.05, scale 1 ± 0.1 and up to 4 segments.</remarks>
    private Tensor<T> AugmentedView(Tensor<T> window)
    {
        var source = window.Cast<double>().ToArray();
        var view = new double[source.Length];
        double Gaussian() => Math.Sqrt(-2.0 * Math.Log(1.0 - _trainingRandom.NextDouble())) * Math.Cos(2.0 * Math.PI * _trainingRandom.NextDouble());
        for (int start = 0; start < source.Length; start += _patchLength)
        {
            int length = Math.Min(_patchLength, source.Length - start);
            var order = Enumerable.Range(0, length).ToArray();
            double scale = 1.0;
            if (_trainingRandom.NextDouble() < 0.5) scale += 0.1 * Gaussian();
            else if (length > 1)
            {
                int segments = 2 + _trainingRandom.Next(Math.Min(4, length) - 1);
                order = Enumerable.Range(0, segments)
                    .Select(s => (Key: _trainingRandom.NextDouble(), From: s * length / segments, To: (s + 1) * length / segments))
                    .OrderBy(s => s.Key).SelectMany(s => Enumerable.Range(s.From, s.To - s.From)).ToArray();
            }
            for (int i = 0; i < length; i++) view[start + i] = scale * source[start + order[i]] + 0.05 * Gaussian();
        }
        return new Tensor<double>(view, window.Shape.ToArray()).Cast<T>();
    }

    #endregion

    #region Forward/Backward Pass

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        var normalized = NormalizeInstanceReversibly(input, out var revinMean, out var revinStd);
        var current = normalized;

        bool addedBatchDim = false;
        if (current.Rank == 1)
        {
            current = current.Reshape(new[] { 1, current.Length });
            addedBatchDim = true;
        }

        // Helper emits a flat, sequentially-composable Layers list
        // (Reshape → Dense(patch) → N × TransformerEncoderLayer
        // (+ optional Dropout) → per-patch Dense(alignment to text embed
        // space) → Flatten → Dense(head)).
        foreach (var layer in Layers)
            current = layer.Forward(current);

        if (addedBatchDim && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return DenormalizeInstance(current, revinMean, revinStd);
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

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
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

    #region Parameter Estimation

    private new int GetParameterCount()
    {
        int numPatches = _contextLength / _patchLength;
        int intermediateSize = _hiddenDimension * 4;
        long total = (long)_patchLength * _hiddenDimension + _hiddenDimension;

        long perLayer = 4L * _hiddenDimension * _hiddenDimension + 4 * _hiddenDimension;
        perLayer += 2L * _hiddenDimension * intermediateSize + _hiddenDimension + intermediateSize;
        perLayer += 4L * _hiddenDimension;
        total += perLayer * _numLayers;

        // Alignment projection
        total += (long)_hiddenDimension * _textEmbeddingDimension + _textEmbeddingDimension;
        // Text prototypes
        total += (long)_numPrototypes * _textEmbeddingDimension;
        // Forecast head
        total += (long)_textEmbeddingDimension * _forecastHorizon;

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
