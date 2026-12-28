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
using AiDotNet.Validation;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Kronos — Foundation Model for the Language of Financial Markets.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Kronos is a decoder-only foundation model pre-trained on 12B+ K-line (candlestick) records
/// across 45 global exchanges. It natively understands OHLCV (Open, High, Low, Close, Volume)
/// candlestick patterns for financial market forecasting.
/// </para>
/// <para><b>For Beginners:</b> Kronos is a foundation model built specifically for financial
/// markets. It was trained on over 12 billion candlestick records from 45 exchanges worldwide,
/// so it natively understands the language of stock charts (open, high, low, close, volume).
/// Think of it as a model that has "read" every trading chart in history and can predict what
/// comes next based on patterns it has learned.</para>
/// <para>
/// <b>Reference:</b> "Kronos: A Foundation Model for the Language of Financial Markets", 2025.
/// https://arxiv.org/abs/2508.02739
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a Kronos foundation model for financial market forecasting
/// // Pre-trained on 12B+ candlestick records across 45 global exchanges
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 5, inputDepth: 1, outputSize: 24);
///
/// // Training mode with OHLCV-native decoder-only architecture
/// var model = new Kronos&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new Kronos&lt;double&gt;(architecture, "kronos.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("Kronos: A Foundation Model for the Language of Financial Markets", "https://arxiv.org/abs/2508.02739", Year = 2025, Authors = "Yu Shi, Zongliang Fu, Shuo Chen, Bohan Zhao, Wei Xu, Changshui Zhang, Jian Li")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[PaperOptimizer(OptimizerKind.AdamW, LearningRate = 5e-4, ReferenceBatchSize = 256,
                MinLearningRate = 0,
                Schedule = LearningRateSchedulerType.CosineAnnealing,
                Source = "Shi et al. 2025, Sec. 4: all models are trained with a batch size of 256 and "
                        + "a learning rate of 5e-4, under a cosine learning rate schedule with a linear "
                        + "warm-up phase. The paper writes Adam in one place and AdamW with the "
                        + "Loshchilov and Hutter 2017 citation in another; the citation settles it as "
                        + "AdamW. The warm-up length is not stated, so none is declared.")]
public partial class Kronos<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly KronosOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private int _intermediateSize;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private int _numCandlestickFeatures;

    // Per-feature RevIN statistics (Kim et al. 2022). The input is a single
    // multivariate OHLCV series [contextLength, numFeatures]; each feature is
    // normalized over the time axis and the forecast is denormalized with the
    // same per-feature stats so level-shifted inputs yield distinct forecasts.
    [Scratch]
    private Tensor<T>? _revinMean;
    [Scratch]
    private Tensor<T>? _revinStd;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => _numCandlestickFeatures;
    /// <inheritdoc/>
    public override int PatchSize => _patchLength;
    /// <inheritdoc/>
    public override int Stride => _patchLength;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => false;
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
    /// Creates a Kronos model using a pretrained ONNX model.
    /// </summary>
    public Kronos(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        KronosOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new KronosOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a Kronos model in native mode for training or fine-tuning.
    /// </summary>
    public Kronos(
        NeuralNetworkArchitecture<T> architecture,
        KronosOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new KronosOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(KronosOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.NumLayers, nameof(options.NumLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _intermediateSize = options.IntermediateSize;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;
        _numCandlestickFeatures = options.NumCandlestickFeatures;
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultKronosLayers(
                _contextLength, _forecastHorizon, _patchLength,
                _hiddenDimension, _numLayers, _numHeads, _intermediateSize,
                _numCandlestickFeatures, _dropout));
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // As in ForecastCore: the native core reads its input as one series, so a [B, L, F] batch goes row by row.
        if (_useNativeMode && input.Rank == 3 && input.Shape[0] > 1)
            return PredictEachRow(input, PredictCore);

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
                { "NetworkType", "Kronos" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "NumCandlestickFeatures", _numCandlestickFeatures },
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
        // The native core treats its input as ONE series, so a [B, L, F] batch is forecast row by row: one forecast
        // per row, each equal to that row's forecast alone (#3004 item 5).
        if (_useNativeMode && historicalData.Rank == 3 && historicalData.Shape[0] > 1)
            return PredictEachRow(historicalData, row => ForecastCore(row, quantiles));

        if (quantiles is not null && quantiles.Length > 0)
            throw new NotSupportedException("Kronos does not support quantile forecasting. Pass null for point forecasts.");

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
        // Each instance of a [batch, steps, features] input is normalized by its own statistics, over time only:
        // pooling the reduction over the batch as well made a row's normalization depend on the other rows (#3027).
        => NormalizePerInstanceFeatureOnTape(
            input, input.Rank > 1 ? input.Shape[input.Rank - 1] : 1, DefaultRevInEpsilon, out _revinMean, out _revinStd);

    /// <summary>
    /// RevIN reverse step (Kim et al. 2022): restores each feature's mean/std to
    /// the forecast (laid out [..., numFeatures]) so it is on the input's original
    /// scale. Tape-connected (Engine broadcast ops) so the forecast head keeps its
    /// gradients.
    /// </summary>
    private Tensor<T> DenormalizeForecast(Tensor<T> forecast)
    {
        if (_revinMean is null || _revinStd is null)
            return forecast;
        int rowWidth = _revinMean.Shape[0] * _revinMean.Shape[_revinMean.Rank - 1];
        if (rowWidth <= 0 || forecast.Length % rowWidth != 0)
            return forecast;

        // Each instance's forecast gets that instance's own per-feature mean and std back.
        return DenormalizePerInstanceFeature(forecast, _revinMean, _revinStd);
    }

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumCandlestickFeatures"] = NumOps.FromDouble(_numCandlestickFeatures),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        // Kronos (financial decoder-only model). Helper emits a flat
        // sequentially-composable layers list: Reshape → Dense(patch) → N ×
        // TransformerEncoderLayer (+ optional Dropout) → Flatten →
        // Dense(head). ForwardNative is a straight sequential dispatch.
        var current = ApplyInstanceNormalization(input);

        // Flatten the whole (possibly multivariate) series into a single batch row
        // [1, contextLength*numFeatures] so the patch ReshapeLayer reshapes the
        // entire sequence into [numPatches, patchLength*numFeatures]. Previously a
        // [contextLength, numFeatures] input left the leading time dimension intact,
        // which the ReshapeLayer mis-read as a batch axis and threw on.
        bool flattened = !(current.Rank == 2 && current.Shape[0] == 1);
        if (flattened)
            current = current.Reshape(new[] { 1, current.Length });

        foreach (var layer in Layers)
            current = layer.Forward(current);

        // RevIN reverse: put the forecast back on the input's per-feature scale.
        current = DenormalizeForecast(current);

        if (flattened && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return current;
    }

    /// <summary>
    /// Captures per-layer activations of the native forward. Mirrors <see cref="ForwardNative"/>'s
    /// RevIN + flatten-to-[1, contextLength*numFeatures] preprocessing so the leading patch
    /// ReshapeLayer receives the batched, flattened sequence it expects — the base walk fed the raw
    /// [contextLength, numFeatures] input straight in and the ReshapeLayer threw on the mis-read axes.
    /// </summary>
    public override System.Collections.Generic.Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));

        var activations = new System.Collections.Generic.Dictionary<string, Tensor<T>>();
        if (!_useNativeMode || Layers.Count == 0)
            return activations;

        var current = ApplyInstanceNormalization(input);
        if (!(current.Rank == 2 && current.Shape[0] == 1))
            current = current.Reshape(new[] { 1, current.Length });

        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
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

    #region Parameter Estimation

    private new int GetParameterCount()
    {
        int numPatches = _contextLength / _patchLength;
        long total = (long)_patchLength * _numCandlestickFeatures * _hiddenDimension + _hiddenDimension;

        long perLayer = 4L * _hiddenDimension * _hiddenDimension + 4 * _hiddenDimension;
        perLayer += 2L * _hiddenDimension * _intermediateSize + _hiddenDimension + _intermediateSize;
        perLayer += 4L * _hiddenDimension;
        total += perLayer * _numLayers;

        total += 2L * _hiddenDimension;
        total += (long)numPatches * _hiddenDimension * _forecastHorizon * _numCandlestickFeatures;

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
