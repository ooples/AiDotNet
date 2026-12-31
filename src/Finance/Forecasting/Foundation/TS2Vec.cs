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
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// TS2Vec — Contrastive Learning of Universal Time Series Representations.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TS2Vec learns universal time series representations via hierarchical contrastive learning
/// across augmented context views, producing contextual representations at arbitrary granularities.
/// It uses a dilated CNN encoder with temporal and instance contrastive losses.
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

    // Draws the crops and masks of each training step.
    private readonly Random _trainingRandom = RandomHelper.CreateSecureRandom();

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TS2VecOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _hiddenDimension;
    private int _outputDimension;
    private int _numLayers;
    private double _dropout;
    private double _temporalContrastiveWeight;
    private double _instanceContrastiveWeight;

    // Per-instance RevIN statistics (Kim et al. 2022, "Reversible Instance
    // Normalization"). ApplyInstanceNormalization removes each series' mean/std;
    // the forecast head output must be denormalized with the same stats so the
    // forecast tracks the input's level. Without the reverse step, level-shifted
    // (e.g. constant) inputs collapse to an identical normalized forecast.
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
    /// Creates a TS2Vec model using a pretrained ONNX model.
    /// </summary>
    public TS2Vec(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TS2VecOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0) // The authors do not clip (ts2vec.py, fit).
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TS2VecOptions<T>();
        options.Validate();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? CreatePublishedOptimizer();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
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
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 0.0) // The authors do not clip (ts2vec.py, fit).
    {
        options ??= new TS2VecOptions<T>();
        options.Validate();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreatePublishedOptimizer();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
        if ((options.Seed ?? UsedSeed) is int seed) _trainingRandom = RandomHelper.CreateSeededRandom(seed);
        InitializeLayers();
    }

    private void CopyOptionsToFields(TS2VecOptions<T> options)
    {
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _outputDimension = options.OutputDimension;
        _numLayers = options.NumLayers;
        _dropout = options.DropoutRate;
        _temporalContrastiveWeight = options.TemporalContrastiveWeight;
        _instanceContrastiveWeight = options.InstanceContrastiveWeight;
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
            Layers.Add(new Ts2VecNetwork<T>(_contextLength, _hiddenDimension, _outputDimension, _numLayers, _forecastHorizon, _dropout));
        }
    }

    /// <summary>
    /// The authors' encoder, or null for custom layers and for a file saved before it was used: such a file holds its own
    /// dense layers, which keep answering as they did.
    /// </summary>
    private Ts2VecNetwork<T>? Network => Layers.Count == 1 ? Layers[0] as Ts2VecNetwork<T> : null;

    /// <summary>
    /// AdamW at 1e-3 with PyTorch's defaults (betas 0.9 and 0.999, weight decay 0.01) and no clipping, as in the authors'
    /// ts2vec.py.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePublishedOptimizer()
        => new AdamWOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamWOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = 1e-3,
            WeightDecay = 0.01,
            EnableGradientClipping = false,
        });

    #endregion

    #region Contrastive Training

    /// <summary>
    /// Two overlapping crops [B, L, 1] of a batch of windows, their timestamp masks, and the steps they share: the last of
    /// the first crop, the first of the second.
    /// </summary>
    internal sealed record Views(Tensor<T> First, Tensor<T> FirstMask, Tensor<T> Second, Tensor<T> SecondMask, int Overlap);

    /// <summary>
    /// The training step: the hierarchical contrastive loss trains the encoder on two random crops of the window, and the
    /// forecast loss trains the linear forecast on the encoder's representation without reaching the encoder, which the
    /// authors have finished training when they fit their forecast.
    /// </summary>
    /// <inheritdoc/>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode || Network is not { } network) return null;

        Tensor<T> window, mean, std;
        using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            window = AsWindows(NormalizeInstanceReversibly(input, DefaultRevInEpsilon, out mean, out std)).Contiguous();
        int batch = window.Shape[0];
        var views = DrawViews(window);
        var loss = LossFunction;
        double instance = _instanceContrastiveWeight, temporal = _temporalContrastiveWeight;
        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { window, target, mean, std, views.First, views.FirstMask, views.Second, views.SecondMask },
                data =>
                {
                    Tensor<T> representation;
                    using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
                        representation = network.Encode(data[0], mask: null, dropout: 0.0);
                    var forecast = Engine.Reshape(network.Forecast(representation), new[] { batch, _forecastHorizon });
                    forecast = DenormalizeInstance(forecast, data[2], data[3]);
                    if (forecast.Length == data[1].Length) forecast = Engine.Reshape(forecast, data[1].Shape.ToArray());
                    var supervised = Engine.Reshape(loss.ComputeTapeLoss(forecast, data[1]), new[] { 1 });
                    return Engine.TensorAdd(supervised, network.ContrastiveLoss(
                        data[4], data[5], data[6], data[7], views.Overlap, instance, temporal));
                })
            {
                EagerReason = "TS2Vec crops every step's windows to a new length.",
            },
        };
    }

    /// <inheritdoc/>
    private protected override bool AccumulatesDeclaredObjective => _useNativeMode && Network is not null;

    /// <summary>
    /// The random crops of ts2vec.py's fit and the binomial timestamp masks (p = 0.5) of its encoder: an overlap of at
    /// least two steps, extended to the left for the first crop and to the right for the second, and shifted for each
    /// series by an offset of its own.
    /// </summary>
    internal virtual Views DrawViews(Tensor<T> window)
    {
        int batch = window.Shape[0], length = window.Shape[1];
        int overlap = _trainingRandom.Next(2, length + 1);
        int left = _trainingRandom.Next(length - overlap + 1), right = left + overlap;
        int outerLeft = _trainingRandom.Next(left + 1), outerRight = _trainingRandom.Next(right, length + 1);
        var offsets = new int[batch];
        for (int i = 0; i < batch; i++) offsets[i] = _trainingRandom.Next(-outerLeft, length - outerRight + 1);

        Tensor<T> Crop(int start, int count)
        {
            var valuesSpan = window.AsSpan();
            var crop = new T[batch * count];
            var cropSpan = crop.AsSpan();
            for (int i = 0; i < batch; i++)
                valuesSpan.Slice((i * length) + offsets[i] + start, count).CopyTo(cropSpan.Slice(i * count, count));
            return new Tensor<T>(crop, new[] { batch, count, 1 });
        }
        T zero = NumOps.Zero, one = NumOps.One;
        Tensor<T> Mask(int count)
        {
            var mask = new T[batch * count];
            for (int i = 0; i < mask.Length; i++) mask[i] = _trainingRandom.Next(2) == 0 ? zero : one;
            return new Tensor<T>(mask, new[] { batch, count, 1 });
        }
        return new Views(Crop(outerLeft, right - outerLeft), Mask(right - outerLeft),
            Crop(left, outerRight - left), Mask(outerRight - left), overlap);
    }

    // [context], [B, context] or [B, context, 1] as [B, context, 1].
    private Tensor<T> AsWindows(Tensor<T> series)
    {
        if (series.Length % _contextLength != 0 || (series.Rank > 1 && series.Shape[1] != _contextLength))
            throw new ArgumentException(
                $"TS2Vec reads windows of {_contextLength} steps; got [{string.Join(", ", series.Shape.ToArray())}].", nameof(series));
        return Engine.Reshape(series, new[] { series.Rank > 1 ? series.Shape[0] : 1, _contextLength, 1 });
    }

    #endregion

    #region NeuralNetworkBase Overrides

    // Files of earlier releases also list the layers of Layers under these names, without a copy of their weights. Forward runs
    // the layers of such a file from Layers.
    private protected override bool IsUnusedSavedLayerGroup(string stableId)
        => stableId is "AiDotNet.Finance.Forecasting.Foundation.TS2Vec<T>::_inputProjection"
            or "AiDotNet.Finance.Forecasting.Foundation.TS2Vec<T>::_encoderLayers"
            or "AiDotNet.Finance.Forecasting.Foundation.TS2Vec<T>::_outputProjection"
            or "AiDotNet.Finance.Forecasting.Foundation.TS2Vec<T>::_forecastHead"
            || base.IsUnusedSavedLayerGroup(stableId);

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
                { "NetworkType", "TS2Vec" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "HiddenDimension", _hiddenDimension },
                { "OutputDimension", _outputDimension },
                { "NumLayers", _numLayers },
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
        => NormalizeInstanceReversibly(input, DefaultRevInEpsilon, out _revinMean, out _revinStd);

    /// <summary>
    /// RevIN reverse step: restores each instance's mean/std to the forecast so it
    /// is expressed on the input's original scale (Kim et al. 2022). The forecast
    /// rows align with the instances normalized in <see cref="ApplyInstanceNormalization"/>.
    /// </summary>
    private Tensor<T> DenormalizeForecast(Tensor<T> forecast)
    {
        int batch = forecast.Shape.Length > 1 ? forecast.Shape[0] : 1;
        if (_revinMean is null || _revinStd is null || _revinMean.Length != batch || forecast.Length % batch != 0)
            return forecast;

        return DenormalizeInstance(forecast, _revinMean, _revinStd);
    }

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
        var normalized = ApplyInstanceNormalization(SqueezeUnivariateFeatureAxis(input));
        var current = normalized;

        bool addedBatchDim = false;
        if (current.Rank == 1)
        {
            current = current.Reshape(new[] { 1, current.Length });
            addedBatchDim = true;
        }

        if (Network is { } network)
        {
            current = Engine.Reshape(network.Forward(AsWindows(current)), new[] { current.Shape[0], _forecastHorizon });
        }
        else
        {
            foreach (var layer in Layers)
                current = layer.Forward(current);
        }

        // RevIN reverse: put the forecast back on the input's scale so distinct
        // input levels yield distinct forecasts (the encoder sees only the
        // mean/std-normalized series).
        current = DenormalizeForecast(current);

        if (addedBatchDim && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return current;
    }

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
