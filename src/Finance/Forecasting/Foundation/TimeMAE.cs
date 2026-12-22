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
/// TimeMAE — Masked Autoencoder for Time Series with Decoupled Masked Autoencoders.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// TimeMAE applies masked autoencoding to time series, randomly masking patches of the input
/// and training a transformer to reconstruct the missing patches, learning rich temporal representations.
/// It uses an asymmetric encoder-decoder architecture where the encoder processes visible patches only.
/// </para>
/// <para><b>For Beginners:</b> TimeMAE learns about time series by hiding random chunks of
/// data and training a model to fill them back in, similar to how a student learns vocabulary
/// by doing fill-in-the-blank exercises. The model only processes the visible chunks with a
/// large encoder and uses a smaller decoder to reconstruct the hidden ones, making training
/// very efficient. The learned representations transfer well to forecasting tasks.</para>
/// <para>
/// <b>Reference:</b> Cheng et al., "TimeMAE: Self-Supervised Representations of Time Series with Decoupled Masked Autoencoders", 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a TimeMAE masked autoencoder for time series representation learning
/// // Asymmetric encoder-decoder learns by reconstructing randomly masked patches
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with masked patch reconstruction
/// var model = new TimeMAE&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new TimeMAE&lt;double&gt;(architecture, "timemae.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelCategory(ModelCategory.FoundationModel)]
[ModelTask(ModelTask.Forecasting)]
[ModelTask(ModelTask.Embedding)]
[ModelComplexity(ModelComplexity.High)]
[ResearchPaper("TimeMAE: Self-Supervised Representations of Time Series with Decoupled Masked Autoencoders", "https://arxiv.org/abs/2303.00320", Year = 2023, Authors = "Mingyue Cheng, Xiaoyu Tao, Zhiding Liu, Qi Liu, Hao Zhang, Rujiao Zhang, Enhong Chen")]
    [ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
public partial class TimeMAE<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly TimeMAEOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _numFeatures = 1;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numEncoderLayers;
    private int _numDecoderLayers;
    private int _numHeads;
    private double _maskRatio;
    private double _dropout;

    #endregion

    #region Properties

    /// <inheritdoc/>
    public override int SequenceLength => _contextLength;
    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;
    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;
    /// <inheritdoc/>
    public override int PatchSize => _patchLength;
    /// <inheritdoc/>
    public override int Stride => _patchLength;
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
    /// Creates a TimeMAE model using a pretrained ONNX model.
    /// </summary>
    public TimeMAE(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        TimeMAEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new TimeMAEOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? CreateDefaultOptimizer(options);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a TimeMAE model in native mode for training or fine-tuning.
    /// </summary>
    public TimeMAE(
        NeuralNetworkArchitecture<T> architecture,
        TimeMAEOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        options ??= new TimeMAEOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateDefaultOptimizer(options);
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(TimeMAEOptions<T> options)
    {
        Guard.Positive(options.ContextLength, nameof(options.ContextLength));
        Guard.Positive(options.ForecastHorizon, nameof(options.ForecastHorizon));
        Guard.Positive(options.NumFeatures, nameof(options.NumFeatures));
        Guard.Positive(options.PatchLength, nameof(options.PatchLength));
        Guard.Positive(options.HiddenDimension, nameof(options.HiddenDimension));
        Guard.Positive(options.NumEncoderLayers, nameof(options.NumEncoderLayers));
        Guard.Positive(options.NumDecoderLayers, nameof(options.NumDecoderLayers));
        Guard.Positive(options.NumHeads, nameof(options.NumHeads));
        // Checked here so an override that no longer fits the paper's width (64, Sec. 4.1.4) names both options instead
        // of failing deep inside the attention layer's construction.
        if (options.HiddenDimension % options.NumHeads != 0)
            throw new ArgumentException(
                $"HiddenDimension ({options.HiddenDimension}) must be divisible by NumHeads ({options.NumHeads}). The defaults " +
                "are the paper's 64 and 4; set HiddenDimension with a head count that does not divide 64.",
                nameof(options));

        if (options.MaskRatio <= 0.0 || options.MaskRatio >= 1.0)
            throw new ArgumentOutOfRangeException(nameof(options), $"MaskRatio must be between 0 and 1 (exclusive) but was {options.MaskRatio}.");

        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _numFeatures = options.NumFeatures;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numEncoderLayers = options.NumEncoderLayers;
        _numDecoderLayers = options.NumDecoderLayers;
        _numHeads = options.NumHeads;
        _maskRatio = options.MaskRatio;
        _dropout = options.DropoutRate;
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer(
        TimeMAEOptions<T> options)
    {
        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = options.LearningRate,
                EnableGradientClipping = true,
                MaxGradientNorm = 1.0
            });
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultTimeMAELayers(
                ContextWidth, ForecastWidth, _patchLength * _numFeatures,
                _hiddenDimension, _numEncoderLayers, _numDecoderLayers, _numHeads, _dropout));
        }
    }

    // A patch covers PatchLength steps of every feature, as the paper's patch convolution over the input channels.
    private int ContextWidth => _contextLength * _numFeatures;
    private int ForecastWidth => _forecastHorizon * _numFeatures;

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
                { "NetworkType", "TimeMAE" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "NumFeatures", _numFeatures },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumDecoderLayers", _numDecoderLayers },
                { "MaskRatio", _maskRatio },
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
            throw new NotSupportedException("TimeMAE does not support quantile forecasting. Pass null for point forecasts.");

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
        // RevIN forward (Kim et al. 2022), delegated to the shared tape-tracked helper. The previous
        // hand-rolled version accumulated mean/variance with scalar NumOps arithmetic and wrote the
        // output through result.Data.Span[...], which the autodiff tape cannot observe: the normalised
        // tensor came back as a LEAF, so no gradient could flow through the normalisation. RevIN is a
        // differentiable layer in the paper, not a preprocessing step.
        => _numFeatures > 1
            ? NormalizePerInstanceFeatureOnTape(input, _numFeatures, DefaultRevInEpsilon, out _, out _)
            : NormalizeInstanceReversibly(input, out _, out _);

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
            ["NumEncoderLayers"] = NumOps.FromDouble(_numEncoderLayers),
            ["NumDecoderLayers"] = NumOps.FromDouble(_numDecoderLayers),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Masked Pretraining (Cheng et al. 2023)

    /// <summary>
    /// Performs one TimeMAE masked-reconstruction pretraining forward pass per Cheng
    /// et al. 2023. Randomly masks a fraction of input patches (MaskRatio, paper default
    /// 0.6), runs the encoder over the partially-masked input, and returns the
    /// reconstructed full signal alongside the patch-level mask. The caller can compute
    /// reconstruction loss ONLY over masked patches (the paper's self-supervised signal).
    /// </summary>
    /// <param name="input">Input time series of shape [B, contextLength] or [contextLength]; with several
    /// features, [B, contextLength, NumFeatures] or [contextLength, NumFeatures]. A masked patch hides every feature.</param>
    /// <param name="seed">
    /// Optional seed for reproducible masking. When null, uses the cryptographically-secure
    /// <see cref="RandomHelper.CreateSecureRandom"/>.
    /// </param>
    /// <returns>
    /// A tuple <c>(reconstructed, patchMask)</c> where <c>reconstructed</c> is the full
    /// signal predicted by the model and <c>patchMask</c> is a binary [B, numPatches]
    /// tensor with 1 at masked positions and 0 at visible positions. For loss computation:
    /// <c>loss = mean( patchMask · (reconstructed - input_raw)² )</c>.
    /// </returns>
    public (Tensor<T> reconstructed, Tensor<T> patchMask) PretrainMaskedReconstruction(
        Tensor<T> input, int? seed = null)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException(
                "Masked pretraining requires native mode. ONNX inference does not support pretraining.");
        if (input is null) throw new ArgumentNullException(nameof(input));

        // Validate input geometry before we index with b * _contextLength +
        // p * _patchLength + t. A bad shape would otherwise walk past
        // input.Data.Span / masked.Data.Span.
        if (_patchLength <= 0)
            throw new InvalidOperationException("PatchLength must be positive.");
        if (_contextLength <= 0 || _contextLength % _patchLength != 0)
            throw new InvalidOperationException(
                $"ContextLength ({_contextLength}) must be positive and divisible by PatchLength ({_patchLength}).");
        bool addedBatch = false;
        if (_numFeatures > 1)
        {
            addedBatch = input.Rank < 3;
            input = Engine.Reshape(
                AsSeriesBatch(input, _contextLength, _numFeatures), new[] { input.Length / ContextWidth, ContextWidth });
        }

        if (input.Rank != 1 && input.Rank != 2)
            throw new ArgumentException(
                $"TimeMAE pretraining expects rank-1 or rank-2 input; got rank {input.Rank}, shape "
                + $"[{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));
        int trailingDim = input.Shape[input.Rank - 1];
        if (trailingDim != ContextWidth)
            throw new ArgumentException(
                $"TimeMAE pretraining expects each sample to have length {_contextLength}; got shape "
                + $"[{string.Join(", ", input.Shape.ToArray())}].",
                nameof(input));

        if (input.Rank == 1)
        {
            input = input.Reshape(new[] { 1, input.Length });
            addedBatch = true;
        }
        int batchSize = input.Shape[0];
        int numPatches = _contextLength / _patchLength;

        // Build patch-level mask [B, numPatches]: 1 = masked, 0 = visible.
        var rng = seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
        var patchMask = new Tensor<T>(new[] { batchSize, numPatches });
        int maskedCount = (int)Math.Round(numPatches * _maskRatio);
        if (maskedCount < 1) maskedCount = 1;
        if (maskedCount > numPatches - 1) maskedCount = numPatches - 1;
        for (int b = 0; b < batchSize; b++)
        {
            // Random subset of patches to mask.
            var indices = Enumerable.Range(0, numPatches).ToList();
            for (int i = indices.Count - 1; i > 0; i--)
            {
                int j = rng.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }
            for (int m = 0; m < maskedCount; m++)
                patchMask.Data.Span[b * numPatches + indices[m]] = NumOps.One;
        }

        // Apply mask: zero out masked patches in input.
        var masked = new Tensor<T>(input._shape);
        for (int b = 0; b < batchSize; b++)
        {
            for (int p = 0; p < numPatches; p++)
            {
                bool isMasked = !NumOps.Equals(patchMask.Data.Span[b * numPatches + p], NumOps.Zero);
                int patchWidth = _patchLength * _numFeatures;
                for (int t = 0; t < patchWidth; t++)
                {
                    int idx = b * ContextWidth + p * patchWidth + t;
                    masked.Data.Span[idx] = isMasked ? NumOps.Zero : input.Data.Span[idx];
                }
            }
        }

        // Forward through the full Layers stack (encoder + decoder + reconstruction head).
        // The reconstruction head's output is [B, contextLength] before the forecast-head
        // Dense. Because the helper emits reconstruction then forecast, we stop one
        // layer early for pure-reconstruction output.
        //
        // Validate that the final layer is the expected forecast-head Dense
        // (contextLength → forecastHorizon). If the layer stack has been
        // customized upstream the "skip the last layer" heuristic would
        // silently slice off the reconstruction head instead and the caller
        // would train on garbage. Fail fast so the bug surfaces at pretrain
        // time rather than as a silent accuracy regression.
        if (Layers.Count == 0)
            throw new InvalidOperationException(
                "TimeMAE pretraining requires a built layer stack, but Layers is empty.");
        if (Layers[Layers.Count - 1] is not DenseLayer<T> forecastHead
            || forecastHead.GetInputShape().Length == 0
            || forecastHead.GetInputShape()[^1] != ContextWidth
            || forecastHead.GetOutputShape().Length == 0
            || forecastHead.GetOutputShape()[^1] != ForecastWidth)
        {
            throw new InvalidOperationException(
                $"TimeMAE pretraining expected the final layer to be a forecast-head DenseLayer<T> "
                + $"of shape ({ContextWidth} → {ForecastWidth}), but found "
                + $"{Layers[Layers.Count - 1].GetType().Name}. The 'Layers.Count - 1' reconstruction "
                + "boundary only holds for the LayerHelper.CreateDefaultTimeMAELayers stack.");
        }

        var current = AsLayerInput(ApplyInstanceNormalization(
            _numFeatures > 1 ? Engine.Reshape(masked, new[] { batchSize, _contextLength, _numFeatures }) : masked));
        int reconEnd = Layers.Count - 1; // skip validated final Dense(contextLength → forecastHorizon)
        for (int i = 0; i < reconEnd; i++)
            current = Layers[i].Forward(current);

        if (_numFeatures > 1)
            current = Engine.Reshape(
                current, addedBatch && batchSize == 1
                    ? new[] { _contextLength, _numFeatures } : new[] { batchSize, _contextLength, _numFeatures });
        else if (addedBatch && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });
        if (addedBatch && batchSize == 1)
            patchMask = patchMask.Reshape(new[] { numPatches });

        return (current, patchMask);
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>[B, steps, features] as the [B, steps * features] row the layers read; a univariate input as it is.</summary>
    private Tensor<T> AsLayerInput(Tensor<T> normalized)
        => _numFeatures > 1 ? Engine.Reshape(normalized, new[] { normalized.Shape[0], ContextWidth }) : normalized;

    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        if (_numFeatures > 1)
        {
            var hidden = AsLayerInput(NormalizePerInstanceFeatureOnTape(
                AsSeriesBatch(input, _contextLength, _numFeatures), _numFeatures, DefaultRevInEpsilon, out var mean, out var std));
            foreach (var layer in Layers)
                hidden = layer.Forward(hidden);
            return DenormalizePerInstanceFeature(
                Engine.Reshape(hidden, new[] { hidden.Shape[0], _forecastHorizon, _numFeatures }), mean, std);
        }

        var normalized = NormalizeInstanceReversibly(input, out var revinMean, out var revinStd);
        var current = normalized;

        bool addedBatchDim = false;
        if (current.Rank == 1)
        {
            current = current.Reshape(new[] { 1, current.Length });
            addedBatchDim = true;
        }

        // Helper emits a flat Layers list: Reshape → Dense(patch) →
        // numEncoder × TransformerEncoderLayer (+ optional Dropout) →
        // numDecoder × TransformerEncoderLayer (+ optional Dropout) →
        // Flatten → Dense(reconstruction head) → Dense(forecast head).
        foreach (var layer in Layers)
            current = layer.Forward(current);

        if (addedBatchDim && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });

        return DenormalizeInstance(current, revinMean, revinStd);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The default <see cref="NeuralNetworkBase{T}.GetNamedLayerActivations"/>
    /// feeds the raw input straight into <c>Layers[0]</c>, but TimeMAE's first
    /// layer is a <see cref="ReshapeLayer{T}"/> that expects the
    /// instance-normalized <c>[batch, contextLength]</c> tensor
    /// <see cref="ForwardNative"/> produces. A raw rank-1 <c>[contextLength]</c>
    /// input makes that ReshapeLayer read a per-sample element count of 1 against
    /// its contextLength-wide output and throw. Mirror ForwardNative's input
    /// preparation (instance normalization + rank-1 → <c>[1, contextLength]</c>
    /// batch axis) before running the layer stack so the captured activations are
    /// the ones the model actually computes on the forward path. ONNX mode has no
    /// native <c>Layers</c>, so it defers to the base (empty) behavior.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        // Snapshot and restore the training mode: this is an introspection helper that must not leave
        // the model flipped to inference mode for a caller that was mid-training (which would silently
        // change Dropout/BatchNorm and streaming-pool behavior on the next forward).
        bool wasTraining = IsTrainingMode;
        SetTrainingMode(false);
        try
        {
            var activations = new Dictionary<string, Tensor<T>>();
            var current = AsLayerInput(ApplyInstanceNormalization(
                _numFeatures > 1 ? AsSeriesBatch(input, _contextLength, _numFeatures) : input));
            if (current.Rank == 1)
                current = current.Reshape(new[] { 1, current.Length });

            for (int i = 0; i < Layers.Count; i++)
            {
                current = Layers[i].Forward(current);
                activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
            }

            return activations;
        }
        finally
        {
            SetTrainingMode(wasTraining);
        }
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
        long total = (long)_patchLength * _numFeatures * _hiddenDimension + _hiddenDimension;

        long perEncoderLayer = 4L * _hiddenDimension * _hiddenDimension + 4 * _hiddenDimension;
        perEncoderLayer += 2L * _hiddenDimension * (_hiddenDimension * 4) + _hiddenDimension + (_hiddenDimension * 4);
        perEncoderLayer += 4L * _hiddenDimension;
        total += perEncoderLayer * _numEncoderLayers;

        long perDecoderLayer = 4L * _hiddenDimension * _hiddenDimension + 4 * _hiddenDimension;
        perDecoderLayer += 2L * _hiddenDimension * (_hiddenDimension * 4) + _hiddenDimension + (_hiddenDimension * 4);
        perDecoderLayer += 4L * _hiddenDimension;
        total += perDecoderLayer * _numDecoderLayers;

        total += ((long)_hiddenDimension + 1) * _patchLength * _numFeatures;
        total += (long)numPatches * _patchLength * _numFeatures * ForecastWidth;

        return (int)Math.Min(total, int.MaxValue);
    }

    #endregion
}
