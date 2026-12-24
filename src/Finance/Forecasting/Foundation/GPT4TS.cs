using System.IO;
using AiDotNet.ActivationFunctions;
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
/// GPT4TS — One Fits All: Power General Time Series Analysis by Pretrained LM.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// GPT4TS uses a frozen GPT-2 backbone with task-specific heads for time series forecasting,
/// classification, and anomaly detection. It demonstrates that pretrained language models
/// transfer effectively to time series tasks without fine-tuning the backbone.
/// </para>
/// <para><b>For Beginners:</b> GPT4TS takes a language model (GPT-2) that was trained to
/// predict text and repurposes it for time series forecasting. The core idea is that patterns
/// in sequences of numbers are similar to patterns in sequences of words. The language model
/// stays frozen (unchanged) while small task-specific layers are added on top, making this
/// approach surprisingly effective with minimal training.</para>
/// <para>
/// <b>Reference:</b> Zhou et al., "One Fits All: Power General Time Series Analysis by Pretrained LM", 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a GPT4TS model using a frozen GPT-2 backbone for time series analysis
/// // Demonstrates that pretrained LLMs transfer effectively to time series tasks
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with frozen GPT-2 backbone and task-specific heads
/// var model = new GPT4TS&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new GPT4TS&lt;double&gt;(architecture, "gpt4ts.onnx");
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
[ResearchPaper("One Fits All: Power General Time Series Analysis by Pretrained LM", "https://arxiv.org/abs/2302.11939", Year = 2023, Authors = "Tian Zhou, Peisong Niu, Xue Wang, Liang Sun, Rong Jin")]
public partial class GPT4TS<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly GPT4TSOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _patchLength;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private double _dropout;
    private TimeSeriesFoundationModelTask _task;
    private bool _freezeBackbone;
    private int _numFeatures;
    private int? _numClasses;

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
    public override bool IsChannelIndependent => _task == TimeSeriesFoundationModelTask.Forecasting;
    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override TimeSeriesFoundationModelTask CurrentTask => _task;

    /// <inheritdoc/>
    /// <remarks>GPT4TS builds one head, so a model does the task it was configured for.</remarks>
    public override IReadOnlyList<TimeSeriesFoundationModelTask> SupportedTasks => new[] { _task };

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a GPT4TS model using a pretrained ONNX model.
    /// </summary>
    public GPT4TS(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        GPT4TSOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? DefaultTaskLoss(options?.Task ?? TimeSeriesFoundationModelTask.Forecasting), PublishedGradientNorm(options?.Task))
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new GPT4TSOptions<T>();
        options.Validate();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? ClipAt(new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this), MaxGradNormValue);
        _lossFunction = lossFunction ?? DefaultTaskLoss(options.Task);

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates a GPT4TS model in native mode for training or fine-tuning.
    /// </summary>
    public GPT4TS(
        NeuralNetworkArchitecture<T> architecture,
        GPT4TSOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? DefaultTaskLoss(options?.Task ?? TimeSeriesFoundationModelTask.Forecasting), PublishedGradientNorm(options?.Task))
    {
        options ??= new GPT4TSOptions<T>();
        options.Validate();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? ClipAt(new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this), MaxGradNormValue);
        _lossFunction = lossFunction ?? DefaultTaskLoss(options.Task);

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    // The released classification training clips gradients to a norm of 4; the other tasks' trainings do not clip.
    private static double PublishedGradientNorm(TimeSeriesFoundationModelTask? task)
        => task == TimeSeriesFoundationModelTask.Classification ? 4.0 : 0.0;

    private void CopyOptionsToFields(GPT4TSOptions<T> options)
    {
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _patchLength = options.PatchLength;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _task = options.Task;
        _freezeBackbone = options.FreezeBackbone;
        _numFeatures = options.NumFeatures;
        _numClasses = options.NumClasses;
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
            var layers = LayerHelper<T>.CreateDefaultGPT4TSLayers(
                Architecture, _contextLength, _forecastHorizon, _patchLength,
                _hiddenDimension, _numLayers, _numHeads, _dropout).ToList();
            ApplyTaskHead(layers);
            Layers.AddRange(layers);
        }
    }

    /// <summary>
    /// Replaces the forecasting input and head with those of the configured task, as in the paper's code
    /// (DAMO-DI-ML/NeurIPS2023-One-Fits-All, <c>Classification/src/models/gpt4ts.py</c> and
    /// <c>Imputation/models/GPT4TS.py</c>).
    /// </summary>
    private void ApplyTaskHead(List<ILayer<T>> layers)
    {
        // The helper ends with Flatten and the forecast projection and starts with the patch reshape.
        const int headLayers = 2;
        if (_task == TimeSeriesFoundationModelTask.Forecasting)
        {
            // Each feature is forecast on its own row, so the head is one horizon wide whatever the architecture states.
            if (_numFeatures > 1)
                layers[layers.Count - 1] = new DenseLayer<T>(outputSize: _forecastHorizon, activationFunction: null);
            return;
        }

        layers.RemoveRange(layers.Count - headLayers, headLayers);
        if (_task == TimeSeriesFoundationModelTask.Classification)
        {
            // Patches join all features; GELU, flatten, layer norm, linear.
            int patches = _contextLength / _patchLength;
            layers[0] = new ReshapeLayer<T>(new[] { patches, _patchLength * _numFeatures });
            layers.Add(new ActivationLayer<T>((IActivationFunction<T>)new GELUActivation<T>()));
            layers.Add(new FlattenLayer<T>());
            layers.Add(new LayerNormalizationLayer<T>(patches * _hiddenDimension, HeadNormEpsilon));
            layers.Add(new DenseLayer<T>(
                outputSize: _numClasses ?? throw new InvalidOperationException("Classification needs NumClasses."),
                activationFunction: null));
            return;
        }

        // Imputation and anomaly detection: one token per time step, layer norm, then one value per feature.
        layers[0] = new ReshapeLayer<T>(new[] { _contextLength, _numFeatures });
        layers.Add(new LayerNormalizationLayer<T>(_hiddenDimension, HeadNormEpsilon));
        layers.Add(new DenseLayer<T>(outputSize: _numFeatures, activationFunction: null));
    }

    /// <summary>The epsilon of PyTorch's LayerNorm, which the published heads use.</summary>
    private const double HeadNormEpsilon = 1e-5;

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// With <see cref="GPT4TSOptions{T}.FreezeBackbone"/>, leaves the attention and feed-forward weights of the
    /// transformer blocks out of training, as the paper's code does (<c>requires_grad</c> stays on only for the GPT-2
    /// parameters named <c>ln</c> or <c>wpe</c>). The blocks' layer norms, the patch embedding and the head still train.
    /// </summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!_freezeBackbone) return parameters;

        var comparer = Helpers.TensorReferenceComparer<Tensor<T>>.Instance;
        var frozen = new HashSet<Tensor<T>>(comparer);
        foreach (var block in Layers.OfType<TransformerEncoderLayer<T>>())
        {
            Training.TapeTrainingStep<T>.CollectLayerParameters(
                block, new List<Tensor<T>>(), frozen, materializedOnly: true);
        }

        foreach (var block in Layers.OfType<TransformerEncoderLayer<T>>())
            frozen.ExceptWith(block.GetLayerNormalizationTrainableParameters());

        return parameters.Where(parameter => !frozen.Contains(parameter)).ToArray();
    }

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? ForwardNative(input) : ForecastOnnx(input);
    }

    /// <inheritdoc/>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        var activations = new Dictionary<string, Tensor<T>>();
        if (!_useNativeMode)
        {
            return activations;
        }

        // The layers read what the task's own forward pass feeds them, not the raw series.
        var current = PrepareLayerInput(input, observed: null, out _, out _);

        for (int i = 0; i < Layers.Count; i++)
        {
            current = Layers[i].Forward(current);
            activations[$"Layer_{i}_{Layers[i].GetType().Name}"] = current.Clone();
        }

        return activations;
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
                { "NetworkType", "GPT4TS" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "PatchLength", _patchLength },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumHeads", _numHeads },
                { "Task", _task.ToString() },
                { "NumFeatures", _numFeatures },
                { "FreezeBackbone", _freezeBackbone },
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
        ValidateTaskSupported(TimeSeriesFoundationModelTask.Forecasting);
        if (quantiles is not null && quantiles.Length > 0)
            throw new NotSupportedException("GPT4TS does not support quantile forecasting. Pass null for point forecasts.");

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
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["FreezeBackbone"] = NumOps.FromDouble(_freezeBackbone ? 1.0 : 0.0),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Runs the configured task: a forecast, class logits [batch, classes], or a reconstruction in the input's shape.
    /// </summary>
    private Tensor<T> ForwardNative(Tensor<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (_task is TimeSeriesFoundationModelTask.Imputation or TimeSeriesFoundationModelTask.AnomalyDetection)
        {
            var series = AsSeriesBatch(input, _contextLength, _numFeatures);
            return Engine.Reshape(Reconstruct(series, observed: null), (int[])input._shape.Clone());
        }

        var current = RunLayerSpan(PrepareLayerInput(input, observed: null, out var mean, out var std), 0, Layers.Count);
        if (_task == TimeSeriesFoundationModelTask.Classification)
            return current;

        if (_numFeatures > 1)
            return RowsToSeries(DenormalizeInstance(current, mean, std), _numFeatures);
        if (input.Rank == 1 && current.Rank == 2 && current.Shape[0] == 1)
            current = Engine.Reshape(current, new[] { current.Shape[1] });
        return DenormalizeInstance(current, mean, std);
    }

    /// <summary>
    /// Builds what the first layer reads for the configured task, with the statistics that put its output back on the
    /// input's scale. Classification reads the values as given, as the published classifier does.
    /// </summary>
    private Tensor<T> PrepareLayerInput(Tensor<T> input, Tensor<T>? observed, out Vector<T> mean, out Vector<T> std)
    {
        if (_task == TimeSeriesFoundationModelTask.Forecasting && _numFeatures == 1)
        {
            var normalized = NormalizeInstanceReversibly(input, out mean, out std);
            return normalized.Rank == 1 ? Engine.Reshape(normalized, new[] { 1, normalized.Length }) : normalized;
        }

        var series = AsSeriesBatch(input, _contextLength, _numFeatures);
        int batch = series.Shape[0];
        if (_task == TimeSeriesFoundationModelTask.Classification)
        {
            mean = new Vector<T>(0);
            std = new Vector<T>(0);
            return Engine.Reshape(series, new[] { batch, _contextLength * _numFeatures });
        }

        if (observed is null && (_task is TimeSeriesFoundationModelTask.Imputation or TimeSeriesFoundationModelTask.AnomalyDetection))
            series = SeparateMissing(series, out observed);

        var rows = NormalizeObservedRows(
            SeriesToRows(series), observed is null ? null : SeriesToRows(observed), out mean, out std);
        return _task == TimeSeriesFoundationModelTask.Forecasting
            ? rows
            : Engine.Reshape(RowsToSeries(rows, _numFeatures), new[] { batch, _contextLength * _numFeatures });
    }

    /// <summary>
    /// Reconstructs a [batch, steps, features] window on its own scale, normalized over its observed values.
    /// </summary>
    /// <remarks>The published anomaly detector normalizes fixed 25-step segments of its 100-step window; this one
    /// normalizes the whole window, so any context length works.</remarks>
    private Tensor<T> Reconstruct(Tensor<T> values, Tensor<T>? observed)
    {
        var current = RunLayerSpan(PrepareLayerInput(values, observed, out var mean, out var std), 0, Layers.Count);
        var output = Engine.Reshape(current, new[] { values.Shape[0], _contextLength, _numFeatures });
        return RowsToSeries(DenormalizeInstance(SeriesToRows(output), mean, std), _numFeatures);
    }

    /// <inheritdoc/>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        if (_task == TimeSeriesFoundationModelTask.Forecasting)
            return base.ForwardNativeForTraining(input);

        var output = ForwardNative(input);
        RequireArchitectureAgreesWithOutput(output);
        return output;
    }

    #endregion

    #region Tasks

    /// <inheritdoc/>
    /// <exception cref="ArgumentException">Thrown when <paramref name="numClasses"/> is not the configured
    /// <see cref="GPT4TSOptions{T}.NumClasses"/>.</exception>
    public override Tensor<T> Classify(Tensor<T> series, int numClasses)
    {
        RequireNativeTask(TimeSeriesFoundationModelTask.Classification);
        if (numClasses != _numClasses)
            throw new ArgumentException(
                $"The classification head scores {_numClasses} classes, not {numClasses}.", nameof(numClasses));
        return InInferenceMode(() => ForwardNative(series));
    }

    /// <inheritdoc/>
    public override Tensor<T> Impute(Tensor<T> series, Tensor<T> mask)
    {
        RequireNativeTask(TimeSeriesFoundationModelTask.Imputation);
        return InInferenceMode(() => FillMissing(series, mask, _contextLength, _numFeatures, Reconstruct));
    }

    /// <inheritdoc/>
    /// <remarks>The score of a step is the squared error of its reconstruction, averaged over the features.</remarks>
    public override Tensor<T> DetectAnomalies(Tensor<T> series, double? threshold = null)
    {
        RequireNativeTask(TimeSeriesFoundationModelTask.AnomalyDetection);
        return InInferenceMode(() =>
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var values = AsSeriesBatch(series, _contextLength, _numFeatures);
            return StepErrors(values, Reconstruct(values, observed: null));
        });
    }

    private void RequireNativeTask(TimeSeriesFoundationModelTask task)
    {
        ValidateTaskSupported(task);
        if (!_useNativeMode)
            throw new NotSupportedException($"{task} requires native mode. ONNX inference only supports forecasting.");
    }

    #endregion

    #region ONNX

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

        // Patch embedding + task head are trainable
        long trainable = (long)_patchLength * _hiddenDimension + _hiddenDimension;
        trainable += _task switch
        {
            TimeSeriesFoundationModelTask.Classification => (long)numPatches * _hiddenDimension * (_numClasses ?? 0),
            TimeSeriesFoundationModelTask.Forecasting => (long)numPatches * _hiddenDimension * _forecastHorizon,
            _ => (long)_hiddenDimension * _numFeatures,
        };

        // GPT-2 backbone params (frozen but counted)
        long backbone = 0;
        long perLayer = 4L * _hiddenDimension * _hiddenDimension + 4 * _hiddenDimension;
        perLayer += 2L * _hiddenDimension * intermediateSize + _hiddenDimension + intermediateSize;
        perLayer += 4L * _hiddenDimension;
        backbone += perLayer * _numLayers;
        backbone += 2L * _hiddenDimension;

        return (int)Math.Min(trainable + backbone, int.MaxValue);
    }

    #endregion
}
