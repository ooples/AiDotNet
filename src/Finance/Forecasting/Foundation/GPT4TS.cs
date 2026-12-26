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
    public override int Stride => Network is null ? _patchLength : PatchStride;
    /// <inheritdoc/>
    public override bool IsChannelIndependent => _task != TimeSeriesFoundationModelTask.Classification;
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
        : base(architecture, lossFunction ?? DefaultTaskLoss(options?.Task ?? TimeSeriesFoundationModelTask.Forecasting), 0.0) // The released training loop does not clip.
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

        _optimizer = optimizer ?? CreatePublishedOptimizer();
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
        : base(architecture, lossFunction ?? DefaultTaskLoss(options?.Task ?? TimeSeriesFoundationModelTask.Forecasting), 0.0) // The released training loop does not clip.
    {
        options ??= new GPT4TSOptions<T>();
        options.Validate();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreatePublishedOptimizer();
        _lossFunction = lossFunction ?? DefaultTaskLoss(options.Task);

        CopyOptionsToFields(options);
        InitializeLayers();
    }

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
            bool classifying = _task == TimeSeriesFoundationModelTask.Classification;
            int outputs = _contextLength; // a reconstruction of the window
            // One feature is forecast as far as the architecture states, if it states a size; several, on a row each, as
            // far as the options do.
            if (_task == TimeSeriesFoundationModelTask.Forecasting)
                outputs = _numFeatures == 1 && Architecture.OutputSize > 0 ? Architecture.OutputSize : _forecastHorizon;
            if (classifying)
                outputs = _numClasses ?? throw new InvalidOperationException("Classification needs NumClasses.");
            // A window to reconstruct may be shorter than a patch (it was once read step by step): then it is one patch.
            int patch = ReconstructsWindow ? Math.Min(_patchLength, _contextLength) : _patchLength;
            Layers.Add(new Gpt4TsNetwork<T>(_contextLength, classifying ? _numFeatures : 1, patch, Math.Max(1, patch / 2),
                _hiddenDimension, _numLayers, _numHeads, outputs, _dropout));
        }
    }

    /// <summary>
    /// The network of every task, or null for custom layers and for a file saved before this network was used: such a file
    /// holds its own layers (separate patches, blocks that read later patches too), which keep answering as they did.
    /// </summary>
    private Gpt4TsNetwork<T>? Network => Layers.Count == 1 ? Layers[0] as Gpt4TsNetwork<T> : null;

    /// <summary>
    /// Steps between patch starts: patches overlap by half, as in the authors' long-term forecasting defaults
    /// (<c>--patch_size 16 --stride 8</c>, main.py).
    /// </summary>
    private int PatchStride => Math.Max(1, _patchLength / 2);

    /// <summary>
    /// Adam at 1e-4 with betas of 0.9 and 0.999 and no clipping: the optimizer and the default <c>--learning_rate</c> of the
    /// authors' Long-term_Forecasting/main.py.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePublishedOptimizer()
        => new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
        {
            InitialLearningRate = 1e-4,
            UseAdaptiveBetas = false,
            EnableGradientClipping = false,
        });

    /// <summary>Runs the layers on the prepared [rows, values] input; the result is [rows, values] too.</summary>
    private Tensor<T> RunTaskLayers(Tensor<T> prepared)
    {
        if (Network is not { } network) return RunLayerSpan(prepared, 0, Layers.Count);
        int rows = prepared.Shape[0];
        var output = network.Forward(AsWindows(prepared));
        if (ReconstructsWindow)
            output = RowsToSeries(Engine.Reshape(output, new[] { rows * _numFeatures, _contextLength }), _numFeatures);
        return Engine.Reshape(output, new[] { rows, output.Length / rows });
    }

    private bool ReconstructsWindow
        => _task is TimeSeriesFoundationModelTask.Imputation or TimeSeriesFoundationModelTask.AnomalyDetection;

    // The prepared rows as the network's windows: [rows, context, 1] when forecasting, [rows, context, features] when
    // classifying, and a row for every feature, [rows * features, context, 1], when reconstructing.
    private Tensor<T> AsWindows(Tensor<T> prepared)
    {
        int rows = prepared.Shape[0], features = _task == TimeSeriesFoundationModelTask.Forecasting ? 1 : _numFeatures;
        if (prepared.Length != (long)rows * _contextLength * features)
            throw new ArgumentException(
                $"GPT4TS reads windows of {_contextLength} steps; got {prepared.Length / rows / features}.", nameof(prepared));
        var series = Engine.Reshape(prepared, new[] { rows, _contextLength, features });
        return ReconstructsWindow
            ? Engine.Reshape(SeriesToRows(series), new[] { rows * features, _contextLength, 1 })
            : series;
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// With <see cref="GPT4TSOptions{T}.FreezeBackbone"/>, leaves the attention and feed-forward weights of the
    /// transformer blocks out of training. The layer norms, the positions, the patch embedding and the head still train
    /// (Zhou et al. 2023, Sec. 3).
    /// </summary>
    protected override IReadOnlyList<Tensor<T>> SelectTrainableParametersForTraining(IReadOnlyList<Tensor<T>> parameters)
    {
        if (!_freezeBackbone) return parameters;

        var comparer = Helpers.TensorReferenceComparer<Tensor<T>>.Instance;
        var frozen = new HashSet<Tensor<T>>(comparer);
        if (Network is { } network) frozen.UnionWith(network.FrozenBackboneTensors());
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
        if (Network is not null) current = AsWindows(current);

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

        var current = RunTaskLayers(PrepareLayerInput(input, observed: null, out var mean, out var std));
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
    /// input's scale. Classification reads the values as given.
    /// </summary>
    private Tensor<T> PrepareLayerInput(Tensor<T> input, Tensor<T>? observed, out Tensor<T> mean, out Tensor<T> std)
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
            // Nothing was normalized: a mean of zero and a scale of one.
            mean = new Tensor<T>(new[] { batch, 1 });
            std = Engine.TensorFullLike(mean, NumOps.One);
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
        var current = RunTaskLayers(PrepareLayerInput(values, observed, out var mean, out var std));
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
}
