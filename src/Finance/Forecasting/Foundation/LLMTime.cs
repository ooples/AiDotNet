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
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// LLM-Time — Zero-Shot Time Series Forecasting via LLM Tokenization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// LLM-Time writes a series as text, digit by digit, and continues the text with a language model that predicts the next
/// token. Several sampled continuations are read back as numbers: their median is the point forecast and their quantiles
/// are the quantile forecasts.
/// </para>
/// <para>
/// The paper uses pretrained language models (GPT-3, LLaMA-2) without training. The native model is the same kind of
/// decoder over the digits alone, starts untrained, and is trained on the next-token cross-entropy.
/// </para>
/// <para><b>For Beginners:</b> The numbers are written out like "3 2 , 3 5 , 3 8 ," and the model writes the next ones, as a
/// language model continues a sentence. Writing the continuation several times shows how certain the forecast is.</para>
/// <para>
/// <b>Reference:</b> Gruver et al., "Large Language Models Are Zero-Shot Time Series Forecasters", NeurIPS 2023.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an LLMTime model for zero-shot forecasting via LLM tokenization
/// // that writes the series as digits and samples the text's continuation
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 512, inputWidth: 1, inputDepth: 1, outputSize: 24);
///
/// // Training mode with text-based time series representation
/// var model = new LLMTime&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new LLMTime&lt;double&gt;(architecture, "llmtime.onnx");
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
[ResearchPaper("Large Language Models Are Zero-Shot Time Series Forecasters", "https://arxiv.org/abs/2310.07820", Year = 2023, Authors = "Nate Gruver, Marc Finzi, Shikai Qiu, Andrew Gordon Wilson")]
public partial class LLMTime<T> : TimeSeriesFoundationModelBase<T>
{
    #region Fields

    private readonly bool _useNativeMode;

    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly LLMTimeOptions<T> _options;

    private int _contextLength;
    private int _forecastHorizon;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numHeads;
    private double _dropout;
    private FoundationModelSize _modelSize;
    private int _numDecimalPlaces;
    private int _numSamples;
    private double _temperature;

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
    /// <summary>The published size this model is configured as.</summary>
    public FoundationModelSize ModelSize => _modelSize;
    /// <inheritdoc/>
    public override int MaxContextLength => _contextLength;
    /// <inheritdoc/>
    public override int MaxPredictionHorizon => _forecastHorizon;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an LLMTime model using a pretrained ONNX model.
    /// </summary>
    public LLMTime(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        LLMTimeOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new LLMTimeOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);

        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();

        CopyOptionsToFields(options);
    }

    /// <summary>
    /// Creates an LLMTime model in native mode for training or fine-tuning.
    /// </summary>
    public LLMTime(
        NeuralNetworkArchitecture<T> architecture,
        LLMTimeOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new PublishedForecastLoss<T>(), 1.0)
    {
        options ??= new LLMTimeOptions<T>();
        _options = options;
        Options = _options;

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        // A usual rate for training a small language model without a warm-up.
        var llmTimeAdamOptions = new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> { InitialLearningRate = 1e-4 };
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this, llmTimeAdamOptions);
        _lossFunction = lossFunction ?? new PublishedForecastLoss<T>();
        // Wire it into the base slot. Without this _optimizer was assigned and never read: as a
        // Finance model, Train routes through FinancialModelBase -> TrainWithTape(.., TrainingOptimizer),
        // TrainingOptimizer defaults to null, and the framework default optimizer won instead. Same
        // dead-dependency shape as MegaTTS/_optimizer and LiteDVDNet; MOIRAI wires it exactly this way.
        SetBaseTrainOptimizer(_optimizer);

        CopyOptionsToFields(options);
        InitializeLayers();
    }

    private void CopyOptionsToFields(LLMTimeOptions<T> options)
    {
        _contextLength = options.ContextLength;
        _forecastHorizon = options.ForecastHorizon;
        _hiddenDimension = options.HiddenDimension;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _dropout = options.DropoutRate;
        _modelSize = options.ModelSize;

        if (options.NumSamples < 1)
            throw new ArgumentException("NumSamples must be at least 1.", nameof(options));
        if (!(options.Temperature >= 0) || double.IsInfinity(options.Temperature))
            throw new ArgumentException("Temperature must be zero or positive.", nameof(options));
        if (options.NumDecimalPlaces < 0 || options.NumDecimalPlaces > DigitSerializer.MaxDecimalPlaces)
            throw new ArgumentException(
                $"NumDecimalPlaces must be between 0 and {DigitSerializer.MaxDecimalPlaces}.", nameof(options));
        _numDecimalPlaces = options.NumDecimalPlaces;
        _numSamples = options.NumSamples;
        _temperature = options.Temperature;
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultLLMTimeLayers(
                Architecture, _contextLength, _forecastHorizon,
                _hiddenDimension, _numLayers, _numHeads, _dropout));
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return ForecastCore(input, null);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <inheritdoc/>
    /// <remarks>
    /// LLMTime's real forward (<see cref="ForwardNative"/>) instance-normalizes the series and
    /// promotes a rank-1 [context] input to a rank-2 [1, context] batch before running the layer
    /// stack, whose leading ReshapeLayer expects a per-sample element count of <c>context</c>. The
    /// base layer-by-layer walk skips that preprocessing, so a rank-1 probe input reaches the
    /// ReshapeLayer as [context] (read as <c>context</c> samples of 1 element) and throws an
    /// element-count mismatch. Apply the same preprocessing here so the activations reflect the
    /// real forward path.
    /// </remarks>
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode)
            return base.GetNamedLayerActivations(input);

        return base.GetNamedLayerActivations(HistoryTokens(input));
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "LLMTime" },
                { "ContextLength", _contextLength },
                { "ForecastHorizon", _forecastHorizon },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumDecimalPlaces", _numDecimalPlaces },
                { "NumSamples", _numSamples },
                { "Temperature", _temperature },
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
        bool wantsQuantiles = quantiles is { Length: > 0 };
        if (!_useNativeMode)
        {
            if (wantsQuantiles)
                throw new NotSupportedException(
                    "An ONNX LLMTime does not support quantile forecasting: only its point forecast is read. Use the native model.");
            return ForecastOnnx(historicalData);
        }

        var levels = quantiles is { Length: > 0 } ? quantiles : new[] { 0.5 };
        ForecastQuantiles<T>.ValidateLevels(levels);
        var forecast = ForecastQuantiles<T>.OfSamples(SampleForecasts(historicalData), levels);
        if (wantsQuantiles) return forecast;
        // The published point forecast is the median of the samples.
        return Engine.Reshape(
            forecast, historicalData.Rank == 1 ? new[] { _forecastHorizon } : new[] { forecast.Shape[0], _forecastHorizon });
    }

    /// <inheritdoc/>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        // LLMTime is inherently autoregressive (token-by-token prediction)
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
        => NormalizeInstanceOnTape(input, DefaultRevInEpsilon, out _, out _);

    /// <inheritdoc/>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["ContextLength"] = NumOps.FromDouble(_contextLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["HiddenDimension"] = NumOps.FromDouble(_hiddenDimension),
            ["NumLayers"] = NumOps.FromDouble(_numLayers),
            ["Temperature"] = NumOps.FromDouble(_temperature),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>Training texts are padded to a multiple of this length, so few different shapes occur.</summary>
    private const int LengthStep = 32;

    private DigitSerializer Serializer => new(_numDecimalPlaces);

    /// <summary>One series per row, cut to the last <see cref="SequenceLength"/> steps.</summary>
    private double[][] Histories(Tensor<T> input)
    {
        if (input.Rank == 3 && input.Shape[2] != 1)
            throw new ArgumentException($"LLMTime forecasts one variable, but the input has {input.Shape[2]}.", nameof(input));
        int batch = input.Rank == 1 ? 1 : input.Shape[0];
        int length = input.Length / batch;
        int kept = Math.Min(length, _contextLength);
        double[] values = input.Contiguous().Cast<double>().ToArray();
        return Enumerable.Range(0, batch)
            .Select(row => values.Skip(row * length + length - kept).Take(kept).ToArray()).ToArray();
    }

    /// <summary>The token ids of one series, and the scaling the numbers were written in.</summary>
    private List<int> Written(double[] history, out double shift, out double scale)
    {
        (shift, scale) = DigitSerializer.FitScaler(history);
        var tokens = new List<int>();
        var serializer = Serializer;
        foreach (double value in history) serializer.Write((value - shift) / scale, tokens);
        return tokens;
    }

    private static Tensor<T> ToTensor(double[] values, params int[] shape)
        => new Tensor<double>(shape, new Vector<double>(values)).Cast<T>();

    /// <summary>[batch, length] token ids; shorter texts end in separators.</summary>
    private static Tensor<T> TokenTensor(IReadOnlyList<List<int>> texts, int length)
    {
        var ids = new double[texts.Count * length];
        for (int i = 0; i < ids.Length; i++) ids[i] = DigitSerializer.Separator;
        for (int row = 0; row < texts.Count; row++)
            for (int t = 0; t < Math.Min(length, texts[row].Count); t++) ids[row * length + t] = texts[row][t];
        return ToTensor(ids, texts.Count, length);
    }

    private Tensor<T> HistoryTokens(Tensor<T> input)
    {
        var texts = Histories(input).Select(history => Written(history, out _, out _)).ToArray();
        return TokenTensor(texts, texts.Max(text => text.Count));
    }

    /// <summary>[batch, length, tokens] next-token logits of [batch, length] token ids.</summary>
    private Tensor<T> Logits(Tensor<T> tokens)
    {
        var current = tokens;
        foreach (var layer in Layers) current = layer.Forward(current);
        return current;
    }

    /// <inheritdoc/>
    /// <remarks>The next-token logits of the written history: a sampled forecast has no gradient.</remarks>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input) => Logits(HistoryTokens(input));

    /// <inheritdoc/>
    /// <remarks>The input is a series, not the token ids the first layer reads.</remarks>
    public override LayerInputDomain GetInputDomain(int[]? inputShape) => LayerInputDomain.Continuous;

    /// <inheritdoc/>
    /// <remarks>
    /// The language model's own loss: the mean cross-entropy of every next token of the history and the target, written in the
    /// history's scale.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode) return null;
        if (LossFunction is not PublishedForecastLoss<T>)
            throw new NotSupportedException(
                $"LLMTime is trained on the cross-entropy of its digits and cannot use {LossFunction.GetType().Name}: its sampled "
                + "forecast has no gradient. Leave the loss function unset.");

        var histories = Histories(input);
        if (target.Length != histories.Length * _forecastHorizon)
            throw new ArgumentException(
                $"The target must hold {_forecastHorizon} steps for each of the {histories.Length} series, but holds "
                + $"{target.Length} values.", nameof(target));

        double[] future = target.Contiguous().Cast<double>().ToArray();
        var serializer = Serializer;
        var texts = new List<List<int>>();
        for (int row = 0; row < histories.Length; row++)
        {
            var text = Written(histories[row], out double shift, out double scale);
            for (int t = 0; t < _forecastHorizon; t++)
                serializer.Write((future[row * _forecastHorizon + t] - shift) / scale, text);
            texts.Add(text);
        }

        int length = (texts.Max(text => text.Count) - 1 + LengthStep - 1) / LengthStep * LengthStep;
        // One-hot next tokens that sum to one over the batch. Padding and missing values are not predicted.
        var next = new double[texts.Count * length * DigitSerializer.TokenCount];
        int predicted = texts.Sum(text => text.Skip(1).Count(token => token != DigitSerializer.Missing));
        for (int row = 0; row < texts.Count; row++)
            for (int t = 1; t < texts[row].Count; t++)
                if (texts[row][t] != DigitSerializer.Missing)
                    next[(row * length + t - 1) * DigitSerializer.TokenCount + texts[row][t]] = 1.0 / predicted;

        return new[]
        {
            new Training.TrainingObjective<T>(
                new[] { TokenTensor(texts, length), ToTensor(next, texts.Count, length, DigitSerializer.TokenCount) },
                data => Engine.TensorNegate(Engine.ReduceSum(
                    Engine.TensorMultiply(Engine.TensorLogSoftmax(Logits(data[0]), axis: -1), data[1]),
                    new[] { 0, 1, 2 }, keepDims: false))) { Optimizer = _optimizer }
        };
    }

    /// <inheritdoc/>
    /// <remarks>Rejects a model saved before the numbers were written as digits.</remarks>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        if (_useNativeMode && Architecture.Layers is not { Count: > 0 } && Layers.Count > 0 && Layers[0] is not EmbeddingLayer<T>)
            throw new InvalidOperationException(
                "This LLMTime was saved by a version that read the raw numbers instead of their digits. Its weights do not fit "
                + "the current model: train a new one.");
    }

    /// <summary>[batch, horizon, samples] forecasts in the input's scale. The same seed and input give the same samples.</summary>
    private Tensor<T> SampleForecasts(Tensor<T> input)
    {
        using var noGrad = new NoGradScope<T>();
        var histories = Histories(input);
        var samples = new double[histories.Length * _forecastHorizon * _numSamples];
        for (int row = 0; row < histories.Length; row++)
            SampleRow(histories[row], samples, row * _forecastHorizon * _numSamples);
        return ToTensor(samples, histories.Length, _forecastHorizon, _numSamples);
    }

    private void SampleRow(double[] history, double[] samples, int offset)
    {
        // Every row starts the same random sequence, so its forecast does not depend on the rest of the batch.
        var random = RandomHelper.CreateSeededRandom(_options.Seed ?? Architecture.RandomSeed ?? 0);
        var serializer = Serializer;
        var prompt = Written(history, out double shift, out double scale);
        var writers = Enumerable.Range(0, _numSamples).Select(_ => new NumberWriter(serializer.MaxDigits)).ToArray();

        // The samples share the prompt, so it is read once; then each step reads one token per sample.
        bool cached = Layers.All(layer => layer is EmbeddingLayer<T> or DropoutLayer<T> or RMSNormalizationLayer<T> or DenseLayer<T>
            || layer is PreLNTransformerBlock<T> { AttentionLayer: GroupedQueryAttentionLayer<T> });
        var caches = cached
            ? Layers.OfType<PreLNTransformerBlock<T>>().Select(block => ((GroupedQueryAttentionLayer<T>)block.AttentionLayer).CreateStepState()).ToArray()
            : Array.Empty<GroupedQueryAttentionStepState<T>>();
        var texts = writers.Select(_ => new List<int>(prompt)).ToArray();
        double[] logits = LastLogits(TokenTensor(new[] { prompt }, prompt.Count), cached, caches);
        for (int i = 0; i < caches.Length; i++) caches[i] = caches[i].Repeat(_numSamples);

        bool shared = true;
        while (true)
        {
            var next = new double[_numSamples];
            bool writing = false;
            for (int s = 0; s < _numSamples; s++)
            {
                var writer = writers[s];
                int token = DigitSerializer.Separator;
                if (writer.Written < _forecastHorizon)
                {
                    token = Draw(logits, shared ? 0 : s * DigitSerializer.TokenCount, writer, random);
                    if (token == DigitSerializer.Separator)
                        samples[offset + writer.Written * _numSamples + s] = serializer.Read(writer.Units, writer.Negative) * scale + shift;
                    writer.Accept(token);
                    writing |= writer.Written < _forecastHorizon;
                }

                next[s] = token;
                if (!cached) texts[s].Add(token);
            }

            if (!writing) return;
            var tokens = cached ? ToTensor(next, _numSamples, 1) : TokenTensor(texts, texts[0].Count);
            logits = LastLogits(tokens, cached, caches);
            shared = false;
        }
    }

    /// <summary>The logits after the last token of each text.</summary>
    private double[] LastLogits(Tensor<T> tokens, bool cached, GroupedQueryAttentionStepState<T>[] caches)
    {
        Tensor<T> current;
        if (cached)
        {
            current = tokens;
            int block = 0;
            foreach (var layer in Layers)
            {
                if (layer is DropoutLayer<T>) continue;
                current = layer is PreLNTransformerBlock<T> decoder ? decoder.Step(current, caches[block++]) : layer.Forward(current);
            }
        }
        else
        {
            current = Logits(tokens);
        }

        return Engine.TensorNarrow(current, 1, current.Shape[1] - 1, 1).Contiguous().Cast<double>().ToArray();
    }

    /// <summary>
    /// Draws the next token at the temperature among those that can follow, as the published code restricts the language
    /// model to digits, signs and separators. Temperature 0 takes the likeliest one.
    /// </summary>
    private int Draw(double[] logits, int offset, NumberWriter writer, Random random)
    {
        int[] allowed = Enumerable.Range(0, DigitSerializer.TokenCount).Where(writer.Allows).ToArray();
        double highest = allowed.Max(token => logits[offset + token]);
        if (_temperature == 0) return allowed.First(token => logits[offset + token] >= highest || double.IsNaN(highest));

        double[] weights = allowed.Select(token => Math.Exp((logits[offset + token] - highest) / _temperature)).ToArray();
        double left = random.NextDouble() * weights.Sum();
        for (int i = 0; i < allowed.Length; i++)
        {
            left -= weights[i];
            if (left < 0) return allowed[i];
        }

        return allowed[allowed.Length - 1];
    }

    /// <summary>The number a sample is writing.</summary>
    private sealed class NumberWriter
    {
        private readonly int _maxDigits;
        private int _digits;

        public NumberWriter(int maxDigits) => _maxDigits = maxDigits;

        /// <summary>The finished numbers.</summary>
        public int Written { get; private set; }

        public long Units { get; private set; }

        public bool Negative { get; private set; }

        public bool Allows(int token) => token switch
        {
            DigitSerializer.Separator => _digits > 0,
            DigitSerializer.Minus => _digits == 0 && !Negative,
            DigitSerializer.Missing => false,
            // Numbers are written without leading zeros, so nothing follows a first 0.
            _ => _digits < _maxDigits && !(_digits > 0 && Units == 0),
        };

        public void Accept(int token)
        {
            switch (token)
            {
                case DigitSerializer.Separator:
                    Written++;
                    Units = 0;
                    _digits = 0;
                    Negative = false;
                    break;
                case DigitSerializer.Minus:
                    Negative = true;
                    break;
                default:
                    Units = 10 * Units + token;
                    _digits++;
                    break;
            }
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
