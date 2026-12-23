using AiDotNet.LearningRateSchedulers;
using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// iTransformer (Inverted Transformer) neural network for time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// iTransformer inverts the traditional transformer approach by treating each variable (channel)
/// as a token instead of each time step. This allows the model to learn cross-variable dependencies
/// more effectively through the attention mechanism.
/// </para>
/// <para>
/// <b>For Beginners:</b> Traditional transformers for time series treat each time step as a "word".
/// iTransformer flips this - it treats each variable (like price, volume) as a "word". This way,
/// the attention mechanism learns how different variables relate to each other, which is often
/// more useful for forecasting than just looking at temporal patterns.
/// </para>
/// <para>
/// <b>Reference:</b> Liu et al., "iTransformer: Inverted Transformers Are Effective for Time Series Forecasting",
/// ICLR 2024. https://arxiv.org/abs/2310.06625
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an iTransformer for multivariate forecasting with inverted attention
/// // Treats each variable as a token instead of each time step for better cross-variable learning
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with inverted variable-as-token attention
/// var model = new ITransformer&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new ITransformer&lt;double&gt;(architecture, "itransformer_traffic.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("iTransformer: Inverted Transformers Are Effective for Time Series Forecasting", "https://arxiv.org/abs/2310.06625", Year = 2024, Authors = "Yong Liu, Tengge Hu, Haoran Zhang, Haixu Wu, Shiyu Wang, Lintao Ma, Mingsheng Long")]
[PaperOptimizer(OptimizerKind.Adam, ReferenceBatchSize = 32, LearningRate = 1e-4,
                Schedule = LearningRateSchedulerType.Exponential, DecayRate = 0.5,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Provenance = RecipeProvenance.Searched,
                SearchedValues = [1e-3, 5e-4, 1e-4],
                Source = "Liu et al. 2024, App. A.2: Adam, batch size 32, 10 epochs, the initial rate searched among 1e-3, 5e-4 and 1e-4. The official run.py defaults to 1e-4 and halves the rate after every epoch (lradj type1).")]
public partial class ITransformer<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    private readonly bool _useNativeMode;

    #endregion

    
    #region Native Mode Fields

    /// <summary>
    /// Instance normalization mean (for RevIN).
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceMean;

    /// <summary>
    /// Instance normalization standard deviation (for RevIN).
    /// </summary>
    [Scratch]
    private Tensor<T>? _instanceStd;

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
    private readonly ITransformerOptions<T> _options;

    /// <summary>
    /// The input sequence length.
    /// </summary>
    private int _sequenceLength;

    /// <summary>
    /// The prediction horizon.
    /// </summary>
    private int _predictionHorizon;

    /// <summary>
    /// The number of input features.
    /// </summary>
    private int _numFeatures;

    #endregion

    #region IForecastingModel Properties

    // 1: computes as the published network. Files of 0.236.1 and before hold weights of another one.
    private protected override int NetworkVersion => 1;

    /// <summary>
    /// The history <c>[batch, SequenceLength, variables]</c>, with the covariates after the variables when there are any.
    /// </summary>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => _options is { NumCovariates: > 0 }
            ? base.GetInputShapeConstraint() with { ExactAxisSizes = new[] { 0, SequenceLength, NumFeatures + _options.NumCovariates } }
            : base.GetInputShapeConstraint();

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _predictionHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> iTransformer doesn't use patches - it embeds entire variable
    /// time series as tokens. This property returns 0 to indicate patching is not used.
    /// </para>
    /// </remarks>
    public override int PatchSize => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> iTransformer doesn't use patches, so stride is not applicable.
    /// This property returns 0.
    /// </para>
    /// </remarks>
    public override int Stride => 0;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In iTransformer, "channel independent" means something different.
    /// The model processes all channels together through cross-variable attention, but each
    /// variable produces its own independent forecast. This returns false because channels
    /// interact through attention.
    /// </para>
    /// </remarks>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an iTransformer network using a pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="sequenceLength">Input sequence length (default: 96).</param>
    /// <param name="predictionHorizon">Prediction horizon (default: 96).</param>
    /// <param name="numFeatures">Number of input features (default: 7).</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained ONNX model.
    /// ONNX allows you to use models trained in other frameworks (like PyTorch) directly
    /// in C# without retraining.
    ///
    /// Example:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
    ///     inputHeight: 96,   // sequence_length
    ///     inputWidth: 7);    // num_features
    ///
    /// var model = new ITransformer&lt;double&gt;(arch, "itransformer_etth1.onnx");
    /// var forecast = model.Predict(historicalData);
    /// </code>
    /// </para>
    /// </remarks>
    public ITransformer(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ITransformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(),
               options?.GradientClipNorm ?? 0.0)
    {
        // Validate ONNX model path
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new ITransformerOptions<T>();
        ValidateOptions(options);
        _options = options;
        Options = _options;

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;

        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = options.NumFeatures;

        InferenceSession? session = null;
        try
        {
            session = new InferenceSession(onnxModelPath);
            OnnxSession = session;
            _optimizer = optimizer ?? CreateForecastOptimizer(
                options.LearningRate, options.GradientClipNorm, options.Epochs, options.BatchSize);
            _lossFunction = lossFunction ?? options.LossFunction ?? new MeanSquaredErrorLoss<T>();
            InitializeLayers();
        }
        catch
        {
            session?.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Creates an iTransformer network using native library layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="sequenceLength">Input sequence length (default: 96).</param>
    /// <param name="predictionHorizon">Prediction horizon (default: 96).</param>
    /// <param name="numFeatures">Number of input features (default: 7).</param>
    /// <param name="numLayers">Number of transformer encoder layers (default: 2).</param>
    /// <param name="numHeads">Number of attention heads (default: 8).</param>
    /// <param name="modelDimension">Model dimension (default: 512).</param>
    /// <param name="feedForwardDimension">Feedforward dimension (default: 512).</param>
    /// <param name="useInstanceNormalization">Whether to use RevIN (default: true).</param>
    /// <param name="dropout">Dropout rate (default: 0.1).</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train an iTransformer model from scratch.
    /// iTransformer works by treating each variable as a token and learning cross-variable
    /// relationships through attention.
    ///
    /// Key parameters:
    /// - <b>sequenceLength</b>: How far back to look (e.g., 96 hours of history)
    /// - <b>predictionHorizon</b>: How far ahead to forecast (e.g., 96 hours ahead)
    /// - <b>numFeatures</b>: How many variables you have (e.g., 7 for OHLCV + indicators)
    /// - <b>numHeads</b>: Each head learns different cross-variable relationships
    ///
    /// Example:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
    ///     inputHeight: 96,
    ///     inputWidth: 7);
    ///
    /// var model = new ITransformer&lt;double&gt;(arch,
    ///     sequenceLength: 96,
    ///     predictionHorizon: 96,
    ///     numFeatures: 7);
    ///
    /// model.Train(inputs, targets);
    /// var forecast = model.Predict(newData);
    /// </code>
    /// </para>
    /// </remarks>
    public ITransformer(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        ITransformerOptions<T>? options = null)
        : base(architecture,
               lossFunction ?? options?.LossFunction ?? new MeanSquaredErrorLoss<T>(),
               options?.GradientClipNorm ?? 0.0)
    {
        options ??= new ITransformerOptions<T>();

        ValidateOptions(options);

        _options = options;
        Options = _options;

        _useNativeMode = true;
        _sequenceLength = options.SequenceLength;
        _predictionHorizon = options.PredictionHorizon;
        _numFeatures = options.NumFeatures;

        _optimizer = optimizer ?? CreateForecastOptimizer(
                options.LearningRate, options.GradientClipNorm, options.Epochs, options.BatchSize);
        _lossFunction = lossFunction ?? options.LossFunction ?? new MeanSquaredErrorLoss<T>();

        InitializeLayers();
    }

    private static void ValidateOptions(ITransformerOptions<T> options)
    {
        var errors = options.Validate();
        if (errors.Count > 0) throw new ArgumentException(string.Join(" ", errors), nameof(options));
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Builds the network of the reference: a linear map of each variable's history to a token, the encoder blocks, a
    /// normalization, and a linear map of each token to its variable's forecast.
    /// </summary>
    /// <remarks>
    /// Layers from the architecture replace all of these. They run one after another on
    /// <c>[batch, variables, SequenceLength]</c> and must end with <c>[batch, variables, PredictionHorizon]</c>.
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (_useNativeMode)
        {
            int width = _options.ModelDimension;
            var random = RandomHelper.CreateSeededRandom(InitializationSeed);
            var embedding = new DenseLayer<T>(width, activationFunction: null);
            Layers.Add(embedding);
            // Also at rate 0, so the first weights of a seed do not depend on the rate.
            Layers.Add(new DropoutLayer<T>(_options.Dropout));
            for (int i = 0; i < _options.NumLayers; i++)
                Layers.Add(new ITransformerEncoderLayer<T>(
                    width, _options.NumHeads, _options.FeedForwardDimension, _options.Dropout, _options.AttentionDropout ?? _options.Dropout,
                    _options.FeedForwardActivation, _options.UsePreNorm, _options.UseChannelAttention));
            Layers.Add(new LayerNormalizationLayer<T>(width, 1e-5));
            var projection = new DenseLayer<T>(_predictionHorizon, activationFunction: null);
            Layers.Add(projection);
            InitializeLikeTorchLinear(embedding, _sequenceLength, width, random);
            InitializeLikeTorchLinear(projection, width, _predictionHorizon, random);
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Training is only supported when using native mode (C# layers),
    /// not when using a pretrained ONNX model. Native mode allows you to adjust the model's
    /// parameters to fit your specific data.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Makes a prediction using the input tensor.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, sequence_length, num_features].</param>
    /// <returns>Output tensor of shape [batch_size, prediction_horizon, num_features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method takes historical time series data and returns
    /// predictions for future time steps. The input should contain your historical data
    /// organized as [samples, time_steps, features].
    /// </para>
    /// <para>
    /// Example:
    /// <code>
    /// // Input: 96 time steps, 7 features
    /// var historicalData = new Tensor&lt;double&gt;(new[] { 1, 96, 7 }, data);
    /// var forecast = model.Predict(historicalData);
    /// // Output: 96 predicted time steps, 7 features
    /// </code>
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return Forecast(input);
    }

    /// <summary>
    /// Training-mode forward: calls <see cref="Forward"/> directly so
    /// attention dropout and the inverted-variable projection stay in
    /// training mode under the gradient tape. The default path uses
    /// <c>ForecastNative</c>, which disables training-time behavior.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <summary>
    /// Gets metadata about the model for serialization and inspection.
    /// </summary>
    /// <returns>A ModelMetadata object containing model information.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Metadata describes the model's configuration and structure.
    /// This is useful for saving/loading models, logging experiments, and understanding
    /// what a saved model does without loading it fully.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "iTransformer" },
                { "SequenceLength", _sequenceLength },
                { "PredictionHorizon", _predictionHorizon },
                { "NumFeatures", _numFeatures },
                { "NumLayers", _options.NumLayers },
                { "NumHeads", _options.NumHeads },
                { "ModelDimension", _options.ModelDimension },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts with optional uncertainty quantification.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, sequence_length, num_features].</param>
    /// <param name="quantiles">Optional quantiles for prediction intervals (e.g., [0.1, 0.5, 0.9]).</param>
    /// <returns>Forecast tensor of shape [batch_size, prediction_horizon, num_features].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method predicts future values for all your variables.
    /// The input is your historical data, and the output is predictions for each variable.
    /// </para>
    /// <para>
    /// Unlike PatchTST which processes patches, iTransformer processes each variable's
    /// entire time series as a single token, then uses attention to learn cross-variable
    /// relationships before generating forecasts.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> input, double[]? quantiles)
    {
        RejectQuantiles(quantiles);
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        if (_useNativeMode)
        {
            return ForecastNative(input, quantiles);
        }
        else
        {
            return ForecastOnnx(input);
        }
    }

    /// <summary>
    /// Applies instance normalization (RevIN) during inference for distribution shift handling.
    /// </summary>
    /// <param name="input">Input tensor to normalize.</param>
    /// <returns>Normalized tensor with zero mean and unit variance per instance.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN helps the model handle data where statistics change over time.
    /// For example, if stock prices go from $100 to $1000, RevIN normalizes each sequence
    /// so the model sees consistent, standardized data regardless of the absolute scale.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (!_options.UseInstanceNormalization)
            return input;

        return ApplyRevIN(input, normalize: true);
    }

    /// <summary>
    /// Gets financial-specific metrics from the model.
    /// </summary>
    /// <returns>Dictionary containing model configuration metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns information about the model's configuration:
    /// </para>
    /// <para>
    /// <list type="bullet">
    /// <item><b>SequenceLength:</b> Input history length</item>
    /// <item><b>PredictionHorizon:</b> Forecast length</item>
    /// <item><b>NumFeatures:</b> Number of variables (tokens in iTransformer)</item>
    /// <item><b>ParameterCount:</b> Total trainable parameters</item>
    /// </list>
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["PredictionHorizon"] = NumOps.FromDouble(_predictionHorizon),
            ["NumFeatures"] = NumOps.FromDouble(_numFeatures),
            ["NumTokens"] = NumOps.FromDouble(_numFeatures + _options.NumCovariates),
            ["ParameterCount"] = NumOps.FromDouble(GetParameterCount())
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the iTransformer network.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <returns>Output tensor containing the forecast.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass is how data flows through the network.
    /// In iTransformer, the key innovation is the "inverted" approach:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>RevIN (optional):</b> Normalize input to handle distribution shift</item>
    /// <item><b>Inversion:</b> Transpose data so each variable becomes a token
    /// (shape changes from [batch, time, features] to [batch, features, time])</item>
    /// <item><b>Variate Embedding:</b> Embed each variable's time series into a dense vector</item>
    /// <item><b>Cross-Variable Attention:</b> Learn relationships between variables</item>
    /// <item><b>Output Projection:</b> Generate forecasts for each variable</item>
    /// <item><b>Un-inversion:</b> Transpose back to [batch, time, features]</item>
    /// <item><b>Reverse RevIN:</b> Scale back to original data range</item>
    /// </list>
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        int covariates = _options.NumCovariates, last = input.Rank - 1;
        if (input.Rank == 2 && _numFeatures + covariates == 1 && input.Shape[1] == _sequenceLength)
        {
            // One series in each row.
            var rows = Forward(Engine.Reshape(input, new[] { input.Shape[0], _sequenceLength, 1 }));
            return Engine.Reshape(rows, new[] { input.Shape[0], _predictionHorizon });
        }

        if (input.Rank is not (2 or 3) || input.Shape[last] != _numFeatures + covariates || input.Shape[last - 1] != _sequenceLength)
            throw new ArgumentException(
                $"iTransformer takes [batch, {_sequenceLength}, {_numFeatures + covariates}]: {_numFeatures} variables, then {covariates} " +
                $"covariates. It got [{string.Join(", ", input.Shape.ToArray())}].", nameof(input));
        var x = input.Rank == 2 ? Engine.Reshape(input, new[] { 1, _sequenceLength, _numFeatures + covariates }) : input;
        int batch = x.Shape[0];

        // Only the forecast variables are normalized; covariates become tokens as they are, and give no forecast.
        var series = covariates > 0 ? Engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { batch, _sequenceLength, _numFeatures }) : x;
        if (_options.UseInstanceNormalization) series = ApplyRevIN(series, normalize: true);
        if (covariates > 0)
            series = Engine.TensorConcatenate(
                new[] { series, Engine.TensorSlice(x, new[] { 0, 0, _numFeatures }, new[] { batch, _sequenceLength, covariates }) }, 2);

        // Each variable's whole history is one token.
        var tokens = Engine.TensorPermute(series, new[] { 0, 2, 1 });
        foreach (var layer in Layers) tokens = layer.Forward(tokens);
        if (covariates > 0) tokens = Engine.TensorSlice(tokens, new[] { 0, 0, 0 }, new[] { batch, _numFeatures, _predictionHorizon });

        var output = Engine.TensorPermute(tokens, new[] { 0, 2, 1 });
        if (_options.UseInstanceNormalization) output = ApplyRevIN(output, normalize: false);
        return input.Rank == 2 ? Engine.Reshape(output, new[] { _predictionHorizon, _numFeatures }) : output;
    }

    /// <summary>
    /// Generates forecasts using native C# layers.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <param name="quantiles">Optional quantiles for uncertainty estimation.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method runs the iTransformer using pure C# neural network
    /// layers. It ensures the model is in inference mode (no dropout) before generating
    /// predictions.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(input);
    }

    /// <summary>
    /// Generates forecasts using a pretrained ONNX model.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <returns>Forecast tensor from the ONNX model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX mode uses a pretrained model for inference.
    /// The process converts data to ONNX format, runs the model, and converts back.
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
    /// Applies Reversible Instance Normalization (RevIN) to handle distribution shift.
    /// </summary>
    /// <param name="input">Input tensor to normalize or denormalize.</param>
    /// <param name="normalize">True to normalize (before model), false to denormalize (after model).</param>
    /// <returns>Normalized or denormalized tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN handles the common problem in time series where data
    /// statistics change over time (non-stationarity). For example, stock prices might
    /// average $100 one year and $500 the next.
    /// </para>
    /// <para>
    /// RevIN normalizes each input sequence to zero mean and unit variance, processes it
    /// through the model, then reverses the normalization so predictions are in the
    /// original scale.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
        if (normalize)
        {
            // Per (instance, feature) over the time axis only, as in the RevIN reference: each batch row keeps its own
            // statistics, so no row's forecast depends on the rest of its batch (#2915). The statistics are constants
            // for the reverse step (paper-faithful affine reverse).
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var normalized = NormalizePerInstanceFeatureOnTape(input, _numFeatures, RevINEpsilon, out var mean, out var std);
            _instanceMean = mean;
            _instanceStd = std;
            return normalized;
        }

        if (_instanceMean is null || _instanceStd is null)
            return input;

        // Tape-connected denormalization: output * std + mean, each batch row and feature restored by its own
        // statistics. Manual per-element indexing here detached the graph right before the loss.
        return DenormalizePerInstanceFeature(input, _instanceMean, _instanceStd);
    }

    /// <summary>Added to each feature's variance before the square root (the RevIN reference's eps).</summary>
    private const double RevINEpsilon = 1e-5;

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the iTransformer model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources, false if called from finalizer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Cleanup method that releases resources when the model is no longer needed.
    /// In ONNX mode, this releases the inference session. Use the model in a using statement
    /// for automatic cleanup:
    /// <code>
    /// using var model = new ITransformer&lt;double&gt;(architecture);
    /// // Use the model...
    /// // Automatically cleaned up here
    /// </code>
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


