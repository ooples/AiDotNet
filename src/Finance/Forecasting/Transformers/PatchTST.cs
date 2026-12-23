using System.IO;
using System.Linq;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Base;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

namespace AiDotNet.Finance.Forecasting.Transformers;

/// <summary>
/// PatchTST (Patch Time Series Transformer) neural network for long-term time series forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// PatchTST is a state-of-the-art transformer model for long-term time series forecasting.
/// It introduces patching (dividing time series into segments) and channel independence
/// to achieve efficient and accurate forecasting.
/// </para>
/// <para><b>For Beginners:</b> PatchTST treats a time series like a sentence: it breaks the
/// data into "patches" (chunks of consecutive values) just as a sentence is split into words.
/// A transformer then processes these patches to make predictions. This patching trick reduces
/// computational cost dramatically while capturing long-range patterns. Each variable in a
/// multivariate series is processed independently, which surprisingly improves accuracy.</para>
/// <para>
/// Reference: Nie et al., "A Time Series is Worth 64 Words: Long-term Forecasting
/// with Transformers", ICLR 2023. https://arxiv.org/abs/2211.14730
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a PatchTST for long-term forecasting with patching and channel independence
/// // Divides time series into patches (like words in a sentence) for efficient transformer processing
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 96, inputWidth: 7, inputDepth: 1, outputSize: 24);
///
/// // Training mode with patch embedding and channel-independent processing
/// var model = new PatchTST&lt;double&gt;(architecture);
///
/// // ONNX inference mode with pre-trained model
/// var onnxModel = new PatchTST&lt;double&gt;(architecture, "patchtst_etth1.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("A Time Series is Worth 64 Words: Long-term Forecasting with Transformers", "https://arxiv.org/abs/2211.14730", Year = 2023, Authors = "Yuqi Nie, Nam H. Nguyen, Phanwadee Sinthong, Jayant Kalagnanam")]
public partial class PatchTST<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Native Mode Fields


    /// <summary>
    /// The learned position encoding W_pos, [networks, patches, model dimension]. Null with layers supplied through the
    /// architecture.
    /// </summary>
    [TrainableParameter]
    private Tensor<T>? _positionEncoding;

    /// <summary>The learned gain of the input scaling, [networks, features], null without it.</summary>
    [TrainableParameter]
    private Tensor<T>? _scalingGain;

    /// <summary>The learned offset of the input scaling, [networks, features], null without it.</summary>
    [TrainableParameter]
    private Tensor<T>? _scalingOffset;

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
    private readonly PatchTSTOptions<T> _options;

    private bool _padEnd;
    private bool _individualHead;
    private bool _useDecomposition;
    private int _decompositionKernelSize;
    private double _attentionDropout;
    private double _headDropout;
    private bool _useAffineScaling;
    private bool _subtractLast;
    private bool _usePreNorm;
    private bool _useBatchNorm;
    private bool _useResidualAttention;

    /// <summary>
    /// The patch size.
    /// </summary>
    private int _patchSize;

    /// <summary>
    /// The stride between patches.
    /// </summary>
    private int _stride;

    /// <summary>
    /// The number of transformer layers.
    /// </summary>
    private int _numLayers;

    /// <summary>
    /// The number of attention heads.
    /// </summary>
    private int _numHeads;

    /// <summary>
    /// The model dimension.
    /// </summary>
    private int _modelDimension;

    /// <summary>
    /// The feedforward dimension.
    /// </summary>
    private int _feedForwardDimension;

    /// <summary>
    /// Whether to use channel-independent mode.
    /// </summary>
    private bool _channelIndependent;

    /// <summary>How each series of the window is scaled before the network, and its forecast afterwards.</summary>
    private ForecastInputScaling _inputScaling;

    /// <summary>The distribution the head outputs, or none for point forecasts.</summary>
    private ForecastDistribution _distributionOutput;

    /// <summary>
    /// Dropout rate.
    /// </summary>
    private double _dropout;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int PatchSize => _patchSize;

    /// <inheritdoc/>
    public override int Stride => _stride;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => _channelIndependent;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates a PatchTST network using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="sequenceLength">Input sequence length (default: 96).</param>
    /// <param name="predictionHorizon">Prediction horizon (default: 24).</param>
    /// <param name="numFeatures">Number of input features (default: 7).</param>
    /// <param name="patchSize">Patch size (default: 16).</param>
    /// <param name="stride">Stride between patches (default: 8).</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor when you have a pretrained ONNX model.
    ///
    /// ONNX (Open Neural Network Exchange) is a format for sharing trained models.
    /// This constructor loads a model that has already learned patterns from data,
    /// so you can use it immediately for predictions without training.
    ///
    /// Example:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
    ///     inputHeight: 96,   // sequence_length
    ///     inputWidth: 7);    // num_features
    ///
    /// var model = new PatchTST&lt;double&gt;(arch, "patchtst_etth1.onnx");
    /// var forecast = model.Predict(historicalData);
    /// </code>
    /// </para>
    /// </remarks>
    public PatchTST(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        PatchTSTOptions<T>? options = null)
        : this(options ?? new PatchTSTOptions<T>(), architecture, onnxModelPath, optimizer, lossFunction)
    {
    }

    /// <summary>
    /// Initializes the ONNX-backed model from an already-resolved options instance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base initializer needs SequenceLength, PredictionHorizon and NumFeatures and runs
    /// before the body, so the options must be resolved first. Options come first in the parameter
    /// list because a nullable and a non-nullable reference type are the same type to the compiler.
    /// </para>
    /// </remarks>
    private PatchTST(
        PatchTSTOptions<T> options,
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture, onnxModelPath, options.SequenceLength, options.PredictionHorizon, options.NumFeatures)
    {
        _options = options;
        Options = _options;

        // Every field below was previously a LITERAL here while the native constructor read the
        // same value from a parameter, so the two constructors described different models even
        // when handed the same options object. Both now read the options.
        _patchSize = options.PatchSize;
        _stride = options.Stride;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _channelIndependent = options.ChannelIndependent;
        _inputScaling = options.InputScaling;
        _distributionOutput = options.DistributionOutput;
        ValidateEnumOptions(options);
        _padEnd = options.PadEnd;
        _individualHead = options.IndividualHead;
        _useDecomposition = options.UseDecomposition;
        _decompositionKernelSize = options.DecompositionKernelSize;
        _attentionDropout = options.AttentionDropout;
        _headDropout = options.HeadDropout;
        _useAffineScaling = options.UseAffineScaling && _inputScaling != ForecastInputScaling.None;
        _subtractLast = options.SubtractLast;
        _usePreNorm = options.UsePreNorm;
        _useBatchNorm = options.UseBatchNorm;
        _useResidualAttention = options.UseResidualAttention;
        _dropout = options.Dropout;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // The optimizer's options alone decide the clipping, so a caller's own optimizer keeps its setting.
        MaxGradNorm = NumOps.Zero;
        // The official run_longExp.py trains with plain Adam and no gradient clipping.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, EnableGradientClipping = false });

        InitializeLayers();
    }

    /// <summary>
    /// Creates a PatchTST network using native library layers.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="sequenceLength">Input sequence length (default: 96).</param>
    /// <param name="predictionHorizon">Prediction horizon (default: 24).</param>
    /// <param name="numFeatures">Number of input features (default: 7).</param>
    /// <param name="patchSize">Patch size (default: 16).</param>
    /// <param name="stride">Stride between patches (default: 8).</param>
    /// <param name="numLayers">Number of transformer encoder layers (default: 3).</param>
    /// <param name="numHeads">Number of attention heads (default: 16).</param>
    /// <param name="modelDimension">Model dimension (default: 128).</param>
    /// <param name="feedForwardDimension">Feedforward dimension (default: 256).</param>
    /// <param name="channelIndependent">Whether to use channel-independent mode (default: true).</param>
    /// <param name="useInstanceNormalization">Whether to use RevIN (default: true).</param>
    /// <param name="dropout">Dropout rate (default: 0.05).</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to train a PatchTST model from scratch.
    ///
    /// PatchTST is like reading a book by looking at groups of words (patches) instead of
    /// individual letters. This makes it faster and often more accurate for time series forecasting.
    ///
    /// Key parameters explained:
    /// - <b>sequenceLength</b>: How far back in time the model looks (e.g., 96 hours of history)
    /// - <b>predictionHorizon</b>: How far ahead to forecast (e.g., next 24 hours)
    /// - <b>patchSize</b>: How many time steps are grouped together (e.g., 16 hours per patch)
    /// - <b>channelIndependent</b>: If true, each variable is processed separately (usually better)
    ///
    /// Example:
    /// <code>
    /// var arch = new NeuralNetworkArchitecture&lt;double&gt;(
    ///     inputType: InputType.ThreeDimensional,
    ///     inputHeight: 96,
    ///     inputWidth: 7);
    ///
    /// var model = new PatchTST&lt;double&gt;(arch,
    ///     sequenceLength: 96,
    ///     predictionHorizon: 24);
    ///
    /// model.Train(inputs, targets);
    /// var forecast = model.Predict(newData);
    /// </code>
    /// </para>
    /// </remarks>
    public PatchTST(
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null,
        PatchTSTOptions<T>? options = null)
        : this(options ?? new PatchTSTOptions<T>(), architecture, optimizer, lossFunction)
    {
    }

    /// <summary>
    /// Initializes the model from an already-resolved options instance.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The base initializer needs SequenceLength, PredictionHorizon and NumFeatures and runs
    /// before the body, so the options must be resolved first. Options come first in the
    /// parameter list because a nullable and a non-nullable reference type are the same type to
    /// the compiler.
    /// </para>
    /// </remarks>
    private PatchTST(
        PatchTSTOptions<T> options,
        NeuralNetworkArchitecture<T> architecture,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer,
        ILossFunction<T>? lossFunction)
        : base(architecture, options.SequenceLength, options.PredictionHorizon, options.NumFeatures, lossFunction)
    {
        // Same checks as before, reading the options rather than shadowing parameters. Kept as a
        // call rather than moved onto the options because PatchTSTOptions derives from
        // ModelOptions, which has no Require helper, and these throw ArgumentOutOfRangeException
        // for the positivity rules -- a type xUnit's Assert.Throws matches exactly.
        ValidateParameters(options.SequenceLength, options.PredictionHorizon, options.NumFeatures,
            options.PatchSize, options.Stride, options.NumLayers, options.NumHeads, options.ModelDimension);

        _options = options;
        Options = _options;

        _patchSize = options.PatchSize;
        _stride = options.Stride;
        _numLayers = options.NumLayers;
        _numHeads = options.NumHeads;
        _modelDimension = options.ModelDimension;
        _feedForwardDimension = options.FeedForwardDimension;
        _channelIndependent = options.ChannelIndependent;
        _inputScaling = options.InputScaling;
        _distributionOutput = options.DistributionOutput;
        ValidateEnumOptions(options);
        _padEnd = options.PadEnd;
        _individualHead = options.IndividualHead;
        _useDecomposition = options.UseDecomposition;
        _decompositionKernelSize = options.DecompositionKernelSize;
        _attentionDropout = options.AttentionDropout;
        _headDropout = options.HeadDropout;
        _useAffineScaling = options.UseAffineScaling && _inputScaling != ForecastInputScaling.None;
        _subtractLast = options.SubtractLast;
        _usePreNorm = options.UsePreNorm;
        _useBatchNorm = options.UseBatchNorm;
        _useResidualAttention = options.UseResidualAttention;
        _dropout = options.Dropout;

        // The rate this model publishes on its own options. Built bare, the optimizer
        // would use its own default instead and LearningRate would be configuration that
        // nothing reads — the defect that diverged MusicFlamingo's training.
        // The optimizer's options alone decide the clipping, so a caller's own optimizer keeps its setting.
        MaxGradNorm = NumOps.Zero;
        // The official run_longExp.py trains with plain Adam and no gradient clipping.
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this,
            new AiDotNet.Models.Options.AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            { InitialLearningRate = _options.LearningRate, EnableGradientClipping = false });

        InitializeLayers();
    }

    /// <summary>
    /// Executes ValidateParameters for the PatchTST.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the PatchTST model, ValidateParameters checks inputs and configuration. This protects the PatchTST architecture from mismatches and errors.
    /// </para>
    /// </remarks>
    private static void ValidateParameters(int sequenceLength, int predictionHorizon, int numFeatures,
        int patchSize, int stride, int numLayers, int numHeads, int modelDimension)
    {
        if (sequenceLength < 1)
            throw new ArgumentOutOfRangeException(nameof(sequenceLength), "Sequence length must be at least 1.");
        if (predictionHorizon < 1)
            throw new ArgumentOutOfRangeException(nameof(predictionHorizon), "Prediction horizon must be at least 1.");
        if (numFeatures < 1)
            throw new ArgumentOutOfRangeException(nameof(numFeatures), "Number of features must be at least 1.");
        if (patchSize < 1)
            throw new ArgumentOutOfRangeException(nameof(patchSize), "Patch size must be at least 1.");
        if (stride < 1 || stride > patchSize)
            throw new ArgumentOutOfRangeException(nameof(stride), "Stride must be between 1 and patch size.");
        if (sequenceLength < patchSize)
            throw new ArgumentException("Sequence length must be at least patch size.", nameof(sequenceLength));
        if (numLayers < 1)
            throw new ArgumentOutOfRangeException(nameof(numLayers), "Number of layers must be at least 1.");
        if (numHeads < 1)
            throw new ArgumentOutOfRangeException(nameof(numHeads), "Number of heads must be at least 1.");
        if (modelDimension % numHeads != 0)
            throw new ArgumentException("Model dimension must be divisible by number of heads.", nameof(modelDimension));
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for PatchTST.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method sets up the building blocks of the PatchTST model.
    /// PatchTST has a specific architecture designed for time series forecasting:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Patch Embedding:</b> Converts each patch (segment) of time series into a
    /// dense vector representation that the transformer can process.</item>
    /// <item><b>Transformer Encoders:</b> Multiple layers that use self-attention to learn
    /// which parts of the historical data are most important for prediction.</item>
    /// <item><b>Output Projection:</b> Converts the transformer output into the final
    /// forecast for the prediction horizon.</item>
    /// </list>
    /// </para>
    /// <para>
    /// If you provide custom layers in the architecture, those are used instead.
    /// Otherwise, the default PatchTST layers are created automatically.
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            // Use the layers provided by the user
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
        }
        else if (UseNativeMode)
        {
            for (int network = 0; network < NetworkCount; network++)
                AddNetworkLayers();

            // The official start values: positions uniform in [-0.02, 0.02], gain 1, offset 0.
            var positions = new double[NetworkCount * CalculateNumPatches() * _modelDimension];
            for (int i = 0; i < positions.Length; i++)
                positions[i] = 0.04 * ModelRandom.NextDouble() - 0.02;
            _positionEncoding = new Tensor<double>(positions, new[] { NetworkCount, CalculateNumPatches(), _modelDimension }).Cast<T>();
            if (_useAffineScaling)
            {
                _scalingGain = Engine.TensorOnesLike(new Tensor<T>(new[] { NetworkCount, NumFeatures }));
                _scalingOffset = new Tensor<T>(new[] { NetworkCount, NumFeatures });
            }
        }
    }

    /// <summary>One network, or one for the remainder and one for the trend.</summary>
    private int NetworkCount => _useDecomposition ? 2 : 1;

    /// <summary>Whether the layers were supplied through the architecture.</summary>
    private bool UsesCustomLayers => Architecture.Layers is { Count: > 0 };

    /// <summary>The layers before the encoder: the patch embedding W_P and its dropout.</summary>
    private const int EmbeddingLayers = 2;

    /// <summary>
    /// An encoder layer's parts in order: query, key, value, attention dropout, output projection, its dropout, residual
    /// dropout, attention norm, wide dense, dropout, dense back, residual dropout, feed-forward norm.
    /// </summary>
    private const int LayersPerEncoder = 13;

    private int HeadCount => _individualHead ? NumFeatures : 1;

    /// <summary>The layers of one network: embedding, encoder, head dropout and one head, or one head per channel.</summary>
    private int LayersPerNetwork => EmbeddingLayers + _numLayers * LayersPerEncoder + 1 + HeadCount;

    /// <summary>
    /// Adds the layers of one official <c>PatchTST_backbone</c> (github.com/yuqinie98/PatchTST). A patch token holds
    /// PatchSize values of one channel, or of every channel when the channels are mixed (Nie et al. 2023, section 4.2);
    /// the head then forecasts all channels together.
    /// </summary>
    /// <remarks>
    /// Every shape is known here, so the lazy layers are resolved at once. The first forecast then runs the same graph as
    /// the later ones, and the parameter count does not change on the first forecast.
    /// </remarks>
    private void AddNetworkLayers()
    {
        void Dense(int inputs, int outputs, IActivationFunction<T>? activation = null)
        {
            var layer = new DenseLayer<T>(outputs, activation);
            layer.ResolveFromShape(new[] { 1, inputs });
            Layers.Add(layer);
        }

        // PyTorch's defaults: epsilon 1e-5, and running statistics that keep 0.9 of their old value.
        void Norm() => Layers.Add(_useBatchNorm
            ? new BatchNormalizationLayer<T>(_modelDimension, 1e-5, 0.9)
            : new LayerNormalizationLayer<T>(_modelDimension, 1e-5));

        int d = _modelDimension;
        Dense(PatchTokenWidth, d);
        Layers.Add(new DropoutLayer<T>(_dropout));
        for (int i = 0; i < _numLayers; i++)
        {
            Dense(d, d);
            Dense(d, d);
            Dense(d, d);
            Layers.Add(new DropoutLayer<T>(_attentionDropout));
            Dense(d, d);
            Layers.Add(new DropoutLayer<T>(_dropout));
            Layers.Add(new DropoutLayer<T>(_dropout));
            Norm();
            Dense(d, _feedForwardDimension, new ExactGELUActivation<T>());
            Layers.Add(new DropoutLayer<T>(_dropout));
            Dense(_feedForwardDimension, d);
            Layers.Add(new DropoutLayer<T>(_dropout));
            Norm();
        }

        Layers.Add(new DropoutLayer<T>(_headDropout));
        int outputs = OutputsPerStep * PredictionHorizon * (_channelIndependent ? 1 : NumFeatures);
        for (int head = 0; head < HeadCount; head++)
            Dense(CalculateNumPatches() * d, outputs);
    }

    /// <summary>
    /// Validates that custom layers meet PatchTST's architectural requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> PatchTST requires a minimum of 3 layers to function:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Patch Embedding:</b> Converts patches to embeddings</item>
    /// <item><b>At least one Encoder:</b> Processes embeddings with attention</item>
    /// <item><b>Output Projection:</b> Produces the final forecast</item>
    /// </list>
    /// </para>
    /// <para>
    /// If you provide custom layers, this method ensures your configuration has
    /// at least these required components. Without them, the model cannot properly
    /// process time series data and generate forecasts.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        if (layers.Count < 3)
            throw new ArgumentException("PatchTST requires at least 3 layers: patch embedding, encoder(s), and output projection.");
        if (_useDecomposition || _individualHead)
            throw new ArgumentException(
                "UseDecomposition and IndividualHead build their own networks, so they cannot be combined with layers supplied "
                + "through the architecture.", nameof(layers));
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Validates the input tensor shape for PatchTST.
    /// </summary>
    /// <param name="input">The input tensor to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Before the model can make a prediction, it needs to ensure
    /// the input data is in the correct format. For PatchTST, the input must have the
    /// correct sequence length and number of features.
    /// </para>
    /// </remarks>
    protected override void ValidateInputShape(Tensor<T> input)
    {
        if (input.Rank != 2 && input.Rank != 3)
            throw new ArgumentException("Input tensor must be 2D [sequence_length, num_features] or 3D [batch_size, sequence_length, num_features].", nameof(input));

        int actualSeqLen = input.Rank == 3 ? input.Shape[1] : input.Shape[0];
        int actualNumFeatures = input.Rank == 3 ? input.Shape[2] : input.Shape[1];

        if (actualSeqLen != SequenceLength)
            throw new ArgumentException($"Input sequence length {actualSeqLen} does not match expected {SequenceLength}.", nameof(input));
        if (actualNumFeatures != NumFeatures)
            throw new ArgumentException($"Input number of features {actualNumFeatures} does not match expected {NumFeatures}.", nameof(input));
    }

    /// <summary>
    /// Trains the model on a single batch of input-output pairs.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <param name="target">Target tensor.</param>
    /// <param name="output">Model output from forward pass.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Training teaches the model to make better predictions by
    /// showing it examples of historical data and what actually happened next.
    /// </para>
    /// <para>
    /// The training process:
    /// <list type="number">
    /// <item>Forward pass: The model makes a prediction based on the input</item>
    /// <item>Loss calculation: The model measures how wrong its prediction was</item>
    /// <item>Backward pass: The model calculates how to adjust its parameters to reduce error</item>
    /// <item>Parameter update: The optimizer applies the adjustments</item>
    /// </list>
    /// </para>
    /// </remarks>
    protected override void TrainCore(Tensor<T> input, Tensor<T> target, Tensor<T> output)
    {
        SetTrainingMode(true);
        try
        {
            TrainWithTape(input, target, optimizer: _optimizer);
        }
        finally
        {
            SetTrainingMode(false);
        }
    }

    // UpdateParameters re-sliced the flat vector across Layers by hand -- the base walks
    // exactly the same enumeration, so this said nothing the base does not already say.
    /// <inheritdoc/>
    /// <remarks>
    /// Declares the layout of the network. A model saved before it matched the official code (version 0) has other
    /// layers, so it is refused.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("PatchTST.$officialBackbone", 1,
            "This PatchTST model was saved by a version with a different network, so it cannot be loaded. Train the model again and "
            + "save it with this version.");
    }

    /// <summary>
    /// Gets metadata about the model for serialization and inspection.
    /// </summary>
    /// <returns>A ModelMetadata object containing model information.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Metadata is information about the model itself, such as
    /// its architecture settings, parameter count, and configuration options.
    /// This is useful for:
    /// <list type="bullet">
    /// <item>Saving the model to disk</item>
    /// <item>Displaying model information to users</item>
    /// <item>Logging for experiment tracking</item>
    /// <item>Reproducing the same model configuration later</item>
    /// </list>
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["NetworkType"] = "PatchTST";
        metadata.AdditionalInfo["PatchSize"] = _patchSize;
        metadata.AdditionalInfo["Stride"] = _stride;
        metadata.AdditionalInfo["NumLayers"] = _numLayers;
        metadata.AdditionalInfo["NumHeads"] = _numHeads;
        metadata.AdditionalInfo["ModelDimension"] = _modelDimension;
        metadata.AdditionalInfo["ChannelIndependent"] = _channelIndependent;
        metadata.AdditionalInfo["ParameterCount"] = GetParameterCount();
        
        return metadata;
    }

    /// <summary>
    /// Writes network-specific configuration data during serialization.
    /// </summary>
    /// <param name="writer">The binary writer to write data to.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Serialization is the process of converting the model to bytes
    /// that can be saved to a file. This method saves all the PatchTST-specific settings
    /// like sequence length, patch size, and number of transformer layers.
    /// </para>
    /// <para>
    /// When you save a model, this data is written automatically. When you load the model
    /// later, the corresponding DeserializeNetworkSpecificData method reads it back.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads network-specific configuration data during deserialization.
    /// </summary>
    /// <param name="reader">The binary reader to read data from.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Deserialization is the process of loading a model from bytes
    /// (e.g., from a saved file). This method reads back all the PatchTST-specific settings
    /// that were saved during serialization and restores the model state.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts with optional uncertainty quantification.
    /// </summary>
    /// <param name="input">Input tensor of shape [batch_size, sequence_length, num_features].</param>
    /// <param name="quantiles">Optional quantiles for prediction intervals (e.g., [0.1, 0.5, 0.9]).</param>
    /// <returns>
    /// Forecast tensor. If quantiles are provided, shape is [batch_size, prediction_horizon, num_quantiles].
    /// Otherwise, shape is [batch_size, prediction_horizon, num_features] for point forecasts.
    /// </returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method makes predictions about the future based on historical data.
    /// </para>
    /// <para>
    /// You can also get uncertainty estimates by providing quantiles. For example, quantiles [0.1, 0.5, 0.9] give you:
    /// <list type="bullet">
    /// <item>10th percentile: The value the prediction is 90% likely to exceed</item>
    /// <item>50th percentile: The median prediction (middle value)</item>
    /// <item>90th percentile: The value the prediction has only 10% chance of exceeding</item>
    /// </list>
    /// Together, these form a prediction interval that shows how confident the model is.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> input, double[]? quantiles)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        // The base ForecastCore validates the window; this override replaces it, so it validates here. Without the check
        // a window of another layout with the same element count was read as [SequenceLength, NumFeatures].
        ValidateInputShape(input);

        if (quantiles is { Length: > 0 })
            return ForecastDistributionQuantiles(input, quantiles);

        return UseNativeMode ? ForecastNative(input, quantiles) : ForecastOnnx(input);
    }

    /// <summary>
    /// Generates multi-step forecasts iteratively (autoregressive forecasting).
    /// </summary>
    /// <param name="input">Initial input tensor.</param>
    /// <param name="steps">Number of future steps to predict.</param>
    /// <returns>Tensor containing predictions for all requested steps.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Sometimes you need to predict further into the future than the model's
    /// native prediction horizon. Autoregressive forecasting solves this by:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item>Making a prediction for the next N steps (where N is the prediction horizon)</item>
    /// <item>Adding those predictions to the input data</item>
    /// <item>Making another prediction for the following N steps</item>
    /// <item>Repeating until you have predictions for all requested steps</item>
    /// </list>
    /// </para>
    /// <para>
    /// Note: Accuracy typically decreases for more distant predictions because the model
    /// is building on its own (potentially incorrect) earlier predictions.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (steps < 1)
            throw new ArgumentOutOfRangeException(nameof(steps), "Steps must be at least 1.");

        var currentInput = input;
        var allPredictions = new List<Tensor<T>>();

        int stepsRemaining = steps;
        while (stepsRemaining > 0)
        {
            var forecast = Forecast(currentInput);
            int stepsToUse = Math.Min(stepsRemaining, PredictionHorizon);
            allPredictions.Add(forecast);
            stepsRemaining -= stepsToUse;

            if (stepsRemaining > 0)
            {
                currentInput = ShiftInputWithPredictions(currentInput, forecast, stepsToUse);
            }
        }

        return ConcatenatePredictions(allPredictions, steps);
    }

    /// <summary>
    /// Evaluates the model's forecasting performance on test data.
    /// </summary>
    /// <param name="inputs">Test input sequences.</param>
    /// <param name="targets">Actual target values.</param>
    /// <returns>Dictionary containing forecasting metrics (MAE, MSE, RMSE).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> After training a model, you need to know how well it performs
    /// on data it hasn't seen before. This method calculates common error metrics:
    /// </para>
    /// <para>
    /// <list type="bullet">
    /// <item><b>MAE (Mean Absolute Error):</b> Average of the absolute differences between
    /// predictions and actual values. Easy to interpret - it's in the same units as your data.</item>
    /// <item><b>MSE (Mean Squared Error):</b> Average of squared differences. Penalizes
    /// large errors more heavily than small ones.</item>
    /// <item><b>RMSE (Root Mean Squared Error):</b> Square root of MSE. Back in the same
    /// units as your data, but still penalizes large errors more than MAE.</item>
    /// </list>
    /// </para>
    /// <para>
    /// Lower values are better for all these metrics.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> inputs, Tensor<T> targets)
    {
        if (inputs is null)
            throw new ArgumentNullException(nameof(inputs));
        if (targets is null)
            throw new ArgumentNullException(nameof(targets));

        var predictions = Forecast(inputs);
        var metrics = new Dictionary<string, T>();

        int count = predictions.Length;
        if (targets.Length < count)
        {
            // Every prediction is paired with a target; a short target buffer is an index error.
            throw new IndexOutOfRangeException();
        }

        var (mseSum, maeSum, _) = SumSquaredAndAbsoluteError(predictions, targets);
        metrics["MAE"] = NumOps.FromDouble(maeSum / count);
        metrics["MSE"] = NumOps.FromDouble(mseSum / count);
        metrics["RMSE"] = NumOps.Sqrt(metrics["MSE"]);

        return metrics;
    }

    /// <summary>
    /// Applies instance normalization (RevIN) during inference for distribution shift handling.
    /// </summary>
    /// <param name="input">Input tensor to normalize.</param>
    /// <returns>Normalized tensor with zero mean and unit variance per instance.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Financial and time series data often experience "distribution shift"
    /// where the statistical properties change over time. For example, stock prices might average
    /// $100 one year and $500 the next.
    /// </para>
    /// <para>
    /// RevIN (Reversible Instance Normalization) helps the model adapt to these changes by:
    /// <list type="number">
    /// <item>Calculating the mean and standard deviation of each input sequence</item>
    /// <item>Normalizing the data to have zero mean and unit variance</item>
    /// <item>Processing the normalized data through the model</item>
    /// <item>Reversing the normalization on the output (so predictions are in original units)</item>
    /// </list>
    /// </para>
    /// <para>
    /// This method performs step 2 (the normalization step).
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        if (_inputScaling == ForecastInputScaling.None)
            return input;

        return ApplyRevIN(input, normalize: true);
    }

    /// <summary>
    /// Gets financial-specific metrics from the model.
    /// </summary>
    /// <returns>Dictionary containing model configuration metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method returns information about the model's configuration
    /// and capacity. These metrics help you understand the model's complexity and resource requirements.
    /// </para>
    /// <para>
    /// Metrics include:
    /// <list type="bullet">
    /// <item><b>SequenceLength:</b> How many historical time steps the model uses as input</item>
    /// <item><b>PredictionHorizon:</b> How many future time steps the model predicts</item>
    /// <item><b>NumFeatures:</b> How many variables/features the model processes</item>
    /// <item><b>NumPatches:</b> How many patches the sequence is divided into</item>
    /// <item><b>ParameterCount:</b> Total number of trainable parameters in the model</item>
    /// </list>
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        var metrics = base.GetFinancialMetrics();
        metrics["NumPatches"] = NumOps.FromDouble(CalculateNumPatches());
        metrics["ParameterCount"] = NumOps.FromDouble(GetParameterCount());

        return metrics;
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the PatchTST network.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <returns>Output tensor containing the forecast.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The forward pass is how data flows through the neural network
    /// to produce a prediction. In PatchTST, the forward pass works as follows:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Instance Normalization (RevIN):</b> If enabled, normalizes each input sequence
    /// to have zero mean and unit variance. This helps the model handle data where the
    /// scale changes over time (like stock prices going from $10 to $1000).</item>
    /// <item><b>Channel Processing:</b> Either processes each feature independently
    /// (channel-independent mode, usually better) or all features together.</item>
    /// <item><b>Reverse Normalization:</b> If RevIN was applied, the output is scaled back
    /// to the original data scale so predictions are in meaningful units.</item>
    /// </list>
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (_distributionOutput != ForecastDistribution.None)
            return Distribution(input).Mean;

        if (!_useDecomposition)
            return ForecastSeries(input, 0);

        // Each network scales and restores its own part of the window, and the forecast is the sum.
        var trend = MovingAverage(input);
        return Engine.TensorAdd(ForecastSeries(Engine.TensorSubtract(input, trend), 0), ForecastSeries(trend, 1));
    }

    /// <summary>One network's forecast in the units of its input, [batch, horizon, features].</summary>
    private Tensor<T> ForecastSeries(Tensor<T> input, int network)
    {
        var output = RunNetwork(input, network);
        return _inputScaling == ForecastInputScaling.None ? output : ApplyRevIN(output, normalize: false);
    }

    /// <summary>
    /// The moving average of every series over DecompositionKernelSize steps, with the first and last value repeated
    /// beyond the window (the official <c>series_decomp</c>). The shape stays the same.
    /// </summary>
    private Tensor<T> MovingAverage(Tensor<T> input)
    {
        int batch = input.Rank == 3 ? input.Shape[0] : 1, half = (_decompositionKernelSize - 1) / 2;
        var weights = new double[SequenceLength * SequenceLength];
        for (int t = 0; t < SequenceLength; t++)
            for (int k = -half; k <= half; k++)
                weights[Math.Min(Math.Max(t + k, 0), SequenceLength - 1) * SequenceLength + t] += 1.0 / _decompositionKernelSize;

        var window = Engine.Reshape(input.Contiguous(), new[] { batch, SequenceLength, NumFeatures });
        var series = Engine.Reshape(
            Engine.TensorPermute(window, new[] { 0, 2, 1 }).Contiguous(), new[] { batch * NumFeatures, SequenceLength });
        var average = Engine.TensorMatMul(
            series, new Tensor<double>(weights, new[] { SequenceLength, SequenceLength }).Cast<T>());
        return Engine.Reshape(
            Engine.TensorPermute(
                Engine.Reshape(average, new[] { batch, NumFeatures, SequenceLength }), new[] { 0, 2, 1 }).Contiguous(),
            input.Shape.ToArray());
    }

    /// <summary>
    /// The network on the scaled window, before the scaling is undone: [batch, outputs per step x horizon, features].
    /// </summary>
    private Tensor<T> RunNetwork(Tensor<T> input, int network = 0)
    {
        int batch = input.Rank == 3 ? input.Shape[0] : 1;
        var window = Engine.Reshape(input.Contiguous(), new[] { batch, SequenceLength, NumFeatures });
        if (_inputScaling != ForecastInputScaling.None)
            window = ApplyRevIN(window, normalize: true);
        if (_scalingGain is not null && _scalingOffset is not null && _instanceMean is not null && _instanceStd is not null)
        {
            var one = new[] { 1, 1, NumFeatures };
            var gain = Engine.Reshape(Engine.TensorNarrow(_scalingGain, 0, network, 1).Contiguous(), one);
            var offset = Engine.Reshape(Engine.TensorNarrow(_scalingOffset, 0, network, 1).Contiguous(), one);
            var all = window.Shape.ToArray();
            window = Engine.TensorAdd(
                Engine.TensorMultiply(window, Engine.TensorBroadcastTo(gain, all)), Engine.TensorBroadcastTo(offset, all));

            // Undoing it, (y - offset) / (gain + eps^2) * std + mean, is again one scale and one shift.
            var perSeries = _instanceStd.Shape.ToArray();
            _instanceStd = Engine.TensorDivide(_instanceStd, Engine.TensorBroadcastTo(
                Engine.TensorAddScalar(gain, NumOps.FromDouble(RevINEpsilon * RevINEpsilon)), perSeries));
            _instanceMean = Engine.TensorSubtract(
                _instanceMean, Engine.TensorMultiply(_instanceStd, Engine.TensorBroadcastTo(offset, perSeries)));
        }

        return UsesCustomLayers ? RunCustomLayers(window) : RunBackbone(window, network);
    }

    /// <summary>The values the head gives per step and feature: one, or one per parameter of the distribution.</summary>
    private int OutputsPerStep => _distributionOutput switch
    {
        ForecastDistribution.StudentT => 3,
        ForecastDistribution.Normal or ForecastDistribution.NegativeBinomial => 2,
        _ => 1,
    };

    private static void ValidateEnumOptions(PatchTSTOptions<T> options)
    {
        if (options.InputScaling is not (ForecastInputScaling.StandardDeviation or ForecastInputScaling.MeanAbsolute or ForecastInputScaling.None))
            throw new ArgumentOutOfRangeException(nameof(options), options.InputScaling,
                "InputScaling must be StandardDeviation, MeanAbsolute or None.");
        if (options.DistributionOutput is not (ForecastDistribution.None or ForecastDistribution.StudentT
            or ForecastDistribution.Normal or ForecastDistribution.NegativeBinomial))
            throw new ArgumentOutOfRangeException(nameof(options), options.DistributionOutput,
                "DistributionOutput must be None, StudentT, Normal or NegativeBinomial.");
        if (options.IndividualHead && !options.ChannelIndependent)
            throw new ArgumentException("IndividualHead needs ChannelIndependent.", nameof(options));
        if (options.UseDecomposition && (options.DecompositionKernelSize < 1 || options.DecompositionKernelSize % 2 == 0))
            throw new ArgumentException("DecompositionKernelSize must be an odd number of at least 1.", nameof(options));
        if (options.UseDecomposition && options.DistributionOutput != ForecastDistribution.None)
            throw new ArgumentException(
                "UseDecomposition gives a point forecast, so it needs DistributionOutput = None.", nameof(options));
    }

    /// <summary>
    /// The forecast distribution of every step and feature in the units of the input, each tensor [batch, horizon,
    /// features].
    /// </summary>
    /// <returns>
    /// The mean, and the distribution's two shape parameters: the scale and the degrees of freedom of a Student-t (the
    /// scale alone for a normal), or the total count and the logits of a negative binomial.
    /// </returns>
    /// <remarks>
    /// The maps of Hugging Face's distribution outputs: positive parameters go through squareplus,
    /// (x + sqrt(x^2 + 4)) / 2, and the degrees of freedom get 2 added, so the variance is finite. The Student-t and the
    /// normal are shifted and stretched by the window's mean and scale. A negative binomial has to stay on whole
    /// numbers, so log(scale) is added to its logits instead, which multiplies its mean by the scale.
    /// </remarks>
    private (Tensor<T> Mean, Tensor<T> First, Tensor<T>? Second) Distribution(Tensor<T> input)
    {
        var raw = RunNetwork(input);
        int batch = input.Rank == 3 ? input.Shape[0] : 1, outputs = OutputsPerStep;
        if (raw.Length != batch * outputs * PredictionHorizon * NumFeatures)
            throw new InvalidOperationException(
                $"PatchTST's {_distributionOutput} output needs {outputs} x {PredictionHorizon} steps x {NumFeatures} feature(s) for each "
                + $"of {batch} window(s), but the network gave {raw.Length} values.");
        var grid = Engine.Reshape(raw.Contiguous(), new[] { batch, outputs * PredictionHorizon, NumFeatures });
        Tensor<T> Parameter(int index) => Engine.TensorNarrow(grid, 1, index * PredictionHorizon, PredictionHorizon).Contiguous();

        var shape = new[] { batch, PredictionHorizon, NumFeatures };
        bool scaled = _inputScaling != ForecastInputScaling.None && _instanceStd is not null;
        // A learned gain can be negative. It mirrors the location, but a deviation or a count's scale stays positive.
        var magnitude = scaled && _instanceStd is not null
            ? _useAffineScaling ? Engine.TensorClampMin(Engine.TensorAbs(_instanceStd), NumOps.FromDouble(1e-10)) : _instanceStd
            : null;

        if (_distributionOutput == ForecastDistribution.NegativeBinomial)
        {
            var totalCount = SquarePlus(Parameter(0));
            var logits = Parameter(1);
            if (magnitude is not null)
                logits = Engine.TensorAdd(logits, Engine.TensorBroadcastTo(Engine.TensorLog(magnitude), shape));
            return (NegativeBinomialForecast<T>.Mean(totalCount, logits), totalCount, logits);
        }

        bool studentT = _distributionOutput == ForecastDistribution.StudentT;
        Tensor<T> location = Parameter(studentT ? 1 : 0), deviation = SquarePlus(Parameter(studentT ? 2 : 1));
        if (magnitude is not null && _instanceStd is not null && _instanceMean is not null)
        {
            location = Engine.TensorAdd(
                Engine.TensorMultiply(location, Engine.TensorBroadcastTo(_instanceStd, shape)),
                Engine.TensorBroadcastTo(_instanceMean, shape));
            deviation = Engine.TensorMultiply(deviation, Engine.TensorBroadcastTo(magnitude, shape));
        }

        return (
            location,
            deviation,
            studentT ? Engine.TensorAddScalar(SquarePlus(Parameter(0)), NumOps.FromDouble(2.0)) : null);
    }

    /// <summary>(x + sqrt(x^2 + 4)) / 2, at least the float32 rounding unit.</summary>
    private Tensor<T> SquarePlus(Tensor<T> raw)
    {
        var root = Engine.TensorSqrt(Engine.TensorAddScalar(Engine.TensorSquare(raw), NumOps.FromDouble(4.0)));
        return Engine.TensorClampMin(
            Engine.TensorMultiplyScalar(Engine.TensorAdd(raw, root), NumOps.FromDouble(0.5)), NumOps.FromDouble(1.1920929e-7));
    }

    /// <summary>The exact quantiles of the forecast distribution, [batch, horizon, features x levels].</summary>
    private Tensor<T> ForecastDistributionQuantiles(Tensor<T> input, double[] quantiles)
    {
        ForecastQuantiles<T>.ValidateLevels(quantiles);
        if (!UseNativeMode)
            throw new NotSupportedException(
                "PatchTST does not support quantile forecasting from an ONNX graph, which holds the point forecast only. "
                + "Pass null for a point forecast, or use the native model.");
        if (_distributionOutput == ForecastDistribution.None)
            throw new NotSupportedException(
                "PatchTST does not support quantile forecasting with a point forecast output. Set "
                + "PatchTSTOptions.DistributionOutput to StudentT, Normal or NegativeBinomial and train the model again. "
                + "Pass null for a point forecast.");

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        var (mean, first, second) = Distribution(input);
        int levels = quantiles.Length;
        Tensor<T> values;
        if (_distributionOutput == ForecastDistribution.NegativeBinomial && second is not null)
        {
            values = NegativeBinomialForecast<T>.Quantiles(first, second, quantiles);
        }
        else
        {
            double[] location = mean.Contiguous().Cast<double>().ToArray(), scale = first.Contiguous().Cast<double>().ToArray();
            double[]? freedom = second?.Contiguous().Cast<double>().ToArray();
            double[] normal = quantiles.Select(StatisticalSpecialFunctions.InverseNormal).ToArray();
            var result = new double[location.Length * levels];
            for (int i = 0; i < location.Length; i++)
                for (int q = 0; q < levels; q++)
                    result[i * levels + q] = location[i] + scale[i]
                        * (freedom is null ? normal[q] : StatisticalSpecialFunctions.InverseStudentT(quantiles[q], freedom[i]));
            values = new Tensor<double>(result, new[] { result.Length }).Cast<T>();
        }

        return Engine.Reshape(values, new[] { mean.Shape[0], PredictionHorizon, NumFeatures * levels });
    }

    /// <inheritdoc/>
    /// <remarks>
    /// With a distribution output, the negative log-likelihood summed over the features and averaged over the steps and
    /// windows, as Hugging Face's <c>PatchTSTForPrediction</c> computes it. Otherwise the loss function of the point forecast.
    /// </remarks>
    protected override IReadOnlyList<Training.TrainingObjective<T>>? DefineTrainingObjectives(Tensor<T> input, Tensor<T> target)
    {
        if (!UseNativeMode || _distributionOutput == ForecastDistribution.None)
            return null;
        if (_distributionOutput == ForecastDistribution.NegativeBinomial)
            NegativeBinomialForecast<T>.RequireCounts(target, "PatchTST with a negative binomial output");
        return new[] { new Training.TrainingObjective<T>(new[] { input, target }, data => DistributionLoss(data[0], data[1])) };
    }

    private Tensor<T> DistributionLoss(Tensor<T> input, Tensor<T> target)
    {
        var (mean, first, second) = Distribution(input);
        if (target.Length != mean.Length)
            throw new ArgumentException(
                $"The target holds {target.Length} values, but the forecast [{string.Join(", ", mean.Shape.ToArray())}] holds {mean.Length}.",
                nameof(target));
        var value = Engine.Reshape(target.Contiguous(), mean.Shape.ToArray());
        var logDensity = second is null
            ? ForecastQuantiles<T>.NormalLogDensity(value, mean, first)
            : _distributionOutput == ForecastDistribution.StudentT
                ? ForecastQuantiles<T>.StudentTLogDensity(value, second, mean, first)
                : ForecastQuantiles<T>.NegativeBinomialLogProbability(value, first, second);
        return Engine.TensorNegate(Engine.TensorDivideScalar(
            Engine.ReduceSum(logDensity, null, keepDims: false), NumOps.FromDouble(mean.Shape[0] * PredictionHorizon)));
    }

    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.Supervised;

    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <inheritdoc/>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return InInferenceMode(() => _distributionOutput == ForecastDistribution.None
            ? DefaultLossFunction.CalculateLoss(Forward(input).ToVector(), target.ToVector())
            : Engine.TensorSum(DistributionLoss(input, target)));
    }

    /// <summary>
    /// Generates forecasts using native C# layers.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <param name="quantiles">Optional quantiles for uncertainty estimation.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method runs the PatchTST model using pure C# neural network
    /// layers. It first ensures the model is in inference mode (not training mode, which would
    /// use dropout and other training-specific behaviors), then runs the forward pass.
    /// </para>
    /// <para>
    /// Native mode is used when you want to:
    /// <list type="bullet">
    /// <item>Train the model from scratch on your own data</item>
    /// <item>Fine-tune a model for your specific use case</item>
    /// <item>Have full control over the model's internals</item>
    /// </list>
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastNative(Tensor<T> input, double[]? quantiles)
    {
        return Forward(input);
    }

    /// <summary>
    /// Generates forecasts using a pretrained ONNX model.
    /// </summary>
    /// <param name="input">Input tensor containing time series data.</param>
    /// <returns>Forecast tensor from the ONNX model.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ONNX (Open Neural Network Exchange) is a format for sharing
    /// trained neural networks. This method uses a pretrained PatchTST model saved in ONNX
    /// format to make predictions.
    /// </para>
    /// <para>
    /// The process:
    /// <list type="number">
    /// <item>Convert the input data to ONNX tensor format (float32)</item>
    /// <item>Run the ONNX inference session</item>
    /// <item>Convert the output back to our tensor format</item>
    /// </list>
    /// </para>
    /// <para>
    /// ONNX mode is ideal for production deployment because:
    /// <list type="bullet">
    /// <item>Pretrained models can be used immediately without training</item>
    /// <item>ONNX runtime is highly optimized for inference speed</item>
    /// <item>Models trained in Python/PyTorch can be used in C#</item>
    /// </list>
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session is not initialized.");

        // Convert to ONNX format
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

    #region Channel Processing

    /// <summary>
    /// Width of one patch token: PatchSize values of one channel (channel-independent) or of every channel
    /// (channel-mixing).
    /// </summary>
    private int PatchTokenWidth => _channelIndependent ? _patchSize : _patchSize * NumFeatures;

    /// <summary>
    /// Cuts the window [batch, steps, features] into patch tokens. Channel-independent: [batch x features, patches,
    /// PatchSize], so every channel is a row of its own through shared weights. Channel-mixing: [batch, patches,
    /// features x PatchSize].
    /// </summary>
    private Tensor<T> CreatePatches(Tensor<T> window)
    {
        int batch = window.Shape[0], patches = CalculateNumPatches();
        var series = Engine.TensorPermute(window, new[] { 0, 2, 1 }).Contiguous();                      // [B, F, L]
        if (_padEnd)
        {
            var last = Engine.TensorNarrow(series, 2, SequenceLength - 1, 1).Contiguous();
            series = Engine.TensorConcatenate(
                new[] { series, Engine.TensorBroadcastTo(last, new[] { batch, NumFeatures, _stride }).Contiguous() }, 2);
        }

        var tokens = new Tensor<T>[patches];
        for (int p = 0; p < patches; p++)
            tokens[p] = Engine.Reshape(
                Engine.TensorNarrow(series, 2, p * _stride, _patchSize).Contiguous(), new[] { batch, NumFeatures, 1, _patchSize });
        var grid = Engine.TensorConcatenate(tokens, 2);                                                 // [B, F, N, P]
        return _channelIndependent
            ? Engine.Reshape(grid, new[] { batch * NumFeatures, patches, _patchSize })
            : Engine.Reshape(
                Engine.TensorPermute(grid, new[] { 0, 2, 1, 3 }).Contiguous(), new[] { batch, patches, PatchTokenWidth });
    }

    /// <summary>
    /// The official backbone on a scaled window [batch, steps, features]: patch embedding plus positions, the encoder,
    /// and the head on all patches of a series together. Gives [batch, outputs per step x horizon, features].
    /// </summary>
    private Tensor<T> RunBackbone(Tensor<T> window, int network)
    {
        if (_positionEncoding is null || Layers.Count != NetworkCount * LayersPerNetwork)
            throw new InvalidOperationException("PatchTST's layers do not match its options.");

        int first = network * LayersPerNetwork, batch = window.Shape[0], patches = CalculateNumPatches();
        var x = Layers[first].Forward(CreatePatches(window));                                           // [R, N, d]
        int rows = x.Shape[0];
        x = Layers[first + 1].Forward(Engine.TensorAdd(
            x, Engine.TensorBroadcastTo(Engine.TensorNarrow(_positionEncoding, 0, network, 1).Contiguous(), x.Shape.ToArray())));

        Tensor<T>? scores = null;
        for (int i = 0; i < _numLayers; i++)
            x = RunEncoderLayer(x, first + EmbeddingLayers + i * LayersPerEncoder, ref scores);

        int headDropout = first + EmbeddingLayers + _numLayers * LayersPerEncoder;
        int steps = OutputsPerStep * PredictionHorizon, width = patches * _modelDimension;
        if (!_channelIndependent)
        {
            var mixed = Layers[headDropout + 1].Forward(Engine.Reshape(x.Contiguous(), new[] { rows, width }));
            return Engine.Reshape(Layers[headDropout].Forward(mixed), new[] { batch, steps, NumFeatures });
        }

        Tensor<T> forecast;
        if (_individualHead)
        {
            var encoded = Engine.Reshape(x.Contiguous(), new[] { batch, NumFeatures, width });
            var channels = new Tensor<T>[NumFeatures];
            for (int f = 0; f < NumFeatures; f++)
                channels[f] = Engine.Reshape(
                    Layers[headDropout + 1 + f].Forward(
                        Engine.Reshape(Engine.TensorNarrow(encoded, 1, f, 1).Contiguous(), new[] { batch, width })),
                    new[] { batch, 1, steps });
            forecast = NumFeatures == 1 ? channels[0] : Engine.TensorConcatenate(channels, 1);
        }
        else
        {
            forecast = Engine.Reshape(
                Layers[headDropout + 1].Forward(Engine.Reshape(x.Contiguous(), new[] { rows, width })),
                new[] { batch, NumFeatures, steps });
        }

        return Engine.TensorPermute(Layers[headDropout].Forward(forecast), new[] { 0, 2, 1 }).Contiguous();
    }

    /// <summary>
    /// The official <c>TSTEncoderLayer</c> on [rows, patches, model dimension]. With residual attention,
    /// <paramref name="scores"/> carries the attention scores before the softmax from layer to layer.
    /// </summary>
    /// <remarks>
    /// With pre-norm the residual adds the normalized input, not the raw one, as the official code does.
    /// </remarks>
    private Tensor<T> RunEncoderLayer(Tensor<T> x, int first, ref Tensor<T>? scores)
    {
        int rows = x.Shape[0], patches = x.Shape[1], width = _modelDimension / _numHeads;
        Tensor<T> Normalize(int layer, Tensor<T> values) => Engine.Reshape(
            Layers[first + layer].Forward(Engine.Reshape(values.Contiguous(), new[] { rows * patches, _modelDimension })),
            new[] { rows, patches, _modelDimension });
        Tensor<T> Heads(int layer, Tensor<T> values) => Engine.Reshape(
            Engine.TensorPermute(
                Engine.Reshape(Layers[first + layer].Forward(values), new[] { rows, patches, _numHeads, width }),
                new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { rows * _numHeads, patches, width });

        if (_usePreNorm)
            x = Normalize(7, x);
        Tensor<T> query = Heads(0, x), key = Heads(1, x), value = Heads(2, x);
        var current = Engine.TensorMultiplyScalar(
            Engine.TensorBatchMatMul(query, Engine.TensorPermute(key, new[] { 0, 2, 1 }).Contiguous()),
            NumOps.FromDouble(1.0 / Math.Sqrt(width)));
        if (_useResidualAttention)
        {
            if (scores is not null)
                current = Engine.TensorAdd(current, scores);
            scores = current;
        }

        var attended = Engine.TensorBatchMatMul(Layers[first + 3].Forward(Engine.Softmax(current, axis: -1)), value);
        var joined = Engine.Reshape(
            Engine.TensorPermute(
                Engine.Reshape(attended, new[] { rows, _numHeads, patches, width }), new[] { 0, 2, 1, 3 }).Contiguous(),
            new[] { rows, patches, _modelDimension });
        var update = Layers[first + 6].Forward(Layers[first + 5].Forward(Layers[first + 4].Forward(joined)));
        x = Engine.TensorAdd(x, update);
        x = Normalize(_usePreNorm ? 12 : 7, x);

        update = x;
        for (int layer = 8; layer < 12; layer++)
            update = Layers[first + layer].Forward(update);
        x = Engine.TensorAdd(x, update);
        return _usePreNorm ? x : Normalize(12, x);
    }

    /// <summary>
    /// Layers supplied through the architecture, run in order. Channel-independent they take the patches of every series
    /// as one row each; channel-mixing they take the window itself.
    /// </summary>
    private Tensor<T> RunCustomLayers(Tensor<T> window)
    {
        var output = _channelIndependent ? CreatePatches(window) : window;
        foreach (var layer in Layers)
            output = layer.Forward(output);
        if (!_channelIndependent)
            return output;

        int batch = window.Shape[0], rows = batch * NumFeatures, steps = OutputsPerStep * PredictionHorizon;
        if (output.Length != rows * steps)
            throw new InvalidOperationException(
                $"PatchTST needs {steps} values per series from its layers, for {rows} series, but they gave "
                + $"[{string.Join(", ", output.Shape.ToArray())}].");
        return Engine.TensorPermute(
            Engine.Reshape(output.Contiguous(), new[] { batch, NumFeatures, steps }), new[] { 0, 2, 1 }).Contiguous();
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Calculates the number of patches that will be created from the input sequence.
    /// </summary>
    /// <returns>The number of patches.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Patching is the key idea behind PatchTST. Instead of looking at
    /// each time step individually (which is slow and doesn't capture local patterns well),
    /// PatchTST groups consecutive time steps into "patches."
    /// </para>
    /// <para>
    /// The formula is: numPatches = (sequenceLength - patchSize) / stride + 1, and one more with PadEnd.
    /// </para>
    /// <para>
    /// For example, with sequence_length=96, patch_size=16, stride=8:
    /// numPatches = (96 - 16) / 8 + 1 = 11 patches, and 12 with PadEnd
    /// </para>
    /// <para>
    /// Each patch becomes a "token" that the transformer processes, similar to how
    /// words become tokens in language models. This is why the original paper is called
    /// "A Time Series is Worth 64 Words."
    /// </para>
    /// </remarks>
    private int CalculateNumPatches()
    {
        return (SequenceLength - _patchSize) / _stride + (_padEnd ? 2 : 1);
    }

    /// <summary>
    /// Applies Reversible Instance Normalization (RevIN) to handle distribution shift.
    /// </summary>
    /// <param name="input">Input tensor to normalize or denormalize.</param>
    /// <param name="normalize">True to normalize (before model), false to denormalize (after model).</param>
    /// <returns>Normalized or denormalized tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> RevIN is a technique that helps models handle "distribution shift" -
    /// when the statistical properties of data change over time. This is very common in financial data
    /// where prices, volatility, and other metrics can vary dramatically.
    /// </para>
    /// <para>
    /// RevIN works in two steps:
    /// <list type="number">
    /// <item><b>Normalize (before model):</b> For each input sequence, calculate its mean and
    /// standard deviation, then transform the data to have mean=0 and std=1. This makes all
    /// inputs "look similar" to the model regardless of their original scale.</item>
    /// <item><b>Denormalize (after model):</b> Apply the reverse transformation to the model's
    /// output, scaling it back to the original data's scale. This ensures predictions are in
    /// meaningful units (e.g., actual dollar amounts, not normalized values).</item>
    /// </list>
    /// </para>
    /// <para>
    /// Without RevIN, a model trained on data with prices around $100 might fail completely
    /// when prices are around $1000, even though the patterns are the same.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyRevIN(Tensor<T> input, bool normalize)
    {
        if (normalize)
        {
            // Per (instance, feature) over the time axis only, as in the RevIN reference: each batch row keeps its own
            // statistics, so no row's forecast depends on the rest of its batch (#2915). The statistics are constants
            // for the reverse step (paper-faithful affine reverse).
            // The statistics are detached (the reference's .detach()), but (x - mean) / std stays on the tape so the
            // forecast's gradient reaches the input window.
            Tensor<T> mean, std;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                if (_inputScaling == ForecastInputScaling.MeanAbsolute)
                    MeanAbsoluteStatistics(input, out mean, out std);
                else
                    NormalizePerInstanceFeatureOnTape(input, NumFeatures, RevINEpsilon, out mean, out std);
                if (_subtractLast && _inputScaling == ForecastInputScaling.StandardDeviation)
                {
                    int steps = input.Length / mean.Length;
                    mean = Engine.TensorNarrow(
                        Engine.Reshape(input.Contiguous(), new[] { mean.Shape[0], steps, NumFeatures }), 1, steps - 1, 1).Contiguous();
                }
            }

            _instanceMean = mean;
            _instanceStd = std;
            return NormalizeByInstanceFeatureStatistics(input, mean, std);
        }

        if (_instanceMean is null || _instanceStd is null)
            return input;

        // Tape-connected denormalization: output * std + mean, each batch row and feature restored by its own
        // statistics. Manual per-element indexing here detached the graph right before the loss.
        return DenormalizePerInstanceFeature(input, _instanceMean, _instanceStd);
    }

    /// <summary>
    /// The mean absolute value of each series, [batch, 1, features], and a shift of zero (Hugging Face's mean scaler). A
    /// window of zeros gets that scaler's minimum, 1e-10.
    /// </summary>
    private void MeanAbsoluteStatistics(Tensor<T> input, out Tensor<T> mean, out Tensor<T> scale)
    {
        int batch = input.Rank == 3 ? input.Shape[0] : 1;
        var series = Engine.Reshape(input.Contiguous(), new[] { batch, input.Length / (batch * NumFeatures), NumFeatures });
        scale = Engine.TensorClampMin(
            Engine.ReduceMean(Engine.TensorAbs(series), new[] { 1 }, keepDims: true), NumOps.FromDouble(1e-10));
        mean = Engine.TensorZerosLike(scale);
    }

    /// <summary>Added to each feature's variance before the square root (the RevIN reference's eps).</summary>
    private const double RevINEpsilon = 1e-5;

    /// <summary>
    /// Shifts the input window forward in time by incorporating new predictions.
    /// </summary>
    /// <param name="input">Original input tensor.</param>
    /// <param name="predictions">New predictions to append.</param>
    /// <param name="stepsToShift">Number of time steps to shift.</param>
    /// <returns>New input tensor with predictions incorporated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method is used for autoregressive forecasting - predicting
    /// further into the future than the model's native horizon by using its own predictions
    /// as new input.
    /// </para>
    /// <para>
    /// For example, if you want to predict 100 steps but the model only predicts 24:
    /// <list type="number">
    /// <item>Start with historical data [t-96 to t-1], predict [t to t+23]</item>
    /// <item>Shift: new input is [t-72 to t+23] (dropped oldest 24, added predictions)</item>
    /// <item>Predict [t+24 to t+47] using the shifted input</item>
    /// <item>Repeat until you have 100 predictions</item>
    /// </list>
    /// </para>
    /// <para>
    /// This is called "autoregressive" because the model's outputs become its future inputs.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> predictions, int stepsToShift)
    {
        var newData = new T[input.Length];
        int shiftAmount = stepsToShift * NumFeatures;

        Array.Copy(input.Data.ToArray(), shiftAmount, newData, 0, input.Length - shiftAmount);
        Array.Copy(predictions.Data.ToArray(), 0, newData, input.Length - shiftAmount, shiftAmount);

        return new Tensor<T>(input._shape, new Vector<T>(newData));
    }

    /// <summary>
    /// Concatenates multiple prediction tensors into a single long forecast.
    /// </summary>
    /// <param name="predictions">List of prediction tensors from autoregressive steps.</param>
    /// <param name="totalSteps">Total number of steps requested in the forecast.</param>
    /// <returns>Combined forecast tensor with all requested steps.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When doing autoregressive forecasting, you make multiple predictions
    /// (each of length prediction_horizon) and need to combine them into one long forecast.
    /// </para>
    /// <para>
    /// For example, to predict 100 steps with a 24-step horizon:
    /// <list type="bullet">
    /// <item>Prediction 1: steps 0-23 (24 steps)</item>
    /// <item>Prediction 2: steps 24-47 (24 steps)</item>
    /// <item>Prediction 3: steps 48-71 (24 steps)</item>
    /// <item>Prediction 4: steps 72-95 (24 steps)</item>
    /// <item>Prediction 5: steps 96-99 (only 4 steps needed)</item>
    /// </list>
    /// </para>
    /// <para>
    /// This method takes all those predictions and stitches them together into one tensor
    /// containing exactly 100 steps.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        var outputData = new T[totalSteps * NumFeatures];
        int currentIdx = 0;

        foreach (var pred in predictions)
        {
            int stepsToCopy = Math.Min(PredictionHorizon, totalSteps - currentIdx / NumFeatures);
            int elementsToCopy = stepsToCopy * NumFeatures;

            Array.Copy(pred.Data.ToArray(), 0, outputData, currentIdx, elementsToCopy);
            currentIdx += elementsToCopy;

            if (currentIdx >= totalSteps * NumFeatures)
                break;
        }

        return new Tensor<T>(new[] { totalSteps, NumFeatures }, new Vector<T>(outputData));
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the PatchTST model.
    /// </summary>
    /// <param name="disposing">True if disposing managed resources, false if called from finalizer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When you're done using a model, it's important to release
    /// the resources it's using (like memory and file handles). This method handles that cleanup.
    /// </para>
    /// <para>
    /// In ONNX mode, this releases the ONNX inference session which may hold
    /// significant memory. In native mode, it releases the native layer resources.
    /// </para>
    /// <para>
    /// You typically don't call this method directly. Instead, use the model in a
    /// using statement or call Dispose() when you're done:
    /// <code>
    /// using var model = new PatchTST&lt;double&gt;(architecture);
    /// // Use the model...
    /// // Automatically disposed when leaving the using block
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
