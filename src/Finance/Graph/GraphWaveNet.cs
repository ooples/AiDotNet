using AiDotNet.LearningRateSchedulers;
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors;
using AiDotNet.Tensors.Helpers;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Graph;

/// <summary>
/// GraphWaveNet (Graph WaveNet) for deep spatial-temporal graph modeling.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// GraphWaveNet combines adaptive graph learning with WaveNet-style dilated causal
/// convolutions for state-of-the-art traffic and time series forecasting.
/// </para>
/// <para><b>For Beginners:</b> GraphWaveNet achieves top performance on traffic forecasting by combining:
///
/// <b>The Key Insight:</b>
/// Traditional methods either use a fixed graph structure OR learn it separately from forecasting.
/// GraphWaveNet jointly learns the graph structure AND the forecasting model, allowing them to
/// inform each other during training.
///
/// <b>What Problems Does GraphWaveNet Solve?</b>
/// - Traffic speed/flow prediction on road networks
/// - Air quality forecasting across sensor networks
/// - Electricity demand prediction across power grids
/// - Any spatial-temporal forecasting with underlying graph structure
///
/// <b>How GraphWaveNet Works:</b>
/// 1. <b>Adaptive Graph:</b> Learns A = softmax(ReLU(E1 * E2^T)) from node embeddings
/// 2. <b>Diffusion Conv:</b> H' = sum_k(P_f^k * H * W_k + P_b^k * H * V_k) for bidirectional propagation
/// 3. <b>Gated TCN:</b> tanh(conv_f) ⊙ sigmoid(conv_g) with exponentially increasing dilation
/// 4. <b>Skip Connections:</b> Sum outputs from all layers for multi-scale features
///
/// <b>GraphWaveNet Architecture:</b>
/// - Node Embeddings E1, E2: Learnable [num_nodes, embedding_dim] matrices
/// - Diffusion Convolution: Forward (A) and backward (A^T) random walk diffusion
/// - Gated TCN: Filter-Gate mechanism with dilated causal convolutions
/// - Skip Connections: Residual learning + skip from each layer to output
/// - Output: ReLU + Linear projection to forecast dimension
///
/// <b>Key Benefits:</b>
/// - Learns graph structure without prior knowledge
/// - Captures complex spatial dependencies via bidirectional diffusion
/// - Efficient training via parallel dilated convolutions
/// - State-of-the-art on METR-LA and PEMS-BAY traffic datasets
/// </para>
/// <para>
/// <b>Reference:</b> Wu et al., "Graph WaveNet for Deep Spatial-Temporal Graph Modeling", IJCAI 2019.
/// https://arxiv.org/abs/1906.00121
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for adaptive graph traffic forecasting (207 sensors, 12-step horizon)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 12, inputWidth: 207, inputDepth: 2, outputSize: 12);
///
/// // Training mode: learns graph structure adaptively via node embeddings
/// var model = new GraphWaveNet&lt;double&gt;(architecture);
///
/// // ONNX inference mode: load pre-trained Graph WaveNet model
/// var onnxModel = new GraphWaveNet&lt;double&gt;(architecture, "graphwavenet.onnx", options: null, predefinedAdjacency: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Graph WaveNet for Deep Spatial-Temporal Graph Modeling", "https://arxiv.org/abs/1906.00121", Year = 2019, Authors = "Zonghan Wu, Shirui Pan, Guodong Long, Jing Jiang, Chengqi Zhang")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001,
                Source = "Wu et al. 2019, Sec. 4: Adam with an initial learning rate of 0.001.")]
public partial class GraphWaveNet<T> : ForecastingModelBase<T>
{
    #region Execution Mode
    private readonly bool _useNativeMode;
    #endregion

    
    #region Native Mode Fields
    private DenseLayer<T>? _inputProjection;
    private List<LayerNormalizationLayer<T>>? _layerNorms;
    private List<DropoutLayer<T>>? _dropoutLayers;
    private DenseLayer<T>? _endLayer1;
    private DenseLayer<T>? _outputLayer;
    #endregion

    #region Graph Fields
    /// <summary>Node embedding E1, trained through the adaptive adjacency.</summary>
    [TrainableParameter]
    private Tensor<T>? _nodeEmbedding1;
    /// <summary>Node embedding E2, trained through the adaptive adjacency.</summary>
    [TrainableParameter]
    private Tensor<T>? _nodeEmbedding2;
    /// <summary>
    /// Diffusion weights W_{s,k}, one [horizon, horizon] matrix per graph support s and hop k = 1..K, stacked as
    /// [supports * K, horizon, horizon] (Wu et al. 2019, eq. 6-7). Initialized to I / (k + 1), the fixed
    /// coefficients the diffusion used before it had weights.
    /// </summary>
    [TrainableParameter]
    private Tensor<T>? _diffusionWeights;
    // Not readonly: a checkpoint restore replaces the graph (and what is derived from it) rather than
    // copying into a constructor-built tensor that may be absent or shaped for a different NumNodes.
    private Tensor<T>? _predefinedAdjacency;
    private Tensor<T>? _predefinedAdjacencyTranspose;
    private readonly Random _random;
    #endregion

    #region Shared Fields
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly GraphWaveNetOptions<T> _options;

    private int _sequenceLength;
    private int _forecastHorizon;
    private int _numNodes;
    private int _numFeatures;
    private int _residualChannels;
    private int _dilationChannels;
    private int _skipChannels;
    private int _endChannels;
    private int _nodeEmbeddingDim;
    private int _numBlocks;
    private int _layersPerBlock;
    private int _diffusionSteps;
    private int _numSamples;
    private bool _useAdaptiveGraph;
    private bool _usePredefinedGraph;
    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => _numFeatures;

    /// <inheritdoc/>
    public override int PatchSize => 1;

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => false;

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    /// <summary>
    /// Gets the number of nodes in the graph.
    /// </summary>
    public int NumNodes => _numNodes;

    /// <summary>
    /// Gets the forecast horizon.
    /// </summary>
    public int ForecastHorizon => _forecastHorizon;

    /// <summary>
    /// Gets whether the model supports training.
    /// </summary>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Gets the number of WaveNet blocks.
    /// </summary>
    public int NumBlocks => _numBlocks;

    /// <summary>
    /// Gets the number of diffusion steps (K).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Diffusion steps control how far information can travel
    /// across the graph. More steps let the model capture longer-range relationships.
    /// </para>
    /// </remarks>
    public int DiffusionSteps => _diffusionSteps;

    /// <summary>
    /// Gets whether adaptive graph learning is enabled.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When enabled, the model learns the graph connections
    /// directly from data instead of relying only on a predefined graph.
    /// </para>
    /// </remarks>
    public bool UseAdaptiveGraph => _useAdaptiveGraph;

    /// <summary>
    /// Gets the number of samples for uncertainty estimation.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is how many times the model samples predictions
    /// to estimate uncertainty around its forecasts.
    /// </para>
    /// </remarks>
    public int NumSamples => _numSamples;

    /// <summary>
    /// Gets the learned adaptive adjacency matrix.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the graph the model has learned, showing how
    /// strongly each node influences others.
    /// </para>
    /// </remarks>
    public Tensor<T>? LearnedAdjacency => CurrentAdaptiveAdjacency();

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the GraphWaveNet model in ONNX mode for inference.
    /// </summary>
    /// <remarks>
    /// <para>Every parameter is required: an ONNX model is inference-only, so it takes no optimizer or loss
    /// function, and the native constructor is the one overload with optional parameters.</para>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, GraphWaveNet sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public GraphWaveNet(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        GraphWaveNetOptions<T>? options,
        Tensor<T>? predefinedAdjacency)
        : base(architecture, new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!System.IO.File.Exists(onnxModelPath))
            throw new System.IO.FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
        _options = options ?? new GraphWaveNetOptions<T>();
        Options = _options;
        _lossFunction = new MeanSquaredErrorLoss<T>();
        _optimizer = CreateRecipeOptimizer();
        AdoptConfiguredOptimizer(_optimizer);

        _sequenceLength = _options.SequenceLength;
        _forecastHorizon = _options.ForecastHorizon;
        _numNodes = _options.NumNodes;
        _numFeatures = _options.NumFeatures;
        _residualChannels = _options.ResidualChannels;
        _dilationChannels = _options.DilationChannels;
        _skipChannels = _options.SkipChannels;
        _endChannels = _options.EndChannels;
        _nodeEmbeddingDim = _options.NodeEmbeddingDim;
        _numBlocks = _options.NumBlocks;
        _layersPerBlock = _options.LayersPerBlock;
        _diffusionSteps = _options.DiffusionSteps;
        _numSamples = _options.NumSamples;
        _useAdaptiveGraph = _options.UseAdaptiveGraph;
        _usePredefinedGraph = _options.UsePredefinedGraph;

        RequireAdjacencyNodeCount(predefinedAdjacency, _numNodes, nameof(predefinedAdjacency));
        _predefinedAdjacency = predefinedAdjacency;
        _predefinedAdjacencyTranspose = predefinedAdjacency is not null ? OwnedTranspose(predefinedAdjacency) : null;
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);

        if (_useAdaptiveGraph)
            InitializeNodeEmbeddings();
    }

    /// <summary>
    /// Initializes a new instance of the GraphWaveNet model in native mode for training.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, GraphWaveNet sets up the architecture and options. This prepares the model for training or inference.
    /// </para>
    /// </remarks>
    public GraphWaveNet(
        NeuralNetworkArchitecture<T> architecture,
        GraphWaveNetOptions<T>? options = null,
        Tensor<T>? predefinedAdjacency = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        _useNativeMode = true;
        _options = options ?? new GraphWaveNetOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer
    ?? CreateRecipeOptimizer();
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);

        _sequenceLength = _options.SequenceLength;
        _forecastHorizon = _options.ForecastHorizon;
        _numNodes = _options.NumNodes;
        _numFeatures = _options.NumFeatures;
        _residualChannels = _options.ResidualChannels;
        _dilationChannels = _options.DilationChannels;
        _skipChannels = _options.SkipChannels;
        _endChannels = _options.EndChannels;
        _nodeEmbeddingDim = _options.NodeEmbeddingDim;
        _numBlocks = _options.NumBlocks;
        _layersPerBlock = _options.LayersPerBlock;
        _diffusionSteps = _options.DiffusionSteps;
        _numSamples = _options.NumSamples;
        _useAdaptiveGraph = _options.UseAdaptiveGraph;
        _usePredefinedGraph = _options.UsePredefinedGraph;

        RequireAdjacencyNodeCount(predefinedAdjacency, _numNodes, nameof(predefinedAdjacency));
        _predefinedAdjacency = predefinedAdjacency ?? ProximityAdjacency(_numNodes, rowNormalize: true);
        _predefinedAdjacencyTranspose = OwnedTranspose(_predefinedAdjacency);
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);

        if (_useAdaptiveGraph)
            InitializeNodeEmbeddings();

        InitializeDiffusionWeights();

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the learnable node embeddings for adaptive graph learning.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, InitializeNodeEmbeddings builds and wires up model components. This sets up the GraphWaveNet architecture before use.
    /// </para>
    /// </remarks>
    // The transpose is kept for the model's lifetime: computed outside any caller's TensorArena, which would
    // reissue an engine result's buffer after Reset/Dispose, into storage of its own.
    private Tensor<T> OwnedTranspose(Tensor<T> adjacency)
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        return ArenaOwnership.Owned(Engine.TensorTranspose(adjacency));
    }

    // The supports the diffusion mixes over, in ApplyDiffusionConvolution's order.
    private int SupportCount()
    {
        int count = 0;
        if (_usePredefinedGraph && _predefinedAdjacency is not null)
            count += _predefinedAdjacencyTranspose is not null ? 2 : 1;
        if (_useAdaptiveGraph)
            count++;
        return count;
    }

    private void InitializeDiffusionWeights()
    {
        int supports = SupportCount();
        if (supports == 0 || _diffusionSteps < 1)
        {
            _diffusionWeights = null;
            return;
        }

        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        int h = _forecastHorizon;
        var initial = new float[supports * _diffusionSteps * h * h];
        for (int s = 0; s < supports; s++)
            for (int k = 0; k < _diffusionSteps; k++)
            {
                int offset = (s * _diffusionSteps + k) * h * h;
                for (int i = 0; i < h; i++)
                    initial[offset + i * h + i] = 1f / (k + 2);
            }

        var values = new T[initial.Length];
        NumOps.FromFloatSpan(initial, values);
        _diffusionWeights = new Tensor<T>(values, new[] { supports * _diffusionSteps, h, h });
    }

    private void InitializeNodeEmbeddings()
    {
        // Weights outlive any caller's TensorArena, which would reissue an engine result's buffer after Reset/Dispose.
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        // Uniform on [-scale, scale], as master's (u - 0.5) * 2 * scale draws were, sampled by the engine in T.
        // Each embedding's stream is seeded from the model's Random, so a fixed Seed reproduces both.
        double scale = Math.Sqrt(2.0 / (_numNodes + _nodeEmbeddingDim));
        var shape = new[] { _numNodes, _nodeEmbeddingDim };
        T low = NumOps.FromDouble(-scale);
        T high = NumOps.FromDouble(scale);
        _nodeEmbedding1 = ArenaOwnership.Owned(Engine.TensorRandomUniformRange(shape, low, high, _random.Next()));
        _nodeEmbedding2 = ArenaOwnership.Owned(Engine.TensorRandomUniformRange(shape, low, high, _random.Next()));
    }

    /// <summary>
    /// The learned graph built from the current node embeddings, as a detached constant, or null when the model
    /// has no embeddings. Computed on demand so it always reflects the embeddings, including after the
    /// parameters are restored or copied into a clone.
    /// </summary>
    private Tensor<T>? CurrentAdaptiveAdjacency()
    {
        if (_nodeEmbedding1 is null || _nodeEmbedding2 is null)
            return null;

        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ComputeAdaptiveAdjacency(_nodeEmbedding1, _nodeEmbedding2);
    }

    /// <summary>
    /// softmax(ReLU(E1 E2^T)) over each row (Wu et al. 2019). Built from engine ops only, so under the
    /// gradient tape the node embeddings receive gradients.
    /// </summary>
    private Tensor<T> ComputeAdaptiveAdjacency(Tensor<T> embedding1, Tensor<T> embedding2)
        => Engine.TensorSoftmax(Engine.TensorReLU(Engine.TensorMatMul(embedding1, Engine.TensorTranspose(embedding2))), 1);

    /// <summary>
    /// Initializes all layers for the GraphWaveNet model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, InitializeLayers builds and wires up model components. This sets up the GraphWaveNet architecture before use.
    /// </para>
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultGraphWaveNetLayers(
                _sequenceLength,
                _forecastHorizon,
                _numNodes,
                _numFeatures,
                _residualChannels,
                _skipChannels,
                _endChannels,
                _numBlocks,
                _layersPerBlock));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to key layers for efficient access.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ExtractLayerReferences performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        var allDense = Layers.OfType<DenseLayer<T>>().ToList();
        _layerNorms = Layers.OfType<LayerNormalizationLayer<T>>().ToList();
        _dropoutLayers = Layers.OfType<DropoutLayer<T>>().ToList();

        if (allDense.Count >= 4)
        {
            _inputProjection = allDense[0];
            // The per-block filter/gate/diffusion/skip layers run through Layers; no separate list reads them.
            _endLayer1 = allDense[allDense.Count - 2];
            _outputLayer = allDense[allDense.Count - 1];
        }
    }

    /// <summary>
    /// Validates custom layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ValidateCustomLayers checks inputs and configuration. This protects the GraphWaveNet architecture from mismatches and errors.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 4)
            throw new ArgumentException("GraphWaveNet requires at least 4 layers.");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Performs forward prediction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, Predict produces predictions from input data. This is the main inference step of the GraphWaveNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    /// <summary>
    /// Training-mode forward: calls <see cref="Forward"/> directly so
    /// dropout and the adaptive-graph conv stay in training mode under
    /// the tape. Default routes through <c>ForecastNative</c>, which
    /// forces inference mode.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        return Forward(input);
    }
    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <summary>
    /// Gets model metadata.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, GetModelMetadata performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "GraphWaveNet" },
                { "SequenceLength", _sequenceLength },
                { "ForecastHorizon", _forecastHorizon },
                { "NumNodes", _numNodes },
                { "NumBlocks", _numBlocks },
                { "LayersPerBlock", _layersPerBlock },
                { "DiffusionSteps", _diffusionSteps },
                { "UseAdaptiveGraph", _useAdaptiveGraph },
                { "UsePredefinedGraph", _usePredefinedGraph },
                { "UseNativeMode", _useNativeMode }
            }
        };
    }

    /// <summary>
    /// Serializes model-specific data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the GraphWaveNet architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes model-specific data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the GraphWaveNet architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, Forecast produces predictions from input data. This is the main inference step of the GraphWaveNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        if (quantiles is not null && quantiles.Length > 0)
        {
            var samples = GenerateSamples(historicalData, _numSamples);
            return ComputeQuantiles(samples, quantiles);
        }
        return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <summary>
    /// Generates forecasts with prediction intervals.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, public performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ForecastWithIntervals(
        Tensor<T> input, double confidenceLevel = 0.95)
    {
        var samples = GenerateSamples(input, _numSamples);
        return ComputePredictionIntervals(samples, confidenceLevel);
    }

    /// <summary>
    /// Performs autoregressive forecasting.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the GraphWaveNet architecture.
    /// </para>
    /// </remarks>
    public override Tensor<T> AutoregressiveForecast(Tensor<T> input, int steps)
    {
        var predictions = new List<Tensor<T>>();
        var currentInput = input;

        for (int i = 0; i < steps; i++)
        {
            var prediction = Forecast(currentInput, null);
            predictions.Add(prediction);
            currentInput = ShiftInputWindow(currentInput, prediction);
        }

        return ConcatenatePredictions(predictions);
    }

    /// <summary>
    /// Evaluates forecast quality.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, Evaluate performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();
        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);
        return metrics;
    }

    /// <summary>
    /// Applies instance normalization (identity for GraphWaveNet).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input) => input;

    /// <summary>
    /// Gets financial metrics.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the GraphWaveNet architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        return new Dictionary<string, T>
        {
            ["LastLoss"] = LastLoss is not null ? LastLoss : NumOps.Zero,
            ["NumNodes"] = NumOps.FromDouble(_numNodes),
            ["NumBlocks"] = NumOps.FromDouble(_numBlocks),
            ["DiffusionSteps"] = NumOps.FromDouble(_diffusionSteps)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, Forward runs the forward pass through the layers. This moves data through the GraphWaveNet architecture to compute outputs.
    /// </para>
    /// </remarks>
    public Tensor<T> Forward(Tensor<T> input)
    {
        // Organize the input as [numNodes, featuresPerNode] (numNodes as the batch
        // dimension) so every DenseLayer applies SHARED per-node weights — the
        // paper-faithful design with O(channels^2) parameters instead of the old
        // numNodes-wide flattened denses that OOM-crashed the optimizer. The
        // tape-aware Engine.Reshape keeps gradients flowing back to the input.
        int totalSize = input.Length;
        int batch = GraphSampleCount(input, _numNodes, _numFeatures);
        int nodeRows = batch * _numNodes;
        int featuresPerNode = totalSize / nodeRows;
        var current = featuresPerNode * nodeRows == totalSize
            ? Engine.Reshape(input, new[] { nodeRows, featuresPerNode })
            : FlattenInput(input);

        // Per-node WaveNet-style temporal stack (shared weights across nodes).
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        // Diffusion convolution: adaptive + predefined graph mixing across each sample's own nodes.
        if (_useNativeMode)
        {
            current = ApplyPerGraphSample(current, batch, _numNodes, ApplyDiffusionConvolution);
        }

        return ShapeGraphBatchOutput(current, batch, _numNodes);
    }

    /// <summary>
    /// Flattens input tensor.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, FlattenInput performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> FlattenInput(Tensor<T> input)
    {
        int totalSize = 1;
        foreach (var dim in input._shape)
            totalSize *= dim;

        var flattened = new Tensor<T>(new[] { totalSize });
        input.Data.Span.Slice(0, totalSize).CopyTo(flattened.Data.Span);

        return flattened;
    }

    /// <summary>
    /// Applies diffusion convolution with forward and backward random walks.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ApplyDiffusionConvolution performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyDiffusionConvolution(Tensor<T> nodeFeatures)
    {
        int totalSize = nodeFeatures.Length;
        int featuresPerNode = totalSize / _numNodes;

        if (featuresPerNode * _numNodes != totalSize)
            return nodeFeatures;

        // Collect the graph supports (constant, non-trainable adjacency matrices).
        var supports = new List<Tensor<T>>();
        if (_usePredefinedGraph && _predefinedAdjacency is not null)
        {
            supports.Add(_predefinedAdjacency);
            if (_predefinedAdjacencyTranspose is not null)
                supports.Add(_predefinedAdjacencyTranspose);
        }
        if (_useAdaptiveGraph && _nodeEmbedding1 is not null && _nodeEmbedding2 is not null)
        {
            // Rebuilt from the embeddings on every call: under the training tape the embeddings get gradients,
            // and at inference it equals the cached LearnedAdjacency.
            supports.Add(ComputeAdaptiveAdjacency(_nodeEmbedding1, _nodeEmbedding2));
        }

        // Reshape features to [numNodes, featuresPerNode] via the tape-aware
        // Engine.Reshape so the diffusion output stays connected to the preceding
        // layer stack on backward (the old manual double-loop implementation
        // detached the graph and zeroed every gradient).
        var xMat = Engine.Reshape(nodeFeatures, new[] { _numNodes, featuresPerNode });

        // Diffusion convolution (Wu et al. 2019, "Graph WaveNet"):
        // The supports P are constants, so P^k X stays differentiable w.r.t. X
        // (and thus the upstream layer weights) through Engine.TensorMatMul.
        //   result = X + sum_s sum_{k=1..K} P_s^k X W_{s,k}
        // with learned W (Wu et al. 2019, eq. 6-7). A layer list whose per-node output is not the horizon wide (custom
        // layers) keeps the fixed coefficients 1 / (k + 1).
        var weights = _diffusionWeights;
        bool learned = weights is not null && weights.Shape[0] == supports.Count * _diffusionSteps
            && weights.Shape[1] == featuresPerNode && weights.Shape[2] == featuresPerNode;
        var result = xMat;
        for (int s = 0; s < supports.Count; s++)
        {
            var supportTensor = Engine.Reshape(supports[s].Contiguous(), new[] { _numNodes, _numNodes });
            var currentPower = xMat;
            for (int k = 0; k < _diffusionSteps; k++)
            {
                currentPower = Engine.TensorMatMul(supportTensor, currentPower);  // P^(k+1) X
                var term = learned && weights is not null
                    ? Engine.TensorMatMul(currentPower, Engine.TensorSliceAxis(weights, 0, s * _diffusionSteps + k))
                    : Engine.TensorMultiplyScalar(currentPower, NumOps.FromDouble(1.0 / (k + 2)));
                result = Engine.TensorAdd(result, term);
            }
        }

        return Engine.Reshape(result, nodeFeatures._shape);
    }
    #endregion

    #region Forecasting Methods

    /// <summary>
    /// Executes ForecastNative for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ForecastNative produces predictions from input data. This is the main inference step of the GraphWaveNet architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> context)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(context);
    }

    /// <summary>
    /// Executes ForecastOnnx for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ForecastOnnx produces predictions from input data. This is the main inference step of the GraphWaveNet architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session not initialized.");

        var flatInput = FlattenInput(input);
        var inputData = new float[flatInput.Data.Length];
        NumOps.ToFloatSpan(flatInput.Data.Span.Slice(0, flatInput.Data.Length), inputData.AsSpan(0, flatInput.Data.Length));

        var inputTensor = new OnnxTensors.DenseTensor<float>(inputData,
            new[] { 1, _numNodes, _sequenceLength, _numFeatures });

        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor("input", inputTensor) };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(new[] { _numNodes * _forecastHorizon }, new Vector<T>(outputData));
    }

    /// <summary>
    /// Executes GenerateSamples for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, GenerateSamples performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private List<Tensor<T>> GenerateSamples(Tensor<T> context, int numSamples)
    {
        var samples = new List<Tensor<T>>();
        for (int i = 0; i < numSamples; i++)
        {
            var perturbedInput = AddSmallPerturbation(context);
            samples.Add(InInferenceMode(() => ForecastNative(perturbedInput)));
        }
        return samples;
    }

    /// <summary>
    /// Executes AddSmallPerturbation for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, AddSmallPerturbation performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> AddSmallPerturbation(Tensor<T> input)
    {
        var inputVec = input.ToVector();
        var perturbed = new T[inputVec.Length];
        for (int i = 0; i < inputVec.Length; i++)
        {
            double val = NumOps.ToDouble(inputVec[i]);
            double noise = (_random.NextDouble() - 0.5) * 0.01 * Math.Abs(val + 1e-6);
            perturbed[i] = NumOps.FromDouble(val + noise);
        }
        return new Tensor<T>(input._shape, new Vector<T>(perturbed));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Executes ShiftInputWindow for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ShiftInputWindow performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ShiftInputWindow(Tensor<T> input, Tensor<T> prediction)
        => ShiftFlatWindow(input, prediction, _numNodes * _numFeatures);

    /// <summary>
    /// Concatenates multiple predictions.
    /// </summary>
    protected Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions)
        => ConcatenateFlatPredictions(predictions);

    /// <summary>
    /// Executes ComputeQuantiles for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, ComputeQuantiles performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ComputeQuantiles(List<Tensor<T>> samples, double[] quantiles)
    {
        if (samples.Count == 0)
            return new Tensor<T>(new[] { 0 });

        int len = samples[0].ToVector().Length;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();

        // One row per sample, sorted down each position; quantile q reads row (int)(q * (n - 1)).
        var rows = new Tensor<T>[samples.Count];
        for (int s = 0; s < samples.Count; s++)
            rows[s] = Engine.TensorNarrow(Engine.Reshape(samples[s], new[] { samples[s].Length }), 0, 0, len);
        var grid = Engine.TensorStack(rows, 0);

        if (Engine.TensorCountNonzero(Engine.TensorIsNan(grid)) > 0)
        {
            // NaN sorts first under the default double comparer; keep that exact ordering.
            using var gridDoubles = Engine.TensorCast<T, double>(grid);
            var gridSpan = gridDoubles.Data.Span;
            int n = samples.Count;
            var outDoubles = new double[quantiles.Length * len];
            var col = new double[n];

            for (int pos = 0; pos < len; pos++)
            {
                for (int s = 0; s < n; s++)
                    col[s] = gridSpan[s * len + pos];
                Array.Sort(col);

                for (int q = 0; q < quantiles.Length; q++)
                {
                    int idx = (int)(quantiles[q] * (n - 1));
                    outDoubles[q * len + pos] = col[idx];
                }
            }

            return quantiles.Length == 0 || len == 0
                ? new Tensor<T>(new[] { quantiles.Length, len })
                : Engine.TensorCast<double, T>(new Tensor<double>(outDoubles, new[] { quantiles.Length, len }));
        }

        var sorted = Engine.TensorSort(grid, 0, false).Values;
        var picks = new int[quantiles.Length];
        for (int q = 0; q < quantiles.Length; q++)
            picks[q] = (int)(quantiles[q] * (samples.Count - 1));

        return Engine.TensorIndexSelect(sorted, new Tensor<int>(new[] { picks.Length }, new Vector<int>(picks)), 0);
    }

    /// <summary>
    /// Executes private for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, private performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ComputePredictionIntervals(
        List<Tensor<T>> samples, double confidenceLevel)
    {
        double alpha = 1 - confidenceLevel;
        double[] quantiles = { alpha / 2, 0.5, 1 - alpha / 2 };

        var quantileResult = ComputeQuantiles(samples, quantiles);
        var resultVec = quantileResult.ToVector();

        int len = samples[0].ToVector().Length;
        var flat = Tensor<T>.FromVector(resultVec);

        // Rows 0, 1 and 2 of the [quantiles, len] block are the lower, median and upper bounds.
        return (
            Engine.TensorNarrow(flat, 0, len, len).Contiguous(),
            Engine.TensorNarrow(flat, 0, 0, len).Contiguous(),
            Engine.TensorNarrow(flat, 0, 2 * len, len).Contiguous()
        );
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Executes Dispose for the GraphWaveNet.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the GraphWaveNet model, Dispose performs a supporting step in the workflow. It keeps the GraphWaveNet architecture pipeline consistent.
    /// </para>
    /// </remarks>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
            OnnxSession?.Dispose();
        base.Dispose(disposing);
    }

    #endregion
}



