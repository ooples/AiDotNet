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
/// STGNN (Spatio-Temporal Graph Neural Network) for forecasting on graph-structured time series data.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// STGNN combines graph neural networks for spatial dependencies with temporal convolutions
/// for time series patterns, enabling forecasting on interconnected entities.
/// </para>
/// <para><b>For Beginners:</b> STGNN is designed for data where locations/entities are connected:
///
/// <b>The Key Insight:</b>
/// Many real-world time series are not independent - they're connected in space or by relationships.
/// Traffic at one intersection affects nearby intersections; one stock's movement affects related stocks.
/// STGNN models both these spatial connections and temporal patterns simultaneously.
///
/// <b>What Problems Does STGNN Solve?</b>
/// - Traffic forecasting (sensors connected by roads)
/// - Financial network prediction (assets connected by correlations)
/// - Weather forecasting (stations connected geographically)
/// - Social network dynamics (users connected by relationships)
///
/// <b>How STGNN Works:</b>
/// 1. <b>Graph Representation:</b> Encode spatial relationships as an adjacency matrix
/// 2. <b>Spatial Aggregation:</b> Each node gathers information from neighbors via graph convolution
/// 3. <b>Temporal Modeling:</b> Capture time patterns using temporal convolutions
/// 4. <b>ST Fusion:</b> Alternate spatial and temporal processing for joint modeling
/// 5. <b>Prediction:</b> Output forecasts for all nodes in the network
///
/// <b>STGNN Architecture:</b>
/// - ST-Conv Blocks: Sandwich structure (Temporal-Spatial-Temporal) for deep ST learning
/// - Graph Convolution: Chebyshev spectral or first-order convolution over the normalized adjacency (STGCN)
/// - Gated Units: Control information flow between spatial and temporal paths
/// - Residual Connections: Enable training of deep networks
///
/// <b>Key Benefits:</b>
/// - Captures complex spatio-temporal dependencies
/// - Scales to large graphs (hundreds of nodes)
/// - Handles both directed and undirected graphs
/// - Provides multi-step ahead forecasts for all nodes
/// </para>
/// <para>
/// <b>Reference:</b> Yu et al., "Spatio-Temporal Graph Convolutional Networks", IJCAI 2018.
/// https://arxiv.org/abs/1709.04875
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for spatio-temporal traffic forecasting (325 sensors, 12-step horizon)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 12, inputWidth: 325, inputDepth: 1, outputSize: 12);
///
/// // Training mode: sandwich temporal-spatial-temporal convolutional blocks
/// var model = new STGNN&lt;double&gt;(architecture);
///
/// // ONNX inference mode: load pre-trained ST-GCN model
/// var onnxModel = new STGNN&lt;double&gt;(architecture, "stgnn_traffic.onnx", options: null, adjacencyMatrix: null);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelCategory(ModelCategory.ConvolutionalNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Spatio-Temporal Graph Convolutional Networks: A Deep Learning Framework for Traffic Forecasting", "https://arxiv.org/abs/1709.04875", Year = 2018, Authors = "Bing Yu, Haoteng Yin, Zhanxing Zhu")]
[PaperOptimizer(OptimizerKind.RmsProp, LearningRate = 1e-3, ReferenceBatchSize = 50,
                DecayRate = 0.7, StepSize = 5,
                Schedule = LearningRateSchedulerType.Step,
                ScheduleStepMode = SchedulerStepMode.StepPerEpoch,
                Source = "Yu et al. 2018, Sec. 4: models are trained by minimizing the mean square "
                        + "error using RMSprop for 50 epochs at a batch size of 50, with an initial "
                        + "learning rate of 1e-3 and a decay rate of 0.7 after every 5 epochs.")]
public partial class STGNN<T> : ForecastingModelBase<T>
{
    #region Execution Mode
    private readonly bool _useNativeMode;
    #endregion

    
    #region Native Mode Fields
    private DenseLayer<T>? _inputEmbedding;
    private List<DenseLayer<T>>? _stConvBlocks;
    private List<LayerNormalizationLayer<T>>? _layerNorms;
    private DenseLayer<T>? _outputLayer;
    #endregion

    #region Graph Fields
    // Not readonly: a checkpoint restore replaces the graph (and what is derived from it) rather than
    // copying into a constructor-built tensor that may be absent or shaped for a different NumNodes.
    private Tensor<T>? _adjacencyMatrix;
    /// <summary>The Chebyshev coefficients theta_0 .. theta_{K-1} (STGCN eq. 5); empty for the first-order convolution.</summary>
    [TrainableParameter]
    private Tensor<T>? _chebyshevCoefficients;
    private readonly Random _random;
    #endregion

    #region Shared Fields
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly STGNNOptions<T> _options;

    private int _sequenceLength;
    private int _forecastHorizon;
    private int _numNodes;
    private int _numFeatures;
    private int _hiddenDimension;
    private int _numSpatialLayers;
    private int _numTemporalLayers;
    private int _numSamples;
    private GraphConvolutionKind _graphConvType;
    private int _chebyshevOrder;
    private bool _useGatedFusion;
    private bool _useResidualConnections;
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
    /// <remarks>
    /// <para><b>For Beginners:</b> How many entities/locations are in the spatial network.
    /// </para>
    /// </remarks>
    public int NumNodes => _numNodes;

    /// <summary>
    /// Gets the forecast horizon.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many future steps to predict for each node.
    /// </para>
    /// </remarks>
    public int ForecastHorizon => _forecastHorizon;

    /// <summary>
    /// Gets whether the model supports training (native mode only).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX mode is inference-only.
    /// Native mode supports both training and inference.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Gets the type of graph convolution used.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The method for aggregating neighbor information.
    /// </para>
    /// </remarks>
    public GraphConvolutionKind GraphConvType => _graphConvType;

    /// <summary>
    /// Gets the number of samples for uncertainty estimation.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> For probabilistic forecasting with MC Dropout.
    /// </para>
    /// </remarks>
    public int NumSamples => _numSamples;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the STGNN model in ONNX mode for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to a pretrained ONNX model file.</param>
    /// <param name="options">STGNN-specific options.</param>
    /// <param name="adjacencyMatrix">Optional pre-defined adjacency matrix for the graph.</param>
    /// <remarks>
    /// <para>Every parameter is required: an ONNX model is inference-only, so it takes no optimizer or loss
    /// function, and the native constructor is the one overload with optional parameters.</para>
    /// <para><b>For Beginners:</b> Use this constructor to load a pretrained STGNN model.
    /// The ONNX model contains the trained spatial and temporal processing layers.
    /// </para>
    /// </remarks>
    public STGNN(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        STGNNOptions<T>? options,
        Tensor<T>? adjacencyMatrix)
        : base(architecture, new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!System.IO.File.Exists(onnxModelPath))
            throw new System.IO.FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
        _options = options ?? new STGNNOptions<T>();
        Options = _options;
        _lossFunction = new MeanSquaredErrorLoss<T>();
        _optimizer = CreateRecipeOptimizer();
        AdoptConfiguredOptimizer(_optimizer);

        _sequenceLength = _options.SequenceLength;
        _forecastHorizon = _options.ForecastHorizon;
        _numNodes = _options.NumNodes;
        _numFeatures = _options.NumFeatures;
        _hiddenDimension = _options.HiddenDimension;
        _numSpatialLayers = _options.NumSpatialLayers;
        _numTemporalLayers = _options.NumTemporalLayers;
        _numSamples = _options.NumSamples;
        _graphConvType = _options.GraphConvType;
        _chebyshevOrder = _options.ChebyshevOrder;
        if (_graphConvType != GraphConvolutionKind.Chebyshev && _graphConvType != GraphConvolutionKind.FirstOrder)
            throw new ArgumentOutOfRangeException(nameof(options), $"Unknown graph convolution {_graphConvType}.");
        if (_chebyshevOrder < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "ChebyshevOrder must be at least 1.");
        _useGatedFusion = _options.UseGatedFusion;
        _useResidualConnections = _options.UseResidualConnections;

        RequireAdjacencyNodeCount(adjacencyMatrix, _numNodes, nameof(adjacencyMatrix));
        // The default graph has no self-loops (STGCN's W_mask): the convolution adds them where its form calls for them.
        _adjacencyMatrix = adjacencyMatrix ?? DefaultAdjacency(_numNodes);
        InitializeChebyshevCoefficients();
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);
    }

    /// <summary>
    /// Initializes a new instance of the STGNN model in native mode for training.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">STGNN-specific options.</param>
    /// <param name="adjacencyMatrix">Optional pre-defined adjacency matrix for the graph.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to create an STGNN model for training.
    /// Provide an adjacency matrix that defines how nodes are connected. If not provided,
    /// a default fully-connected graph with distance-based weights is used.
    /// </para>
    /// </remarks>
    public STGNN(
        NeuralNetworkArchitecture<T> architecture,
        STGNNOptions<T>? options = null,
        Tensor<T>? adjacencyMatrix = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        _useNativeMode = true;
        _options = options ?? new STGNNOptions<T>();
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
        _hiddenDimension = _options.HiddenDimension;
        _numSpatialLayers = _options.NumSpatialLayers;
        _numTemporalLayers = _options.NumTemporalLayers;
        _numSamples = _options.NumSamples;
        _graphConvType = _options.GraphConvType;
        _chebyshevOrder = _options.ChebyshevOrder;
        if (_graphConvType != GraphConvolutionKind.Chebyshev && _graphConvType != GraphConvolutionKind.FirstOrder)
            throw new ArgumentOutOfRangeException(nameof(options), $"Unknown graph convolution {_graphConvType}.");
        if (_chebyshevOrder < 1)
            throw new ArgumentOutOfRangeException(nameof(options), "ChebyshevOrder must be at least 1.");
        _useGatedFusion = _options.UseGatedFusion;
        _useResidualConnections = _options.UseResidualConnections;

        RequireAdjacencyNodeCount(adjacencyMatrix, _numNodes, nameof(adjacencyMatrix));
        // The default graph has no self-loops (STGCN's W_mask): the convolution adds them where its form calls for them.
        _adjacencyMatrix = adjacencyMatrix ?? DefaultAdjacency(_numNodes);
        InitializeChebyshevCoefficients();
        _random = LayerInitializationSeedScope.CreateComponentRandom(_options.Seed);

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes all layers for the STGNN model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the spatio-temporal processing architecture:
    ///
    /// <b>Layer Structure:</b>
    /// 1. Input embedding: Projects node features to hidden dimension
    /// 2. ST-Conv blocks: Alternating temporal and spatial processing
    /// 3. Output projection: Maps to forecast dimension for all nodes
    ///
    /// The key insight is the "sandwich" structure: temporal-spatial-temporal processing
    /// captures how spatial patterns evolve over time.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultSTGNNLayers(
                _sequenceLength,
                _forecastHorizon,
                _numNodes,
                _numFeatures,
                _hiddenDimension,
                _numSpatialLayers,
                _numTemporalLayers));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to key layers for efficient access.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Keeps direct references to the input embedding,
    /// ST-Conv blocks, and output layer for organized processing.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        var allDense = Layers.OfType<DenseLayer<T>>().ToList();
        _layerNorms = Layers.OfType<LayerNormalizationLayer<T>>().ToList();

        if (allDense.Count >= 2)
        {
            _inputEmbedding = allDense[0];
            _stConvBlocks = allDense.Skip(1).Take(allDense.Count - 3).ToList();
            _outputLayer = allDense[allDense.Count - 1];
        }
    }
    /// <summary>
    /// Validates custom layers provided by the user.
    /// </summary>
    /// <param name="layers">The list of custom layers.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Ensures custom layers form a valid STGNN architecture.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        if (layers.Count < 4)
            throw new ArgumentException("STGNN requires at least 4 layers (input, ST blocks, output).");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Performs forward prediction on the input tensor.
    /// </summary>
    /// <param name="input">Input tensor with shape [nodes, sequence, features].</param>
    /// <returns>Output tensor with forecasts for all nodes.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Processes graph-structured input through:
    /// 1. Embed node features
    /// 2. Apply ST-Conv blocks (temporal-spatial-temporal processing)
    /// 3. Apply graph convolution for neighbor aggregation
    /// 4. Project to forecast dimension
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        // A prediction is inference: dropout off, batch normalization on its running statistics.
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <summary>
    /// Gets metadata about the STGNN model.
    /// </summary>
    /// <returns>ModelMetadata containing model information.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, GetModelMetadata performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "STGNN" },
                { "SequenceLength", _sequenceLength },
                { "ForecastHorizon", _forecastHorizon },
                { "NumNodes", _numNodes },
                { "NumFeatures", _numFeatures },
                { "HiddenDimension", _hiddenDimension },
                { "NumSpatialLayers", _numSpatialLayers },
                { "NumTemporalLayers", _numTemporalLayers },
                { "GraphConvType", _graphConvType.ToString() },
                { "UseGatedFusion", _useGatedFusion },
                { "UseResidualConnections", _useResidualConnections },
                { "NumSamples", _numSamples },
                { "UseNativeMode", _useNativeMode }
            }
        };
    }

    /// <summary>
    /// Serializes STGNN-specific data.
    /// </summary>
    /// <param name="writer">The binary writer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the STGNN architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes STGNN-specific data.
    /// </summary>
    /// <param name="reader">The binary reader.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the STGNN architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts for all nodes in the graph.
    /// </summary>
    /// <param name="historicalData">Input tensor with historical data for all nodes.</param>
    /// <param name="quantiles">Optional quantile levels for probabilistic forecasting.</param>
    /// <returns>Forecast tensor with predictions for all nodes.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Predicts future values for every node in the graph
    /// simultaneously. The spatial structure helps because nodes can "borrow information"
    /// from their neighbors through graph convolution.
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
    /// <param name="input">Input tensor.</param>
    /// <param name="confidenceLevel">Confidence level (e.g., 0.95).</param>
    /// <returns>Tuple of (forecast, lower bound, upper bound).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, public performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ForecastWithIntervals(
        Tensor<T> input,
        double confidenceLevel = 0.95)
    {
        var samples = InInferenceMode(() => GenerateSamples(input, _numSamples));
        return ComputePredictionIntervals(samples, confidenceLevel);
    }

    /// <summary>
    /// Performs autoregressive forecasting for extended horizons.
    /// </summary>
    /// <param name="input">Initial input.</param>
    /// <param name="steps">Number of forecast steps.</param>
    /// <returns>Extended forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the STGNN architecture.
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
    /// Evaluates forecast quality against actual values.
    /// </summary>
    /// <param name="predictions">Predicted values for all nodes.</param>
    /// <param name="actuals">Actual values for all nodes.</param>
    /// <returns>Dictionary of evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, Evaluate performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);

        T rmse = NumOps.Sqrt(mse);

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = rmse;

        return metrics;
    }

    /// <summary>
    /// Applies instance normalization (identity for STGNN).
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>The input tensor unchanged.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <summary>
    /// Gets financial-specific metrics.
    /// </summary>
    /// <returns>Dictionary of financial metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the STGNN architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["LastLoss"] = lastLoss,
            ["NumNodes"] = NumOps.FromDouble(_numNodes),
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumSpatialLayers"] = NumOps.FromDouble(_numSpatialLayers),
            ["NumTemporalLayers"] = NumOps.FromDouble(_numTemporalLayers)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through all layers.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The forward pass:
    /// 1. Embeds input features
    /// 2. Applies graph convolution for spatial aggregation
    /// 3. Processes through ST-Conv blocks
    /// 4. Projects to output dimension
    /// </para>
    /// </remarks>
    public Tensor<T> Forward(Tensor<T> input)
    {
        // Organize the input as [numNodes, featuresPerNode] (numNodes is the batch
        // dimension) so every DenseLayer applies SHARED per-node weights — the
        // paper-faithful design with O(hiddenDim^2) parameters instead of the old
        // numNodes-wide flattened denses that OOM-crashed the optimizer. The
        // tape-aware Engine.Reshape keeps gradients flowing back to the input.
        //
        // A batch of B samples, each [numNodes, sequence, features], becomes B * numNodes node rows, and the graph
        // convolution mixes each sample's own nodes only. Reading the whole batch as one sample, as this did, gave each
        // node all B windows as its features: one forecast for the batch, and a first layer sized by the batch, which
        // the next call with another batch size silently re-sized, so a forecast depended on the previous call.
        int batch = SampleCount(input);
        int totalSize = input.Length;
        int featuresPerNode = totalSize / (batch * _numNodes);
        var current = featuresPerNode * batch * _numNodes == totalSize
            ? Engine.Reshape(input, new[] { batch * _numNodes, featuresPerNode })
            : FlattenInput(input);

        // Per-node temporal MLP stack (shared weights across nodes).
        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        // Spatial graph convolution: mix node representations via the adjacency
        // (H' = A H), the spatial half of the spatio-temporal architecture.
        if (_adjacencyMatrix is not null && _useNativeMode)
        {
            if (batch == 1)
                return ApplyGraphConvolution(current);

            int width = current.Length / (batch * _numNodes);
            var nodes = Engine.Reshape(current, new[] { batch * _numNodes, width });
            var samples = new Tensor<T>[batch];
            for (int b = 0; b < batch; b++)
                samples[b] = ApplyGraphConvolution(Engine.TensorNarrow(nodes, 0, b * _numNodes, _numNodes));
            current = Engine.TensorConcatenate(samples, 0);
        }

        if (batch == 1)
            return current;

        int outputWidth = current.Length / (batch * _numNodes);
        return Engine.Reshape(current, _numNodes == 1 ? new[] { batch, outputWidth } : new[] { batch, _numNodes, outputWidth });
    }

    /// <summary>
    /// The number of samples in <paramref name="input"/>: its leading axis when that axis holds whole samples of
    /// numNodes x sequenceLength x numFeatures values and there is more than one, otherwise 1.
    /// </summary>
    private int SampleCount(Tensor<T> input)
    {
        long perSample = (long)_numNodes * _sequenceLength * Math.Max(1, _numFeatures);
        if (input.Rank < 2 || input.Shape[0] <= 1 || perSample <= 0)
            return 1;
        return input.Length == input.Shape[0] * perSample ? input.Shape[0] : 1;
    }

    /// <summary>
    /// Flattens input tensor for dense layer processing.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Flattened tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, FlattenInput performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> FlattenInput(Tensor<T> input)
    {
        int totalSize = 1;
        foreach (var dim in input._shape)
        {
            totalSize *= dim;
        }

        var flattened = new Tensor<T>(new[] { totalSize });
        input.Data.Span.Slice(0, totalSize).CopyTo(flattened.Data.Span);

        return flattened;
    }

    /// <summary>The proximity graph used when none is given, without its self-loops.</summary>
    private Tensor<T> DefaultAdjacency(int numNodes)
    {
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return ArenaOwnership.Owned(Engine.TensorSubtract(ProximityAdjacency(numNodes, rowNormalize: false), Engine.TensorEye<T>(numNodes)));
    }

    /// <summary>
    /// theta = [1/2, -1/2, 0, ...]: with lambda_max = 2, T_1 = L~ = -D^-1/2 A D^-1/2, so theta_0 T_0 + theta_1 T_1 =
    /// (I + D^-1/2 A D^-1/2) / 2, an even mix of each node and its normalized neighbourhood (STGCN eq. 6 with
    /// theta = theta_0 = -theta_1). Order 1 starts as the identity.
    /// </summary>
    /// <summary>
    /// A checkpoint restores the options and the Chebyshev coefficients but not the enum field, so the convolution kind
    /// is reread from the restored options. The coefficients are not reinitialized: they are the restored ones.
    /// </summary>
    protected override void OnMutableConstructorConfigurationRestored()
    {
        base.OnMutableConstructorConfigurationRestored();
        _graphConvType = _options.GraphConvType;
    }

    private void InitializeChebyshevCoefficients()
    {
        if (_graphConvType != GraphConvolutionKind.Chebyshev)
        {
            _chebyshevCoefficients = null;
            return;
        }

        var initial = new T[_chebyshevOrder];
        if (_chebyshevOrder == 1)
        {
            initial[0] = NumOps.One;
        }
        else
        {
            initial[0] = NumOps.FromDouble(0.5);
            initial[1] = NumOps.FromDouble(-0.5);
        }

        _chebyshevCoefficients = new Tensor<T>(new[] { _chebyshevOrder }, new Vector<T>(initial));
    }

    /// <summary>
    /// Applies the spatial graph convolution of <see cref="GraphConvType"/> to the node features [numNodes, width].
    /// </summary>
    /// <param name="nodeFeatures">Node feature tensor.</param>
    /// <returns>Aggregated features after graph convolution.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Graph convolution aggregates information from neighbors, after normalizing the
    /// adjacency by the node degrees so a busy node is not scaled up by how many neighbours it has:</para>
    /// <list type="bullet">
    /// <item><description>First order (STGCN eq. 7): H' = D~^-1/2 (A + I) D~^-1/2 H.</description></item>
    /// <item><description>Chebyshev (eq. 5): H' = sum_k theta_k T_k(L~) H, with T_0 = I, T_1 = L~,
    /// T_k = 2 L~ T_{k-1} - T_{k-2} and L~ = -D^-1/2 A D^-1/2 (the scaled Laplacian with lambda_max = 2).</description></item>
    /// </list>
    /// <para>The normalized operator is rebuilt from the current adjacency on every call, so a restored or replaced
    /// graph is always the one used. Every step on the node features is an engine op, so gradients reach the layers
    /// below and the Chebyshev coefficients.</para>
    /// </remarks>
    private Tensor<T> ApplyGraphConvolution(Tensor<T> nodeFeatures)
    {
        if (_adjacencyMatrix is null)
            return nodeFeatures;

        int totalSize = nodeFeatures.Length;
        int featuresPerNode = totalSize / _numNodes;

        if (featuresPerNode * _numNodes != totalSize)
            return nodeFeatures; // Can't reshape, return unchanged

        var hMat = Engine.Reshape(nodeFeatures, new[] { _numNodes, featuresPerNode });
        var square = new[] { _numNodes, _numNodes };
        Tensor<T> conv;
        if (_graphConvType == GraphConvolutionKind.FirstOrder || _chebyshevCoefficients is null)
        {
            Tensor<T> propagation;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                var adjacency = Engine.Reshape(_adjacencyMatrix.Contiguous(), square);
                propagation = SymmetricNormalizedAdjacency(Engine.TensorAdd(adjacency, Engine.TensorEye<T>(_numNodes)));
            }

            conv = Engine.TensorMatMul(propagation, hMat);
        }
        else
        {
            Tensor<T> scaledLaplacian;
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                scaledLaplacian = Engine.TensorNegate(SymmetricNormalizedAdjacency(Engine.Reshape(_adjacencyMatrix.Contiguous(), square)));
            }

            // T_0 H = H, T_1 H = L~ H, T_k H = 2 L~ T_{k-1} H - T_{k-2} H.
            T two = NumOps.FromDouble(2.0);
            var previous = hMat;
            conv = Engine.TensorMultiply(hMat, Engine.TensorNarrow(_chebyshevCoefficients, 0, 0, 1));
            if (_chebyshevOrder > 1)
            {
                var current = Engine.TensorMatMul(scaledLaplacian, hMat);
                conv = Engine.TensorAdd(conv, Engine.TensorMultiply(current, Engine.TensorNarrow(_chebyshevCoefficients, 0, 1, 1)));
                for (int k = 2; k < _chebyshevOrder; k++)
                {
                    var next = Engine.TensorSubtract(
                        Engine.TensorMultiplyScalar(Engine.TensorMatMul(scaledLaplacian, current), two), previous);
                    conv = Engine.TensorAdd(conv, Engine.TensorMultiply(next, Engine.TensorNarrow(_chebyshevCoefficients, 0, k, 1)));
                    previous = current;
                    current = next;
                }
            }
        }

        return Engine.Reshape(conv, nodeFeatures._shape);
    }
    #endregion

    #region Forecasting Methods

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <param name="context">Input context tensor.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, ForecastNative produces predictions from input data. This is the main inference step of the STGNN architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> context)
    {
        // No training-mode switch here: Forecast and PredictCore run this in inference mode, and the training
        // forward reaches it too, where dropout and batch normalization keep their training behaviour.
        return Forward(context);
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, ForecastOnnx produces predictions from input data. This is the main inference step of the STGNN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session not initialized.");

        var flatInput = FlattenInput(input);
        var inputData = new float[flatInput.Data.Length];
        NumOps.ToFloatSpan(flatInput.Data.Span.Slice(0, flatInput.Data.Length), inputData.AsSpan(0, flatInput.Data.Length));

        var inputTensor = new OnnxTensors.DenseTensor<float>(
            inputData,
            new[] { 1, _numNodes, _sequenceLength, _numFeatures });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(new[] { _numNodes * _forecastHorizon }, new Vector<T>(outputData));
    }

    /// <summary>
    /// Generates multiple forecast samples using MC Dropout.
    /// </summary>
    /// <param name="context">Input context.</param>
    /// <param name="numSamples">Number of samples to generate.</param>
    /// <returns>List of forecast samples.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Monte Carlo Dropout keeps dropout active during inference.
    /// Each forward pass gives a slightly different result, capturing model uncertainty.
    /// </para>
    /// </remarks>
    private List<Tensor<T>> GenerateSamples(Tensor<T> context, int numSamples)
    {
        var samples = new List<Tensor<T>>();

        // For MC Dropout, we would keep dropout active
        // Here we add small perturbations for diversity
        for (int i = 0; i < numSamples; i++)
        {
            var perturbedInput = AddSmallPerturbation(context);
            samples.Add(ForecastNative(perturbedInput));
        }

        return samples;
    }

    /// <summary>
    /// Adds small random perturbation to input for sample diversity.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Perturbed tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, AddSmallPerturbation performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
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
    /// Shifts input window by appending new prediction.
    /// </summary>
    /// <param name="input">Current input.</param>
    /// <param name="prediction">New prediction to append.</param>
    /// <returns>Shifted input.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, ShiftInputWindow performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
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
    /// Computes quantiles from samples.
    /// </summary>
    /// <param name="samples">List of samples.</param>
    /// <param name="quantiles">Quantile levels.</param>
    /// <returns>Quantile tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, ComputeQuantiles performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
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
    /// Computes prediction intervals from samples.
    /// </summary>
    /// <param name="samples">List of samples.</param>
    /// <param name="confidenceLevel">Confidence level.</param>
    /// <returns>Tuple of (median, lower, upper).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, private performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ComputePredictionIntervals(
        List<Tensor<T>> samples,
        double confidenceLevel)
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
    /// Disposes of resources.
    /// </summary>
    /// <param name="disposing">Whether to dispose managed resources.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the STGNN model, Dispose performs a supporting step in the workflow. It keeps the STGNN architecture pipeline consistent.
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



