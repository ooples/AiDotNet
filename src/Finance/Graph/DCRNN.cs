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
using AiDotNet.Training;
using Microsoft.ML.OnnxRuntime;
using OnnxTensors = Microsoft.ML.OnnxRuntime.Tensors;

using AiDotNet.Finance.Base;
namespace AiDotNet.Finance.Graph;

/// <summary>
/// DCRNN (Diffusion Convolutional Recurrent Neural Network) for spatial-temporal forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically double or float).</typeparam>
/// <remarks>
/// <para>
/// DCRNN combines diffusion convolution with sequence-to-sequence architecture for
/// traffic forecasting on road networks and other spatial-temporal prediction tasks.
/// </para>
/// <para><b>For Beginners:</b> DCRNN was a breakthrough model for traffic prediction that introduced
/// two key innovations:
///
/// <b>The Key Insight:</b>
/// Traffic flow can be modeled as a diffusion process - congestion spreads through a road network
/// similar to how heat diffuses through a material. DCRNN captures this with diffusion convolution
/// while using an encoder-decoder architecture for multi-step forecasting.
///
/// <b>What Makes DCRNN Special:</b>
/// 1. <b>Diffusion Convolution:</b> Models spatial dependencies as bidirectional random walks on the graph
/// 2. <b>DCGRU Cells:</b> GRU cells where matrix multiplications are replaced with diffusion convolution
/// 3. <b>Encoder-Decoder:</b> Seq2seq architecture for multi-step prediction
/// 4. <b>Scheduled Sampling:</b> Gradually transitions from teacher forcing to autoregressive during training
///
/// <b>Mathematical Foundation:</b>
/// Diffusion convolution: X_star = sum_k (theta_k * (D_O^(-1)*W)^k * X + theta'_k * (D_I^(-1)*W^T)^k * X)
/// where D_O, D_I are out/in-degree matrices and W is the adjacency matrix.
///
/// <b>Architecture:</b>
/// - Encoder: Stacked DCGRU layers process input sequence
/// - Final encoder state becomes initial decoder state
/// - Decoder: Stacked DCGRU layers generate output autoregressively
/// - Output: Linear projection to forecast dimension
///
/// <b>Key Benefits:</b>
/// - Captures bidirectional spatial dependencies (upstream and downstream effects)
/// - Multi-step prediction without error accumulation from teacher forcing
/// - Effective on large-scale traffic networks
/// </para>
/// <para>
/// <b>Reference:</b> Li et al., "Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting", ICLR 2018.
/// https://arxiv.org/abs/1707.01926
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Define architecture for spatial-temporal traffic forecasting (207 sensors, 12-step horizon)
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 12, inputWidth: 207, inputDepth: 2, outputSize: 12);
///
/// // Training mode: diffusion convolutional recurrent network with graph structure
/// var model = new DCRNN&lt;double&gt;(architecture);
///
/// // ONNX inference mode: load pre-trained DCRNN model
/// var onnxModel = new DCRNN&lt;double&gt;(architecture, "dcrnn_traffic.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.GraphAnalysis)]
[ModelCategory(ModelCategory.GraphNetwork)]
[ModelCategory(ModelCategory.RecurrentNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting", "https://arxiv.org/abs/1707.01926", Year = 2018, Authors = "Yaguang Li, Rose Yu, Cyrus Shahabi, Yan Liu")]
public partial class DCRNN<T> : ForecastingModelBase<T>
{
    #region Execution Mode
    private readonly bool _useNativeMode;
    #endregion

    
    #region Native Mode Fields
    private DenseLayer<T>? _inputProjection;
    private List<DiffusionConvolutionalGRULayer<T>> _encoderDCGRUs;
    private List<DiffusionConvolutionalGRULayer<T>> _decoderDCGRUs;
    private DenseLayer<T>? _outputLayer;
    #endregion

    #region Diffusion Fields
    /// <summary>
    /// Executes D_O^ for the DCRNN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, D_O^ performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private double[,]? _forwardDiffusion;    // D_O^(-1) * W
    /// <summary>
    /// Executes D_I^ for the DCRNN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, D_I^ performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private double[,]? _backwardDiffusion;   // D_I^(-1) * W^T
    private List<double[,]> _forwardPowers;  // Powers of forward diffusion
    private List<double[,]> _backwardPowers; // Powers of backward diffusion
    private readonly double[,]? _adjacencyMatrix;
    private readonly Random _random;
    #endregion

    #region Shared Fields
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly DCRNNOptions<T> _options;

    /// <summary>Uses the configured DCRNN Adam recipe in the shared tape trainer.</summary>
    protected internal override IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? TrainingOptimizer => _optimizer;

    private int _sequenceLength;
    private int _forecastHorizon;
    private int _numNodes;
    private int _numFeatures;
    private int _hiddenDimension;
    private int _numEncoderLayers;
    private int _numDecoderLayers;
    private int _diffusionSteps;
    private int _numSamples;
    private int _trainingStep;
    private Tensor<T>? _teacherForcingTarget;
    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _sequenceLength;
    /// <summary>The input DCRNN reads: [numNodes, sequenceLength, featuresPerNode].</summary>
    /// <remarks>
    /// The financial base states [batch, sequenceLength, NumFeatures], but DCRNN's NumFeatures is numNodes *
    /// featuresPerNode and its first axis is the graph's nodes, not a batch (Li et al. 2018 run every node as one
    /// row of a shared DCGRU). The base contract therefore pinned the last axis to numNodes * featuresPerNode and
    /// rejected the very [nodes, steps, features] tensor the forward pass consumes.
    /// </remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
    {
        if (_numNodes < 1 || _sequenceLength < 1 || _numFeatures < 1)
            return base.GetInputShapeConstraint();

        return new ModelInputShapeConstraint(
            MinimumRank: 0,
            MinimumElementCount: 0,
            ExactRank: 3,
            MaximumRank: 0,
            MinimumAxisSizes: null,
            AxisDivisors: null,
            ExactAxisSizes: new[] { _numNodes == 1 ? 0 : _numNodes, _sequenceLength, _numFeatures });
    }

    internal override ModelInputShapeConstraint GetInputShapeConstraintForShape(int[]? inputShape)
    {
        if (inputShape is { Length: 4 } && _numNodes > 1 && _sequenceLength >= 1 && _numFeatures >= 1)
        {
            return new ModelInputShapeConstraint(
                MinimumRank: 0,
                MinimumElementCount: 0,
                ExactRank: 4,
                MaximumRank: 0,
                MinimumAxisSizes: null,
                AxisDivisors: null,
                ExactAxisSizes: new[] { 0, _numNodes, _sequenceLength, _numFeatures });
        }

        return GetInputShapeConstraint();
    }

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    /// <remarks>
    /// <para><b>For Beginners:</b> For DCRNN (a graph model), the expected input feature
    /// dimension is numNodes * numFeatures since we process all nodes together.
    /// </para>
    /// </remarks>
    public override int NumFeatures => _numNodes * _numFeatures;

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
    /// <para><b>For Beginners:</b> How many sensors/locations in the network.
    /// </para>
    /// </remarks>
    public int NumNodes => _numNodes;

    /// <summary>
    /// Gets the forecast horizon.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many future time steps to predict.
    /// </para>
    /// </remarks>
    public int ForecastHorizon => _forecastHorizon;

    /// <summary>
    /// Gets whether the model supports training.
    /// </summary>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Gets the number of diffusion steps.
    /// </summary>
    public int DiffusionSteps => _diffusionSteps;

    /// <summary>
    /// Gets the number of samples for uncertainty estimation.
    /// </summary>
    public int NumSamples => _numSamples;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of DCRNN in ONNX inference mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the pre-trained ONNX model file.</param>
    /// <param name="options">DCRNN configuration options.</param>
    /// <param name="adjacencyMatrix">Optional predefined adjacency matrix.</param>
    /// <param name="optimizer">Optional gradient-based optimizer.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor when you have a pre-trained DCRNN model
    /// saved in ONNX format. ONNX models can be trained in PyTorch or other frameworks
    /// and loaded here for inference.
    /// </para>
    /// </remarks>
    public DCRNN(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        DCRNNOptions<T>? options = null,
        double[,]? adjacencyMatrix = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanAbsoluteErrorLoss<T>(), 5.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        var session = new InferenceSession(onnxModelPath);
        try
        {
            _useNativeMode = false;
            OnnxModelPath = onnxModelPath;
            _options = options ?? new DCRNNOptions<T>();
            Options = _options;
            _lossFunction = lossFunction ?? new MeanAbsoluteErrorLoss<T>();
            _optimizer = optimizer ?? CreatePaperOptimizer();
            SetBaseTrainOptimizer(_optimizer);

            _sequenceLength = _options.SequenceLength;
            _forecastHorizon = _options.ForecastHorizon;
            _numNodes = _options.NumNodes;
            _numFeatures = _options.NumFeatures;
            _hiddenDimension = _options.HiddenDimension;
            _numEncoderLayers = _options.NumEncoderLayers;
            _numDecoderLayers = _options.NumDecoderLayers;
            _diffusionSteps = _options.DiffusionSteps;
            _numSamples = _options.NumSamples;
            _trainingStep = 0;

            _adjacencyMatrix = adjacencyMatrix;
            _random = (_options.Seed ?? UsedSeed) is int seed
                ? RandomHelper.CreateSeededRandom(seed)
                : RandomHelper.CreateSecureRandom();
            _encoderDCGRUs = new List<DiffusionConvolutionalGRULayer<T>>();
            _decoderDCGRUs = new List<DiffusionConvolutionalGRULayer<T>>();
            _forwardPowers = new List<double[,]>();
            _backwardPowers = new List<double[,]>();

            if (adjacencyMatrix is not null)
            {
                InitializeDiffusionMatrices(adjacencyMatrix);
            }

            OnnxSession = session;
        }
        catch
        {
            session.Dispose();
            throw;
        }
    }

    /// <summary>
    /// Initializes a new instance of DCRNN in native training/inference mode.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">DCRNN configuration options.</param>
    /// <param name="adjacencyMatrix">Optional predefined adjacency matrix for the graph.</param>
    /// <param name="optimizer">Optional gradient-based optimizer.</param>
    /// <param name="lossFunction">Optional loss function for training.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor for training DCRNN from scratch or
    /// when you need full control over the model. You can provide the adjacency matrix
    /// representing the road network.
    /// </para>
    /// </remarks>
    public DCRNN(
        NeuralNetworkArchitecture<T> architecture,
        DCRNNOptions<T>? options = null,
        double[,]? adjacencyMatrix = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanAbsoluteErrorLoss<T>(), 5.0)
    {
        _useNativeMode = true;
        _options = options ?? new DCRNNOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanAbsoluteErrorLoss<T>();
        _optimizer = optimizer ?? CreatePaperOptimizer();
        SetBaseTrainOptimizer(_optimizer);

        _sequenceLength = _options.SequenceLength;
        _forecastHorizon = _options.ForecastHorizon;
        _numNodes = _options.NumNodes;
        _numFeatures = _options.NumFeatures;
        _hiddenDimension = _options.HiddenDimension;
        _numEncoderLayers = _options.NumEncoderLayers;
        _numDecoderLayers = _options.NumDecoderLayers;
        _diffusionSteps = _options.DiffusionSteps;
        _numSamples = _options.NumSamples;
        _trainingStep = 0;

        _adjacencyMatrix = adjacencyMatrix;
        _random = (_options.Seed ?? UsedSeed) is int seed
            ? RandomHelper.CreateSeededRandom(seed)
            : RandomHelper.CreateSecureRandom();
        _encoderDCGRUs = new List<DiffusionConvolutionalGRULayer<T>>();
        _decoderDCGRUs = new List<DiffusionConvolutionalGRULayer<T>>();
        _forwardPowers = new List<double[,]>();
        _backwardPowers = new List<double[,]>();

        // DCGRU layers own graph-support constants, so build the random walks first.
        if (adjacencyMatrix is not null)
        {
            InitializeDiffusionMatrices(adjacencyMatrix);
        }
        else
        {
            InitializeDefaultDiffusionMatrices();
        }

        InitializeLayers();
    }


    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreatePaperOptimizer()
    {
        return new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            this,
            new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = _options.LearningRate,
                Beta1 = 0.9,
                Beta2 = 0.999,
                Epsilon = 1e-3,
                UseAdaptiveLearningRate = false,
                UseAdaptiveBetas = false,
                UseAMSGrad = false,
                EnableGradientClipping = false,
            });
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for DCRNN.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This method sets up all the components of DCRNN:
    /// - Input projection to convert features to hidden dimension
    /// - Encoder GRU layers for processing input sequence
    /// - Decoder GRU layers for generating predictions
    /// - Output projection to generate final forecasts
    /// </para>
    /// </remarks>
    protected override void InitializeLayers()
    {
        if (Architecture.Layers is not null && Architecture.Layers.Count > 0)
        {
            Layers.AddRange(Architecture.Layers);
            ValidateCustomLayersWithOwnershipRollback(Layers);
            ExtractLayerReferences();
        }
        else if (_useNativeMode)
        {
            Layers.AddRange(LayerHelper<T>.CreateDefaultDCRNNLayers(
                Architecture,
                numNodes: _numNodes,
                numFeatures: _numFeatures,
                hiddenDimension: _hiddenDimension,
                numEncoderLayers: _numEncoderLayers,
                numDecoderLayers: _numDecoderLayers,
                forecastHorizon: _forecastHorizon,
                diffusionSteps: _options.MaxDiffusionStep,
                forwardTransition: _forwardDiffusion,
                backwardTransition: _backwardDiffusion,
                filterType: _options.FilterType));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to specific layers for direct access during forward pass.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> DCRNN has encoder and decoder sections.
    /// This method identifies each layer type so we can apply them correctly.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        _encoderDCGRUs = new List<DiffusionConvolutionalGRULayer<T>>();
        _decoderDCGRUs = new List<DiffusionConvolutionalGRULayer<T>>();

        var denseLayers = new List<DenseLayer<T>>();
        int dcgruCount = 0;

        foreach (var layer in Layers)
        {
            if (layer is DenseLayer<T> dense)
            {
                denseLayers.Add(dense);
            }
            else if (layer is DiffusionConvolutionalGRULayer<T> dcgru)
            {
                dcgruCount++;
                if (dcgruCount <= _numEncoderLayers)
                    _encoderDCGRUs.Add(dcgru);
                else
                    _decoderDCGRUs.Add(dcgru);
            }
        }

        _outputLayer = denseLayers.LastOrDefault();
        _inputProjection = dcgruCount == 0 ? denseLayers.FirstOrDefault() : null;
    }

    /// <summary>
    /// Initializes diffusion matrices from the adjacency matrix.
    /// </summary>
    /// <param name="adjacencyMatrix">The graph adjacency matrix.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> DCRNN uses random walk diffusion to model how traffic
    /// propagates through the network. This method computes two diffusion matrices:
    /// - Forward: D_O^(-1) * W - models traffic flowing with edge direction
    /// - Backward: D_I^(-1) * W^T - models traffic flowing against edge direction
    /// </para>
    /// </remarks>
    private void InitializeDiffusionMatrices(double[,] adjacencyMatrix)
    {
        int n = adjacencyMatrix.GetLength(0);

        // Compute out-degree and in-degree
        double[] outDegree = new double[n];
        double[] inDegree = new double[n];

        for (int i = 0; i < n; i++)
        {
            double outSum = 0;
            double inSum = 0;
            for (int j = 0; j < n; j++)
            {
                outSum += adjacencyMatrix[i, j];
                inSum += adjacencyMatrix[j, i];
            }
            outDegree[i] = outSum;
            inDegree[i] = inSum;
        }

        // Create forward diffusion: D_O^(-1) * W
        _forwardDiffusion = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            double dInv = outDegree[i] > 0 ? 1.0 / outDegree[i] : 0;
            for (int j = 0; j < n; j++)
            {
                _forwardDiffusion[i, j] = dInv * adjacencyMatrix[i, j];
            }
        }

        // Create backward diffusion: D_I^(-1) * W^T
        _backwardDiffusion = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            double dInv = inDegree[i] > 0 ? 1.0 / inDegree[i] : 0;
            for (int j = 0; j < n; j++)
            {
                _backwardDiffusion[i, j] = dInv * adjacencyMatrix[j, i];
            }
        }

        ComputeDiffusionPowers();
    }

    /// <summary>
    /// Initializes default diffusion matrices when no adjacency is provided.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> When no road network is provided, we create identity
    /// diffusion matrices. This means each node only considers itself.
    /// </para>
    /// </remarks>
    private void InitializeDefaultDiffusionMatrices()
    {
        int n = _numNodes;

        _forwardDiffusion = new double[n, n];
        _backwardDiffusion = new double[n, n];

        for (int i = 0; i < n; i++)
        {
            _forwardDiffusion[i, i] = 1.0;
            _backwardDiffusion[i, i] = 1.0;
        }

        ComputeDiffusionPowers();
    }

    /// <summary>
    /// Precomputes powers of the diffusion matrices.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Diffusion convolution uses P^0, P^1, ..., P^K.
    /// Computing these once is more efficient than during each forward pass.
    /// </para>
    /// </remarks>
    private void ComputeDiffusionPowers()
    {
        if (_forwardDiffusion is null || _backwardDiffusion is null)
            return;

        int n = _forwardDiffusion.GetLength(0);

        _forwardPowers = new List<double[,]>();
        _backwardPowers = new List<double[,]>();

        // P^0 = Identity
        var identityF = new double[n, n];
        var identityB = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            identityF[i, i] = 1.0;
            identityB[i, i] = 1.0;
        }
        _forwardPowers.Add(identityF);
        _backwardPowers.Add(identityB);

        // P^1
        _forwardPowers.Add((double[,])_forwardDiffusion.Clone());
        _backwardPowers.Add((double[,])_backwardDiffusion.Clone());

        // Compute P^2, P^3, ..., P^K
        var currentF = (double[,])_forwardDiffusion.Clone();
        var currentB = (double[,])_backwardDiffusion.Clone();

        for (int k = 2; k <= _options.MaxDiffusionStep; k++)
        {
            currentF = MatrixMultiply(currentF, _forwardDiffusion);
            currentB = MatrixMultiply(currentB, _backwardDiffusion);
            _forwardPowers.Add((double[,])currentF.Clone());
            _backwardPowers.Add((double[,])currentB.Clone());
        }
        RebindDiffusionSupports();
    }

    private void RebindDiffusionSupports()
    {
        if (_forwardDiffusion is null || _backwardDiffusion is null)
            return;

        foreach (var layer in _encoderDCGRUs.Concat(_decoderDCGRUs))
            layer.SetDiffusionMatrices(_forwardDiffusion, _backwardDiffusion);
    }

    /// <summary>
    /// Validates custom layers provided by the user.
    /// </summary>
    /// <param name="layers">The list of layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, ValidateCustomLayers checks inputs and configuration. This protects the DCRNN architecture from mismatches and errors.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        int gruCount = layers.Count(layer =>
            layer is GRULayer<T> or DiffusionConvolutionalGRULayer<T>);
        int expectedGrus = _numEncoderLayers + _numDecoderLayers;

        if (gruCount < expectedGrus)
        {
            throw new ArgumentException(
                $"DCRNN requires at least {expectedGrus} recurrent layers " +
                $"({_numEncoderLayers} encoder + {_numDecoderLayers} decoder), " +
                $"but only {gruCount} were provided.");
        }
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Makes a prediction using the DCRNN model.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Predictions tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, Predict produces predictions from input data. This is the main inference step of the DCRNN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? ForecastNative(input) : ForecastOnnx(input);
    }

    /// <inheritdoc />
    public override Dictionary<string, Tensor<T>> GetNamedLayerActivations(Tensor<T> input)
    {
        if (!_useNativeMode || _encoderDCGRUs.Count == 0)
            return base.GetNamedLayerActivations(input);

        // A seq2seq decoder is initialized from encoder states; it is not the next member of a
        // sequential fold. Report the activation at the model graph boundary, as the base fallback
        // does for other non-sequential architectures.
        return new Dictionary<string, Tensor<T>>
        {
            ["DCRNN_Seq2SeqForecast"] = ForwardPaperArchitecture(input),
        };
    }

    /// <summary>
    /// Runs tape training through the same last-step readout and graph-diffusion path
    /// used by native forecasting.
    /// </summary>
    /// <remarks>
    /// The generic sequential fallback returns every recurrent time step and omits
    /// <see cref="ApplyDiffusionConvolution"/>. DCRNN supervises the decoder forecast,
    /// so training that fallback optimizes a different tensor and objective than
    /// <see cref="PredictCore"/>.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input) => Forward(input);


    /// <inheritdoc/>
    /// <remarks>The step's target is the decoder's teacher-forcing input (Li et al. 2018, scheduled sampling).</remarks>
    protected override void OnTrainingStepStarting(Tensor<T> input, Tensor<T> target)
    {
        ValidateTeacherForcingTarget(target);
        _teacherForcingTarget = target;
    }

    /// <inheritdoc/>
    protected override void OnTrainingStepEnded(bool succeeded)
    {
        _teacherForcingTarget = null;
        if (succeeded) _trainingStep++;
    }

    /// <inheritdoc />
    // Scheduled sampling: the target the decoder is given.
    private protected override bool StepHooksChangeTraining => true;

    /// <summary>
    /// Gets metadata about the DCRNN model.
    /// </summary>
    /// <returns>ModelMetadata containing model information.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, GetModelMetadata performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "DCRNN" },
                { "SequenceLength", _sequenceLength },
                { "ForecastHorizon", _forecastHorizon },
                { "NumNodes", _numNodes },
                { "NumFeatures", _numFeatures },
                { "HiddenDimension", _hiddenDimension },
                { "NumEncoderLayers", _numEncoderLayers },
                { "NumDecoderLayers", _numDecoderLayers },
                { "DiffusionSteps", _diffusionSteps },
                { "FilterType", _options.FilterType },
                { "NumSamples", _numSamples },
                { "UseNativeMode", _useNativeMode }
            }
        };
    }

    /// <summary>
    /// Serializes DCRNN-specific data.
    /// </summary>
    /// <param name="writer">The binary writer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the DCRNN architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes DCRNN-specific data.
    /// </summary>
    /// <param name="reader">The binary reader.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the DCRNN architecture be reused later.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts for all nodes.
    /// </summary>
    /// <param name="historicalData">Input tensor with historical data.</param>
    /// <param name="quantiles">Optional quantile levels for probabilistic forecasting.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, Forecast produces predictions from input data. This is the main inference step of the DCRNN architecture.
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
    /// <b>For Beginners:</b> In the DCRNN model, public performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ForecastWithIntervals(
        Tensor<T> input,
        double confidenceLevel = 0.95)
    {
        var samples = GenerateSamples(input, _numSamples);
        return ComputePredictionIntervals(samples, confidenceLevel);
    }

    /// <summary>
    /// Performs autoregressive forecasting for extended horizons.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the DCRNN architecture.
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
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, Evaluate performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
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
    /// Applies instance normalization (identity for DCRNN).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        return input;
    }

    /// <summary>
    /// Gets financial-specific metrics.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the DCRNN architecture is performing.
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
            ["DiffusionSteps"] = NumOps.FromDouble(_diffusionSteps),
            ["TrainingStep"] = NumOps.FromDouble(_trainingStep)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs forward pass through all layers.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, Forward runs the forward pass through the layers. This moves data through the DCRNN architecture to compute outputs.
    /// </para>
    /// </remarks>
    public Tensor<T> Forward(Tensor<T> input)
    {
        int batch = GraphSampleCount(input, _numNodes, _numFeatures);
        if (batch > 1)
        {
            var source = input.IsContiguous ? input : input.Contiguous();
            var samples = new Tensor<T>[batch];
            for (int b = 0; b < batch; b++)
            {
                var row = Engine.TensorNarrow(source, 0, b, 1).Contiguous();
                samples[b] = _encoderDCGRUs.Count > 0
                    ? ForwardPaperArchitecture(row, b)
                    : ForwardLegacySingleSample(row);
            }

            return ShapeGraphBatchOutput(Engine.TensorConcatenate(samples, 0), batch, _numNodes);
        }

        if (_encoderDCGRUs.Count > 0)
            return ForwardPaperArchitecture(input);

        return ForwardLegacySingleSample(input);
    }

    private Tensor<T> ForwardLegacySingleSample(Tensor<T> input)
    {
        // Paper-faithful per-node DCRNN (Li et al. 2018): organize the input as
        // [numNodes, seqLen, numFeatures] with numNodes as the batch dimension, so
        // every GRULayer is a per-node DCGRU and every DenseLayer a per-node MLP, all
        // with SHARED weights (O(hiddenDim^2) params instead of the old
        // numNodes*hiddenDim-wide flattened denses that OOM-crashed the optimizer).
        Tensor<T> current;
        if (input.Rank == 3 && input.Shape[0] == _numNodes)
        {
            current = input;                                       // [numNodes, seqLen, features]
        }
        else if (_numNodes > 0 && input.Length % _numNodes == 0)
        {
            current = Engine.Reshape(input, new[] { _numNodes, input.Length / _numNodes, 1 });
        }
        else
        {
            current = FlattenInput(input);
        }

        // Run embedding / encoder / decoder (all layers but the output projection),
        // keeping the [numNodes, seqLen, hiddenDim] layout; GRUs (returnSequences=true)
        // process each node's sequence with shared weights.
        int lastIndex = Layers.Count - 1;
        for (int i = 0; i < lastIndex; i++)
        {
            current = Layers[i].Forward(current);
        }

        // Last-step readout -> [numNodes, hiddenDim].
        if (current.Rank == 3)
        {
            int seqLen = current.Shape[1];
            int hidden = current.Shape[2];
            current = Engine.TensorNarrow(current, 1, seqLen - 1, 1);
            current = Engine.Reshape(current, new[] { current.Shape[0], hidden });
        }

        // Output projection -> [numNodes, forecastHorizon].
        if (lastIndex >= 0)
        {
            current = Layers[lastIndex].Forward(current);
        }

        // Diffusion convolution (spatial aggregation across nodes).
        if (_forwardDiffusion is not null && _useNativeMode)
        {
            current = ApplyDiffusionConvolution(current);
        }

        return current;
    }

    private Tensor<T> ForwardPaperArchitecture(Tensor<T> input, int? batchIndex = null)
    {
        if (_outputLayer is null
            || _encoderDCGRUs.Count != _numEncoderLayers
            || _decoderDCGRUs.Count != _numDecoderLayers)
        {
            throw new InvalidOperationException(
                "The paper DCRNN path requires complete encoder, decoder, and output layers.");
        }

        var current = NormalizePaperInput(input);
        var encoderStates = new List<Tensor<T>>(_encoderDCGRUs.Count);

        foreach (var encoder in _encoderDCGRUs)
        {
            current = encoder.Forward(current);
            encoderStates.Add(encoder.LastState
                ?? throw new InvalidOperationException("DCGRU encoder did not produce a final state."));
        }

        var decoderStates = new List<Tensor<T>>(_decoderDCGRUs.Count);
        for (int layer = 0; layer < _decoderDCGRUs.Count; layer++)
        {
            // The reference architecture uses equal-depth stacks. Retain the deepest available
            // encoder context for a custom decoder that contains additional layers.
            decoderStates.Add(encoderStates[Math.Min(layer, encoderStates.Count - 1)]);
        }

        var decoderInput = Tensor<T>.CreateDefault([_numNodes, 1], NumOps.Zero);
        var predictions = new List<Tensor<T>>(_forecastHorizon);
        (Tensor<T> Taught, Tensor<T> UsePrediction)? teacher = _teacherForcingTarget is null
            ? null
            : DrawTeacherForcing(_teacherForcingTarget, batchIndex);

        for (int step = 0; step < _forecastHorizon; step++)
        {
            var layerInput = decoderInput;
            for (int layer = 0; layer < _decoderDCGRUs.Count; layer++)
            {
                var state = _decoderDCGRUs[layer].ForwardStep(layerInput, decoderStates[layer]);
                decoderStates[layer] = state;
                layerInput = state;
            }

            var prediction = _outputLayer.Forward(layerInput);
            predictions.Add(prediction);

            decoderInput = teacher is { } forcing
                ? Engine.TensorAdd(
                    Engine.TensorNarrow(forcing.Taught, 1, step, 1),
                    Engine.TensorMultiply(prediction, Engine.TensorNarrow(forcing.UsePrediction, 1, step, 1)))
                : prediction;
        }

        return Engine.TensorConcatenate(predictions.ToArray(), axis: 1);
    }

    /// <summary>
    /// This step's scheduled sampling: for every horizon step either the target or the decoder's own prediction is the next
    /// decoder input. <c>UsePrediction</c> [1, horizon] is 1 where the prediction is used, and <c>Taught</c>
    /// [nodes, horizon] holds the target where it is not and 0 elsewhere.
    /// </summary>
    /// <remarks>
    /// Both are data of the step, not constants of the graph: a compiled step refills them from the current target and
    /// the current sampling ratio before every replay. A branch in the forward kept the first batch's choice and target.
    /// </remarks>
    private (Tensor<T> Taught, Tensor<T> UsePrediction) DrawTeacherForcing(Tensor<T> target, int? batchIndex = null)
    {
        ValidateTeacherForcingTarget(target);
        var usePrediction = CompiledStepRandom<T>.Draw([1, _forecastHorizon], FillUsePrediction);
        var taught = new Tensor<T>([_numNodes, _forecastHorizon]);
        FillTaught(taught);
        CompiledStepRandom<T>.RecordDerived<T>(taught, FillTaught);
        return (taught, usePrediction);

        void FillUsePrediction(Tensor<T> gate)
        {
            double ratio = GetTeacherForcingRatio();
            var values = new T[_forecastHorizon];
            for (int step = 0; step < values.Length; step++)
                values[step] = _random.NextDouble() < ratio ? NumOps.Zero : NumOps.One;
            values.AsSpan().CopyTo(gate.AsWritableSpan());
        }

        void FillTaught(Tensor<T> destination)
        {
            var current = _teacherForcingTarget
                ?? throw new InvalidOperationException("DCRNN scheduled sampling needs the step's target.");
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            using var suspension = AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording();
            var sampleTarget = ExtractSingleSampleTarget(current, batchIndex);
            var useTarget = Engine.ScalarMinusTensor(NumOps.One, usePrediction);
            Engine.TensorMultiply(Engine.TensorNarrow(sampleTarget, 1, 0, _forecastHorizon), useTarget)
                .Contiguous().AsSpan().CopyTo(destination.AsWritableSpan());
        }
    }

    private Tensor<T> ExtractSingleSampleTarget(Tensor<T> target, int? batchIndex)
    {
        if (batchIndex is not int rowIdx)
        {
            if (target.Rank != 3)
                return target;
            if (target.Shape[0] != 1)
                throw new ArgumentException(
                    "A single graph requires exactly one target sample.", nameof(target));
            return Engine.Reshape(target.Contiguous(),
                new[] { _numNodes, target.Shape[2] });
        }

        var source = target.IsContiguous ? target : target.Contiguous();
        if (source.Rank == 3)
            return Engine.Reshape(Engine.TensorNarrow(source, 0, rowIdx, 1), new[] { _numNodes, source.Shape[2] });

        return Engine.TensorNarrow(source, 0, rowIdx, 1);
    }

    private void ValidateTeacherForcingTarget(Tensor<T> target)
    {
        bool singleSample = target.Rank == 2
            && target.Shape[0] == _numNodes
            && target.Shape[1] >= _forecastHorizon;
        bool batchedSingleNode = _numNodes == 1
            && target.Rank == 2
            && target.Shape[0] >= 1
            && target.Shape[1] >= _forecastHorizon;
        bool batchedMultiNode = target.Rank == 3
            && target.Shape[0] >= 1
            && target.Shape[1] == _numNodes
            && target.Shape[2] >= _forecastHorizon;

        if (!singleSample && !batchedSingleNode && !batchedMultiNode)
        {
            throw new ArgumentException(
                $"DCRNN scheduled sampling requires a target of shape [{_numNodes}, >= {_forecastHorizon}] "
                + $"or [batch, {_numNodes}, >= {_forecastHorizon}], "
                + $"but received rank {target.Rank} with shape [{string.Join(", ", target.Shape)}].",
                nameof(target));
        }
    }

    private Tensor<T> NormalizePaperInput(Tensor<T> input)
    {
        if (input.Rank == 3
            && input.Shape[0] == _numNodes
            && input.Shape[2] == _numFeatures)
        {
            return input;
        }

        int valuesPerStep = _numNodes * _numFeatures;
        if (valuesPerStep > 0 && input.Length % valuesPerStep == 0)
        {
            int sequenceLength = input.Length / valuesPerStep;
            return Engine.Reshape(input, [_numNodes, sequenceLength, _numFeatures]);
        }

        throw new ArgumentException(
            $"DCRNN input must contain {_numNodes} nodes with {_numFeatures} features per step.",
            nameof(input));
    }

    /// <summary>
    /// Flattens input tensor for processing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, FlattenInput performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> FlattenInput(Tensor<T> input)
    {
        // For DCRNN, we need to preserve temporal structure for GRU layers
        // Expected input: [batch, sequence, features] or [batch, sequence, nodes, features]
        // First layer (DenseLayer) expects: [batch * sequence, numNodes * numFeatures]
        // GRU layers expect: [batch, sequence, hiddenDim]

        if (input.Rank == 2)
        {
            // Already [sequence, features] - add batch dimension
            return input.Reshape(new[] { 1, input.Shape[0], input.Shape[1] });
        }
        else if (input.Rank == 3)
        {
            // [batch, sequence, features] - flatten for first dense layer
            int batchSize = input.Shape[0];
            int seqLength = input.Shape[1];
            int features = input.Shape[2];

            // Reshape to [batch * seqLength, features] for dense layer
            return input.Reshape(new[] { batchSize * seqLength, features });
        }
        else if (input.Rank == 4)
        {
            // [batch, sequence, nodes, features] - flatten nodes and features
            int batchSize = input.Shape[0];
            int seqLength = input.Shape[1];
            int nodes = input.Shape[2];
            int features = input.Shape[3];

            // Reshape to [batch * seqLength, nodes * features] for dense layer
            return input.Reshape(new[] { batchSize * seqLength, nodes * features });
        }
        else
        {
            // Fallback: flatten to 2D preserving first dimension as batch
            int batchDim = input.Shape[0];
            int restDim = input.Length / batchDim;
            return input.Reshape(new[] { batchDim, restDim });
        }
    }

    /// <summary>
    /// Performs native forward pass through DCRNN.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, ForecastNative produces predictions from input data. This is the main inference step of the DCRNN architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        return Forward(input);
    }

    /// <summary>
    /// Performs ONNX inference.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, ForecastOnnx produces predictions from input data. This is the main inference step of the DCRNN architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastOnnx(Tensor<T> input)
    {
        if (OnnxSession is null)
            throw new InvalidOperationException("ONNX session not initialized");

        var inputMeta = OnnxSession.InputMetadata;
        var inputName = inputMeta.Keys.First();

        float[] inputData = new float[input.Data.Length];
        NumOps.ToFloatSpan(input.Data.Span.Slice(0, input.Data.Length), inputData.AsSpan(0, input.Data.Length));

        var inputTensor = new OnnxTensors.DenseTensor<float>(inputData, input._shape.Select(d => (int)d).ToArray());
        var inputs = new List<NamedOnnxValue> { NamedOnnxValue.CreateFromTensor(inputName, inputTensor) };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputShape = outputTensor.Dimensions.ToArray();
        var output = new Tensor<T>(outputShape);
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), output.Data.Span.Slice(0, (int)outputTensor.Length));

        return output;
    }

    #endregion

    #region Diffusion Convolution

    /// <summary>
    /// Applies diffusion convolution using precomputed diffusion matrices.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Output after diffusion convolution.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Diffusion convolution aggregates information from neighbors
    /// using random walk diffusion. It's computed as:
    /// sum_k (theta_k * P_forward^k * X + theta'_k * P_backward^k * X)
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyDiffusionConvolution(Tensor<T> input)
    {
        if (_forwardPowers.Count == 0 || _backwardPowers.Count == 0)
            return input;

        var result = new Tensor<T>(input._shape);
        int n = _numNodes;
        int featuresPerNode = input.Data.Length / n;

        // Sum contributions from each diffusion step
        for (int k = 0; k < Math.Min(_forwardPowers.Count, _diffusionSteps + 1); k++)
        {
            var forwardResult = ApplyMatrixToTensor(_forwardPowers[k], input, n, featuresPerNode);

            if (_options.FilterType == "dual_random_walk")
            {
                var backwardResult = ApplyMatrixToTensor(_backwardPowers[k], input, n, featuresPerNode);

                // Average forward and backward: combined = 0.5 * (forward + backward)
                var sum = Engine.TensorAdd(forwardResult, backwardResult);
                var combined = Engine.TensorMultiplyScalar(sum, NumOps.FromDouble(0.5));
                result = Engine.TensorAdd(result, combined);
            }
            else
            {
                result = Engine.TensorAdd(result, forwardResult);
            }
        }

        // Normalize
        T scale = NumOps.FromDouble(1.0 / (_diffusionSteps + 1));
        result = Engine.TensorMultiplyScalar(result, scale);

        return result;
    }

    /// <summary>
    /// Applies a matrix to a tensor along the node dimension.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, ApplyMatrixToTensor performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ApplyMatrixToTensor(double[,] matrix, Tensor<T> tensor, int n, int featuresPerNode)
    {
        // Transition-matrix product P X along the node dimension. The previous
        // manual element loop + fresh new Tensor<T> detached the autodiff graph and
        // zeroed gradients; express it as a tape-aware matmul against the constant
        // transition matrix so gradients flow back through the layer stack.
        var p = BuildConstantMatrix(matrix, n);                         // [n, n]
        var xMat = Engine.Reshape(tensor, new[] { n, featuresPerNode });
        var conv = Engine.TensorMatMul(p, xMat);                        // P X
        return Engine.Reshape(conv, tensor._shape);
    }

    /// <summary>
    /// Builds a constant (non-trainable) <see cref="Tensor{T}"/> from an n x n
    /// transition/adjacency matrix so it can participate in tape-aware matmuls.
    /// </summary>
    private Tensor<T> BuildConstantMatrix(double[,] matrix, int n)
    {
        var data = new T[n * n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < n; j++)
                data[i * n + j] = NumOps.FromDouble(matrix[i, j]);
        return new Tensor<T>(new[] { n, n }, new Vector<T>(data));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Multiplies two matrices.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, MatrixMultiply performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private double[,] MatrixMultiply(double[,] a, double[,] b)
    {
        int m = a.GetLength(0);
        int n = b.GetLength(1);
        int k = a.GetLength(1);

        var result = new double[m, n];

        for (int i = 0; i < m; i++)
        {
            for (int j = 0; j < n; j++)
            {
                double sum = 0;
                for (int p = 0; p < k; p++)
                {
                    sum += a[i, p] * b[p, j];
                }
                result[i, j] = sum;
            }
        }

        return result;
    }

    /// <summary>
    /// Generates multiple samples using MC dropout.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, GenerateSamples performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private List<Tensor<T>> GenerateSamples(Tensor<T> input, int numSamples)
    {
        var samples = new List<Tensor<T>>();

        SetTrainingMode(true); // Enable dropout
        for (int i = 0; i < numSamples; i++)
        {
            samples.Add(Predict(input));
        }
        SetTrainingMode(false);

        return samples;
    }

    /// <summary>
    /// Computes quantiles from samples.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, ComputeQuantiles performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ComputeQuantiles(List<Tensor<T>> samples, double[] quantiles)
    {
        if (samples.Count == 0)
            return new Tensor<T>(new[] { quantiles.Length });

        int size = samples[0].Data.Length;
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();

        // One row per sample, sorted down each position; quantile q reads the clamped row (int)(q * (n - 1)).
        var rows = new Tensor<T>[samples.Count];
        for (int s = 0; s < samples.Count; s++)
            rows[s] = Engine.TensorNarrow(Engine.Reshape(samples[s], new[] { samples[s].Length }), 0, 0, size);
        var grid = Engine.TensorStack(rows, 0);

        if (Engine.TensorCountNonzero(Engine.TensorIsNan(grid)) > 0)
        {
            // NaN sorts first under the default double comparer; keep that exact ordering.
            using var gridDoubles = Engine.TensorCast<T, double>(grid);
            var gridSpan = gridDoubles.Data.Span;
            int n = samples.Count;
            var outDoubles = new double[quantiles.Length * size];
            var col = new double[n];

            for (int i = 0; i < size; i++)
            {
                for (int s = 0; s < n; s++)
                    col[s] = gridSpan[s * size + i];
                Array.Sort(col);

                for (int q = 0; q < quantiles.Length; q++)
                {
                    int idx = (int)(quantiles[q] * (n - 1));
                    idx = Math.Max(0, Math.Min(n - 1, idx));
                    outDoubles[q * size + i] = col[idx];
                }
            }

            return quantiles.Length == 0 || size == 0
                ? new Tensor<T>(new[] { quantiles.Length, size })
                : Engine.TensorCast<double, T>(new Tensor<double>(outDoubles, new[] { quantiles.Length, size }));
        }

        var sorted = Engine.TensorSort(grid, 0, false).Values;
        var picks = new int[quantiles.Length];
        for (int q = 0; q < quantiles.Length; q++)
            picks[q] = Math.Max(0, Math.Min(samples.Count - 1, (int)(quantiles[q] * (samples.Count - 1))));

        return Engine.TensorIndexSelect(sorted, new Tensor<int>(new[] { picks.Length }, new Vector<int>(picks)), 0);
    }

    /// <summary>
    /// Computes prediction intervals from samples.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, private performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ComputePredictionIntervals(
        List<Tensor<T>> samples, double confidenceLevel)
    {
        if (samples.Count == 0)
        {
            var empty = new Tensor<T>(new[] { 1 });
            return (empty, empty, empty);
        }

        double alpha = 1 - confidenceLevel;
        var quantiles = new[] { alpha / 2, 0.5, 1 - alpha / 2 };
        var quantileTensor = ComputeQuantiles(samples, quantiles);

        int size = samples[0].Data.Length;

        // Rows 0, 1 and 2 of the [quantiles, size] block are the lower, forecast and upper bounds.
        var flat = Engine.Reshape(quantileTensor, new[] { quantileTensor.Length });
        var forecast = Engine.TensorNarrow(flat, 0, size, size).Contiguous();
        var lower = Engine.TensorNarrow(flat, 0, 0, size).Contiguous();
        var upper = Engine.TensorNarrow(flat, 0, 2 * size, size).Contiguous();

        return (forecast, lower, upper);
    }

    /// <summary>
    /// Shifts input window to include new prediction.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, ShiftInputWindow performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ShiftInputWindow(Tensor<T> input, Tensor<T> newData)
        => ShiftFlatWindow(input, newData, Math.Max(1, _numNodes * _numFeatures), preserveInputShape: true);

    /// <summary>
    /// Concatenates multiple prediction tensors.
    /// </summary>
    protected Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions)
        => predictions.Count == 0 ? new Tensor<T>(new[] { 1 }) : ConcatenateFlatPredictions(predictions);

    /// <summary>
    /// Gets the teacher forcing ratio based on scheduled sampling.
    /// </summary>
    /// <returns>Probability of using ground truth during decoding.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Scheduled sampling gradually reduces teacher forcing
    /// as training progresses using inverse sigmoid decay.
    /// </para>
    /// </remarks>
    private double GetTeacherForcingRatio()
    {
        if (!_options.UseScheduledSampling)
            return 1.0;

        double k = _options.ScheduledSamplingDecaySteps;
        double ratio = k / (k + Math.Exp(_trainingStep / k));

        return Math.Max(_options.MinTeacherForcingRatio, ratio);
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the DCRNN model.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the DCRNN model, Dispose performs a supporting step in the workflow. It keeps the DCRNN architecture pipeline consistent.
    /// </para>
    /// </remarks>
    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            OnnxSession?.Dispose();
            _encoderDCGRUs.Clear();
            _decoderDCGRUs.Clear();
            _forwardPowers.Clear();
            _backwardPowers.Clear();
        }
        base.Dispose(disposing);
    }

    #endregion
}



