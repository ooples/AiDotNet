using System.IO;
using AiDotNet.ActivationFunctions;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Finance.Interfaces;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LearningRateSchedulers;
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
namespace AiDotNet.Finance.Forecasting.Neural;

/// <summary>
/// N-BEATS (Neural Basis Expansion Analysis for Time Series) model for financial forecasting.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (typically float or double).</typeparam>
/// <remarks>
/// <para>
/// N-BEATS is a deep neural architecture that uses basis expansion to decompose time series
/// into interpretable components. It achieves state-of-the-art performance while providing
/// the ability to decompose forecasts into trend and seasonality components.
/// </para>
/// <para>
/// <b>For Beginners:</b> N-BEATS works by stacking multiple "blocks" that each try to explain
/// part of the time series. Each block:
/// - Looks at the input
/// - Produces a "backcast" (its explanation of the past)
/// - Produces a "forecast" (its prediction for the future)
/// - Passes the "residual" (what it couldn't explain) to the next block
///
/// This hierarchical approach allows N-BEATS to decompose complex patterns into simpler components,
/// similar to how you might break down a sound wave into different frequency components.
///
/// Key benefits:
/// - <b>Interpretable:</b> Can separate trend from seasonality
/// - <b>No feature engineering:</b> Works directly on raw time series
/// - <b>State-of-the-art accuracy:</b> Competitive with or better than traditional methods
/// </para>
/// <para>
/// <b>Reference:</b> Oreshkin et al., "N-BEATS: Neural basis expansion analysis for
/// interpretable time series forecasting", ICLR 2020. https://arxiv.org/abs/1905.10437
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 60, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new NBEATSFinance&lt;double&gt;(architecture);
/// var onnxModel = new NBEATSFinance&lt;double&gt;(architecture, "nbeats.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("N-BEATS: Neural Basis Expansion Analysis for Interpretable Time Series Forecasting", "https://arxiv.org/abs/1905.10437", Year = 2020, Authors = "Boris N. Oreshkin, Dmitri Carpov, Nicolas Chapados, Yoshua Bengio")]
[PaperOptimizer(OptimizerKind.Adam, LearningRate = 0.001, ReferenceBatchSize = 1024, MaxGradientNorm = 1.0,
                Schedule = LearningRateSchedulerType.MultiStep, MilestoneFractions = [1.0 / 3.0, 2.0 / 3.0], DecayRate = 0.5,
                Source = "Oreshkin et al. 2020, Sec. 5: Adam with default settings and an initial learning rate of 0.001, training batches of fixed size 1024. ServiceNow/N-BEATS experiments/trainer.py: clip_grad_norm_(1.0) and the rate halved after every third of the iterations.")]
public partial class NBEATSFinance<T> : ForecastingModelBase<T>
{
    #region Execution Mode

    /// <summary>
    /// Indicates whether this network uses native layers (true) or ONNX model (false).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Native mode allows training and full control,
    /// while ONNX mode uses pre-trained models for fast inference.
    /// </para>
    /// </remarks>
    private bool _useNativeMode;

    #endregion


    #region Native Mode Fields

    /// <summary>
    /// Groups of layers representing each N-BEATS block.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Each block contains multiple fully connected layers
    /// followed by backcast and forecast output layers.
    /// </para>
    /// </remarks>
    private readonly List<List<ILayer<T>>> _blocks = [];

    /// <summary>
    /// Cached per-block hidden layer outputs from Forward pass for proper gradient routing.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> To properly backpropagate gradients through the N-BEATS
    /// architecture, we need to remember the intermediate values computed during Forward.
    /// This list stores the hidden layer output for each block before it branches to
    /// backcast and forecast heads.
    /// </para>
    /// </remarks>
    [Scratch]
    private List<Tensor<T>> _cachedBlockHiddenOutputs = [];

    /// <summary>
    /// Final output projection layer.
    /// </summary>
    private ILayer<T>? _outputProjection;

    /// <summary>
    /// The fixed basis of each block's backcast and forecast thetas ([thetaSize, lookback] and [thetaSize, horizon]),
    /// or null for a generic block whose heads output the backcast and forecast directly.
    /// </summary>
    /// <remarks>
    /// N-BEATS-I (Oreshkin et al. 2020, Sec. 3.3; ElementAI's TrendBasis and SeasonalityBasis): a trend block's thetas
    /// are the coefficients of a polynomial of degree PolynomialDegree in time, a seasonality block's the coefficients
    /// of a Fourier series, so each stack's output is a trend or a seasonal component.
    /// </remarks>
    [Scratch]
    private readonly List<(Tensor<T> Backcast, Tensor<T> Forecast)?> _blockBases = [];

    /// <summary>The harmonics of the seasonality basis (<see cref="NBEATSModelOptions{T}.Harmonics"/>; the reference M4 configuration uses 1).</summary>
    private int _harmonics = 1;

    // ServiceNow/N-BEATS models/nbeats.py, NBeats.forward: "forecast = x[:, -1:]". The blocks forecast the change from
    // the last observed value. A file from before this was built in restores as false and keeps its answers.
    private bool _startsAtLastValue = true;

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
    private readonly NBEATSModelOptions<T> _options;

    /// <summary>
    /// The lookback window size.
    /// </summary>
    private int _lookbackWindow;

    /// <summary>
    /// The forecast horizon.
    /// </summary>
    private int _forecastHorizon;

    /// <summary>
    /// Number of stacks.
    /// </summary>
    private int _numStacks;

    /// <summary>
    /// Number of blocks per stack.
    /// </summary>
    private int _numBlocksPerStack;

    /// <summary>
    /// Size of hidden layers.
    /// </summary>
    private int _hiddenSize;

    /// <summary>
    /// Number of hidden layers per block.
    /// </summary>
    private int _numHiddenLayers;

    /// <summary>
    /// Polynomial degree for trend basis.
    /// </summary>
    private int _polynomialDegree;

    /// <summary>
    /// Whether to use interpretable basis functions.
    /// </summary>
    private bool _useInterpretableBasis;

    /// <summary>
    /// Whether to share weights within stacks.
    /// </summary>
    private bool _shareWeightsInStack;

    #endregion

    #region IForecastingModel Properties

    /// <inheritdoc/>
    public override int SequenceLength => _lookbackWindow;

    /// <inheritdoc/>
    public override int PredictionHorizon => _forecastHorizon;

    /// <inheritdoc/>
    public override int NumFeatures => 1; // N-BEATS works on univariate series

    /// <inheritdoc/>
    public override int PatchSize => 1; // N-BEATS doesn't use patching

    /// <summary>
    /// N-BEATS reads one univariate window per row: [batch, lookback] (its native layout) or [batch, lookback, 1].
    /// </summary>
    /// <remarks>
    /// The base contract publishes [batch, SequenceLength, NumFeatures] at exactly rank 3, which refused the [batch,
    /// lookback] window the forward pass is built around (Oreshkin et al. 2020 feed the lookback as a flat vector).
    /// The axis rules are [batch, lookback, 1]: a rank-2 input is checked on its first two axes only, so [batch,
    /// lookback] is accepted, while a rank-3 input must carry one feature. A conformed shape is [batch, lookback, 1].
    /// The rules keep three axes, so the base class still checks the architecture against the lookback and the
    /// single feature (an InputSize of 1 or of the lookback).
    /// </remarks>
    public override ModelInputShapeConstraint GetInputShapeConstraint()
        => _lookbackWindow < 1
            ? base.GetInputShapeConstraint()
            : new ModelInputShapeConstraint(MinimumRank: 2, MinimumElementCount: 0, MaximumRank: 3,
                ExactAxisSizes: new[] { 0, _lookbackWindow, 1 });

    /// <inheritdoc/>
    public override int Stride => 1;

    /// <inheritdoc/>
    public override bool IsChannelIndependent => true; // N-BEATS processes each channel independently

    /// <inheritdoc/>
    public override bool UseNativeMode => _useNativeMode;

    #endregion

    #region Constructors

    /// <summary>
    /// Creates an N-BEATS network using pretrained ONNX model.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to the ONNX model file.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a pretrained ONNX model.
    /// ONNX models are pre-trained and ready to use for predictions immediately.
    /// </para>
    /// </remarks>
    public NBEATSFinance(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        NBEATSModelOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), options?.GradientClipNorm ?? 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentException("ONNX model path cannot be null or empty.", nameof(onnxModelPath));
        if (!File.Exists(onnxModelPath))
            throw new FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        options ??= new NBEATSModelOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = false;
        OnnxSession = new InferenceSession(onnxModelPath);
        OnnxModelPath = onnxModelPath;

        _optimizer = optimizer ?? CreateDefaultOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numStacks = options.NumStacks;
        _numBlocksPerStack = options.NumBlocksPerStack;
        _hiddenSize = options.HiddenLayerSize;
        _numHiddenLayers = options.NumHiddenLayers;
        _polynomialDegree = options.PolynomialDegree;
        _harmonics = options.Harmonics;
        _useInterpretableBasis = options.UseInterpretableBasis;
        _shareWeightsInStack = options.ShareWeightsInStack;
    }

    /// <summary>
    /// Creates an N-BEATS network in native mode for training from scratch.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">Configuration options for the model.</param>
    /// <param name="optimizer">Optional optimizer.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor to train a new N-BEATS model from scratch.
    /// N-BEATS excels at:
    /// - Univariate time series forecasting
    /// - Decomposing series into trend and seasonality
    /// - Achieving high accuracy without feature engineering
    /// </para>
    /// </remarks>
    public NBEATSFinance(
        NeuralNetworkArchitecture<T> architecture,
        NBEATSModelOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), options?.GradientClipNorm ?? 1.0)
    {
        options ??= new NBEATSModelOptions<T>();
        _options = options;
        Options = _options;
        ValidateOptions(options);

        _useNativeMode = true;
        OnnxSession = null;
        OnnxModelPath = null;

        _optimizer = optimizer ?? CreateDefaultOptimizer();
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();

        _lookbackWindow = options.LookbackWindow;
        _forecastHorizon = options.ForecastHorizon;
        _numStacks = options.NumStacks;
        _numBlocksPerStack = options.NumBlocksPerStack;
        _hiddenSize = options.HiddenLayerSize;
        _numHiddenLayers = options.NumHiddenLayers;
        _polynomialDegree = options.PolynomialDegree;
        _harmonics = options.Harmonics;
        _useInterpretableBasis = options.UseInterpretableBasis;
        _shareWeightsInStack = options.ShareWeightsInStack;

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes the neural network layers for N-BEATS.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> N-BEATS has a hierarchical structure:
    /// </para>
    /// <para>
    /// <list type="number">
    /// <item><b>Stacks:</b> Groups of blocks, each focusing on different patterns</item>
    /// <item><b>Blocks:</b> Each produces backcast (past) and forecast (future)</item>
    /// <item><b>Residual connections:</b> Pass unexplained signal to next block</item>
    /// </list>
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
            Layers.AddRange(_useInterpretableBasis
                ? CreateInterpretableLayers()
                : CreateGenericLayers());

            ExtractLayerReferences();
            InitializeLikeReference();
        }
    }

    /// <summary>
    /// Initializes every default layer as the reference N-BEATS does (ElementAI's models/nbeats.py, PyTorch's
    /// <c>nn.Linear</c> default): weights and biases uniform in ±1/√fan_in.
    /// </summary>
    /// <remarks>
    /// The layers' own default (He for the ReLU stack, Xavier for the heads) makes every block's backcast about 1.3
    /// times the residual it explains, so the residual and the summed forecast grow geometrically through the stacks:
    /// at the paper's 30 blocks of 4 x 512 the untrained forecast of a unit-scale series is in the hundreds (a first
    /// MSE of ~1e5) and Adam diverged from there. The reference scale shrinks each block's output instead.
    /// </remarks>
    private void InitializeLikeReference()
    {
        var random = RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        void Uniform(ILayer<T> layer, int inputs, int outputs)
        {
            if (layer is not DenseLayer<T> dense) return;
            double bound = 1.0 / Math.Sqrt(inputs);
            var weight = new double[outputs * inputs];
            var bias = new double[outputs];
            for (int i = 0; i < weight.Length; i++) weight[i] = (2 * random.NextDouble() - 1) * bound;
            for (int i = 0; i < bias.Length; i++) bias[i] = (2 * random.NextDouble() - 1) * bound;
            AiDotNet.TextToSpeech.CodecBased.TorchParameters.Linear(Engine, dense, inputs, outputs, weight, bias);
        }

        // A block is its hidden stack (the first layer reads the lookback window), then the backcast and forecast heads.
        for (int blockIndex = 0; blockIndex < _blocks.Count; blockIndex++)
        {
            var block = _blocks[blockIndex];
            int hidden = block.Count - 2;
            for (int i = 0; i < block.Count; i++)
            {
                int inputs = i == 0 ? _lookbackWindow : _hiddenSize;
                int outputs = i < hidden ? _hiddenSize : HeadSize(blockIndex, backcast: i == hidden);
                Uniform(block[i], inputs, outputs);
            }
        }
        if (_outputProjection is not null) Uniform(_outputProjection, _forecastHorizon, _forecastHorizon);
    }

    /// <summary>
    /// Extracts references to specific layers from the layer collection.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This organizes the layers into logical blocks for easier
    /// access during the forward pass.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        int idx = 0;
        int layersPerBlock = _numHiddenLayers + 2; // hidden layers + backcast + forecast
        // The interpretable layout ends with the last seasonality block: its forecast is the sum of the stacks'
        // components, with no output projection mixing them (Oreshkin et al. 2020, Sec. 3.3).
        bool interpretable = UsesInterpretableLayout;

        // A shared stack holds the layers of one block, which every block of the stack runs (interpretable() in
        // experiments/model.py repeats the same block object). Files from before the option was honoured hold all blocks.
        int blocksHeld = _numStacks * _numBlocksPerStack;
        bool shared = _shareWeightsInStack && Layers.Count < blocksHeld * layersPerBlock;
        if (shared) blocksHeld = _numStacks;

        // The generic network of the paper sums the block forecasts too. Custom layers, and generic networks saved by
        // earlier releases, end with one more layer that projects the sum.
        bool projects = !interpretable && Layers.Count != blocksHeld * layersPerBlock;
        int blockLayerEnd = projects ? Layers.Count - 1 : Layers.Count;

        _blocks.Clear();
        _blockBases.Clear();
        _outputProjection = null;

        for (int stack = 0; stack < _numStacks; stack++)
        {
            for (int block = 0; block < _numBlocksPerStack; block++)
            {
                if (shared && block > 0)
                {
                    _blocks.Add(_blocks[_blocks.Count - 1]);
                    _blockBases.Add(_blockBases[_blockBases.Count - 1]);
                    continue;
                }

                var blockLayers = new List<ILayer<T>>();
                for (int i = 0; i < layersPerBlock && idx < blockLayerEnd; i++)
                {
                    blockLayers.Add(Layers[idx++]);
                }
                _blocks.Add(blockLayers);
                _blockBases.Add(interpretable ? BlockBasis(stack) : null);
            }
        }

        // Final output projection
        if (projects && idx < Layers.Count)
            _outputProjection = Layers[idx];
    }

    /// <summary>
    /// Expands a block's theta heads through its fixed basis (theta [batch, p] times basis [p, steps]); a generic block's
    /// heads are already the backcast and forecast.
    /// </summary>
    private (Tensor<T>? Backcast, Tensor<T>? Forecast) ExpandBasis(int blockIndex, Tensor<T>? backcastTheta, Tensor<T>? forecastTheta)
    {
        if (blockIndex < 0 || blockIndex >= _blockBases.Count || _blockBases[blockIndex] is not { } basis)
            return (backcastTheta, forecastTheta);

        Tensor<T>? Expand(Tensor<T>? theta, Tensor<T> fixedBasis)
        {
            if (theta is null) return null;
            int p = fixedBasis.Shape[0];
            var rows = Engine.Reshape(theta, new[] { theta.Length / p, p });
            return Engine.TensorMatMul(rows, fixedBasis);
        }

        return (Expand(backcastTheta, basis.Backcast), Expand(forecastTheta, basis.Forecast));
    }

    /// <summary>
    /// Whether the layers are the default interpretable layout (built from the options, not supplied by the caller).
    /// </summary>
    private bool UsesInterpretableLayout
        => _useInterpretableBasis && _useNativeMode && (Architecture.Layers is null || Architecture.Layers.Count == 0);

    /// <summary>
    /// Whether stack <paramref name="stack"/> is a trend stack. The first ceil(NumStacks / 2) stacks are trend stacks and
    /// the rest seasonality stacks, so two stacks are the paper's trend stack followed by its seasonality stack.
    /// </summary>
    private bool IsTrendStack(int stack) => stack < (_numStacks + 1) / 2;

    /// <summary>The seasonality basis frequencies: 0, then arange(h, h / 2 * horizon) / h (the reference SeasonalityBasis).</summary>
    private double[] SeasonalityFrequencies()
    {
        double h = _harmonics;
        double stop = h / 2.0 * _forecastHorizon;
        var frequencies = new List<double> { 0.0 };
        for (double value = h; value < stop; value += 1.0)
            frequencies.Add(value / h);
        return frequencies.ToArray();
    }

    /// <summary>The theta size of a stack's heads: degree + 1 for trend, twice the frequency count (cos and sin) for seasonality.</summary>
    private int ThetaSize(int stack)
        => IsTrendStack(stack) ? _polynomialDegree + 1 : 2 * SeasonalityFrequencies().Length;

    /// <summary>The output size of a block's backcast or forecast head.</summary>
    private int HeadSize(int blockIndex, bool backcast)
    {
        if (blockIndex < _blockBases.Count && _blockBases[blockIndex] is { } basis)
            return backcast ? basis.Backcast.Shape[0] : basis.Forecast.Shape[0];
        return backcast ? _lookbackWindow : _forecastHorizon;
    }

    // GenericBasis in models/nbeats.py: the heads give the backcast and the forecast themselves, and the network adds the
    // block forecasts up with no further layer.
    private IEnumerable<ILayer<T>> CreateGenericLayers()
    {
        int blocks = _numStacks * (_shareWeightsInStack ? 1 : _numBlocksPerStack);
        for (int block = 0; block < blocks; block++)
        {
            for (int layer = 0; layer < _numHiddenLayers; layer++)
                yield return new DenseLayer<T>(outputSize: _hiddenSize, activationFunction: new ReLUActivation<T>());
            yield return new DenseLayer<T>(outputSize: _lookbackWindow, activationFunction: null);
            yield return new DenseLayer<T>(outputSize: _forecastHorizon, activationFunction: null);
        }
    }

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("NBEATSFinance._startsAtLastValue", () => _startsAtLastValue = false);
        // The blocks and their bases follow from the restored settings and layers.
        state.DeclareAfterParameterRestore("NBEATSFinance.$blocks", ExtractLayerReferences);
    }

    // The forecast every block adds to: the last observed value at every step, or null for a file from before.
    private Tensor<T>? StartingForecast(Tensor<T> window)
        => _startsAtLastValue
            ? Engine.TensorTile(Engine.TensorNarrow(window, 1, _lookbackWindow - 1, 1), new[] { 1, _forecastHorizon })
            : null;

    /// <summary>
    /// The default interpretable layers: each block is its ReLU stack and two linear theta heads; there is no output
    /// projection.
    /// </summary>
    private IEnumerable<ILayer<T>> CreateInterpretableLayers()
    {
        for (int stack = 0; stack < _numStacks; stack++)
        {
            int thetaSize = ThetaSize(stack);
            for (int block = 0; block < (_shareWeightsInStack ? 1 : _numBlocksPerStack); block++)
            {
                for (int layer = 0; layer < _numHiddenLayers; layer++)
                {
                    yield return new DenseLayer<T>(
                        outputSize: _hiddenSize,
                        activationFunction: new ReLUActivation<T>());
                }

                // Backcast theta, then forecast theta.
                yield return new DenseLayer<T>(
                    outputSize: thetaSize,
                    activationFunction: null);
                yield return new DenseLayer<T>(
                    outputSize: thetaSize,
                    activationFunction: null);
            }
        }
    }

    /// <summary>
    /// The fixed backcast and forecast bases of stack <paramref name="stack"/>, as the reference builds them for its
    /// time-reversed input. The input here is in time order, so backcast column t is the reference's column
    /// L - 1 - t, the most recent step: the backcast and forecast bases meet at the forecast origin.
    /// </summary>
    /// <remarks>
    /// Trend (TrendBasis): row i is (j / L)^i over the backcast and (t / H)^i over the forecast, i = 0 .. degree.
    /// Seasonality (SeasonalityBasis): rows cos(2 pi f t / H) for every frequency f, then sin(2 pi f t / H); the
    /// backcast uses -2 pi f j / H.
    /// </remarks>
    private (Tensor<T> Backcast, Tensor<T> Forecast) BlockBasis(int stack)
    {
        int lookback = _lookbackWindow, horizon = _forecastHorizon;
        double[] backcast, forecast;
        int rows;
        if (IsTrendStack(stack))
        {
            rows = _polynomialDegree + 1;
            backcast = new double[rows * lookback];
            forecast = new double[rows * horizon];
            for (int i = 0; i < rows; i++)
            {
                for (int t = 0; t < lookback; t++)
                    backcast[i * lookback + t] = Math.Pow((double)(lookback - 1 - t) / lookback, i);
                for (int t = 0; t < horizon; t++)
                    forecast[i * horizon + t] = Math.Pow((double)t / horizon, i);
            }
        }
        else
        {
            var frequencies = SeasonalityFrequencies();
            int count = frequencies.Length;
            rows = 2 * count;
            backcast = new double[rows * lookback];
            forecast = new double[rows * horizon];
            for (int k = 0; k < count; k++)
            {
                for (int t = 0; t < lookback; t++)
                {
                    double angle = -2.0 * Math.PI * (lookback - 1 - t) / horizon * frequencies[k];
                    backcast[k * lookback + t] = Math.Cos(angle);
                    backcast[(count + k) * lookback + t] = Math.Sin(angle);
                }

                for (int t = 0; t < horizon; t++)
                {
                    double angle = 2.0 * Math.PI * t / horizon * frequencies[k];
                    forecast[k * horizon + t] = Math.Cos(angle);
                    forecast[(count + k) * horizon + t] = Math.Sin(angle);
                }
            }
        }

        return (
            new Tensor<double>(new[] { rows, lookback }, new Vector<double>(backcast)).Cast<T>(),
            new Tensor<double>(new[] { rows, horizon }, new Vector<double>(forecast)).Cast<T>());
    }

    /// <summary>
    /// Validates that custom layers meet N-BEATS architectural requirements.
    /// </summary>
    /// <param name="layers">The list of custom layers to validate.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> N-BEATS requires at least one block with hidden layers
    /// and backcast/forecast outputs.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);
        if (layers.Count < 3)
        {
            throw new ArgumentException(
                "N-BEATS requires at least 3 layers: hidden, backcast, and forecast.",
                nameof(layers));
        }
    }

    /// <summary>
    /// Validates the N-BEATS options.
    /// </summary>
    /// <param name="options">The options to validate.</param>
    /// <exception cref="ArgumentException">Thrown when options are invalid.</exception>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This ensures all configuration values are reasonable
    /// before attempting to build the model.
    /// </para>
    /// </remarks>
    private static void ValidateOptions(NBEATSModelOptions<T> options)
    {
        var errors = new List<string>();

        if (options.LookbackWindow < 1)
            errors.Add("LookbackWindow must be at least 1.");
        if (options.ForecastHorizon < 1)
            errors.Add("ForecastHorizon must be at least 1.");
        if (options.NumStacks < 1)
            errors.Add("NumStacks must be at least 1.");
        if (options.NumBlocksPerStack < 1)
            errors.Add("NumBlocksPerStack must be at least 1.");
        if (options.HiddenLayerSize < 1)
            errors.Add("HiddenLayerSize must be at least 1.");
        if (options.Epochs < 1)
            errors.Add("Epochs must be at least 1.");
        if (options.BatchSize < 1)
            errors.Add("BatchSize must be at least 1.");
        if (options.NumHiddenLayers < 1)
            errors.Add("NumHiddenLayers must be at least 1.");
        if (options.UseInterpretableBasis && options.PolynomialDegree < 0)
            errors.Add("PolynomialDegree must be at least 0 when UseInterpretableBasis is true.");
        if (options.UseInterpretableBasis && options.Harmonics < 1)
            errors.Add("Harmonics must be at least 1 when UseInterpretableBasis is true.");

        if (errors.Count > 0)
            throw new ArgumentException($"Invalid options: {string.Join(", ", errors)}");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <inheritdoc/>
    public override bool SupportsTraining => _useNativeMode;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, Predict produces predictions from input data. This is the main inference step of the NBEATSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        return _useNativeMode ? InInferenceMode(() => ForecastNative(input)) : ForecastOnnx(input);
    }

    /// <summary>
    /// Training-mode forward that keeps the residual subtraction and forecast
    /// accumulation connected to the autodiff tape. The inference path uses
    /// span-based helpers for those operations, which intentionally avoid tape
    /// allocation but cannot be used while training.
    /// </summary>
    protected override Tensor<T> ForwardNativeForTraining(Tensor<T> input)
    {
        if (input.Rank < 1)
            throw new ArgumentException("Input tensor cannot be empty.", nameof(input));

        var normalizedInput = input;
        if (input.Rank == 1)
        {
            normalizedInput = Engine.Reshape(input, new[] { 1, input.Shape[0] });
        }
        else if (input.Rank == 3 && input.Shape[2] == 1)
        {
            normalizedInput = Engine.Reshape(input, new[] { input.Shape[0], input.Shape[1] });
        }
        else if (input.Rank == 3)
        {
            throw new ArgumentException(
                $"Expected univariate input with feature dimension 1, but got {input.Shape[2]}.",
                nameof(input));
        }
        else if (input.Rank > 3)
        {
            if (input.Shape[0] == 0)
                throw new ArgumentException("Input tensor cannot have zero batch size.", nameof(input));

            normalizedInput = Engine.Reshape(
                input,
                new[] { input.Shape[0], input.Length / input.Shape[0] });
        }

        if (normalizedInput.Length == 0 || normalizedInput.Shape[0] == 0)
            throw new ArgumentException("Input tensor cannot be empty.", nameof(input));
        if (normalizedInput.Shape[1] != _lookbackWindow)
            throw new ArgumentException(
                $"Expected lookback window of {_lookbackWindow}, but got {normalizedInput.Shape[1]}.",
                nameof(input));

        _cachedBlockHiddenOutputs.Clear();
        var residual = normalizedInput;
        Tensor<T>? totalForecast = StartingForecast(normalizedInput);

        int blockIndex = -1;
        foreach (var blockLayers in _blocks)
        {
            blockIndex++;
            if (blockLayers.Count == 0)
            {
                _cachedBlockHiddenOutputs.Add(new Tensor<T>(new[] { 1 }));
                continue;
            }

            var current = residual;
            int numHidden = blockLayers.Count - 2;
            for (int i = 0; i < numHidden && i < blockLayers.Count; i++)
                current = blockLayers[i].Forward(current);

            _cachedBlockHiddenOutputs.Add(current);
            Tensor<T>? backcast = numHidden < blockLayers.Count
                ? blockLayers[numHidden].Forward(current)
                : null;
            Tensor<T>? forecast = numHidden + 1 < blockLayers.Count
                ? blockLayers[numHidden + 1].Forward(current)
                : null;

            (backcast, forecast) = ExpandBasis(blockIndex, backcast, forecast);

            if (backcast is not null)
            {
                if (!residual._shape.SequenceEqual(backcast._shape) && residual.Length == backcast.Length)
                    backcast = Engine.Reshape(backcast, residual._shape);
                residual = Engine.TensorSubtract(residual, backcast);
            }

            if (forecast is not null)
            {
                if (totalForecast is null)
                {
                    totalForecast = forecast;
                }
                else
                {
                    if (!totalForecast._shape.SequenceEqual(forecast._shape) && totalForecast.Length == forecast.Length)
                        forecast = Engine.Reshape(forecast, totalForecast._shape);
                    totalForecast = Engine.TensorAdd(totalForecast, forecast);
                }
            }
        }

        totalForecast ??= new Tensor<T>(new[] { normalizedInput.Shape[0], _forecastHorizon });
        if (_outputProjection is not null)
            totalForecast = _outputProjection.Forward(totalForecast);
        return totalForecast;
    }

    // UpdateParameters folded one enumeration the base already folds. Removed under AIDN082.
    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, GetModelMetadata performs a supporting step in the workflow. It keeps the NBEATSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "N-BEATS" },
                { "LookbackWindow", _lookbackWindow },
                { "ForecastHorizon", _forecastHorizon },
                { "NumStacks", _numStacks },
                { "NumBlocksPerStack", _numBlocksPerStack },
                { "HiddenSize", _hiddenSize },
                { "UseInterpretableBasis", _useInterpretableBasis },
                { "UseNativeMode", _useNativeMode },
                { "ParameterCount", GetParameterCount() }
            },
            ModelDataProvider = () => _useNativeMode ? this.Serialize() : Array.Empty<byte>()
        };
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> CreateDefaultOptimizer()
    {
        var optimizer = CreateRecipeOptimizer(_options.LearningRate);
        if (optimizer.GetOptions() is AdamOptimizerOptions<T, Tensor<T>, Tensor<T>> adam)
        {
            adam.MaxIterations = _options.Epochs;
            adam.BatchSize = _options.BatchSize;
            adam.Beta1 = _options.OptimizerBeta1;
            adam.Beta2 = _options.OptimizerBeta2;
            adam.Epsilon = _options.OptimizerEpsilon;
            adam.EnableGradientClipping = _options.GradientClipNorm > 0.0;
            if (_options.GradientClipNorm > 0.0) adam.MaxGradientNorm = _options.GradientClipNorm;
        }

        return optimizer;
    }

    /// <summary>
    /// Writes N-BEATS-specific configuration during serialization.
    /// </summary>
    /// <param name="writer">Binary writer for output.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This saves N-BEATS settings to a file so the model
    /// can be loaded later with the same configuration.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Reads N-BEATS-specific configuration during deserialization.
    /// </summary>
    /// <param name="reader">Binary reader for input.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This reads back N-BEATS settings when loading a saved model.
    /// </para>
    /// </remarks>


    #endregion

    #region IForecastingModel Implementation

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, Forecast produces predictions from input data. This is the main inference step of the NBEATSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        return _useNativeMode ? ForecastNative(historicalData) : ForecastOnnx(historicalData);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the NBEATSFinance architecture.
    /// </para>
    /// </remarks>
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
            {
                currentInput = ShiftInputWithPredictions(currentInput, prediction, stepsUsed);
            }
        }

        return ConcatenatePredictions(predictions, steps);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, Evaluate performs a supporting step in the workflow. It keeps the NBEATSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> Evaluate(Tensor<T> predictions, Tensor<T> actuals)
    {
        var metrics = new Dictionary<string, T>();

        var (mse, mae, count) = MeanSquaredAndAbsoluteError(predictions, actuals);
        T smape = NumOps.Zero;
        if (count > 0)
        {
            // sMAPE terms |p - a| / (|p| + |a|), counted only where the denominator is positive.
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var p = FlattenPrefix(predictions, count);
            var a = FlattenPrefix(actuals, count);
            var absSum = Engine.TensorAdd(Engine.TensorAbs(p), Engine.TensorAbs(a));
            var positive = Engine.TensorGreaterThan(absSum, NumOps.Zero);
            var safeSum = Engine.TensorWhere(positive, absSum, Engine.TensorFullLike(absSum, NumOps.One));
            var terms = Engine.TensorDivide(Engine.TensorAbs(Engine.TensorSubtract(p, a)), safeSum);
            smape = Engine.TensorSum(Engine.TensorWhere(positive, terms, Engine.TensorZerosLike(terms)));
        }

        if (count > 0)
        {
            smape = NumOps.Multiply(NumOps.Divide(smape, NumOps.FromDouble(count)), NumOps.FromDouble(200)); // Convert to percentage
        }

        metrics["MSE"] = mse;
        metrics["MAE"] = mae;
        metrics["RMSE"] = NumOps.Sqrt(mse);
        metrics["sMAPE"] = smape;

        return metrics;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the NBEATSFinance architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override Tensor<T> ApplyInstanceNormalization(Tensor<T> input)
    {
        // N-BEATS typically doesn't use instance normalization
        return input;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the NBEATSFinance architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;
        return new Dictionary<string, T>
        {
            ["LookbackWindow"] = NumOps.FromDouble(_lookbackWindow),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumStacks"] = NumOps.FromDouble(_numStacks),
            ["NumBlocksPerStack"] = NumOps.FromDouble(_numBlocksPerStack),
            ["HiddenSize"] = NumOps.FromDouble(_hiddenSize),
            ["LastLoss"] = lastLoss
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through the N-BEATS network.
    /// </summary>
    /// <param name="input">Input tensor. Supports multiple ranks:
    /// - 1D: [lookback_window] - treated as batch size 1
    /// - 2D: [batch, lookback_window] - standard format
    /// - 3D: [batch, lookback_window, 1] - univariate time series (last dim squeezed)
    /// </param>
    /// <returns>Output tensor of shape [batch, forecast_horizon].</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The N-BEATS forward pass is unique:
    /// 1. Each block processes the residual from the previous block
    /// 2. Each block outputs a backcast (explanation of past) and forecast (prediction)
    /// 3. The residual = input - backcast is passed to the next block
    /// 4. All forecasts are summed to get the final prediction
    /// </para>
    /// </remarks>
    private Tensor<T> Forward(Tensor<T> input)
    {
        if (input.Rank < 1)
            throw new ArgumentException("Input tensor cannot be empty.", nameof(input));

        var normalizedInput = input;

        // Normalize input to 2D [batch, lookback_window]
        // N-BEATS is designed for univariate time series, so we need to handle different input ranks
        if (input.Rank == 1)
        {
            // 1D [lookback_window] -> [1, lookback_window]
            normalizedInput = input.Reshape(1, input.Shape[0]);
        }
        else if (input.Rank == 3 && input.Shape[2] == 1)
        {
            // 3D [batch, lookback_window, 1] -> [batch, lookback_window]
            // This is common for univariate time series data
            normalizedInput = input.Reshape(input.Shape[0], input.Shape[1]);
        }
        else if (input.Rank == 3)
        {
            // N-BEATS in this implementation is univariate only
            throw new ArgumentException(
                $"Expected univariate input with feature dimension 1, but got {input.Shape[2]}.",
                nameof(input));
        }
        else if (input.Rank > 3)
        {
            // Higher dimensional input: flatten all but first dimension
            if (input.Shape[0] == 0)
                throw new ArgumentException("Input tensor cannot have zero batch size.", nameof(input));
            int flattenedDim = input.Length / input.Shape[0];
            normalizedInput = input.Reshape(input.Shape[0], flattenedDim);
        }
        // Rank == 2 is already in correct format

        // Validate normalized input dimensions
        if (normalizedInput.Length == 0 || normalizedInput.Shape[0] == 0)
            throw new ArgumentException("Input tensor cannot be empty.", nameof(input));

        if (normalizedInput.Shape[1] != _lookbackWindow)
            throw new ArgumentException(
                $"Expected lookback window of {_lookbackWindow}, but got {normalizedInput.Shape[1]}.",
                nameof(input));

        // Clear cached outputs from previous forward pass
        _cachedBlockHiddenOutputs.Clear();

        // Initialize residual as normalized 2D input
        var residual = normalizedInput;
        int batchSize = normalizedInput.Shape[0];
        var totalForecast = StartingForecast(normalizedInput) ?? new Tensor<T>(new[] { batchSize, _forecastHorizon });

        // Process each block
        int blockIndex = -1;
        foreach (var blockLayers in _blocks)
        {
            blockIndex++;
            if (blockLayers.Count == 0)
            {
                _cachedBlockHiddenOutputs.Add(new Tensor<T>(new[] { 1 }));
                continue;
            }

            // Forward through hidden layers
            var current = residual;
            int numHidden = blockLayers.Count - 2; // Exclude backcast and forecast layers

            for (int i = 0; i < numHidden && i < blockLayers.Count; i++)
            {
                current = blockLayers[i].Forward(current);
            }

            // Cache the hidden layer output for proper gradient routing in Backward
            _cachedBlockHiddenOutputs.Add(current);

            // Get backcast
            Tensor<T>? backcast = null;
            if (numHidden < blockLayers.Count)
            {
                backcast = blockLayers[numHidden].Forward(current);
            }

            // Get forecast
            Tensor<T>? forecast = null;
            if (numHidden + 1 < blockLayers.Count)
            {
                forecast = blockLayers[numHidden + 1].Forward(current);
            }

            (backcast, forecast) = ExpandBasis(blockIndex, backcast, forecast);

            // Update residual (subtract backcast)
            if (backcast is not null)
            {
                residual = SubtractTensors(residual, backcast);
            }

            // Accumulate forecast
            if (forecast is not null)
            {
                totalForecast = AddTensors(totalForecast, forecast);
            }
        }

        // Final output projection
        if (_outputProjection is not null)
        {
            totalForecast = _outputProjection.Forward(totalForecast);
        }

        return totalForecast;
    }

    /// <summary>
    /// Performs native mode forecasting.
    /// </summary>
    /// <param name="input">Input historical data.</param>
    /// <returns>Forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, ForecastNative produces predictions from input data. This is the main inference step of the NBEATSFinance architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> input)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.
        return Forward(input);
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <param name="input">Input historical data.</param>
    /// <returns>Forecasted values.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, ForecastOnnx produces predictions from input data. This is the main inference step of the NBEATSFinance architecture.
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
    /// Subtracts two tensors element-wise.
    /// </summary>
    /// <param name="a">First tensor.</param>
    /// <param name="b">Second tensor (subtracted from first).</param>
    /// <returns>Result tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This computes a - b for each element.
    /// Used to compute residuals in the N-BEATS architecture.
    /// </para>
    /// </remarks>
    private Tensor<T> SubtractTensors(Tensor<T> a, Tensor<T> b)
    {
        // Validate shapes match to avoid silent data corruption
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Tensor shape mismatch in SubtractTensors: a.Length={a.Length}, b.Length={b.Length}. " +
                "This may indicate a bug in the N-BEATS block architecture.");
        }

        return Engine.TensorSubtract(a, b);
    }

    /// <summary>
    /// Adds two tensors element-wise.
    /// </summary>
    /// <param name="a">First tensor.</param>
    /// <param name="b">Second tensor.</param>
    /// <returns>Result tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This computes a + b for each element.
    /// Used to accumulate forecasts from all blocks.
    /// </para>
    /// </remarks>
    private Tensor<T> AddTensors(Tensor<T> a, Tensor<T> b)
    {
        // Validate shapes match to avoid silent data corruption
        if (a.Length != b.Length)
        {
            throw new ArgumentException(
                $"Tensor shape mismatch in AddTensors: a.Length={a.Length}, b.Length={b.Length}. " +
                "This may indicate a bug in the N-BEATS block architecture.");
        }

        return Engine.TensorAdd(a, b);
    }

    /// <summary>
    /// Shifts input by incorporating recent predictions.
    /// </summary>
    /// <param name="input">Current input tensor.</param>
    /// <param name="prediction">Recent prediction tensor.</param>
    /// <param name="stepsUsed">Number of prediction steps to incorporate.</param>
    /// <returns>Shifted input tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, ShiftInputWithPredictions produces predictions from input data. This is the main inference step of the NBEATSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ShiftInputWithPredictions(Tensor<T> input, Tensor<T> prediction, int stepsUsed)
    {
        int batchSize = input.Shape[0];
        int seqLen = input.Shape.Length > 1 ? input.Shape[1] : input.Length / batchSize;
        int steps = Math.Min(stepsUsed, seqLen);
        int predSteps = prediction.Length / batchSize;

        var shifted = new Tensor<T>(input._shape);

        for (int b = 0; b < batchSize; b++)
        {
            // Shift old values
            for (int t = 0; t < seqLen - steps; t++)
            {
                int srcIdx = b * seqLen + t + steps;
                int dstIdx = b * seqLen + t;
                if (srcIdx < input.Length && dstIdx < shifted.Length)
                    shifted.Data.Span[dstIdx] = input.Data.Span[srcIdx];
            }

            // Add new predictions
            for (int t = seqLen - steps; t < seqLen; t++)
            {
                // A forecast longer than the window fills it with its own last steps.
                int predIdx = b * predSteps + stepsUsed - seqLen + t;
                int dstIdx = b * seqLen + t;
                if (predIdx < prediction.Length && dstIdx < shifted.Length)
                    shifted.Data.Span[dstIdx] = prediction.Data.Span[predIdx];
            }
        }

        return shifted;
    }

    /// <summary>
    /// Concatenates multiple predictions into a single tensor.
    /// </summary>
    /// <param name="predictions">List of prediction tensors.</param>
    /// <param name="totalSteps">Total number of steps to include.</param>
    /// <returns>Concatenated prediction tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, ConcatenatePredictions produces predictions from input data. This is the main inference step of the NBEATSFinance architecture.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ConcatenatePredictions(List<Tensor<T>> predictions, int totalSteps)
    {
        if (predictions.Count == 0)
        {
            throw new ArgumentException(
                "Cannot concatenate empty predictions list. " +
                "This likely indicates a logic error in the forecasting pipeline.");
        }

        int batchSize = predictions[0].Shape[0];
        var result = new Tensor<T>(new[] { batchSize, totalSteps });
        int currentStep = 0;

        foreach (var pred in predictions)
        {
            int predSteps = pred.Shape.Length > 1 ? pred.Shape[1] : pred.Length / batchSize;
            int stepsToCopy = Math.Min(predSteps, totalSteps - currentStep);

            for (int b = 0; b < batchSize; b++)
            {
                for (int t = 0; t < stepsToCopy; t++)
                {
                    int srcIdx = b * predSteps + t;
                    int dstIdx = b * totalSteps + currentStep + t;
                    if (srcIdx < pred.Length && dstIdx < result.Length)
                        result.Data.Span[dstIdx] = pred.Data.Span[srcIdx];
                }
            }

            currentStep += stepsToCopy;
            if (currentStep >= totalSteps)
                break;
        }

        return result;
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Releases resources used by the N-BEATS model.
    /// </summary>
    /// <param name="disposing">True if called from Dispose(), false if from finalizer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the NBEATSFinance model, Dispose performs a supporting step in the workflow. It keeps the NBEATSFinance architecture pipeline consistent.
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

