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
namespace AiDotNet.Finance.Probabilistic;

/// <summary>
/// ScoreGrad (Score-based Gradient Model) for probabilistic time series forecasting using score matching.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// ScoreGrad is a score-based generative model that learns the gradient of the log probability
/// density function (score) and uses it for sampling via Langevin dynamics.
/// </para>
/// <para><b>For Beginners:</b> ScoreGrad uses a principled probabilistic approach called "score matching":
///
/// <b>The Key Insight:</b>
/// Instead of directly generating samples or predicting noise, ScoreGrad learns the "score function" -
/// the direction in which probability increases. By following this direction (with some randomness),
/// the model can generate realistic time series from noise.
///
/// <b>What is the Score Function?</b>
/// The score is ∇_x log p(x) - the gradient of log probability with respect to the data x.
/// - If you're at point x, the score tells you which direction has higher probability
/// - Following the score uphill leads to likely data points
/// - It's like having a compass that points toward "good" data
///
/// <b>How ScoreGrad Works:</b>
/// 1. <b>Score Network:</b> Train a neural network to predict the score at different noise levels
/// 2. <b>Denoising Score Matching:</b> Learn scores by adding noise and learning to denoise
/// 3. <b>Langevin Dynamics:</b> Sample by iteratively following the score plus random noise
/// 4. <b>Annealing:</b> Start with high noise (easy to sample), gradually reduce for refinement
///
/// <b>ScoreGrad Architecture:</b>
/// - Score Network: Predicts ∇_x log p(x|σ) conditioned on noise level σ
/// - Noise Embedding: Sinusoidal encoding of current noise level
/// - Residual Blocks: Deep architecture for learning complex score functions
/// - Output: Gradient direction at each position in the forecast
///
/// <b>Key Benefits:</b>
/// - Principled probabilistic foundation
/// - Flexible sampling (adjust step size and iterations)
/// - Natural uncertainty quantification
/// - Works well for complex multivariate dynamics
/// </para>
/// <para>
/// <b>Reference:</b> Yan et al., "ScoreGrad: Multivariate Probabilistic Time Series Forecasting with Continuous Energy-based Generative Models", 2021.
/// https://arxiv.org/abs/2106.10121
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create a ScoreGrad model for energy-based time series forecasting
/// var architecture = new NeuralNetworkArchitecture&lt;double&gt;(
///     inputType: InputType.OneDimensional,
///     taskType: NeuralNetworkTaskType.Regression,
///     inputHeight: 100, inputWidth: 1, inputDepth: 1, outputSize: 24);
/// var model = new ScoreGrad&lt;double&gt;(architecture);
///
/// // Or load a pre-trained ONNX model for score-based forecasting
/// var onnxModel = new ScoreGrad&lt;double&gt;(architecture, "scoregrad.onnx");
/// </code>
/// </example>
[ModelDomain(ModelDomain.Finance)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelTask(ModelTask.Forecasting)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("ScoreGrad: Multivariate Probabilistic Time Series Forecasting with Continuous Energy-based Generative Models", "https://arxiv.org/abs/2106.10121", Year = 2021, Authors = "Tijin Yan, Hongwei Zhang, Tong Zhou, Yufeng Zhan, Yuanqing Xia")]
public partial class ScoreGrad<T> : ForecastingModelBase<T>, ITrainingObjectiveProvider<T>
{
    #region Execution Mode
    private readonly bool _useNativeMode;
    #endregion

    
    #region Native Mode Fields
    private DenseLayer<T>? _inputProjection;
    private List<DenseLayer<T>>? _scoreNetworkLayers;
    private List<LayerNormalizationLayer<T>>? _layerNorms;
    private DenseLayer<T>? _outputHead;
    #endregion

    #region Score/Noise Fields
    private readonly double[] _sigmas;
    private Random _random;
    #endregion

    #region Shared Fields
    private readonly IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> _optimizer;
    private readonly ILossFunction<T> _lossFunction;
    private readonly ScoreGradOptions<T> _options;

    private int _sequenceLength;
    private int _forecastHorizon;
    private int _numFeatures;
    private int _hiddenDimension;
    private int _numLayers;
    private int _numNoiseScales;
    private int _numLangevinSteps;
    private int _numSamples;
    private double _sigmaMin;
    private double _sigmaMax;
    private double _stepSize;
    private bool _useAnnealing;
    private double _annealingPower;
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
    /// Gets the context length (input history length).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> The number of past time steps used as context for
    /// computing the score function.
    /// </para>
    /// </remarks>
    public int ContextLength => _sequenceLength - _forecastHorizon;

    /// <summary>
    /// Gets the forecast horizon.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> How many future steps to predict using Langevin sampling.
    /// </para>
    /// </remarks>
    public int ForecastHorizon => _forecastHorizon;

    /// <summary>
    /// Gets whether the model supports training (native mode only).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> ONNX mode is inference-only. Native mode allows
    /// training the score network using denoising score matching.
    /// </para>
    /// </remarks>
    public override bool SupportsTraining => _useNativeMode;

    /// <summary>
    /// Gets the number of noise scales for multi-scale score matching.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> ScoreGrad learns scores at multiple noise levels.
    /// More levels give smoother sampling trajectories.
    /// </para>
    /// </remarks>
    public int NumNoiseScales => _numNoiseScales;

    /// <summary>
    /// Gets the number of Langevin steps per noise level.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> More steps give better samples but slower generation.
    /// </para>
    /// </remarks>
    public int NumLangevinSteps => _numLangevinSteps;

    /// <summary>
    /// Gets the number of samples for uncertainty estimation.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each sample follows a different random Langevin
    /// trajectory, capturing uncertainty in the forecast.
    /// </para>
    /// </remarks>
    public int NumSamples => _numSamples;

    #endregion

    #region Constructors

    /// <summary>
    /// Initializes a new instance of the ScoreGrad model in ONNX mode for inference.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="onnxModelPath">Path to a pretrained ONNX model file.</param>
    /// <param name="options">ScoreGrad-specific options.</param>
    /// <param name="optimizer">Optional optimizer for fine-tuning.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to load a pretrained ScoreGrad model.
    /// The ONNX model contains the trained score network that can predict scores for
    /// Langevin sampling.
    /// </para>
    /// </remarks>
    public ScoreGrad(
        NeuralNetworkArchitecture<T> architecture,
        string onnxModelPath,
        ScoreGradOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        if (string.IsNullOrWhiteSpace(onnxModelPath))
            throw new ArgumentNullException(nameof(onnxModelPath));
        if (!System.IO.File.Exists(onnxModelPath))
            throw new System.IO.FileNotFoundException($"ONNX model not found: {onnxModelPath}");

        _useNativeMode = false;
        OnnxModelPath = onnxModelPath;
        OnnxSession = new InferenceSession(onnxModelPath);
        _options = options ?? new ScoreGradOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);

        _sequenceLength = _options.SequenceLength;
        _forecastHorizon = _options.ForecastHorizon;
        _numFeatures = _options.NumFeatures;
        _hiddenDimension = _options.HiddenDimension;
        _numLayers = _options.NumLayers;
        _numNoiseScales = _options.NumNoiseScales;
        _numLangevinSteps = _options.NumLangevinSteps;
        _numSamples = _options.NumSamples;
        _sigmaMin = _options.SigmaMin;
        _sigmaMax = _options.SigmaMax;
        _stepSize = _options.StepSize;
        _useAnnealing = _options.UseAnnealing;
        _annealingPower = _options.AnnealingPower;

        _sigmas = InitializeNoiseSchedule(_numNoiseScales, _sigmaMin, _sigmaMax);
        _random = CreateSamplingStream();
    }

    /// <summary>
    /// Initializes a new instance of the ScoreGrad model in native mode for training.
    /// </summary>
    /// <param name="architecture">The neural network architecture configuration.</param>
    /// <param name="options">ScoreGrad-specific options.</param>
    /// <param name="optimizer">Optional optimizer for training.</param>
    /// <param name="lossFunction">Optional loss function.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Use this constructor to create a ScoreGrad model for training.
    /// The model learns the score function using denoising score matching - adding noise to data
    /// and learning to predict the direction toward the original data.
    /// </para>
    /// </remarks>
    public ScoreGrad(
        NeuralNetworkArchitecture<T> architecture,
        ScoreGradOptions<T>? options = null,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? optimizer = null,
        ILossFunction<T>? lossFunction = null)
        : base(architecture, lossFunction ?? new MeanSquaredErrorLoss<T>(), 1.0)
    {
        _useNativeMode = true;
        _options = options ?? new ScoreGradOptions<T>();
        Options = _options;
        _lossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        _optimizer = optimizer ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(this);
        if (optimizer is null) AdoptConfiguredOptimizer(_optimizer);
        else SetBaseTrainOptimizer(optimizer);

        _sequenceLength = _options.SequenceLength;
        _forecastHorizon = _options.ForecastHorizon;
        _numFeatures = _options.NumFeatures;
        _hiddenDimension = _options.HiddenDimension;
        _numLayers = _options.NumLayers;
        _numNoiseScales = _options.NumNoiseScales;
        _numLangevinSteps = _options.NumLangevinSteps;
        _numSamples = _options.NumSamples;
        _sigmaMin = _options.SigmaMin;
        _sigmaMax = _options.SigmaMax;
        _stepSize = _options.StepSize;
        _useAnnealing = _options.UseAnnealing;
        _annealingPower = _options.AnnealingPower;

        _sigmas = InitializeNoiseSchedule(_numNoiseScales, _sigmaMin, _sigmaMax);
        _random = CreateSamplingStream();

        InitializeLayers();
    }

    #endregion

    #region Initialization

    /// <summary>
    /// Initializes all layers for the ScoreGrad model.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> This sets up the score network architecture:
    ///
    /// <b>Layer Structure:</b>
    /// 1. Input projection: Combines context, noisy forecast, and noise embedding
    /// 2. Score network core: Residual blocks for learning complex score functions
    /// 3. Output head: Projects to forecast dimension (the score/gradient)
    ///
    /// The network learns to output ∇_x log p(x|σ) for any input x and noise level σ.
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
            Layers.AddRange(LayerHelper<T>.CreateDefaultScoreGradLayers(
                _sequenceLength,
                _forecastHorizon,
                _numFeatures,
                _hiddenDimension,
                _numLayers));

            ExtractLayerReferences();
        }
    }

    /// <summary>
    /// Extracts references to key layers for efficient access.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Keeps direct references to important layers
    /// for quick access during forward/backward passes.
    /// </para>
    /// </remarks>
    private void ExtractLayerReferences()
    {
        var allDense = Layers.OfType<DenseLayer<T>>().ToList();
        _layerNorms = Layers.OfType<LayerNormalizationLayer<T>>().ToList();

        if (allDense.Count >= 2)
        {
            _inputProjection = allDense[0];
            _scoreNetworkLayers = allDense.Skip(1).Take(allDense.Count - 2).ToList();
            _outputHead = allDense[allDense.Count - 1];
        }
    }

    /// <summary>
    /// Initializes the geometric noise schedule (sigma levels).
    /// </summary>
    /// <param name="numScales">Number of noise levels.</param>
    /// <param name="sigmaMin">Minimum noise level.</param>
    /// <param name="sigmaMax">Maximum noise level.</param>
    /// <returns>Array of sigma values in geometric progression.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a geometric sequence of noise levels from
    /// sigmaMax down to sigmaMin. Geometric spacing works better than linear because
    /// perceptual differences in noise are logarithmic.
    /// </para>
    /// </remarks>
    private double[] InitializeNoiseSchedule(int numScales, double sigmaMin, double sigmaMax)
    {
        var sigmas = new double[numScales];
        double ratio = Math.Pow(sigmaMin / sigmaMax, 1.0 / (numScales - 1));

        for (int i = 0; i < numScales; i++)
        {
            sigmas[i] = sigmaMax * Math.Pow(ratio, i);
        }

        return sigmas;
    }

    /// <summary>
    /// Validates custom layers provided by the user.
    /// </summary>
    /// <param name="layers">The list of custom layers.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Ensures custom layers form a valid ScoreGrad
    /// architecture that can learn and output scores.
    /// </para>
    /// </remarks>
    protected override void ValidateCustomLayers(List<ILayer<T>> layers)
    {
        base.ValidateCustomLayers(layers);

        if (layers.Count < 3)
            throw new ArgumentException("ScoreGrad requires at least 3 layers (input, score network, output).");
    }

    #endregion

    #region NeuralNetworkBase Overrides

    /// <summary>
    /// Creates a fresh sampling noise stream at the configured seed.
    /// </summary>
    /// <remarks>
    /// Called at every public inference entry point, not inside the per-sample loop. Seeding
    /// once in the constructor is not enough: one Random carried for the model's lifetime keeps
    /// advancing, so Predict called twice on the same input drew different noise and returned a
    /// different answer. Reseeding inside the per-sample loop would be the opposite mistake --
    /// every one of the NumSamples paths would draw the same noise and the spread would collapse
    /// to a point. Restarting the stream per CALL leaves the samples within a call distinct while
    /// making the call itself reproducible. With Seed null the draw is secure and deliberately
    /// not reproducible.
    /// </remarks>
    private Random CreateSamplingStream() =>
        _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

    /// <summary>
    /// Performs forward prediction on the input tensor.
    /// </summary>
    /// <param name="input">Input tensor containing historical time series data.</param>
    /// <returns>Output tensor containing the forecast.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This runs annealed Langevin dynamics to generate forecasts:
    /// 1. Start with random noise
    /// 2. At each noise level, iteratively follow the score
    /// 3. Gradually reduce noise level (annealing)
    /// 4. Return the refined sample as forecast
    /// </para>
    /// </remarks>
    protected override Tensor<T> PredictCore(Tensor<T> input)
    {
        if (!_useNativeMode)
            return ForecastOnnx(input);

        // The score network conditions on one flattened window, so a [B, L, F] batch is predicted row by row, each row
        // from a fresh sampling stream, as Forecast does: flattening the batch into one context returned a single
        // horizon for B windows.
        return PredictEachRow(input, row =>
        {
            _random = CreateSamplingStream();
            return InInferenceMode(() => ForecastNative(row));
        });
    }

    /// <summary>
    /// The score network's output for a history, at a sample of zeros and the lowest noise level: one row of
    /// ForecastHorizon x NumFeatures values per window.
    /// </summary>
    /// <remarks>
    /// Training does not regress this output on the target; it runs <see cref="ScoreMatchingLoss"/> through the same
    /// layers. The input has the width the sampler feeds the network (history, sample and noise embedding). It used to
    /// be the history alone, so the first layer was built anew, with fresh random weights, whenever training and
    /// forecasting alternated.
    /// </remarks>
    public override Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        int window = _sequenceLength * _numFeatures;
        int rows = input.Length % window == 0 ? input.Length / window : input.Rank > 1 ? input.Shape[0] : 1;
        return Score(
            Engine.Reshape(input, new[] { rows, input.Length / rows }),
            new Tensor<T>(new[] { rows, _forecastHorizon * _numFeatures }),
            SigmaEmbeddings(Enumerable.Repeat(_sigmas.Length - 1, rows).ToArray()));
    }

    /// <summary>The network's score of <paramref name="sample"/>, laid out per row as <see cref="CombineInputs"/> does.</summary>
    private Tensor<T> Score(Tensor<T> context, Tensor<T> sample, Tensor<T> sigmaEmbeddings)
    {
        var current = Engine.TensorConcatenate(new[] { context, sample, sigmaEmbeddings }, axis: 1);
        foreach (var layer in Layers) current = layer.Forward(current);
        return Engine.Reshape(current, sample._shape);
    }

    /// <summary>One noise embedding row per entry of <paramref name="levels"/>, an index into the noise schedule.</summary>
    private Tensor<T> SigmaEmbeddings(int[] levels)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        return Engine.TensorStack(levels.Select(level => CreateSigmaEmbedding(_sigmas[level])).ToArray(), 0);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Denoising score matching: every row of the batch gets a random noise level sigma and noise sigma z, and the
    /// network learns the score of the noisy target, -z / sigma, which <see cref="LangevinStep"/> then follows.
    /// </remarks>
    private protected override bool TryApplyInternalLearningRule(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("Training is only supported in native mode.");

        var random = TrainingRandom;
        var levels = new int[RowsOf(input, target)];
        for (int row = 0; row < levels.Length; row++) levels[row] = random.Next(_sigmas.Length);
        TrainDeclaredObjective(new AiDotNet.Training.TrainingObjective<T>(
            ScoreMatchingData(input, target, levels, random), ScoreMatchingLoss)
        {
            Parameters = CollectModelTrainableTensors,
        });
        return true;
    }

    /// <summary>
    /// The stream training draws its noise from: one for the model's life, seeded from the configured seed when there
    /// is one.
    /// </summary>
    private Random TrainingRandom => _trainingRandom ??= (_options.Seed ?? UsedSeed) is int seed
        ? RandomHelper.CreateSeededRandom(seed)
        : RandomHelper.CreateSecureRandom();

    private Random? _trainingRandom;

    /// <summary>The number of forecasts in <paramref name="target"/>, each with its window in <paramref name="input"/>.</summary>
    private int RowsOf(Tensor<T> input, Tensor<T> target)
    {
        int size = _forecastHorizon * _numFeatures;
        int rows = target.Length / size;
        if (rows == 0 || target.Length % size != 0 || input.Length % rows != 0)
        {
            throw new ArgumentException(
                $"ScoreGrad trains on {_forecastHorizon} steps x {_numFeatures} features after each window; got a target of shape "
                + $"[{string.Join(", ", target._shape)}] for an input of shape [{string.Join(", ", input._shape)}].", nameof(target));
        }

        return rows;
    }

    /// <summary>
    /// What changes from step to step, one row per window: the history, the noisy target x + sigma z, the negated noise
    /// -z, sigma, and sigma's embedding.
    /// </summary>
    private IReadOnlyList<Tensor<T>> ScoreMatchingData(Tensor<T> input, Tensor<T> target, int[] levels, Random random)
    {
        using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
        int rows = levels.Length;
        var shape = new[] { rows, _forecastHorizon * _numFeatures };
        var draws = new T[target.Length];
        SeededNoiseTensors.WriteStandardNormal<T>(draws, random, 1.0, BoxMullerGuard.Floored);
        var noise = new Tensor<T>(shape, new Vector<T>(draws));
        var sigmas = new T[rows];
        ConversionsHelper.FromDoubles<T>(levels.Select(level => _sigmas[level]).ToArray(), sigmas);
        var sigma = new Tensor<T>(new[] { rows, 1 }, new Vector<T>(sigmas));
        return new[]
        {
            Engine.Reshape(input.Contiguous(), new[] { rows, input.Length / rows }),
            Engine.TensorAdd(Engine.Reshape(target.Contiguous(), shape), Engine.TensorMultiply(noise, sigma)),
            Engine.TensorNegate(noise),
            sigma,
            SigmaEmbeddings(levels),
        };
    }

    /// <summary>
    /// The loss between sigma * score and -z. The factor sigma gives every noise level the same weight; without it the
    /// lowest levels, whose scores are the largest, would dominate.
    /// </summary>
    private Tensor<T> ScoreMatchingLoss(IReadOnlyList<Tensor<T>> data)
        => LossFunction.ComputeTapeLoss(Engine.TensorMultiply(Score(data[0], data[1], data[4]), data[3]), data[2]);

    #region ITrainingObjectiveProvider

    /// <inheritdoc/>
    TrainingObjectiveKind ITrainingObjectiveProvider<T>.TrainingObjectiveKind => TrainingObjectiveKind.DiffusionDenoising;

    /// <inheritdoc/>
    Tensor<T> ITrainingObjectiveProvider<T>.ResolveTrainingTarget(Tensor<T> input, Tensor<T> proposedTarget) => proposedTarget;

    /// <summary>
    /// The score matching loss averaged over every noise level with fixed noise, so the same parameters always give the
    /// same value. A training step reports the loss at random levels, so two of them cannot show a trend. Changes nothing.
    /// </summary>
    T ITrainingObjectiveProvider<T>.EvaluateTrainingObjective(Tensor<T> input, Tensor<T> target)
    {
        if (!_useNativeMode)
            throw new InvalidOperationException("The training objective is only defined in native mode.");

        int rows = RowsOf(input, target);
        var random = RandomHelper.CreateSeededRandom(ObjectiveEvaluationSeed);
        return InInferenceMode(() =>
        {
            using var noGrad = new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>();
            var losses = new Tensor<T>[_sigmas.Length];
            for (int level = 0; level < _sigmas.Length; level++)
            {
                var data = ScoreMatchingData(input, target, Enumerable.Repeat(level, rows).ToArray(), random);
                losses[level] = Engine.Reshape(ScoreMatchingLoss(data), new[] { 1 });
            }

            return NumOps.Divide(Engine.TensorSum(Engine.TensorConcatenate(losses, 0)), NumOps.FromDouble(_sigmas.Length));
        });
    }

    private const int ObjectiveEvaluationSeed = 20210619;

    #endregion

    // UpdateParameters was an empty override, silently dropping every restore. The base
    // distributes the vector over the declared enumeration.
    /// <summary>
    /// Gets metadata about the ScoreGrad model.
    /// </summary>
    /// <returns>ModelMetadata containing model information.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, GetModelMetadata performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NetworkType", "ScoreGrad" },
                { "SequenceLength", _sequenceLength },
                { "ForecastHorizon", _forecastHorizon },
                { "NumFeatures", _numFeatures },
                { "HiddenDimension", _hiddenDimension },
                { "NumLayers", _numLayers },
                { "NumNoiseScales", _numNoiseScales },
                { "SigmaMin", _sigmaMin },
                { "SigmaMax", _sigmaMax },
                { "NumLangevinSteps", _numLangevinSteps },
                { "StepSize", _stepSize },
                { "UseAnnealing", _useAnnealing },
                { "AnnealingPower", _annealingPower },
                { "NumSamples", _numSamples },
                { "UseNativeMode", _useNativeMode }
            }
        };
    }

    /// <summary>
    /// Serializes ScoreGrad-specific data.
    /// </summary>
    /// <param name="writer">The binary writer.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, SerializeNetworkSpecificData saves or restores model-specific settings. This lets the ScoreGrad architecture be reused later.
    /// </para>
    /// </remarks>


    /// <summary>
    /// Deserializes ScoreGrad-specific data.
    /// </summary>
    /// <param name="reader">The binary reader.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, DeserializeNetworkSpecificData saves or restores model-specific settings. This lets the ScoreGrad architecture be reused later.
    /// </para>
    /// </remarks>


    // 1: a Langevin step grows from the lowest noise level, as published. 0: it shrank from the highest one.
    private const int StepScaleVersion = 1;

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        if (!_useNativeMode) return;
        state.DeclareLayoutVersion("ScoreGrad.$stepScale", StepScaleVersion, _ => { });
        state.RefuseLayoutsBelow("ScoreGrad.$stepScale", StepScaleVersion, _ =>
            "This ScoreGrad was saved by an older version, whose sampling steps were sized from the highest noise level instead of "
            + "the lowest, so its forecasts hardly used what it had learned. Its StepSize means another step now. Train the model again.");
    }

    #endregion

    #region IForecastingModel Implementation

    /// <summary>
    /// Generates forecasts for the given input time series.
    /// </summary>
    /// <param name="historicalData">Input tensor (context/history).</param>
    /// <param name="quantiles">Optional quantile levels for probabilistic forecasting.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Runs annealed Langevin dynamics to generate forecasts.
    /// If quantiles are specified, generates multiple samples and computes percentiles.
    /// </para>
    /// </remarks>
    protected override Tensor<T> ForecastCore(Tensor<T> historicalData, double[]? quantiles)
    {
        // The score network conditions on one flattened window, so a batch [B, L, F] is forecast row by row, each
        // row from a fresh sampling stream: one forecast per row ([B, ...]), and row b equals the forecast of window
        // b alone. Flattening the whole batch into one context returned a single horizon for B windows.
        if (historicalData is not null && historicalData.Rank == 3 && historicalData.Shape[0] > 1)
        {
            int batch = historicalData.Shape[0];
            var rows = new Tensor<T>[batch];
            for (int b = 0; b < batch; b++)
            {
                var window = Engine.Reshape(Engine.TensorSliceAxis(historicalData, 0, b).Contiguous(),
                    new[] { 1, historicalData.Shape[1], historicalData.Shape[2] });
                rows[b] = ForecastCore(window, quantiles);
            }

            return Engine.TensorStack(rows, 0);
        }

        if (historicalData is null) throw new ArgumentNullException(nameof(historicalData));
        _random = CreateSamplingStream();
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
    /// <b>For Beginners:</b> In the ScoreGrad model, public performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
    /// </para>
    /// </remarks>
    public (Tensor<T> Forecast, Tensor<T> Lower, Tensor<T> Upper) ForecastWithIntervals(
        Tensor<T> input,
        double confidenceLevel = 0.95)
    {
        _random = CreateSamplingStream();
        var samples = GenerateSamples(input, _numSamples);
        return ComputePredictionIntervals(samples, confidenceLevel);
    }

    /// <summary>
    /// Performs autoregressive forecasting.
    /// </summary>
    /// <param name="input">Initial input.</param>
    /// <param name="steps">Number of forecast steps.</param>
    /// <returns>Extended forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, AutoregressiveForecast produces predictions from input data. This is the main inference step of the ScoreGrad architecture.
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
    /// <param name="predictions">Predicted values.</param>
    /// <param name="actuals">Actual values.</param>
    /// <returns>Dictionary of evaluation metrics.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, Evaluate performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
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
    /// Applies instance normalization (identity for ScoreGrad).
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>The input tensor unchanged.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, ApplyInstanceNormalization performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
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
    /// <b>For Beginners:</b> In the ScoreGrad model, GetFinancialMetrics calculates evaluation metrics. This summarizes how the ScoreGrad architecture is performing.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFinancialMetrics()
    {
        T lastLoss = LastLoss is not null ? LastLoss : NumOps.Zero;

        return new Dictionary<string, T>
        {
            ["LastLoss"] = lastLoss,
            ["SequenceLength"] = NumOps.FromDouble(_sequenceLength),
            ["ForecastHorizon"] = NumOps.FromDouble(_forecastHorizon),
            ["NumNoiseScales"] = NumOps.FromDouble(_numNoiseScales),
            ["NumLangevinSteps"] = NumOps.FromDouble(_numLangevinSteps),
            ["NumSamples"] = NumOps.FromDouble(_numSamples)
        };
    }

    #endregion

    #region Forward/Backward Pass

    /// <summary>
    /// Performs the forward pass through all layers.
    /// </summary>
    /// <param name="input">Input tensor (combined context, noisy sample, sigma embedding).</param>
    /// <returns>Output tensor (predicted score).</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The forward pass computes the score function
    /// ∇_x log p(x|σ) given the input and noise level embedding.
    /// </para>
    /// </remarks>
    public Tensor<T> Forward(Tensor<T> input)
    {
        var current = FlattenInput(input);

        foreach (var layer in Layers)
        {
            current = layer.Forward(current);
        }

        return current;
    }

    /// <summary>
    /// Flattens input tensor for dense layer processing.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Flattened tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, FlattenInput performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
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

    #endregion

    #region Langevin Dynamics

    /// <summary>
    /// Performs native mode forecasting with annealed Langevin dynamics.
    /// </summary>
    /// <param name="context">Input context tensor.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Annealed Langevin dynamics samples from the distribution by:
    /// 1. Starting from random noise
    /// 2. At each noise level σ, run multiple Langevin steps with ε = StepSize * (σ / σ_min)²:
    ///    x_{t+1} = x_t + ε * score(x_t, σ) + sqrt(2ε) * noise
    /// 3. Gradually reduce σ (annealing) for refinement
    /// 4. The final x is the forecast
    ///
    /// The key insight is that following the score uphill leads to likely data points.
    /// </para>
    /// </remarks>
    private Tensor<T> ForecastNative(Tensor<T> context)
    {
        // No training-mode switch here: Forecast, PredictCore and the sampling loops run this in inference mode,
        // and a training forward that reaches it must keep dropout and batch normalization in training mode.

        int forecastSize = _forecastHorizon * _numFeatures;

        // Initialize with random noise scaled by max sigma
        var sample = GenerateNoise(forecastSize, _sigmaMax);

        // Annealed Langevin dynamics
        if (_useAnnealing)
        {
            // Iterate through noise levels from high to low
            for (int sigmaIdx = 0; sigmaIdx < _numNoiseScales; sigmaIdx++)
            {
                double sigma = _sigmas[sigmaIdx];
                // Song & Ermon 2019, Algorithm 1: StepSize is the step at the LOWEST noise level, and a level's step grows
                // with (sigma / sigma_min)^2. Taken relative to sigma_max, a step of 2e-5 left the sample where it started.
                double effectiveStepSize = _stepSize * Math.Pow(sigma / _sigmaMin, _annealingPower);

                // Langevin steps at this noise level
                for (int step = 0; step < _numLangevinSteps / _numNoiseScales; step++)
                {
                    sample = LangevinStep(sample, context, sigma, effectiveStepSize);
                }
            }
        }
        else
        {
            // Single noise level Langevin
            double sigma = _sigmaMin;
            for (int step = 0; step < _numLangevinSteps; step++)
            {
                sample = LangevinStep(sample, context, sigma, _stepSize);
            }
        }

        return sample;
    }

    /// <summary>
    /// Performs one step of Langevin dynamics.
    /// </summary>
    /// <param name="current">Current sample.</param>
    /// <param name="context">Context tensor.</param>
    /// <param name="sigma">Current noise level.</param>
    /// <param name="stepSize">Step size (epsilon).</param>
    /// <returns>Updated sample.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Langevin dynamics update rule:
    /// x_{t+1} = x_t + ε * score(x_t, σ) + sqrt(2ε) * z
    ///
    /// where:
    /// - ε is the step size
    /// - score() is the learned score function
    /// - z is standard Gaussian noise
    ///
    /// This is like gradient ascent on log probability, plus noise for exploration.
    /// </para>
    /// </remarks>
    private Tensor<T> LangevinStep(Tensor<T> current, Tensor<T> context, double sigma, double stepSize)
    {
        // Create sigma embedding
        var sigmaEmbed = CreateSigmaEmbedding(sigma);

        // Combine inputs
        var combinedInput = CombineInputs(context, current, sigmaEmbed);

        // Get score from network
        var score = Forward(combinedInput);

        var currentVec = current.ToVector();
        var scoreVec = score.ToVector();
        var resultVec = new T[currentVec.Length];

        double noiseScale = Math.Sqrt(2 * stepSize);

        for (int i = 0; i < currentVec.Length; i++)
        {
            double x = NumOps.ToDouble(currentVec[i]);
            double s = NumOps.ToDouble(scoreVec[i % scoreVec.Length]);

            // Sample random noise
            double u1 = _random.NextDouble();
            double u2 = _random.NextDouble();
            double z = Math.Sqrt(-2.0 * Math.Log(Math.Max(u1, 1e-10))) * Math.Cos(2.0 * Math.PI * u2);

            // Langevin update: x + stepSize * score + noiseScale * z
            double newX = x + stepSize * s + noiseScale * z;
            resultVec[i] = NumOps.FromDouble(newX);
        }

        return new Tensor<T>(current._shape, new Vector<T>(resultVec));
    }

    /// <summary>
    /// Performs ONNX mode forecasting.
    /// </summary>
    /// <param name="input">Input tensor.</param>
    /// <returns>Forecast tensor.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, ForecastOnnx produces predictions from input data. This is the main inference step of the ScoreGrad architecture.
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
            new[] { 1, _sequenceLength, _numFeatures });

        var inputs = new List<NamedOnnxValue>
        {
            NamedOnnxValue.CreateFromTensor("input", inputTensor)
        };

        using var results = OnnxSession.Run(inputs);
        var outputTensor = results.First().AsTensor<float>();

        var outputData = new T[outputTensor.Length];
        NumOps.FromFloatSpan(outputTensor.ToDenseTensor().Buffer.Span.Slice(0, (int)outputTensor.Length), outputData.AsSpan(0, (int)outputTensor.Length));

        return new Tensor<T>(new[] { _forecastHorizon }, new Vector<T>(outputData));
    }

    /// <summary>
    /// Generates multiple forecast samples for uncertainty estimation.
    /// </summary>
    /// <param name="context">Input context.</param>
    /// <param name="numSamples">Number of samples to generate.</param>
    /// <returns>List of forecast samples.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each sample follows a different random Langevin
    /// trajectory due to the stochastic noise in each step. This diversity
    /// captures the uncertainty in the forecast.
    /// </para>
    /// </remarks>
    private List<Tensor<T>> GenerateSamples(Tensor<T> context, int numSamples)
    {
        var samples = new List<Tensor<T>>();
        for (int i = 0; i < numSamples; i++)
        {
            samples.Add(InInferenceMode(() => ForecastNative(context)));
        }
        return samples;
    }

    #endregion

    #region Score Matching Helpers

    /// <summary>
    /// Creates a sinusoidal embedding for the noise level (sigma).
    /// </summary>
    /// <param name="sigma">The noise level.</param>
    /// <returns>Sigma embedding tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Sinusoidal embeddings represent the noise level
    /// in a way the network can easily learn from. Similar to positional encoding
    /// in transformers, it uses sine and cosine functions at different frequencies.
    /// </para>
    /// </remarks>
    private Tensor<T> CreateSigmaEmbedding(double sigma)
    {
        int embedDim = _hiddenDimension / 4;
        var embedding = new T[embedDim];

        double logSigma = Math.Log(sigma + 1e-10);

        for (int i = 0; i < embedDim; i++)
        {
            double freq = Math.Exp(-i * Math.Log(10000.0) / embedDim);
            if (i % 2 == 0)
            {
                embedding[i] = NumOps.FromDouble(Math.Sin(logSigma * freq));
            }
            else
            {
                embedding[i] = NumOps.FromDouble(Math.Cos(logSigma * freq));
            }
        }

        return new Tensor<T>(new[] { embedDim }, new Vector<T>(embedding));
    }

    /// <summary>
    /// Combines context, sample, and sigma embedding into network input.
    /// </summary>
    /// <param name="context">Context tensor.</param>
    /// <param name="sample">Current sample (noisy for training, iterating for inference).</param>
    /// <param name="sigmaEmbed">Sigma embedding tensor.</param>
    /// <returns>Combined input tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> The score network needs all this information:
    /// - Context: Historical data that conditions the forecast
    /// - Sample: The current point where we're computing the score
    /// - Sigma embedding: The noise level, so the network knows which scale to work at
    /// </para>
    /// </remarks>
    private Tensor<T> CombineInputs(Tensor<T> context, Tensor<T> sample, Tensor<T> sigmaEmbed)
    {
        var contextVec = context.ToVector();
        var sampleVec = sample.ToVector();
        var embedVec = sigmaEmbed.ToVector();

        int totalLen = contextVec.Length + sampleVec.Length + embedVec.Length;
        var combined = new T[totalLen];

        int offset = 0;
        for (int i = 0; i < contextVec.Length; i++)
        {
            combined[offset++] = contextVec[i];
        }
        for (int i = 0; i < sampleVec.Length; i++)
        {
            combined[offset++] = sampleVec[i];
        }
        for (int i = 0; i < embedVec.Length; i++)
        {
            combined[offset++] = embedVec[i];
        }

        return new Tensor<T>(new[] { totalLen }, new Vector<T>(combined));
    }

    /// <summary>
    /// Generates random Gaussian noise scaled by sigma.
    /// </summary>
    /// <param name="size">Size of noise vector.</param>
    /// <param name="sigma">Noise scale (standard deviation).</param>
    /// <returns>Noise tensor.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Generates starting noise for Langevin sampling.
    /// The noise is scaled by sigma so the initial sample is at the right scale
    /// for the highest noise level.
    /// </para>
    /// </remarks>
    private Tensor<T> GenerateNoise(int size, double sigma)
    {
        var noiseVec = new T[size];

        SeededNoiseTensors.WriteStandardNormal<T>(noiseVec, _random, sigma, BoxMullerGuard.Floored);

        return new Tensor<T>(new[] { size }, new Vector<T>(noiseVec));
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Shifts input window by appending new prediction.
    /// </summary>
    /// <param name="input">Current input.</param>
    /// <param name="prediction">New prediction to append.</param>
    /// <returns>The shifted input, as long as before: the score network's first layer is sized for the whole window.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, ShiftInputWindow performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ShiftInputWindow(Tensor<T> input, Tensor<T> prediction)
        => ShiftFlatWindow(input, prediction, prediction.Length);

    /// <summary>
    /// Concatenates multiple predictions into one tensor.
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
    /// <b>For Beginners:</b> In the ScoreGrad model, ComputeQuantiles performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
    /// </para>
    /// </remarks>
    private Tensor<T> ComputeQuantiles(List<Tensor<T>> samples, double[] quantiles)
    {
        if (samples.Count == 0)
            return new Tensor<T>(new[] { 0 });

        int len = samples[0].ToVector().Length;
        var result = new T[len * quantiles.Length];

        for (int pos = 0; pos < len; pos++)
        {
            var values = samples.Select(s => NumOps.ToDouble(s.ToVector()[pos])).OrderBy(v => v).ToList();

            for (int q = 0; q < quantiles.Length; q++)
            {
                int idx = (int)(quantiles[q] * (values.Count - 1));
                result[q * len + pos] = NumOps.FromDouble(values[idx]);
            }
        }

        return new Tensor<T>(new[] { quantiles.Length, len }, new Vector<T>(result));
    }

    /// <summary>
    /// Computes prediction intervals from samples.
    /// </summary>
    /// <param name="samples">List of samples.</param>
    /// <param name="confidenceLevel">Confidence level.</param>
    /// <returns>Tuple of (median, lower, upper).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, private performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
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
        var lowerVec = new T[len];
        var medianVec = new T[len];
        var upperVec = new T[len];

        for (int i = 0; i < len; i++)
        {
            lowerVec[i] = resultVec[i];
            medianVec[i] = resultVec[len + i];
            upperVec[i] = resultVec[2 * len + i];
        }

        var shape = new[] { len };
        return (new Tensor<T>(shape, new Vector<T>(medianVec)),
                new Tensor<T>(shape, new Vector<T>(lowerVec)),
                new Tensor<T>(shape, new Vector<T>(upperVec)));
    }

    #endregion

    #region IDisposable

    /// <summary>
    /// Disposes of resources.
    /// </summary>
    /// <param name="disposing">Whether to dispose managed resources.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In the ScoreGrad model, Dispose performs a supporting step in the workflow. It keeps the ScoreGrad architecture pipeline consistent.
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



