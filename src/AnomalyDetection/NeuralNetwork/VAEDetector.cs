using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Detects anomalies using Variational Autoencoder (VAE).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A VAE is a generative neural network that learns to encode data into
/// a lower-dimensional probabilistic latent space and decode it back. Anomalies are points
/// that are poorly reconstructed or fall in low-probability regions of the latent space.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Train encoder to map data to latent distribution (mean + variance)
/// 2. Train decoder to reconstruct from latent samples
/// 3. Score each row by the distance to its reconstruction
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Complex, high-dimensional data
/// - When you want probabilistic anomaly scores
/// - Image, text, or structured data anomalies
/// </para>
/// <para>
/// The network, its training and the defaults are those of PyOD's VAE, except for the loss: the default here is the paper's,
/// with the whole KL divergence. PyOD's own default leaves the KL divergence out. For PyOD's loss set beta to 1 and
/// capacity to 0; for its random scores set scoreSamples to 1.
/// </para>
/// <para>
/// Reference: Kingma, D.P., Welling, M. (2014). "Auto-Encoding Variational Bayes." ICLR.
/// An, J., Cho, S. (2015). "Variational Autoencoder based Anomaly Detection."
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Auto-Encoding Variational Bayes", "https://doi.org/10.48550/arXiv.1312.6114", Year = 2014, Authors = "Diederik P. Kingma, Max Welling")]
public partial class VAEDetector<T> : AnomalyDetectorBase<T>
{
    private static readonly int[] DefaultEncoderSizes = { 128, 64, 32 };
    private static readonly int[] DefaultDecoderSizes = { 32, 64, 128 };

    /// <inheritdoc/>
    /// <remarks>Version 1: the distance to the reconstruction (was the mean squared error plus a tenth of the KL divergence).</remarks>
    private protected override int ScoringVersion => 1;

    private readonly int _latentDim;
    private readonly int[] _encoderSizes;
    private readonly int[] _decoderSizes;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _batchSize;
    private readonly double? _beta;
    private readonly double? _capacity;
    private readonly ActivationFunction _activation;
    private readonly ActivationFunction _outputActivation;
    private readonly bool _batchNormalization;
    private readonly double _dropoutRate;
    private readonly double _weightDecay;
    private readonly bool _standardize;
    private readonly int _scoreSamples;

    // All weights and running statistics, in the order of VariationalNetwork
    [TrainableParameter]
    private Vector<T>? _weights;
    [Buffer]
    private Vector<T>? _runningStatistics;
    // What standardizes a row: training means and standard deviations, or zeros and ones
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;
    private int _inputDim;

    /// <summary>
    /// Gets the latent space dimensions.
    /// </summary>
    public int LatentDim => _latentDim;

    /// <summary>Gets the units of the encoder's layers.</summary>
    public IReadOnlyList<int> EncoderSizes => Array.AsReadOnly(_encoderSizes);

    /// <summary>Gets the units of the decoder's layers.</summary>
    public IReadOnlyList<int> DecoderSizes => Array.AsReadOnly(_decoderSizes);

    /// <summary>Gets the weight of the KL divergence, or null for the paper's.</summary>
    public double? Beta => _beta;

    /// <summary>Gets the largest KL divergence the loss counts, or null for no limit.</summary>
    public double? Capacity => _capacity;

    /// <summary>Gets the random codes drawn per row when scoring; 0 uses the mean code.</summary>
    public int ScoreSamples => _scoreSamples;

    /// <summary>
    /// Creates a new VAE anomaly detector.
    /// </summary>
    /// <param name="latentDim">Dimensions of the latent space. Default is 2.</param>
    /// <param name="encoderSizes">Units of the encoder's layers. Null (the default) means 128, 64 and 32.</param>
    /// <param name="decoderSizes">Units of the decoder's layers. Null (the default) means 32, 64 and 128.</param>
    /// <param name="epochs">Passes over the training rows. Default is 30.</param>
    /// <param name="learningRate">Adam's learning rate. Default is 0.001.</param>
    /// <param name="batchSize">
    /// Rows per training step. Default is 32. An incomplete last batch is left out, unless it is the only one.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="beta">
    /// Weight of the KL divergence next to the mean squared error. Null (the default) is the paper's loss for a Gaussian
    /// output of unit variance, half the squared error plus the KL divergence: on this scale 2 / columns. PyOD uses 1.
    /// </param>
    /// <param name="capacity">
    /// The loss counts the KL divergence only up to this value, beyond which it no longer guides training. Null (the default)
    /// sets no limit, as in the paper. PyOD's default of 0 switches the KL divergence off.
    /// </param>
    /// <param name="activation">Activation of the hidden layers. Default is ReLU. Softmax is not supported.</param>
    /// <param name="outputActivation">Activation of the output. Default is the identity. Softmax is not supported.</param>
    /// <param name="batchNormalization">Whether the hidden layers normalize their batch. Default is false.</param>
    /// <param name="dropoutRate">Share of hidden units dropped during training, from 0 to below 1. Default is 0.2.</param>
    /// <param name="weightDecay">Adam's weight decay (an L2 penalty). Default is 1e-5.</param>
    /// <param name="standardize">Whether to scale every column to mean 0 and standard deviation 1 first. Default is true.</param>
    /// <param name="scoreSamples">
    /// Random codes drawn per row when scoring. 0 (the default) reconstructs from the mean code, 1 from one random code as PyOD
    /// does, and more average the distances. The draws follow from the random seed and the row's values, so a row always gets
    /// the same score.
    /// </param>
    /// <exception cref="ArgumentOutOfRangeException">A size, count, weight or rate is outside its range.</exception>
    public VAEDetector(int latentDim = 2, int[]? encoderSizes = null, int[]? decoderSizes = null, int epochs = 30,
        double learningRate = 0.001, int batchSize = 32, double contamination = 0.1, int randomSeed = 42, double? beta = null,
        double? capacity = null, ActivationFunction activation = ActivationFunction.ReLU,
        ActivationFunction outputActivation = ActivationFunction.Identity, bool batchNormalization = false,
        double dropoutRate = 0.2, double weightDecay = 1e-5, bool standardize = true, int scoreSamples = 0)
        : base(contamination, randomSeed)
    {
        if (latentDim < 1) throw new ArgumentOutOfRangeException(nameof(latentDim), "The latent space needs at least 1 dimension.");
        _encoderSizes = NeuralOptions.Sizes(encoderSizes, DefaultEncoderSizes, nameof(encoderSizes));
        _decoderSizes = NeuralOptions.Sizes(decoderSizes, DefaultDecoderSizes, nameof(decoderSizes));
        NeuralOptions.Training(epochs, learningRate, batchSize, dropoutRate, weightDecay);
        NeuralOptions.Elementwise(activation, nameof(activation));
        NeuralOptions.Elementwise(outputActivation, nameof(outputActivation));
        if (beta is double weight && !(weight >= 0.0 && weight <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(beta), "Beta must be 0 or more, or null for the paper's weight.");
        }

        if (capacity is double limit && !(limit >= 0.0))
        {
            throw new ArgumentOutOfRangeException(nameof(capacity), "The capacity must be 0 or more, or null for no limit.");
        }

        if (scoreSamples < 0) throw new ArgumentOutOfRangeException(nameof(scoreSamples), "ScoreSamples must be 0 or more.");
        _latentDim = latentDim;
        _epochs = epochs;
        _learningRate = learningRate;
        _batchSize = batchSize;
        _beta = beta;
        _capacity = capacity;
        _activation = activation;
        _outputActivation = outputActivation;
        _batchNormalization = batchNormalization;
        _dropoutRate = dropoutRate;
        _weightDecay = weightDecay;
        _standardize = standardize;
        _scoreSamples = scoreSamples;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        var rows = NeuralOptions.FiniteRows(X);
        if (_batchNormalization && X.Rows < 2)
        {
            throw new ArgumentException("Batch normalization needs at least 2 rows. Turn it off to train on one row.", nameof(X));
        }

        _inputDim = X.Columns;
        (_dataMeans, _dataStds) = NeuralOptions.Scaling(rows, _standardize);
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        var network = VariationalNetwork<T>.Create(Blocks(), _random);
        double beta = _beta ?? 2.0 / _inputDim;
        double capacity = _capacity ?? double.PositiveInfinity;
        foreach (var batch in NeuralOptions.Batches(X.Rows, _batchSize, _epochs, _random))
        {
            network.Train(AnomalyTensorOps.SelectRows(input, batch), VariationalNetwork<T>.Noise(_random, batch.Length, _latentDim),
                _random, beta, capacity, _learningRate, _weightDecay);
        }

        _weights = network.Parameters;
        _runningStatistics = network.Statistics;
        SetThresholdFromContamination(Score(rows));
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        if (X.Columns != _inputDim)
        {
            throw new ArgumentException($"Input has {X.Columns} features, but model was fitted with {_inputDim} features.", nameof(X));
        }

        return Score(NeuralOptions.FiniteRows(X));
    }

    private Vector<T> Score(Tensor<T> rows)
    {
        if (_weights is not { } weights) throw new InvalidOperationException("Model not properly fitted.");
        var network = VariationalNetwork<T>.Restore(Blocks(), weights, _runningStatistics ?? new Vector<T>(0));
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        if (_scoreSamples == 0) return NeuralOptions.RowDistance(network.Reconstruct(input, null), input).ToVector();

        var distances = new List<Vector<T>>();
        for (int i = 0; i < _scoreSamples; i++)
        {
            var noise = VariationalNetwork<T>.RowNoise(input, _randomSeed, i, _latentDim);
            distances.Add(NeuralOptions.RowDistance(network.Reconstruct(input, noise), input).ToVector());
        }

        return AnomalyTensorOps.ElementwiseMean(distances);
    }

    private DenseBlock[][] Blocks() => VariationalNetwork<T>.Blocks(_inputDim, _encoderSizes, _latentDim, _decoderSizes,
        _activation, _outputActivation, _batchNormalization, _dropoutRate);

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width, so that saved values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(Blocks().Sum(part => part.Sum(b => b.ParameterCount)));
    }
}
