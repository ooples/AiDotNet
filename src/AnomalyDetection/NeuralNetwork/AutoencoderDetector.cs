using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Implements an Autoencoder-based method for anomaly detection using reconstruction error.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> An autoencoder is a neural network that learns to compress data into
/// a smaller representation and then reconstruct it. Normal data can be reconstructed well,
/// but anomalies (which the autoencoder hasn't learned to represent) will have high reconstruction error.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Training an encoder-decoder network on the data
/// 2. For each data point, computing the reconstruction error (how different the output is from input)
/// 3. Points with high reconstruction error are likely anomalies
/// </para>
/// <para>
/// <b>When to use:</b> Autoencoder-based detection is particularly effective for:
/// - High-dimensional data
/// - Data with complex patterns
/// - When you want the detector to automatically learn important features
/// </para>
/// <para>
/// The network, its training and all defaults are those of PyOD's AutoEncoder: layers of 64 and 32 units and their mirror
/// image, each with batch normalization, ReLU and dropout, trained by Adam on standardized columns. The score is the
/// Euclidean distance between a standardized row and its reconstruction.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.Autoencoder)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Reducing the Dimensionality of Data with Neural Networks", "https://doi.org/10.1126/science.1127647")]
public partial class AutoencoderDetector<T> : AnomalyDetectorBase<T>
{
    private static readonly int[] DefaultHiddenSizes = { 64, 32 };

    /// <inheritdoc/>
    /// <remarks>Version 2: the distance to the reconstruction of a deep network (was the mean squared error of a shallow one).</remarks>
    private protected override int ScoringVersion => 2;

    private readonly int[] _hiddenSizes;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _batchSize;
    private readonly ActivationFunction _activation;
    private readonly bool _batchNormalization;
    private readonly double _dropoutRate;
    private readonly double _weightDecay;
    private readonly bool _standardize;

    // All weights and running statistics, in the order of DenseNetwork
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

    /// <summary>Gets the units of the encoder's layers; the decoder mirrors them.</summary>
    public IReadOnlyList<int> HiddenSizes => Array.AsReadOnly(_hiddenSizes);

    /// <summary>
    /// Gets the number of training epochs.
    /// </summary>
    public int Epochs => _epochs;

    /// <summary>
    /// Gets the learning rate.
    /// </summary>
    public double LearningRate => _learningRate;

    /// <summary>
    /// Creates a new Autoencoder-based anomaly detector.
    /// </summary>
    /// <param name="hiddenSizes">
    /// Units of the encoder's layers, narrowest last; the decoder mirrors them. Null (the default) means 64 and 32.
    /// </param>
    /// <param name="epochs">Passes over the training rows. Default is 10.</param>
    /// <param name="learningRate">Adam's learning rate. Default is 0.001.</param>
    /// <param name="batchSize">
    /// Rows per training step. Default is 32. An incomplete last batch is left out, unless it is the only one.
    /// </param>
    /// <param name="contamination">The expected proportion of anomalies in the data. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="activation">Activation of every layer but the last. Default is ReLU. Softmax is not supported.</param>
    /// <param name="batchNormalization">Whether every layer but the last normalizes its batch. Default is true.</param>
    /// <param name="dropoutRate">Share of units dropped during training, from 0 to below 1. Default is 0.2.</param>
    /// <param name="weightDecay">Adam's weight decay (an L2 penalty). Default is 1e-5.</param>
    /// <param name="standardize">Whether to scale every column to mean 0 and standard deviation 1 first. Default is true.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Start with the defaults. If the detector misses obvious anomalies, train for more epochs or make
    /// the last hidden size smaller, so that only the main patterns fit through the network.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">A size, count or rate is outside its range.</exception>
    public AutoencoderDetector(int[]? hiddenSizes = null, int epochs = 10, double learningRate = 0.001, int batchSize = 32,
        double contamination = 0.1, int randomSeed = 42, ActivationFunction activation = ActivationFunction.ReLU,
        bool batchNormalization = true, double dropoutRate = 0.2, double weightDecay = 1e-5, bool standardize = true)
        : base(contamination, randomSeed)
    {
        _hiddenSizes = NeuralOptions.Sizes(hiddenSizes, DefaultHiddenSizes, nameof(hiddenSizes));
        NeuralOptions.Training(epochs, learningRate, batchSize, dropoutRate, weightDecay);
        NeuralOptions.Elementwise(activation, nameof(activation));
        _epochs = epochs;
        _learningRate = learningRate;
        _batchSize = batchSize;
        _activation = activation;
        _batchNormalization = batchNormalization;
        _dropoutRate = dropoutRate;
        _weightDecay = weightDecay;
        _standardize = standardize;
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
        var input = Standardize(rows);
        var network = DenseNetwork<T>.Create(Blocks(), _random);
        foreach (var batch in NeuralOptions.Batches(X.Rows, _batchSize, _epochs, _random))
        {
            var target = AnomalyTensorOps.SelectRows(input, batch);
            var output = network.Forward(target, _random, out var pass);
            // The gradient of the mean squared error over all entries of the batch
            var gradient = Engine.TensorMultiplyScalar(Engine.TensorSubtract(output, target), NumOps.FromDouble(2.0 / target.Length));
            network.Backward(pass, gradient);
            network.Step(_learningRate, _weightDecay);
        }

        _weights = network.Parameters;
        _runningStatistics = network.Statistics;
        SetThresholdFromContamination(Score(rows));
        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X) => Score(CheckedRows(X));

    /// <summary>
    /// Gets the narrowest layer's output for every row.
    /// </summary>
    /// <param name="X">The input data matrix.</param>
    /// <returns>One row per input row, with as many columns as the last hidden size.</returns>
    public Matrix<T> Encode(Matrix<T> X) => Network().Forward(Standardize(CheckedRows(X)), _hiddenSizes.Length).ToMatrix();

    private Tensor<T> CheckedRows(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        if (X.Columns != _inputDim)
        {
            throw new ArgumentException($"Input has {X.Columns} features, but model was fitted with {_inputDim} features.", nameof(X));
        }

        return NeuralOptions.FiniteRows(X);
    }

    private Vector<T> Score(Tensor<T> rows)
    {
        var input = Standardize(rows);
        var difference = Engine.TensorSubtract(Network().Forward(input), input);
        return Engine.TensorSqrt(Engine.ReduceSum(Engine.TensorSquare(difference), new[] { 1 }, false)).ToVector();
    }

    private Tensor<T> Standardize(Tensor<T> rows)
    {
        if (_dataMeans is not { } means || _dataStds is not { } stds) throw new InvalidOperationException("Model not properly fitted.");
        return AnomalyTensorOps.DivideRow(AnomalyTensorOps.SubtractRow(rows, means.AsTensor()), stds.AsTensor());
    }

    private DenseNetwork<T> Network()
    {
        if (_weights is not { } weights) throw new InvalidOperationException("Model not properly fitted.");
        return DenseNetwork<T>.Restore(Blocks(), weights, _runningStatistics ?? new Vector<T>(0));
    }

    private List<DenseBlock> Blocks()
    {
        var blocks = new List<DenseBlock>();
        int inputs = _inputDim;
        foreach (int units in _hiddenSizes.Concat(Enumerable.Reverse(_hiddenSizes).Skip(1)))
        {
            blocks.Add(new DenseBlock(inputs, units, _activation, _batchNormalization, _dropoutRate, wideStart: true));
            inputs = units;
        }

        blocks.Add(new DenseBlock(inputs, _inputDim));
        return blocks;
    }

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width, so that saved values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(Blocks().Sum(b => b.ParameterCount));
    }
}
