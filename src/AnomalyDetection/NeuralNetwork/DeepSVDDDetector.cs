using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Detects anomalies using Deep SVDD (Support Vector Data Description).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Deep SVDD trains a neural network to map normal data points close to
/// a hypersphere center in the output space. Anomalies are points that map far from this center.
/// It combines deep learning with the classic SVDD concept.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Optionally pretrain the network as the encoder of an autoencoder
/// 2. Fix the center at the network's mean output, with coordinates near 0 moved to 0.1 or -0.1
/// 3. Train the network to pull the training rows towards the center
/// 4. The anomaly score is the squared distance to the center
/// </para>
/// <para>
/// <b>When to use:</b>
/// - One-class classification with deep learning
/// - When you have only normal examples for training
/// - Complex, high-dimensional data
/// </para>
/// <para>
/// The network, its training and the defaults are those of PyOD's DeepSVDD. The paper's own experiments use image networks;
/// for the variant in the authors' code set pretrainEpochs, batchNormalization, activation (LeakyReLU) and embeddingActivation
/// (Identity). Setting nu gives the paper's soft boundary, which PyOD lacks.
/// </para>
/// <para>
/// Reference: Ruff, L., et al. (2018). "Deep One-Class Classification." ICML.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.SVM)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Deep One-Class Classification", "https://doi.org/10.48550/arXiv.1802.04365", Year = 2018, Authors = "Lukas Ruff, Robert A. Vandermeulen, Nico Görnitz, Lucas Deecke, Shoaib A. Siddiqui, Alexander Binder, Emmanuel Müller, Marius Kloft")]
public partial class DeepSVDDDetector<T> : AnomalyDetectorBase<T>
{
    private static readonly int[] DefaultHiddenSizes = { 64, 32 };

    // How far from 0 the coordinates of a center found from the data are kept
    private const double SmallestCenter = 0.1;
    // PyOD's small penalty on the length of every weight matrix
    private const double NormPenalty = 1e-6;

    /// <inheritdoc/>
    /// <remarks>Version 3: PyOD's network, training and defaults, and the soft boundary.</remarks>
    private protected override int ScoringVersion => 3;

    private readonly int[] _hiddenSizes;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly int _batchSize;
    private readonly ActivationFunction _activation;
    private readonly ActivationFunction _embeddingActivation;
    private readonly ActivationFunction _outputActivation;
    private readonly bool _useAutoencoder;
    private readonly bool _batchNormalization;
    private readonly double _dropoutRate;
    private readonly double _weightDecay;
    private readonly double? _nu;
    private readonly int _warmUpEpochs;
    private readonly int _pretrainEpochs;
    private readonly double[]? _givenCenter;
    private readonly bool _standardize;

    [TrainableParameter]
    private Vector<T>? _weights;
    [Buffer]
    private Vector<T>? _runningStatistics;
    [Buffer]
    private Vector<T>? _center;
    // What standardizes a row: training means and standard deviations, or zeros and ones
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;
    private double _radius;
    private int _inputDim;

    /// <summary>Gets the units of the layers; the last one is the width of the sphere's space.</summary>
    public IReadOnlyList<int> HiddenSizes => Array.AsReadOnly(_hiddenSizes);

    /// <summary>Gets whether the network goes on to reconstruct the row, and the sphere lies in the space of the rows.</summary>
    public bool UseAutoencoder => _useAutoencoder;

    /// <summary>Gets the share of rows the soft boundary may leave outside, or null for the one-class objective.</summary>
    public double? Nu => _nu;

    /// <summary>Gets the radius of the fitted sphere with a soft boundary; 0 for the one-class objective.</summary>
    public double Radius => _radius;

    /// <summary>
    /// Creates a new Deep SVDD anomaly detector.
    /// </summary>
    /// <param name="hiddenSizes">Units of the layers, the last being the width of the sphere's space. Null (the default) means 64 and 32.</param>
    /// <param name="epochs">Passes over the training rows. Default is 100.</param>
    /// <param name="learningRate">Adam's learning rate. Default is 0.0001.</param>
    /// <param name="batchSize">Rows per training step. Default is 32. An incomplete last batch is used too.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="activation">Activation of the hidden layers. Default is ReLU. Softmax is not supported.</param>
    /// <param name="outputActivation">Activation of the reconstruction with <paramref name="useAutoencoder"/>. Default is the sigmoid.</param>
    /// <param name="useAutoencoder">
    /// Whether a mirrored decoder follows the layers, the sphere surrounds the reconstructions, and the reconstruction error
    /// joins the loss. Default is false.
    /// </param>
    /// <param name="dropoutRate">Share of units dropped during training after every layer but the first and last, from 0 to below 1. Default is 0.2.</param>
    /// <param name="weightDecay">Adam's weight decay (an L2 penalty). Default is 5e-7.</param>
    /// <param name="nu">
    /// Null (the default) minimizes the mean squared distance to the center. A value above 0 and up to 1 trains the paper's soft
    /// boundary instead, a sphere that leaves about this share of the rows outside; the score is then the squared distance minus
    /// the squared radius, so rows above 0 lie outside.
    /// </param>
    /// <param name="warmUpEpochs">Epochs before the radius of a soft boundary is first set from the data, 0 or more. Default is 10.</param>
    /// <param name="pretrainEpochs">Epochs of training as an autoencoder before the center is set, 0 or more. Default is 0.</param>
    /// <param name="center">
    /// The center, one value per output, not all 0. Null (the default) takes the mean output of the network before training.
    /// </param>
    /// <param name="batchNormalization">Whether hidden layers normalize their batch, without a trained scale or shift. Default is false.</param>
    /// <param name="embeddingActivation">Activation of the last layer. Null (the default) uses <paramref name="activation"/>.</param>
    /// <param name="standardize">Whether to scale every column to mean 0 and standard deviation 1 first. Default is true.</param>
    /// <exception cref="ArgumentOutOfRangeException">A size, count, weight or rate is outside its range.</exception>
    /// <exception cref="ArgumentException">The center holds a value that is not finite, or only zeros.</exception>
    public DeepSVDDDetector(int[]? hiddenSizes = null, int epochs = 100, double learningRate = 0.0001, int batchSize = 32,
        double contamination = 0.1, int randomSeed = 42, ActivationFunction activation = ActivationFunction.ReLU,
        ActivationFunction outputActivation = ActivationFunction.Sigmoid, bool useAutoencoder = false, double dropoutRate = 0.2,
        double weightDecay = 5e-7, double? nu = null, int warmUpEpochs = 10, int pretrainEpochs = 0, double[]? center = null,
        bool batchNormalization = false, ActivationFunction? embeddingActivation = null, bool standardize = true)
        : base(contamination, randomSeed)
    {
        _hiddenSizes = NeuralOptions.Sizes(hiddenSizes, DefaultHiddenSizes, nameof(hiddenSizes));
        NeuralOptions.Training(epochs, learningRate, batchSize, dropoutRate, weightDecay);
        NeuralOptions.Elementwise(activation, nameof(activation));
        NeuralOptions.Elementwise(outputActivation, nameof(outputActivation));
        NeuralOptions.Elementwise(embeddingActivation ?? activation, nameof(embeddingActivation));
        if (nu is double share && !(share > 0.0 && share <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(nu), "Nu must be above 0 and at most 1, or null for the one-class objective.");
        }

        if (warmUpEpochs < 0) throw new ArgumentOutOfRangeException(nameof(warmUpEpochs), "WarmUpEpochs must be 0 or more.");
        if (pretrainEpochs < 0) throw new ArgumentOutOfRangeException(nameof(pretrainEpochs), "PretrainEpochs must be 0 or more.");
        if (center is not null)
        {
            if (center.Any(v => double.IsNaN(v) || double.IsInfinity(v)))
            {
                throw new ArgumentException("The center must hold only finite values.", nameof(center));
            }

            if (center.All(v => v == 0.0)) throw new ArgumentException(ZeroCenter, nameof(center));
        }

        _epochs = epochs;
        _learningRate = learningRate;
        _batchSize = batchSize;
        _activation = activation;
        _embeddingActivation = embeddingActivation ?? activation;
        _outputActivation = outputActivation;
        _useAutoencoder = useAutoencoder;
        _batchNormalization = batchNormalization;
        _dropoutRate = dropoutRate;
        _weightDecay = weightDecay;
        _nu = nu;
        _warmUpEpochs = warmUpEpochs;
        _pretrainEpochs = pretrainEpochs;
        _givenCenter = (double[]?)center?.Clone();
        _standardize = standardize;
    }

    // Proposition 1 of the paper
    private const string ZeroCenter = "The center must not be all zeros: a network with zero weights would map every row to it.";

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        var rows = NeuralOptions.FiniteRows(X);
        int outputs = _useAutoencoder ? X.Columns : _hiddenSizes[_hiddenSizes.Length - 1];
        if (_givenCenter is not null && _givenCenter.Length != outputs)
        {
            throw new ArgumentException($"The center has {_givenCenter.Length} values, but the network has {outputs} outputs.", nameof(X));
        }

        if (_batchNormalization && X.Rows < 2)
        {
            throw new ArgumentException("Batch normalization needs at least 2 rows. Turn it off to train on one row.", nameof(X));
        }

        _inputDim = X.Columns;
        (_dataMeans, _dataStds) = NeuralOptions.Scaling(rows, _standardize);
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        var network = DenseNetwork<T>.Create(Blocks(), _random);
        Pretrain(network, input);
        _center = _givenCenter is null ? FindCenter(network.Forward(input)) : AnomalyTensorOps.FromDoubles<T>(_givenCenter, outputs).ToVector();
        _radius = 0.0;
        double lowest = double.PositiveInfinity;
        for (int epoch = 0; epoch < _epochs; epoch++)
        {
            double total = 0.0;
            foreach (var picked in Batches(X.Rows, 1))
            {
                var batch = AnomalyTensorOps.SelectRows(input, picked);
                var output = network.Forward(batch, _random, out var pass);
                var (loss, gradient) = SphereObjective.Evaluate(output, _center, _nu is null ? null : _radius, _nu ?? 1.0,
                    _useAutoencoder ? batch : null);
                network.Backward(pass, gradient);
                network.Step(_learningRate, _weightDecay, normPenalty: NormPenalty);
                total += loss;
                if (_nu is double nu && epoch >= _warmUpEpochs)
                {
                    _radius = Quantile(AnomalyTensorOps.ToDoubles(
                        AiDotNetEngine.Current.TensorSqrt(SphereObjective.SquaredDistances(output, _center))), 1.0 - nu);
                }
            }

            // PyOD keeps the epoch with the lowest loss. Under a soft boundary the radius changes what the loss measures, so
            // the last epoch counts, as in the authors' code.
            if (_nu is null && !(total < lowest)) continue;
            lowest = total;
            _weights = network.Parameters;
            _runningStatistics = network.Statistics;
        }

        if (_weights is null || double.IsNaN(lowest) || double.IsInfinity(lowest))
        {
            throw new InvalidOperationException("The training diverged. Lower the learning rate.");
        }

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
        if (_weights is not { } weights || _center is not { } center) throw new InvalidOperationException("Model not properly fitted.");
        var network = DenseNetwork<T>.Restore(Blocks(), weights, _runningStatistics ?? new Vector<T>(0));
        var squared = SphereObjective.SquaredDistances(network.Forward(NeuralOptions.Scale(rows, _dataMeans, _dataStds)), center);
        return AiDotNetEngine.Current.TensorAddScalar(squared, NumOps.FromDouble(-_radius * _radius)).ToVector();
    }

    // Batch normalization cannot use a last batch of one row
    private IEnumerable<int[]> Batches(int rows, int epochs)
        => NeuralOptions.Batches(rows, _batchSize, epochs, _random, keepIncomplete: !_batchNormalization);

    // Trains the network to reconstruct the rows, through a decoder of its own unless it has one
    private void Pretrain(DenseNetwork<T> network, Tensor<T> input)
    {
        if (_pretrainEpochs == 0) return;
        var decoder = _useAutoencoder ? null : DenseNetwork<T>.Create(Decoder(ActivationFunction.Identity).ToArray(), _random);
        foreach (var picked in Batches(input.Shape[0], _pretrainEpochs))
        {
            var batch = AnomalyTensorOps.SelectRows(input, picked);
            var output = network.Forward(batch, _random, out var pass);
            if (decoder is null)
            {
                network.Backward(pass, SphereObjective.Reconstruction(output, batch).Gradient);
            }
            else
            {
                var reconstruction = decoder.Forward(output, _random, out var decoderPass);
                network.Backward(pass, decoder.Backward(decoderPass, SphereObjective.Reconstruction(reconstruction, batch).Gradient));
                decoder.Step(_learningRate, _weightDecay);
            }

            network.Step(_learningRate, _weightDecay);
        }
    }

    // The mean output, with coordinates near 0 moved away from it so that zero weights cannot reach the center
    internal static Vector<T> FindCenter(Tensor<T> outputs)
    {
        double[] center = AnomalyTensorOps.ToDoubles(AiDotNetEngine.Current.ReduceMean(outputs, new[] { 0 }, false));
        for (int i = 0; i < center.Length; i++)
        {
            if (center[i] != 0.0 && Math.Abs(center[i]) < SmallestCenter) center[i] = center[i] < 0.0 ? -SmallestCenter : SmallestCenter;
        }

        if (center.All(v => v == 0.0))
        {
            throw new InvalidOperationException(ZeroCenter + " The untrained network maps these rows to zeros, which happens when " +
                "all rows are equal. Pass a center, or data that varies.");
        }

        return AnomalyTensorOps.FromDoubles<T>(center, center.Length).ToVector();
    }

    // Linear interpolation between order statistics, as in NumPy
    internal static double Quantile(double[] values, double share)
    {
        Array.Sort(values);
        double position = share * (values.Length - 1);
        int below = (int)position;
        return below + 1 < values.Length ? values[below] + (position - below) * (values[below + 1] - values[below]) : values[below];
    }

    // Without biases, which could map every row to the center (Proposition 2 of the paper)
    private DenseBlock[] Blocks()
    {
        var blocks = new List<DenseBlock>();
        int inputs = _inputDim;
        for (int i = 0; i < _hiddenSizes.Length; i++)
        {
            bool last = i == _hiddenSizes.Length - 1;
            blocks.Add(new DenseBlock(inputs, _hiddenSizes[i], last ? _embeddingActivation : _activation, _batchNormalization && !last,
                i == 0 || last ? 0.0 : _dropoutRate, bias: false));
            inputs = _hiddenSizes[i];
        }

        if (_useAutoencoder) blocks.AddRange(Decoder(_outputActivation));
        return blocks.ToArray();
    }

    // The way back from the last layer to a row
    private IEnumerable<DenseBlock> Decoder(ActivationFunction outputActivation)
    {
        for (int i = _hiddenSizes.Length - 1; i > 0; i--)
        {
            yield return new DenseBlock(_hiddenSizes[i], _hiddenSizes[i - 1], _activation, _batchNormalization, _dropoutRate, bias: false);
        }

        yield return new DenseBlock(_hiddenSizes[0], _inputDim, outputActivation, bias: false);
    }

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width, so that saved values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(Blocks().Sum(b => b.ParameterCount));
    }
}
