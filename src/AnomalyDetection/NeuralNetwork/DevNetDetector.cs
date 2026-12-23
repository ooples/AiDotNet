using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Detects anomalies with a deviation network (DevNet), which learns anomaly scores from a few labeled anomalies.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Often you know a handful of anomalies, such as confirmed frauds, and have many rows nobody has
/// checked. DevNet uses both: it learns a score that stays near 0 for the unchecked rows and is high for the known
/// anomalies, and so also for rows like them.
/// </para>
/// <para>
/// How it trains:
/// 1. Each batch takes one half from the labeled anomalies and the other half from the unlabeled rows
/// 2. A sample of normal reference scores is drawn from the standard normal distribution
/// 3. The deviation loss pulls the scores of unlabeled rows to the mean of the reference, and pushes those of labeled
/// anomalies at least <see cref="MarginScale"/> standard deviations above it
/// </para>
/// <para>
/// The scores read like standard normal values: the paper calls a row anomalous with a confidence of 97.5% if its score is
/// above 1.96. <c>Predict</c> uses the expected share of anomalies instead, as all detectors do.
/// </para>
/// <para>
/// The network, its training and the defaults are those of the paper's experiments. Scaling the columns is this library's
/// choice; the paper doesn't mention it.
/// </para>
/// <para>
/// Reference: Pang, G., Shen, C., and van den Hengel, A. (2019). "Deep Anomaly Detection with Deviation Networks." KDD.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Deep Anomaly Detection with Deviation Networks", "https://doi.org/10.1145/3292500.3330871", Year = 2019, Authors = "Guansong Pang, Chunhua Shen, Anton van den Hengel")]
public partial class DevNetDetector<T> : AnomalyDetectorBase<T>
{
    private static readonly int[] DefaultHiddenSizes = { 20 };

    /// <inheritdoc/>
    /// <remarks>Version 2: the network, batches, penalty and defaults of the paper.</remarks>
    private protected override int ScoringVersion => 2;

    private readonly int[] _hiddenSizes;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly double _marginScale;
    private readonly int _batchSize;
    private readonly int _batchesPerEpoch;
    private readonly int _referenceSamples;
    private readonly double _weightDecay;
    private readonly bool _standardize;

    [TrainableParameter]
    private Vector<T>? _weights;
    // What standardizes a row: training means and standard deviations, or zeros and ones
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;
    private int _inputDim;

    /// <summary>Gets the units of the hidden layers. Empty means that the score is a linear function of the row.</summary>
    public IReadOnlyList<int> HiddenSizes => Array.AsReadOnly(_hiddenSizes);

    /// <summary>
    /// Gets the margin of the deviation loss: how many standard deviations of the reference scores labeled anomalies are
    /// pushed above their mean.
    /// </summary>
    public double MarginScale => _marginScale;

    /// <summary>Creates a new DevNet anomaly detector.</summary>
    /// <param name="hiddenSizes">
    /// Units of the hidden ReLU layers. Null (the default) means one layer of 20. The paper's deeper network is 1000, 250 and
    /// 20, and an empty list is its linear variant.
    /// </param>
    /// <param name="epochs">Number of epochs. Default is 50.</param>
    /// <param name="learningRate">RMSprop's learning rate. Default is 0.001.</param>
    /// <param name="marginScale">The margin of the deviation loss. Default is 5.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    /// <param name="batchSize">Rows per training step, at least 2. Default is 512. Rows are drawn with replacement.</param>
    /// <param name="batchesPerEpoch">Training steps per epoch. Default is 20.</param>
    /// <param name="referenceSamples">Reference scores drawn for every step, at least 2. Default is 5000.</param>
    /// <param name="weightDecay">
    /// Weight of the squared weights of the hidden layers in the loss. Default is 0.01. The output layer and the biases have
    /// no penalty.
    /// </param>
    /// <param name="standardize">Whether to scale every column to mean 0 and standard deviation 1 first. Default is true.</param>
    /// <exception cref="ArgumentOutOfRangeException">A size, count, weight or rate is outside its range.</exception>
    public DevNetDetector(int[]? hiddenSizes = null, int epochs = 50, double learningRate = 0.001, double marginScale = 5.0,
        double contamination = 0.1, int randomSeed = 42, int batchSize = 512, int batchesPerEpoch = 20,
        int referenceSamples = 5000, double weightDecay = 0.01, bool standardize = true)
        : base(contamination, randomSeed)
    {
        _hiddenSizes = NeuralOptions.Sizes(hiddenSizes, DefaultHiddenSizes, nameof(hiddenSizes), allowNone: true);
        NeuralOptions.Training(epochs, learningRate, batchSize, 0.0, weightDecay);
        if (batchSize < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(batchSize), "A batch needs a labeled anomaly and an unlabeled row, so at least 2 rows.");
        }

        if (!(marginScale > 0.0 && marginScale <= double.MaxValue))
        {
            throw new ArgumentOutOfRangeException(nameof(marginScale), "The margin must be positive and finite.");
        }

        if (batchesPerEpoch < 1) throw new ArgumentOutOfRangeException(nameof(batchesPerEpoch), "An epoch needs at least 1 batch.");
        if (referenceSamples < 2)
        {
            throw new ArgumentOutOfRangeException(nameof(referenceSamples), "A standard deviation needs at least 2 reference scores.");
        }

        _epochs = epochs;
        _learningRate = learningRate;
        _marginScale = marginScale;
        _batchSize = batchSize;
        _batchesPerEpoch = batchesPerEpoch;
        _referenceSamples = referenceSamples;
        _weightDecay = weightDecay;
        _standardize = standardize;
    }

    /// <summary>Fits the detector without labels.</summary>
    /// <param name="X">The training rows.</param>
    /// <remarks>
    /// All scores are only pulled towards 0 then, which says little about anomalies. DevNet needs at least one labeled
    /// anomaly to learn from: use <see cref="Fit(Matrix{T}, Vector{T})"/>.
    /// </remarks>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        FitRows(X, new bool[X.Rows]);
    }

    /// <summary>Fits the detector with a few labeled anomalies.</summary>
    /// <param name="X">The training rows.</param>
    /// <param name="labels">One label per row: 1 for a known anomaly, 0 for a row without a label.</param>
    /// <exception cref="ArgumentNullException">The labels are null.</exception>
    /// <exception cref="ArgumentException">
    /// The number of labels differs from the number of rows, a label is not 0 or 1, or every row is a labeled anomaly.
    /// </exception>
    public void Fit(Matrix<T> X, Vector<T> labels)
    {
        if (labels is null) throw new ArgumentNullException(nameof(labels));
        ValidateInput(X);
        if (labels.Length != X.Rows)
        {
            throw new ArgumentException($"There are {X.Rows} rows but {labels.Length} labels.", nameof(labels));
        }

        double[] values = AnomalyTensorOps.ToDoubles(labels.AsTensor());
        int wrong = Array.FindIndex(values, v => v != 0.0 && v != 1.0);
        if (wrong >= 0)
        {
            throw new ArgumentException($"Label {wrong} is neither 1 (a known anomaly) nor 0 (no label).", nameof(labels));
        }

        FitRows(X, Array.ConvertAll(values, v => v == 1.0));
    }

    /// <summary>Fits the detector, with the expected output as labels if it has one value per row.</summary>
    /// <param name="input">The training rows.</param>
    /// <param name="expectedOutput">1 for a known anomaly and 0 for a row without a label, or empty for no labels.</param>
    public override void Train(Matrix<T> input, Vector<T> expectedOutput)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        if (expectedOutput is null || expectedOutput.Length == 0)
        {
            Fit(input);
        }
        else
        {
            Fit(input, expectedOutput);
        }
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

    private void FitRows(Matrix<T> X, bool[] labeled)
    {
        var rows = NeuralOptions.FiniteRows(X);
        int[] anomalies = Enumerable.Range(0, labeled.Length).Where(i => labeled[i]).ToArray();
        int[] unlabeled = Enumerable.Range(0, labeled.Length).Where(i => !labeled[i]).ToArray();
        if (unlabeled.Length == 0)
        {
            throw new ArgumentException("Every row is a labeled anomaly. DevNet also needs rows without a label.", nameof(X));
        }

        _inputDim = X.Columns;
        (_dataMeans, _dataStds) = NeuralOptions.Scaling(rows, _standardize);
        var input = NeuralOptions.Scale(rows, _dataMeans, _dataStds);
        var blocks = Blocks();
        var weights = StartingWeights(blocks, _random);
        var penalty = Penalty(blocks, _weightDecay);
        var steps = new RootMeanSquareSteps<T>(_learningRate);

        // Half of a batch comes from the labeled anomalies. They are few, so rows are drawn with replacement.
        int known = anomalies.Length == 0 ? 0 : _batchSize / 2;
        var picked = new int[_batchSize];
        var isAnomaly = new bool[_batchSize];
        for (int i = 0; i < known; i++) isAnomaly[i] = true;
        for (int step = 0; step < _epochs * (long)_batchesPerEpoch; step++)
        {
            for (int i = 0; i < _batchSize; i++)
            {
                picked[i] = i < known ? anomalies[_random.Next(anomalies.Length)] : unlabeled[_random.Next(unlabeled.Length)];
            }

            var (mean, deviation) = DeviationLoss.Reference(_referenceSamples, _random);
            weights = TrainingStep(blocks, weights, penalty, steps, AnomalyTensorOps.SelectRows(input, picked), isAnomaly, mean,
                deviation, _marginScale, _random);
        }

        if (AnomalyTensorOps.ToDoubles(weights.AsTensor()).Any(w => double.IsNaN(w) || double.IsInfinity(w)))
        {
            throw new InvalidOperationException("The training diverged. Lower the learning rate.");
        }

        _weights = weights;
        SetThresholdFromContamination(Score(rows));
        _isFitted = true;
    }

    /// <summary>The weights after one step of RMSprop on a batch.</summary>
    internal static Vector<T> TrainingStep(DenseBlock[] blocks, Vector<T> weights, Tensor<T> penalty, RootMeanSquareSteps<T> steps,
        Tensor<T> batch, bool[] isAnomaly, double mean, double deviation, double margin, Random random)
    {
        var network = DenseNetwork<T>.Restore(blocks, weights, new Vector<T>(0));
        var output = network.Forward(batch, random, out var pass);
        var (_, slopes) = DeviationLoss.Evaluate(AnomalyTensorOps.ToDoubles(output), isAnomaly, mean, deviation, margin);
        network.Backward(pass, AnomalyTensorOps.FromDoubles<T>(slopes, slopes.Length, 1));
        var engine = AiDotNetEngine.Current;
        var gradient = engine.TensorAdd(network.TakeGradients().AsTensor(), engine.TensorMultiply(penalty, weights.AsTensor()));
        return steps.Step(weights, gradient);
    }

    /// <summary>Glorot's uniform weights and zero biases.</summary>
    internal static Vector<T> StartingWeights(DenseBlock[] blocks, Random random)
    {
        var weights = new double[blocks.Sum(b => b.ParameterCount)];
        int start = 0;
        foreach (var block in blocks)
        {
            double bound = Math.Sqrt(6.0 / (block.Inputs + block.Outputs));
            for (int i = 0; i < block.Inputs * block.Outputs; i++) weights[start + i] = bound * (2.0 * random.NextDouble() - 1.0);
            start += block.ParameterCount;
        }

        return AnomalyTensorOps.FromDoubles<T>(weights, weights.Length).ToVector();
    }

    /// <summary>What each weight is multiplied by to get the penalty's gradient: 0 for biases and the output layer.</summary>
    internal static Tensor<T> Penalty(DenseBlock[] blocks, double weightDecay)
    {
        var factors = new double[blocks.Sum(b => b.ParameterCount)];
        int start = 0;
        for (int layer = 0; layer < blocks.Length - 1; layer++)
        {
            for (int i = 0; i < blocks[layer].Inputs * blocks[layer].Outputs; i++) factors[start + i] = 2.0 * weightDecay;
            start += blocks[layer].ParameterCount;
        }

        return AnomalyTensorOps.FromDoubles<T>(factors, factors.Length);
    }

    private Vector<T> Score(Tensor<T> rows)
    {
        if (_weights is not { } weights) throw new InvalidOperationException("Model not properly fitted.");
        var output = DenseNetwork<T>.Restore(Blocks(), weights, new Vector<T>(0))
            .Forward(NeuralOptions.Scale(rows, _dataMeans, _dataStds));
        return AiDotNetEngine.Current.Reshape(output, new[] { rows.Shape[0] }).ToVector();
    }

    private DenseBlock[] Blocks()
    {
        var blocks = new List<DenseBlock>();
        int inputs = _inputDim;
        foreach (int units in _hiddenSizes)
        {
            blocks.Add(new DenseBlock(inputs, units, ActivationFunction.ReLU));
            inputs = units;
        }

        blocks.Add(new DenseBlock(inputs, 1));
        return blocks.ToArray();
    }

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width, so that saved values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(Blocks().Sum(b => b.ParameterCount));
    }
}
