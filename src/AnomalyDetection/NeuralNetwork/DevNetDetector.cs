using AiDotNet.Tensors.Engines;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.NeuralNetwork;

/// <summary>
/// Implements DevNet (Deep Anomaly Detection Network) for end-to-end anomaly scoring.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> DevNet learns to directly output anomaly scores using a deviation
/// network. It combines feature learning and anomaly scoring in a single network,
/// using reference points and deviation loss for training.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Learn feature representations through neural network
/// 2. Use Gaussian reference points to define normalcy
/// 3. Train with deviation loss to produce anomaly scores directly
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you want end-to-end anomaly scoring
/// - Tabular data with known anomaly labels (semi-supervised)
/// - When reconstruction-based methods don't work well
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Hidden dimensions: 64
/// - Output dimensions: 1
/// - Epochs: 50
/// - Learning rate: 0.001
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Pang, G., Shen, C., and van den Hengel, A. (2019).
/// "Deep Anomaly Detection with Deviation Networks." KDD.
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
    /// <inheritdoc/>
    /// <remarks>Version 1: the deviation loss of Pang et al. (2019) with the confidence margin, trained by RMSprop.</remarks>
    private protected override int ScoringVersion => 1;

    /// <inheritdoc/>
    private protected override string? RetrainReason(int savedVersion) =>
        "The network was trained towards random numbers instead of with the published deviation loss.";

    private readonly int _hiddenDim;
    private readonly int _epochs;
    private readonly double _learningRate;
    private readonly double _marginScale;

    // Size l of the N(0, 1) reference sample drawn per mini-batch (Pang et al. 2019, Algorithm 1).
    private const int ReferenceSampleSize = 5000;

    // Network weights
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _w1;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _b1;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _w2;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _b2;
    [AiDotNet.Attributes.TrainableParameter]
    private Matrix<T>? _w3;
    [AiDotNet.Attributes.TrainableParameter]
    private Vector<T>? _b3;

    // Reference statistics (initialized in Fit, default to zero before that)
    private T _refMean;
    private T _refStd;
    private int _inputDim;

    // Normalization parameters
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;

    /// <summary>
    /// Gets the hidden dimensions.
    /// </summary>
    public int HiddenDim => _hiddenDim;

    /// <summary>
    /// Creates a new DevNet anomaly detector.
    /// </summary>
    /// <param name="hiddenDim">Dimensions of hidden layers. Default is 64.</param>
    /// <param name="epochs">Number of training epochs. Default is 50.</param>
    /// <param name="learningRate">Learning rate. Default is 0.001.</param>
    /// <param name="marginScale">Scale for deviation margin. Default is 5.0.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public DevNetDetector(int hiddenDim = 64, int epochs = 50,
        double learningRate = 0.001, double marginScale = 5.0,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (hiddenDim < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hiddenDim),
                "Hidden dimensions must be at least 1. Recommended is 64.");
        }

        if (epochs < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(epochs),
                "Epochs must be at least 1. Recommended is 50.");
        }

        if (learningRate <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(learningRate),
                "Learning rate must be positive. Recommended is 0.001.");
        }

        if (!(marginScale > 0) || double.IsInfinity(marginScale))
        {
            throw new ArgumentOutOfRangeException(nameof(marginScale),
                "Margin scale must be a finite positive number. Recommended is 5.0.");
        }

        _hiddenDim = hiddenDim;
        _epochs = epochs;
        _learningRate = learningRate;
        _marginScale = marginScale;

        // Initialize reference statistics to default values (will be set in Fit)
        _refMean = NumOps.Zero;
        _refStd = NumOps.One;
    }

    /// <summary>
    /// Gets the confidence margin <c>a</c> of the deviation loss: labeled anomalies are pushed to a deviation of at
    /// least <c>a</c> reference standard deviations above the reference mean.
    /// </summary>
    public double MarginScale => _marginScale;

    /// <inheritdoc/>
    /// <remarks>
    /// Without labels every training row is treated as unlabeled (normal), so the deviation loss only pulls the
    /// scores towards the reference mean. DevNet is a weakly supervised method; use
    /// <see cref="Fit(Matrix{T}, Vector{T})"/> with the few labeled anomalies it is designed for.
    /// </remarks>
    public override void Fit(Matrix<T> X) => FitCore(X, null);

    /// <summary>
    /// Fits the deviation network with a few labeled anomalies (Pang et al. 2019; pyod <c>DevNet.fit(X, y)</c>).
    /// </summary>
    /// <param name="X">The training rows.</param>
    /// <param name="labels">One label per row: 1 for a labeled anomaly, 0 for an unlabeled (assumed normal) row.</param>
    /// <exception cref="ArgumentException">The label count differs from the row count, or a label is not 0 or 1.</exception>
    public void Fit(Matrix<T> X, Vector<T> labels)
    {
        if (labels is null)
        {
            throw new ArgumentNullException(nameof(labels));
        }

        ValidateInput(X);
        if (labels.Length != X.Rows)
        {
            throw new ArgumentException($"Expected {X.Rows} labels (one per row) but got {labels.Length}.", nameof(labels));
        }

        // Compared in T itself: narrowing to float first would accept 1.00000001 or 1e-50 as binary labels.
        var flags = new bool[labels.Length];
        var comparer = System.Collections.Generic.EqualityComparer<T>.Default;
        T zero = NumOps.Zero;
        T one = NumOps.One;
        var span = labels.AsSpan();
        for (int i = 0; i < span.Length; i++)
        {
            bool isOne = comparer.Equals(span[i], one);
            if (!isOne && !comparer.Equals(span[i], zero))
            {
                throw new ArgumentException(
                    $"Label {i} is {span[i]}; DevNet labels must be exactly 1 (labeled anomaly) or 0 (unlabeled).", nameof(labels));
            }

            flags[i] = isOne;
        }

        FitCore(X, flags);
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The expected output is used as the DevNet labels (1 = labeled anomaly, 0 = unlabeled) when it has one value
    /// per row; otherwise the detector is fitted without labels.
    /// </remarks>
    public override void Train(Matrix<T> input, Vector<T> expectedOutput)
    {
        if (input is null)
        {
            throw new ArgumentNullException(nameof(input));
        }

        using var noArena = AiDotNet.Tensors.Helpers.TensorArena.Suspend();
        if (expectedOutput is not null && expectedOutput.Length > 0 && expectedOutput.Length == input.Rows)
        {
            Fit(input, expectedOutput);
        }
        else
        {
            Fit(input);
        }
    }

    private void FitCore(Matrix<T> X, bool[]? anomalyLabels)
    {
        ValidateInput(X);
        _ = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));

        _inputDim = X.Columns;

        // Normalize data
        var (normalizedData, means, stds) = NormalizeData(X);
        _dataMeans = means;
        _dataStds = stds;

        // Scores are deviations from the N(0, 1) prior of normal scores
        _refMean = NumOps.Zero;
        _refStd = NumOps.One;

        // Initialize weights
        InitializeWeights();

        // Train network with the deviation loss
        Train(normalizedData, anomalyLabels);

        // Calculate scores for training data
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    private (Matrix<T> normalized, Vector<T> means, Vector<T> stds) NormalizeData(Matrix<T> data)
    {
        // Per-feature mean and population std (std below 1e-10 replaced by 1), then (x - mean) / std
        var engine = Engine;
        var values = AnomalyTensorOps.ToTensor(data);
        var (std, mean) = engine.TensorStdMean(values, new[] { 0 }, 0, false);
        var tiny = engine.TensorLessThan(std, NumOps.FromDouble(1e-10));
        var stds = engine.TensorWhere(tiny, Tensor<T>.CreateOnes(new[] { data.Columns }), std);
        var normalized = AnomalyTensorOps.DivideRow(AnomalyTensorOps.SubtractRow(values, mean), stds);
        return (normalized.ToMatrix(), mean.ToVector(), stds.ToVector());
    }

    /// <inheritdoc/>
    /// <remarks>Allocates the weights with the restored input width so the saved parameter values can be loaded into a fresh instance.</remarks>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _w1 is null)
        {
            InitializeWeights();
        }
    }

    private void InitializeWeights()
    {
        double scale1 = Math.Sqrt(2.0 / (_inputDim + _hiddenDim));
        double scale2 = Math.Sqrt(2.0 / (_hiddenDim + _hiddenDim));
        double scale3 = Math.Sqrt(2.0 / (_hiddenDim + 1));

        // Biases start at zero
        _w1 = InitializeMatrix(_inputDim, _hiddenDim, scale1);
        _b1 = new Vector<T>(_hiddenDim);
        _w2 = InitializeMatrix(_hiddenDim, _hiddenDim, scale2);
        _b2 = new Vector<T>(_hiddenDim);
        _w3 = InitializeMatrix(_hiddenDim, 1, scale3);
        _b3 = new Vector<T>(1);
    }

    private Matrix<T> InitializeMatrix(int rows, int cols, double scale)
    {
        var matrix = new Matrix<T>(rows, cols);
        SeededNoiseTensors.WriteStandardNormal(matrix.AsWritableSpan(), _random, scale);
        return matrix;
    }

    private void Train(Matrix<T> data, bool[]? anomalyLabels)
    {
        if (_w1 == null || _b1 == null || _w2 == null || _b2 == null || _w3 == null || _b3 == null)
        {
            throw new InvalidOperationException("Weights not initialized.");
        }

        var engine = Engine;
        int n = data.Rows;
        int batchSize = Math.Min(64, n);
        var values = AnomalyTensorOps.ToTensor(data);

        var anomalies = new List<int>();
        var unlabeled = new List<int>();
        for (int i = 0; i < n; i++)
        {
            if (anomalyLabels is not null && anomalyLabels[i])
            {
                anomalies.Add(i);
            }
            else
            {
                unlabeled.Add(i);
            }
        }

        bool weaklySupervised = anomalies.Count > 0 && unlabeled.Count > 0;
        T lr = NumOps.FromDouble(_learningRate);

        // RMSprop (alpha 0.99, eps 1e-8, weight decay 1e-6), the optimizer of the reference implementation
        var state = new RmsPropState(engine, NumOps);

        // Scalars used inside the batch loop, converted to T once: the margin a, and the batch sizes that occur
        // (full batches and the final partial batch of an unsupervised epoch).
        T margin = NumOps.FromDouble(_marginScale);
        T fullBatchCount = NumOps.FromDouble(batchSize);
        T lastBatchCount = NumOps.FromDouble(n % batchSize == 0 ? batchSize : n % batchSize);

        for (int epoch = 0; epoch < _epochs; epoch++)
        {
            var indices = Enumerable.Range(0, n).OrderBy(_ => _random.NextDouble()).ToArray();

            for (int batch = 0; batch < n; batch += batchSize)
            {
                int actualBatchSize = Math.Min(batchSize, n - batch);
                var batchRows = new int[actualBatchSize];
                var batchIsAnomaly = new float[actualBatchSize];
                if (weaklySupervised)
                {
                    // Balanced mini-batch (Algorithm 1): half unlabeled rows, half labeled anomalies, drawn with
                    // replacement so the few labeled anomalies appear in every batch
                    for (int i = 0; i < actualBatchSize; i++)
                    {
                        bool anomaly = i >= actualBatchSize / 2;
                        var pool = anomaly ? anomalies : unlabeled;
                        batchRows[i] = pool[_random.Next(pool.Count)];
                        batchIsAnomaly[i] = anomaly ? 1f : 0f;
                    }
                }
                else
                {
                    Array.Copy(indices, batch, batchRows, 0, actualBatchSize);
                    for (int i = 0; i < actualBatchSize; i++)
                    {
                        batchIsAnomaly[i] = anomalyLabels is not null && anomalyLabels[batchRows[i]] ? 1f : 0f;
                    }
                }

                var x = AnomalyTensorOps.SelectRows(values, batchRows);
                var (h1, h2, score) = Forward(x);

                // Reference mean and (unbiased) std of l = 5000 draws from the N(0, 1) prior of normal scores
                var reference = SeededNoiseTensors.StandardNormal<T>(new[] { ReferenceSampleSize }, _random);
                var (refStdT, refMeanT) = engine.TensorStdMean(reference, new[] { 0 }, 1, false);
                T refMean = refMeanT.AsSpan()[0];
                T refStd = refStdT.AsSpan()[0];

                // Deviation loss (Pang et al. 2019, eq. 3; pyod deviation_loss), averaged over the batch:
                //   L = mean[(1 - y) |dev| + y max(0, a - dev)],  dev = (phi(x) - mu_R) / sigma_R
                // dL/dphi = [(1 - y) sign(dev) - y 1{dev < a}] / (sigma_R * batch)
                var yValues = new T[actualBatchSize];
                NumOps.FromFloatSpan(batchIsAnomaly, yValues);
                var y = new Tensor<T>(yValues, new[] { actualBatchSize, 1 });
                var dev = engine.TensorDivideScalar(engine.TensorSubtractScalar(score, refMean), refStd);
                var inlierGrad = engine.TensorMultiply(engine.TensorSign(dev), engine.TensorSubtractScalar(y, NumOps.One));
                var belowMargin = engine.TensorLessThan(dev, margin);
                var outlierGrad = engine.TensorMultiply(y, belowMargin);
                // inlierGrad currently holds sign(dev) * (y - 1) = -(1 - y) sign(dev)
                T batchCount = actualBatchSize == batchSize ? fullBatchCount : lastBatchCount;
                var dScore = engine.TensorDivideScalar(
                    engine.TensorDivideScalar(engine.TensorNegate(engine.TensorAdd(inlierGrad, outlierGrad)), refStd),
                    batchCount);

                var w2 = Tensor<T>.FromMatrix(_w2);
                var w3 = Tensor<T>.FromMatrix(_w3);
                var dW3 = engine.TensorMatMul(engine.TensorTranspose(h2), dScore);
                var dB3 = engine.ReduceSum(dScore, new[] { 0 }, false);
                var dH2 = engine.TensorMultiply(engine.TensorMatMul(dScore, engine.TensorTranspose(w3)),
                    engine.TensorGreaterThan(h2, NumOps.Zero));
                var dW2 = engine.TensorMatMul(engine.TensorTranspose(h1), dH2);
                var dB2 = engine.ReduceSum(dH2, new[] { 0 }, false);
                var dH1 = engine.TensorMultiply(engine.TensorMatMul(dH2, engine.TensorTranspose(w2)),
                    engine.TensorGreaterThan(h1, NumOps.Zero));
                var dW1 = engine.TensorMatMul(engine.TensorTranspose(x), dH1);
                var dB1 = engine.ReduceSum(dH1, new[] { 0 }, false);

                _w1 = state.Step(0, Tensor<T>.FromMatrix(_w1), dW1, lr).ToMatrix();
                _b1 = state.Step(1, _b1.AsTensor(), dB1, lr).ToVector();
                _w2 = state.Step(2, w2, dW2, lr).ToMatrix();
                _b2 = state.Step(3, _b2.AsTensor(), dB2, lr).ToVector();
                _w3 = state.Step(4, w3, dW3, lr).ToMatrix();
                _b3 = state.Step(5, _b3.AsTensor(), dB3, lr).ToVector();
            }
        }
    }

    // torch.optim.RMSprop(alpha=0.99, eps=1e-8, weight_decay=1e-6) over the six parameter tensors:
    //   g += wd * w;  v = alpha v + (1 - alpha) g^2;  w -= lr g / (sqrt(v) + eps)
    private sealed class RmsPropState
    {
        private readonly AiDotNet.Tensors.Engines.IEngine _engine;
        private readonly INumericOperations<T> _ops;
        private readonly Tensor<T>?[] _squareAverages = new Tensor<T>?[6];

        public RmsPropState(AiDotNet.Tensors.Engines.IEngine engine, INumericOperations<T> ops)
        {
            _engine = engine;
            _ops = ops;
        }

        public Tensor<T> Step(int slot, Tensor<T> weights, Tensor<T> gradient, T lr)
        {
            var g = _engine.TensorAdd(gradient, _engine.TensorMultiplyScalar(weights, _ops.FromDouble(1e-6)));
            var g2 = _engine.TensorMultiplyScalar(_engine.TensorSquare(g), _ops.FromDouble(0.01));
            var previous = _squareAverages[slot];
            var v = previous is null ? g2 : _engine.TensorAdd(_engine.TensorMultiplyScalar(previous, _ops.FromDouble(0.99)), g2);
            _squareAverages[slot] = v;
            var denom = _engine.TensorAddScalar(_engine.TensorSqrt(v), _ops.FromDouble(1e-8));
            return _engine.TensorSubtract(weights, _engine.TensorMultiplyScalar(_engine.TensorDivide(g, denom), lr));
        }
    }

    // Batched forward pass: h1 = ReLU(x W1 + b1), h2 = ReLU(h1 W2 + b2), score = h2 W3 + b3 ([rows, 1], linear).
    private (Tensor<T> h1, Tensor<T> h2, Tensor<T> score) Forward(Tensor<T> x)
    {
        var w1 = _w1;
        var b1 = _b1;
        var w2 = _w2;
        var b2 = _b2;
        var w3 = _w3;
        var b3 = _b3;
        if (w1 == null || b1 == null || w2 == null || b2 == null || w3 == null || b3 == null)
        {
            throw new InvalidOperationException("Weights not initialized.");
        }

        var engine = Engine;
        int rows = x.Shape[0];
        var h1 = engine.TensorMax(engine.TensorAdd(engine.TensorMatMul(x, Tensor<T>.FromMatrix(w1)),
            AnomalyTensorOps.BroadcastRow(b1.AsTensor(), rows)), NumOps.Zero);
        var h2 = engine.TensorMax(engine.TensorAdd(engine.TensorMatMul(h1, Tensor<T>.FromMatrix(w2)),
            AnomalyTensorOps.BroadcastRow(b2.AsTensor(), rows)), NumOps.Zero);
        var score = engine.TensorAdd(engine.TensorMatMul(h2, Tensor<T>.FromMatrix(w3)),
            AnomalyTensorOps.BroadcastRow(b3.AsTensor(), rows));
        return (h1, h2, score);
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);
        _ = AnomalyTensorOps.ToFiniteDoubles(AnomalyTensorOps.ToTensor(X), nameof(X));

        var dataMeans = _dataMeans;
        var dataStds = _dataStds;
        if (dataMeans == null || dataStds == null)
        {
            throw new InvalidOperationException("Model not properly fitted. Normalization parameters missing.");
        }

        if (X.Columns != _inputDim)
        {
            throw new ArgumentException($"Expected {_inputDim} features but got {X.Columns}.", nameof(X));
        }

        // Anomaly score |score - refMean| of the normalized rows (higher = more anomalous)
        var engine = Engine;
        var normalized = AnomalyTensorOps.DivideRow(
            AnomalyTensorOps.SubtractRow(AnomalyTensorOps.ToTensor(X), dataMeans.AsTensor()), dataStds.AsTensor());
        var (_, _, score) = Forward(normalized);
        return engine.TensorAbs(engine.TensorSubtractScalar(engine.Reshape(score, new[] { X.Rows }), _refMean)).ToVector();
    }
}
