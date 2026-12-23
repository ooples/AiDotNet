using AiDotNet.AnomalyDetection.NeuralNetwork;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TimeSeries;

/// <summary>
/// Detects anomalies in a time series with the Anomaly Transformer.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A transformer learns to rebuild windows of the series. While doing so, every time point pays attention to
/// other time points. A normal point finds related points all over the window; an anomaly mostly relates to its direct neighbours.
/// The difference between the learned attention and a bell curve around the point, the association discrepancy, is therefore small
/// for anomalies. The score is high for points that are both badly rebuilt and have a small discrepancy.
/// </para>
/// <para>
/// Rows are time points in order, columns are the measured variables. A window's score is
/// softmax(-temperature * discrepancy) times the squared error of every time point, with the softmax over the window.
/// </para>
/// <para>
/// <b>Three published versions</b> exist, chosen with <see cref="AnomalyTransformerVariant"/>. Every setting left at null takes the
/// value of the variant, and any setting you give wins over it:
/// </para>
/// <list type="table">
/// <listheader><term>Setting</term><description>Paper, AuthorsCode, PyOD</description></listheader>
/// <item><term>modelDim, numHeads, numLayers, seqLength</term><description>512, 8, 3, 100 in all</description></item>
/// <item><term>step</term><description>seqLength (windows do not overlap), 1, 1</description></item>
/// <item><term>epochs</term><description>10, 3, 10</description></item>
/// <item><term>batchSize</term><description>32, 256, 32</description></item>
/// <item><term>learningRate</term><description>0.0001 in all</description></item>
/// <item><term>learningRateDecay</term><description>0.5, 0.5, 1</description></item>
/// <item><term>associationWeight</term><description>3 in all</description></item>
/// <item><term>dropoutRate</term><description>0, 0, 0.1</description></item>
/// <item><term>feedForwardDim</term><description>512, 512, 4 * modelDim</description></item>
/// <item><term>temperature</term><description>1, 50, 1</description></item>
/// <item><term>contamination</term><description>0.01, 0.01, 0.1</description></item>
/// <item><term>validationFraction</term><description>0.2, 0, 0</description></item>
/// <item><term>patience</term><description>3, none, none</description></item>
/// <item><term>standardize</term><description>true, true, false</description></item>
/// </list>
/// <para>
/// The paper gives the first four, epochs, batch size, learning rate, association weight, window step, contamination and the share of
/// the validation rows. It says nothing of the feed-forward width, dropout, the decay of the learning rate, the patience and
/// standardizing, which come from the authors' program. Its temperature of 1 is equation 6, which has no temperature.
/// </para>
/// <para>
/// The published network is large and slow to train without a graphics card. For a small and much faster one, set for example
/// modelDim: 64, numHeads: 4, numLayers: 1 and feedForwardDim: 256.
/// </para>
/// <para>
/// <b>Short series:</b> the paper trains on tens of thousands of time points. With a few hundred, its score
/// can hide a plain spike: in runs of the reference programs with 230 rows, the paper's version ranked a clear spike first with 17 of
/// 40 random seeds, the authors' program with none and PyOD's with 39. Use <see cref="AnomalyTransformerVariant.PyOD"/> or a
/// simpler detector there.
/// </para>
/// <para>
/// <b>Left out on purpose</b> from what the authors' program does: it stops early on the test set and keeps the weights that did
/// best on it, it computes the threshold from training and test scores together, and it corrects its predictions with the true
/// labels ("point adjustment"). All three use what is not known when a detector is applied. Here, early stopping uses the last
/// training rows, and the threshold uses training rows only: the held-out ones if there are any, as in the paper.
/// </para>
/// <para>
/// Reference: Xu, J., Wu, H., Wang, J., Long, M. (2022). "Anomaly Transformer: Time Series Anomaly Detection with Association
/// Discrepancy." ICLR.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.TimeSeries)]
[ModelCategory(ModelCategory.Transformer)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelCategory(ModelCategory.AnomalyDetection)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Anomaly Transformer: Time Series Anomaly Detection with Association Discrepancy",
    "https://openreview.net/forum?id=LzQQ89U1qm_",
    Year = 2022,
    Authors = "Jiehui Xu, Haixu Wu, Jianmin Wang, Mingsheng Long")]
public partial class AnomalyTransformerDetector<T> : AnomalyDetectorBase<T>
{
    private readonly AnomalyTransformerVariant _variant;
    private readonly int _modelDim;
    private readonly int _numHeads;
    private readonly int _numLayers;
    private readonly int _seqLength;
    private readonly int _step;
    private readonly int _epochs;
    private readonly int _batchSize;
    private readonly double _learningRate;
    private readonly double _learningRateDecay;
    private readonly double _associationWeight;
    private readonly double _dropoutRate;
    private readonly int _feedForwardDim;
    private readonly double _temperature;
    private readonly double _validationFraction;
    private readonly bool _validationRequired;
    private readonly int? _patience;
    private readonly bool _standardize;

    [TrainableParameter]
    private Vector<T>? _weights;
    // What standardizes a row: training means and standard deviations, or zeros and ones
    [Buffer]
    private Vector<T>? _dataMeans;
    [Buffer]
    private Vector<T>? _dataStds;
    private int _inputDim;

    /// <inheritdoc/>
    /// <remarks>Version 1: the paper's network and score.</remarks>
    private protected override int ScoringVersion => 1;

    /// <summary>Gets the published version the detector follows.</summary>
    public AnomalyTransformerVariant Variant => _variant;

    /// <summary>Gets the width of the hidden states.</summary>
    public int ModelDim => _modelDim;

    /// <summary>Gets the number of attention heads.</summary>
    public int NumHeads => _numHeads;

    /// <summary>Gets the number of attention layers.</summary>
    public int NumLayers => _numLayers;

    /// <summary>Gets the number of time points in a window.</summary>
    public int SeqLength => _seqLength;

    /// <summary>Gets the distance between the starts of two training windows.</summary>
    public int Step => _step;

    /// <summary>Gets the number of windows in a training step.</summary>
    public int BatchSize => _batchSize;

    /// <summary>Gets the factor of the learning rate after every epoch from the second on.</summary>
    public double LearningRateDecay => _learningRateDecay;

    /// <summary>Gets the weight of the association discrepancy in the loss.</summary>
    public double AssociationWeight => _associationWeight;

    /// <summary>Gets the share of values dropped in training.</summary>
    public double DropoutRate => _dropoutRate;

    /// <summary>Gets the width between the two feed-forward maps of a layer.</summary>
    public int FeedForwardDim => _feedForwardDim;

    /// <summary>Gets the factor of the association discrepancy in the score.</summary>
    public double Temperature => _temperature;

    /// <summary>Gets the share of the training rows, taken from the end, that is held out.</summary>
    public double ValidationFraction => _validationFraction;

    /// <summary>Gets the number of epochs without improvement after which training stops, or null to run every epoch.</summary>
    public int? Patience => _patience;

    /// <summary>Gets whether every column is standardized with its training mean and standard deviation.</summary>
    public bool Standardize => _standardize;

    /// <summary>
    /// Creates a new Anomaly Transformer detector. Null stands for the variant's value, listed at the class.
    /// </summary>
    /// <param name="modelDim">Width of the hidden states, a multiple of <paramref name="numHeads"/>.</param>
    /// <param name="numHeads">Attention heads.</param>
    /// <param name="seqLength">Time points in a window, at least 2. Training needs at least this many rows.</param>
    /// <param name="epochs">Passes over the training windows; the most there are if training stops early.</param>
    /// <param name="learningRate">Step size of Adam in the first two epochs.</param>
    /// <param name="contamination">
    /// Share of the held-out rows, or of all training rows if none are held out, that lies above the threshold.
    /// </param>
    /// <param name="randomSeed">Seed of the starting weights, the order of the windows and dropout.</param>
    /// <param name="variant">The published version whose settings and formulas apply.</param>
    /// <param name="numLayers">Attention layers.</param>
    /// <param name="batchSize">Windows in a training step.</param>
    /// <param name="associationWeight">Weight of the association discrepancy in the loss, 0 or more.</param>
    /// <param name="step">
    /// Distance between the starts of two training windows. PyOD's variant also scores with it and averages over the windows of a time
    /// point; the others score with windows side by side.
    /// </param>
    /// <param name="dropoutRate">Share of values dropped in training.</param>
    /// <param name="feedForwardDim">Width between the two feed-forward maps of a layer.</param>
    /// <param name="temperature">Factor of the association discrepancy in the score, 0 or more. At 0 the score is the squared error.</param>
    /// <param name="learningRateDecay">Factor of the learning rate after every epoch from the second on, above 0 and at most 1.</param>
    /// <param name="validationFraction">
    /// Share of the training rows, taken from the end, on which training only measures its loss. The weights of the best epoch are kept.
    /// Left at null, nothing is held out from a series too short to give a window to both parts.
    /// </param>
    /// <param name="patience">
    /// Training stops once this many epochs did not lower both losses, the one with the discrepancy subtracted and the one with it added.
    /// Needs held-out rows.
    /// </param>
    /// <param name="standardize">Whether to subtract every column's mean and divide by its standard deviation.</param>
    public AnomalyTransformerDetector(int? modelDim = null, int? numHeads = null, int? seqLength = null, int? epochs = null,
        double? learningRate = null, double? contamination = null, int randomSeed = 42,
        AnomalyTransformerVariant variant = AnomalyTransformerVariant.Paper, int? numLayers = null, int? batchSize = null,
        double? associationWeight = null, int? step = null, double? dropoutRate = null, int? feedForwardDim = null,
        double? temperature = null, double? learningRateDecay = null, double? validationFraction = null, int? patience = null,
        bool? standardize = null)
        : base(contamination ?? (variant == AnomalyTransformerVariant.PyOD ? 0.1 : 0.01), randomSeed)
    {
        if (!Enum.IsDefined(typeof(AnomalyTransformerVariant), variant))
        {
            throw new ArgumentOutOfRangeException(nameof(variant), variant, "Unknown variant.");
        }

        bool paper = variant == AnomalyTransformerVariant.Paper;
        bool pyod = variant == AnomalyTransformerVariant.PyOD;
        _variant = variant;
        _modelDim = AtLeast(modelDim ?? 512, 1, nameof(modelDim));
        _numHeads = AtLeast(numHeads ?? 8, 1, nameof(numHeads));
        _numLayers = AtLeast(numLayers ?? 3, 1, nameof(numLayers));
        _seqLength = AtLeast(seqLength ?? 100, 2, nameof(seqLength));
        _step = AtLeast(step ?? (paper ? _seqLength : 1), 1, nameof(step));
        _epochs = epochs ?? (variant == AnomalyTransformerVariant.AuthorsCode ? 3 : 10);
        _batchSize = batchSize ?? (variant == AnomalyTransformerVariant.AuthorsCode ? 256 : 32);
        _learningRate = learningRate ?? 1e-4;
        _dropoutRate = dropoutRate ?? (pyod ? 0.1 : 0.0);
        NeuralOptions.Training(_epochs, _learningRate, _batchSize, _dropoutRate, 0.0);
        _feedForwardDim = AtLeast(feedForwardDim ?? (pyod ? checked(4 * _modelDim) : 512), 1, nameof(feedForwardDim));
        _associationWeight = ZeroOrMore(associationWeight ?? 3.0, nameof(associationWeight));
        _temperature = ZeroOrMore(temperature ?? (variant == AnomalyTransformerVariant.AuthorsCode ? 50.0 : 1.0), nameof(temperature));
        _learningRateDecay = learningRateDecay ?? (pyod ? 1.0 : 0.5);
        _validationFraction = validationFraction ?? (paper ? 0.2 : 0.0);
        _validationRequired = validationFraction is not null || patience is not null;
        _standardize = standardize ?? !pyod;
        if (_modelDim % _numHeads != 0)
        {
            throw new ArgumentException($"The model width ({_modelDim}) must be a multiple of the number of heads ({_numHeads}).", nameof(modelDim));
        }

        if (!(_learningRateDecay > 0.0 && _learningRateDecay <= 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(learningRateDecay), "The decay must be above 0 and at most 1.");
        }

        if (!(_validationFraction >= 0.0 && _validationFraction < 1.0))
        {
            throw new ArgumentOutOfRangeException(nameof(validationFraction), "The held-out share must be at least 0 and below 1.");
        }

        if (patience is int epochsToWait)
        {
            AtLeast(epochsToWait, 1, nameof(patience));
            if (_validationFraction == 0.0)
            {
                throw new ArgumentException("Early stopping needs held-out rows. Set validationFraction above 0.", nameof(patience));
            }
        }

        _patience = patience ?? (paper && _validationFraction > 0.0 ? 3 : null);
    }

    private static int AtLeast(int value, int smallest, string name)
        => value >= smallest ? value : throw new ArgumentOutOfRangeException(name, value, $"The value must be at least {smallest}.");

    private static double ZeroOrMore(double value, string name)
        => value >= 0.0 && value <= double.MaxValue ? value : throw new ArgumentOutOfRangeException(name, value, "The value must be 0 or more.");

    private AnomalyTransformerShape Shape => new(_inputDim, _seqLength, _modelDim, _numHeads, _numLayers, _feedForwardDim, _dropoutRate,
        _variant == AnomalyTransformerVariant.PyOD);

    // Only the paper sums the squared errors of a row; both programs take their mean
    private double ErrorScale(int columns) => _variant == AnomalyTransformerVariant.Paper ? 1.0 : 1.0 / columns;

    // Turns the sum of the discrepancies over the layers into the one of the loss: PyOD's is half the sum, the others' the mean
    private double LossDiscrepancyScale => _variant == AnomalyTransformerVariant.PyOD ? 0.5 : 1.0 / _numLayers;

    // The authors' program scores with the sum
    private double ScoreDiscrepancyScale => _variant == AnomalyTransformerVariant.AuthorsCode ? 1.0 : LossDiscrepancyScale;

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X) => FitFrom(X, null);

    /// <summary>Fits from the given starting weights, or from random ones.</summary>
    /// <returns>The number of epochs trained.</returns>
    internal int FitFrom(Matrix<T> X, Vector<T>? start)
    {
        ValidateInput(X);
        var rows = NeuralOptions.FiniteRows(X);
        int n = X.Rows;
        if (n < _seqLength)
        {
            throw new ArgumentException($"A window has {_seqLength} time points, but the series has only {n}. Lower seqLength.", nameof(X));
        }

        int heldOut = (int)(n * _validationFraction);
        if (heldOut > 0 || _validationRequired && _validationFraction > 0.0)
        {
            if (heldOut < _seqLength || n - heldOut < _seqLength)
            {
                if (_validationRequired)
                {
                    throw new ArgumentException($"Holding out {_validationFraction} of {n} time points leaves one part with less than a " +
                        $"window of {_seqLength}. Use a longer series, a shorter window or validationFraction 0.", nameof(X));
                }

                heldOut = 0;
            }
        }

        _inputDim = X.Columns;
        (_dataMeans, _dataStds) = Scaling(rows);
        var input = Neighbours(NeuralOptions.Scale(rows, _dataMeans, _dataStds));
        var network = start is null
            ? AnomalyTransformerNetwork<T>.Create(Shape, _random)
            : AnomalyTransformerNetwork<T>.Restore(Shape, start);
        (_weights, int trainedEpochs) = Train(network, input, n - heldOut, n);

        var scores = Score(input, n);
        if (heldOut > 0)
        {
            // The paper's threshold leaves the given share of the held-out rows above it
            var last = new Vector<T>(heldOut);
            for (int i = 0; i < heldOut; i++) last[i] = scores[n - heldOut + i];
            SetThresholdFromContamination(last);
            SetTrainingScores(scores);
        }
        else
        {
            SetThresholdFromContamination(scores);
        }

        _isFitted = true;
        return trainedEpochs;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The rows are one series in order. If windows side by side do not reach its end, one more window ends at the last row and scores
    /// the rows the others left out. A series shorter than a window is scored as one short window, whose scores are multiplied by its
    /// share of the window, because the softmax divides a total of 1 among fewer time points.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);
        if (X.Columns != _inputDim)
        {
            throw new ArgumentException($"Input has {X.Columns} features, but model was fitted with {_inputDim} features.", nameof(X));
        }

        return Score(Neighbours(NeuralOptions.Scale(NeuralOptions.FiniteRows(X), _dataMeans, _dataStds)), X.Rows);
    }

    private (Vector<T> Means, Vector<T> Stds) Scaling(Tensor<T> rows)
    {
        if (!_standardize) return NeuralOptions.Scaling(rows, false);
        var (std, mean) = AiDotNetEngine.Current.TensorStdMean(rows, new[] { 0 }, 0, false);
        var stds = std.ToVector();
        for (int j = 0; j < stds.Length; j++)
        {
            // As scikit-learn's StandardScaler, which the authors' program uses: a constant column is only shifted
            if (!NumOps.GreaterThan(stds[j], NumOps.Zero)) stds[j] = NumOps.One;
        }

        return (mean.ToVector(), stds);
    }

    // The rows followed by one row of zeros, which stands for the time points PyOD's network sees around a window
    internal static Tensor<T> Neighbours(Tensor<T> rows)
        => AiDotNetEngine.Current.TensorConcatenate(new[] { rows, Tensor<T>.CreateZeros(new[] { 1, rows.Shape[1] }) }, 0);

    // What the network reads for the windows at the given starts: the previous, the same and the next time point, side by side
    internal (Tensor<T> Input, Tensor<T> Target) Windows(Tensor<T> rows, int[] starts, int length)
    {
        int zeros = rows.Shape[0] - 1;
        bool around = _variant != AnomalyTransformerVariant.PyOD;
        var pieces = new int[3][];
        for (int offset = -1; offset <= 1; offset++)
        {
            var picked = new int[starts.Length * length];
            for (int i = 0; i < picked.Length; i++)
            {
                int position = i % length + offset;
                bool inside = position >= 0 && position < length;
                picked[i] = inside || around ? starts[i / length] + (position + length) % length : zeros;
            }

            pieces[offset + 1] = picked;
        }

        var target = AnomalyTensorOps.SelectRows(rows, pieces[1]);
        var input = AiDotNetEngine.Current.TensorConcatenate(
            new[] { AnomalyTensorOps.SelectRows(rows, pieces[0]), target, AnomalyTensorOps.SelectRows(rows, pieces[2]) }, 1);
        return (input, target);
    }

    private (Vector<T> Weights, int Epochs) Train(AnomalyTransformerNetwork<T> network, Tensor<T> rows, int training, int all)
    {
        int[] starts = Starts(0, training, _step);
        int[] heldOut = Starts(training, all, _seqLength);
        Vector<T>? best = null;
        double lowest = double.PositiveInfinity, lowestWithPrior = double.PositiveInfinity;
        int waited = 0, trained = 0;
        for (int epoch = 0; epoch < _epochs; epoch++)
        {
            // The authors' program lowers the rate after an epoch by the exponent of that epoch, so the second one keeps it
            double rate = _learningRate * Math.Pow(_learningRateDecay, Math.Max(0, epoch - 1));
            foreach (var picked in NeuralOptions.Batches(starts.Length, _batchSize, 1, _random, keepIncomplete: true))
            {
                var (input, target) = Windows(rows, picked.Select(i => starts[i]).ToArray(), _seqLength);
                TrainStep(network, input, target, picked.Length, rate);
            }

            trained++;
            if (heldOut.Length == 0) continue;
            var (error, discrepancy) = Losses(network, rows, heldOut);
            double loss = error - _associationWeight * discrepancy;
            double withPrior = error + _associationWeight * discrepancy;
            if (double.IsNaN(loss) || double.IsInfinity(loss)) throw Diverged();
            if (best is null || loss <= lowest && withPrior <= lowestWithPrior)
            {
                (best, lowest, lowestWithPrior, waited) = (network.Parameters, loss, withPrior, 0);
            }
            else if (++waited >= _patience)
            {
                break;
            }
        }

        var weights = best ?? network.Parameters;
        for (int i = 0; i < weights.Length; i++)
        {
            double weight = NumOps.ToDouble(weights[i]);
            if (double.IsNaN(weight) || double.IsInfinity(weight)) throw Diverged();
        }

        return (weights, trained);
    }

    private static InvalidOperationException Diverged() => new("The training diverged. Lower the learning rate or standardize the columns.");

    /// <summary>One training step on a batch of windows.</summary>
    /// <remarks>
    /// The paper's two phases lower the error plus the weighted discrepancy as a function of the prior, and the error minus the
    /// weighted discrepancy as a function of the series association. Both gradients enter one step, as in the authors' program.
    /// PyOD takes a step for the second, and then one that raises the discrepancy as a function of the prior.
    /// </remarks>
    internal void TrainStep(AnomalyTransformerNetwork<T> network, Tensor<T> input, Tensor<T> target, int windows, double rate,
        Random? dropout = null)
    {
        var engine = AiDotNetEngine.Current;
        bool pyod = _variant == AnomalyTransformerVariant.PyOD;
        var pass = network.Forward(input, windows, dropout ?? _random);
        double weight = _associationWeight * LossDiscrepancyScale;
        double factor = (pyod ? 2.0 : 4.0) * ErrorScale(target.Shape[1]) / input.Shape[0];
        var gradient = engine.TensorMultiplyScalar(engine.TensorSubtract(pass.Reconstruction, target), NumOps.FromDouble(factor));
        network.Backward(pass, gradient, -weight, pyod ? 0.0 : weight);
        network.Step(rate);
        if (!pyod) return;
        network.Backward(network.Forward(input, windows, dropout ?? _random), null, 0.0, -LossDiscrepancyScale);
        network.Step(rate);
    }

    // The mean squared error and discrepancy of the time points of the windows
    private (double Error, double Discrepancy) Losses(AnomalyTransformerNetwork<T> network, Tensor<T> rows, int[] starts)
    {
        double error = 0.0, discrepancy = 0.0;
        foreach (var (windows, target, pass) in Passes(network, rows, starts, _seqLength))
        {
            error += AnomalyTensorOps.ToDoubles(Errors(target, pass)).Sum();
            discrepancy += AnomalyTensorOps.ToDoubles(network.Discrepancy(pass)).Sum();
        }

        double points = (double)starts.Length * _seqLength;
        return (error / points, LossDiscrepancyScale * discrepancy / points);
    }

    private IEnumerable<(int[] Starts, Tensor<T> Target, AnomalyTransformerNetwork<T>.Pass Pass)> Passes(
        AnomalyTransformerNetwork<T> network, Tensor<T> rows, int[] starts, int length)
    {
        for (int first = 0; first < starts.Length; first += _batchSize)
        {
            var picked = starts.Skip(first).Take(_batchSize).ToArray();
            var (input, target) = Windows(rows, picked, length);
            yield return (picked, target, network.Forward(input, picked.Length));
        }
    }

    private Tensor<T> Errors(Tensor<T> target, AnomalyTransformerNetwork<T>.Pass pass)
    {
        var engine = AiDotNetEngine.Current;
        var squared = engine.TensorSquare(engine.TensorSubtract(target, pass.Reconstruction));
        return engine.TensorMultiplyScalar(engine.ReduceSum(squared, new[] { 1 }, false), NumOps.FromDouble(ErrorScale(target.Shape[1])));
    }

    private Vector<T> Score(Tensor<T> rows, int n)
    {
        if (_weights is not { } weights) throw new InvalidOperationException("Model not properly fitted.");
        var network = AnomalyTransformerNetwork<T>.Restore(Shape, weights);
        int length = Math.Min(n, _seqLength);
        int[] starts = Starts(0, n, length, _variant == AnomalyTransformerVariant.PyOD ? _step : length);
        var sums = new double[n];
        var counts = new int[n];
        foreach (var (windows, target, pass) in Passes(network, rows, starts, length))
        {
            Add(ScoreWindows(network, target, pass), windows, length, 0, sums, counts);
        }

        int covered = starts[starts.Length - 1] + length;
        if (covered < n)
        {
            // Only the rows after the last window take their score from this one
            var (windows, target, pass) = Passes(network, rows, new[] { n - length }, length).Single();
            Add(ScoreWindows(network, target, pass), windows, length, covered, sums, counts);
        }

        double share = (double)length / _seqLength;
        for (int i = 0; i < n; i++)
        {
            // A step beyond the window leaves gaps, which get windows of their own
            if (counts[i] == 0)
            {
                var (windows, target, pass) = Passes(network, rows, new[] { Math.Min(i, n - length) }, length).Single();
                Add(ScoreWindows(network, target, pass), windows, length, i, sums, counts, onlyEmpty: true);
            }

            sums[i] = share * sums[i] / counts[i];
        }

        return AnomalyTensorOps.FromDoubles<T>(sums, n).ToVector();
    }

    internal double[] ScoreWindows(AnomalyTransformerNetwork<T> network, Tensor<T> target, AnomalyTransformerNetwork<T>.Pass pass)
    {
        var engine = AiDotNetEngine.Current;
        var discrepancy = engine.Reshape(network.Discrepancy(pass), new[] { pass.Windows, pass.Length });
        var weights = engine.TensorSoftmax(
            engine.TensorMultiplyScalar(discrepancy, NumOps.FromDouble(-_temperature * ScoreDiscrepancyScale)), 1);
        return AnomalyTensorOps.ToDoubles(
            engine.TensorMultiply(engine.Reshape(weights, new[] { pass.Windows * pass.Length }), Errors(target, pass)));
    }

    private static void Add(double[] scores, int[] starts, int length, int from, double[] sums, int[] counts, bool onlyEmpty = false)
    {
        for (int i = 0; i < scores.Length; i++)
        {
            int row = starts[i / length] + i % length;
            if (row < from || onlyEmpty && counts[row] > 0) continue;
            sums[row] += scores[i];
            counts[row]++;
        }
    }

    private int[] Starts(int from, int to, int step) => Starts(from, to, _seqLength, step);

    // The starts of all windows of the length that lie between the two rows
    private static int[] Starts(int from, int to, int length, int step)
    {
        if (to - from < length) return Array.Empty<int>();
        return Enumerable.Range(0, (to - from - length) / step + 1).Select(i => from + i * step).ToArray();
    }

    /// <inheritdoc/>
    protected override void PrepareFittedShapesForRestore()
    {
        if (_inputDim > 0 && _weights is null) _weights = new Vector<T>(AnomalyTransformerNetwork<T>.ParameterCount(Shape));
    }
}
