using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Validation;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

using AiDotNet.Models.Parameters;
namespace AiDotNet.Classification.Calibration;

/// <summary>
/// Wrapper that adds probability calibration to any probabilistic classifier.
/// </summary>
/// <remarks>
/// <para>
/// CalibratedClassifier wraps any probabilistic classifier and applies post-hoc probability
/// calibration to improve the reliability of predicted probabilities.
/// </para>
/// <para>
/// <b>For Beginners:</b> Many classifiers give poor probability estimates:
/// - Random Forest tends to push probabilities towards 0.5
/// - SVM's margin-based scores aren't true probabilities
/// - Neural networks without proper training can be overconfident
///
/// This wrapper fixes that by learning to transform raw scores into
/// well-calibrated probabilities that match actual event frequencies.
///
/// Example: If the model says "80% probability", approximately 80% of
/// such predictions should actually be positive.
///
/// Usage:
/// <code>
/// var baseClassifier = new RandomForestClassifier&lt;double&gt;(...);
/// var calibrated = new CalibratedClassifier&lt;double&gt;(
///     baseClassifier,
///     new CalibratedClassifierOptions&lt;double&gt;
///     {
///         CalibrationMethod = ProbabilityCalibrationMethod.IsotonicRegression,
///         CrossValidationFolds = 5
///     });
/// calibrated.Train(X, y);
/// var probs = calibrated.PredictProbabilities(X_test);
/// </code>
/// </para>
/// </remarks>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Predicting Good Probabilities with Supervised Learning", "https://doi.org/10.1145/1102351.1102430")]
public partial class CalibratedClassifier<T> : ProbabilisticClassifierBase<T>,
    IParameterizable<T, Matrix<T>, Vector<T>>, ITrainingNoticeSource
{
    [Scratch]
    private string? _trainingNotice;

    /// <summary>What the last training has to report, for the build result.</summary>
    IReadOnlyList<string> ITrainingNoticeSource.TrainingNotices
        => _trainingNotice is { } notice ? new[] { notice } : Array.Empty<string>();

    /// <inheritdoc />
    /// <remarks>All four calibration coefficients -- Platt A and B, then beta A and B. Registering the two Platt scalars by hand missed the beta pair and made a restore throw "Expected 2 parameters, got 4"; keeping the original packing cannot miss anything. PackParameters and UnpackParameters ARE the previous
    /// GetParameters and SetParameters, renamed rather than rewritten, so the layout is
    /// byte-for-byte unchanged. What changes is that the COUNT now folds this same
    /// component instead of ClassifierBase's NumFeatures * NumClasses formula, which
    /// described the classifier's shape rather than what it serializes.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length,
            PackParameters,
            UnpackParameters));
    }

    /// <summary>
    /// The base classifier being calibrated.
    /// </summary>
    private IClassifier<T> _baseClassifier;

    // Whether the calibrators take the decision values of the base classifier as they are, one per class. False in files
    // of 0.238.0 and older, whose calibrators take decisions squashed into probabilities.
    private bool _calibratesDecisions;

    // A model of an older file keeps that version's Platt scaling of probabilities, also when fitted again: targets of
    // exactly 0 and 1, and probabilities cut off at 1e-10.
    private bool _plainPlattTargets;

    // With Ensemble, the model of every fold; null otherwise. The calibrators of the folds then follow each other in
    // _classCalibration and _classIsotonicMappings.
    private IClassifier<T>[]? _foldModels;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private CalibratedClassifierOptions<T> _options;

    /// <summary>
    /// Platt scaling parameters (A, B) for sigmoid calibration.
    /// P_calibrated = 1 / (1 + exp(-(A * logit(P) + B)))
    /// </summary>
    private T _plattA;
    private T _plattB;

    /// <summary>
    /// Beta calibration parameters (a, b, c).
    /// </summary>
    private T _betaA;
    private T _betaB;
    private T _betaC;

    /// <summary>
    /// Temperature scaling parameter.
    /// </summary>
    private T _temperature;

    /// <summary>
    /// Isotonic regression mapping (sorted by probability).
    /// </summary>
    private (T prob, T calibrated)[]? _isotonicMapping;

    // More than two classes: one calibrator per class against the rest (scikit-learn's CalibratedClassifierCV), each
    // the six coefficients above in their packing order, and each class's isotonic mapping. Empty for two classes,
    // whose single calibrator is the fields above.
    private T[] _classCalibration = Array.Empty<T>();
    private (T prob, T calibrated)[]?[] _classIsotonicMappings = Array.Empty<(T prob, T calibrated)[]?>();

    private const int CoefficientsPerCalibrator = 6;

    /// <summary>
    /// Whether the model has been trained.
    /// </summary>
    private bool _isTrained;

    /// <summary>
    /// Initializes a new instance with default settings using Gaussian Naive Bayes as the base classifier.
    /// </summary>
    public CalibratedClassifier()
        : this(new AiDotNet.Classification.NaiveBayes.GaussianNaiveBayes<T>())
    {
    }

    /// <summary>
    /// Initializes a new CalibratedClassifier.
    /// </summary>
    /// <param name="baseClassifier">
    /// The classifier to calibrate. One without probabilities, such as <c>LinearSupportVectorClassifier</c>, is calibrated
    /// from its decision values.
    /// </param>
    /// <param name="options">Calibration configuration options.</param>
    /// <param name="regularization">Optional regularization.</param>
    public CalibratedClassifier(
        IClassifier<T> baseClassifier,
        CalibratedClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ??= new CalibratedClassifierOptions<T>(), regularization, new CrossEntropyWithLogitsLoss<T>())
    {
        _baseClassifier = baseClassifier;
        _options = options;
        _isTrained = false;
        _plattA = NumOps.One;
        _plattB = NumOps.Zero;
        _betaA = NumOps.One;
        _betaB = NumOps.One;
        _betaC = NumOps.Zero;
        _temperature = NumOps.One;
    }

    /// <summary>
    /// Gets the base classifier. With <c>Ensemble</c> it stays untrained: every fold trains a copy of it.
    /// </summary>
    public IClassifier<T> BaseClassifier => _baseClassifier;

    /// <summary>
    /// Gets the calibration method.
    /// </summary>
    public ProbabilityCalibrationMethod CalibrationMethod => _options.CalibrationMethod;

    /// <summary>
    /// Gets whether the model is trained.
    /// </summary>
    public bool IsTrained => _isTrained;

    /// <summary>
    /// Trains the base classifier and fits calibration.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y) => TrainWeighted(x, y, null);

    /// <summary>
    /// Gets whether training takes a weight per row, which it does when the base classifier takes one. The weights count in
    /// the base classifier and in the calibration.
    /// </summary>
    public override bool SupportsSampleWeights
        => _baseClassifier is ISampleWeightedModel<T, Matrix<T>, Vector<T>> { SupportsSampleWeights: true };

    /// <inheritdoc/>
    protected override void TrainWeighted(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        // Keep the accepted fit intact while each fold, calibrator and final base fit can still fail.
        // The caller can change Options for a refit. Inference uses the last successful snapshot.
        var requested = Options as CalibratedClassifierOptions<T> ?? _options;
        var settings = new CalibratedClassifierOptions<T>
        {
            Seed = requested.Seed,
            TaskType = requested.TaskType,
            DecisionThreshold = requested.DecisionThreshold,
            CalibrationMethod = requested.CalibrationMethod,
            CrossValidationFolds = requested.CrossValidationFolds,
            CalibrationSetFraction = requested.CalibrationSetFraction,
            Ensemble = requested.Ensemble,
        };
        var candidate = new CalibratedClassifier<T>(
            _isTrained ? (IClassifier<T>)_baseClassifier.Clone() : _baseClassifier, settings, Regularization);
        candidate._plainPlattTargets = _plainPlattTargets;
        candidate.Fit(x, y, sampleWeights);

        _options = settings;
        _trainingNotice = candidate._trainingNotice;
        ClassLabels = candidate.ClassLabels;
        NumClasses = candidate.NumClasses;
        NumFeatures = candidate.NumFeatures;
        TaskType = candidate.TaskType;
        UsedSeed = candidate.UsedSeed;
        _baseClassifier = candidate._baseClassifier;
        _calibratesDecisions = candidate._calibratesDecisions;
        _foldModels = candidate._foldModels;
        _plattA = candidate._plattA;
        _plattB = candidate._plattB;
        _betaA = candidate._betaA;
        _betaB = candidate._betaB;
        _betaC = candidate._betaC;
        _temperature = candidate._temperature;
        _isotonicMapping = candidate._isotonicMapping;
        _classCalibration = candidate._classCalibration;
        _classIsotonicMappings = candidate._classIsotonicMappings;
        _isTrained = true;
    }

    private void Fit(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        // Extract class labels
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        NumFeatures = x.Columns;
        TaskType = InferTaskType(y);
        _calibratesDecisions = ClassifierProbabilities.Of<T>(_baseClassifier) is null
            && _baseClassifier is IDecisionFunctionClassifier<T>
            && _options.CalibrationMethod is ProbabilityCalibrationMethod.PlattScaling
                or ProbabilityCalibrationMethod.IsotonicRegression;

        if (_options.CalibrationMethod == ProbabilityCalibrationMethod.None
            || _options.CalibrationMethod == ProbabilityCalibrationMethod.Auto)
        {
            // No calibration - just train base
            TrainBase(_baseClassifier, x, y, sampleWeights);
            return;
        }

        int n = x.Rows;

        // Deals the rows out. The base classifier keeps the seed in its own options.
        var random = FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;

        if (UsesEnsemble(y))
        {
            TrainEnsemble(x, y, sampleWeights, random);
            return;
        }

        if (_options.CrossValidationFolds > 1 && n >= _options.CrossValidationFolds * 2)
        {
            // K-fold cross-validation approach
            TrainWithCrossValidation(x, y, sampleWeights, random);
        }
        else
        {
            // Simple holdout approach
            int calibSize = Math.Max(2, (int)(n * _options.CalibrationSetFraction));
            int trainSize = n - calibSize;

            // Create shuffled indices
            var indices = Enumerable.Range(0, n).ToArray();
            for (int i = n - 1; i > 0; i--)
            {
                int j = random.Next(i + 1);
                (indices[i], indices[j]) = (indices[j], indices[i]);
            }

            // Split data
            var trainIndices = new int[trainSize];
            var calibIndices = new int[calibSize];
            Array.Copy(indices, 0, trainIndices, 0, trainSize);
            Array.Copy(indices, trainSize, calibIndices, 0, calibSize);
            var trainX = x.GetRows(trainIndices);
            var trainY = GatherElements(y, trainIndices);
            var calibX = x.GetRows(calibIndices);
            var calibY = GatherElements(y, calibIndices);

            // Train base classifier
            TrainBase(_baseClassifier, trainX, trainY, Gather(sampleWeights, trainIndices));

            // Get uncalibrated predictions on calibration set
            var uncalibrated = Uncalibrated(_baseClassifier, calibX);

            // Fit calibration
            FitCalibration(uncalibrated, calibY, Gather(sampleWeights, calibIndices));
        }

        // Retrain base classifier on all data for final model
        TrainBase(_baseClassifier, x, y, sampleWeights);
    }

    private static void TrainBase(IClassifier<T> model, Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights)
    {
        if (sampleWeights is null) model.Train(x, y);
        else if (model is ISampleWeightedModel<T, Matrix<T>, Vector<T>> weighted) weighted.Train(x, y, sampleWeights);
        else throw TrainingWeights.NotSupported(model);
    }

    private Vector<T>? Gather(Vector<T>? values, int[] indices) => values is null ? null : GatherElements(values, indices);

    // Whether to keep a calibrated model per fold. Automatic keeps them only where the folds allow it.
    private bool UsesEnsemble(Vector<T> y)
    {
        if (_options.Ensemble == CalibrationEnsemble.Off) return false;
        int folds = _options.CrossValidationFolds;
        var rarest = y.ToArray().GroupBy(label => label).OrderBy(rows => rows.Count()).First();
        bool possible = folds >= 2 && rarest.Count() >= folds;
        if (_options.Ensemble == CalibrationEnsemble.Automatic)
        {
            if (_options.CalibrationMethod != ProbabilityCalibrationMethod.IsotonicRegression) return false;
            if (folds >= 2 && !possible)
            {
                _trainingNotice = $"{TrainingWeights.NameOf(this)}: Ensemble is off, because class {rarest.Key} has "
                    + $"{rarest.Count()} rows, fewer than the {folds} folds. Lower CrossValidationFolds to keep a model per fold.";
                System.Diagnostics.Trace.TraceWarning($"[AiDotNet] Warning: {_trainingNotice}");
            }

            return possible;
        }

        if (possible) return true;
        if (folds < 2) throw new InvalidOperationException("Ensemble needs CrossValidationFolds of at least 2.");
        throw new ArgumentException(
            $"Class {rarest.Key} has {rarest.Count()} rows, fewer than the {folds} folds. Lower CrossValidationFolds.", nameof(y));
    }

    // The fold of every row. Each class is dealt out by itself, so every fold holds the classes in the same proportions.
    private int[] DealIntoFolds(Vector<T> y, int folds, Random random)
    {
        var order = Enumerable.Range(0, y.Length).ToArray();
        for (int i = order.Length - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            (order[i], order[j]) = (order[j], order[i]);
        }

        // A class goes on where the one before it ended, so the folds stay equally large with many rare classes.
        var foldOf = new int[order.Length];
        var labels = y.ToArray();
        int next = 0;
        foreach (var rows in order.GroupBy(row => labels[row]).OrderBy(rows => rows.Key))
        {
            foreach (int row in rows) foldOf[row] = next++ % folds;
        }

        return foldOf;
    }

    /// <summary>
    /// Trains a copy of the base classifier per fold on the other folds, and calibrates it on that fold. The prediction is
    /// the mean of the calibrated copies, as in scikit-learn's CalibratedClassifierCV with ensemble=True.
    /// </summary>
    private void TrainEnsemble(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights, Random random)
    {
        int folds = _options.CrossValidationFolds;
        int[] foldOf = DealIntoFolds(y, folds, random);
        var models = new IClassifier<T>[folds];
        var coefficients = new List<T>();
        var mappings = new List<(T prob, T calibrated)[]?>();
        for (int fold = 0; fold < folds; fold++)
        {
            int[] held = Enumerable.Range(0, foldOf.Length).Where(row => foldOf[row] == fold).ToArray();
            int[] kept = Enumerable.Range(0, foldOf.Length).Where(row => foldOf[row] != fold).ToArray();
            var model = (IClassifier<T>)_baseClassifier.Clone();
            TrainBase(model, x.GetRows(kept), GatherElements(y, kept), Gather(sampleWeights, kept));
            FitCalibration(Uncalibrated(model, x.GetRows(held)), GatherElements(y, held), Gather(sampleWeights, held));
            coefficients.AddRange(NumClasses == 2 ? PackParameters().ToArray() : _classCalibration);
            mappings.AddRange(NumClasses == 2 ? new[] { _isotonicMapping } : _classIsotonicMappings);
            models[fold] = model;
        }

        _foldModels = models;
        _classCalibration = coefficients.ToArray();
        _classIsotonicMappings = mappings.ToArray();
    }

    /// <summary>
    /// Trains with cross-validation to use all data for calibration.
    /// </summary>
    private void TrainWithCrossValidation(Matrix<T> x, Vector<T> y, Vector<T>? sampleWeights, Random random)
    {
        int n = x.Rows;
        int k = _options.CrossValidationFolds;
        int[] foldOf = DealIntoFolds(y, k, random);

        // The predictions for the rows that each fold holds out, one fold after another; put back in order at the end
        var indices = new List<int>();
        var foldPredictions = new Tensor<T>[k];
        for (int fold = 0; fold < k; fold++)
        {
            int[] testIndices = Enumerable.Range(0, n).Where(row => foldOf[row] == fold).ToArray();
            int[] trainIndices = Enumerable.Range(0, n).Where(row => foldOf[row] != fold).ToArray();
            int testSize = testIndices.Length;
            indices.AddRange(testIndices);

            var trainX = x.GetRows(trainIndices);
            var trainY = GatherElements(y, trainIndices);
            var testX = x.GetRows(testIndices);

            // Clone and train on this fold's training data
            var foldModel = (IClassifier<T>)_baseClassifier.Clone();
            TrainBase(foldModel, trainX, trainY, Gather(sampleWeights, trainIndices));
            if (foldModel.NumClasses != NumClasses)
            {
                throw new InvalidOperationException(
                    $"The training rows of a fold hold {foldModel.NumClasses} of the {NumClasses} classes. Give rare classes more rows.");
            }

            // Get predictions on test fold
            var foldPreds = Uncalibrated(foldModel, testX);
            foldPredictions[fold] = Tensor<T>.FromMatrix(foldPreds.GetSubMatrix(0, 0, testSize, foldPreds.Columns));
        }

        // Row r of the stacked folds belongs to sample indices[r]; invert the shuffle to restore sample order
        var inverse = new int[n];
        for (int r = 0; r < n; r++)
        {
            inverse[indices[r]] = r;
        }

        var stacked = Engine.TensorConcatenate(foldPredictions, 0);
        var allPredictions = Engine.TensorIndexSelect(stacked, new Tensor<int>(inverse, new[] { n }), 0).ToMatrix();

        // Fit calibration on all out-of-fold predictions
        FitCalibration(allPredictions, y, sampleWeights);
    }

    // What the calibrators take: one column per class, or for two classes' decision values the column of the second class.
    // The other methods than Platt scaling and isotonic regression need probabilities, so for them decisions are squashed.
    private Matrix<T> Uncalibrated(object classifier, Matrix<T> input)
        => (_calibratesDecisions && classifier is IDecisionFunctionClassifier<T> scoring ? scoring.DecisionFunction(input)
                : ClassifierProbabilities.OrSquashedDecisions(classifier, input))
            ?? throw new InvalidOperationException("The base classifier gives neither probabilities nor decision values.");

    // The column of the second of two classes.
    private int SecondClassColumn => _calibratesDecisions ? 0 : 1;

    /// <summary>
    /// Fits the calibration model to uncalibrated predictions.
    /// </summary>
    private void FitCalibration(Matrix<T> uncalibrated, Vector<T> actuals, Vector<T>? sampleWeights)
    {
        if (NumClasses < 2)
        {
            throw new ArgumentException(
                $"Calibration needs at least two classes; the labels hold {NumClasses}.", nameof(actuals));
        }

        var classLabels = ClassLabels ?? throw new InvalidOperationException("Class labels not initialized.");
        double[]? weights = sampleWeights is null ? null : DoubleArrays.From(sampleWeights);
        _classCalibration = Array.Empty<T>();
        _classIsotonicMappings = Array.Empty<(T prob, T calibrated)[]?>();
        if (NumClasses == 2)
        {
            // Two classes: one calibrator, for the last class's value against being that class.
            FitOneCalibrator(uncalibrated, actuals, SecondClassColumn, classLabels[NumClasses - 1], weights);
            return;
        }

        // More than two: one calibrator per class, for its probability against being that class.
        var coefficients = new T[NumClasses * CoefficientsPerCalibrator];
        var mappings = new (T prob, T calibrated)[]?[NumClasses];
        var labels = classLabels.ToArray();
        for (int c = 0; c < NumClasses; c++)
        {
            FitOneCalibrator(uncalibrated, actuals, c, labels[c], weights);
            Array.Copy(PackParameters().ToArray(), 0, coefficients, c * CoefficientsPerCalibrator, CoefficientsPerCalibrator);
            mappings[c] = _isotonicMapping;
        }

        _classCalibration = coefficients;
        _classIsotonicMappings = mappings;
    }

    // Fits the calibration fields to one class's uncalibrated probability against membership in that class.
    private void FitOneCalibrator(Matrix<T> uncalibrated, Vector<T> actuals, int column, T label, double[]? weights)
    {
        int n = uncalibrated.Rows;
        var probs = n == 0 ? new Vector<T>(0) : uncalibrated.GetColumn(column);
        var targets = n == 0 ? new Vector<T>(0) : Engine.TensorEquals(actuals.AsTensor(), label).ToVector();
        _isotonicMapping = null;

        switch (_options.CalibrationMethod)
        {
            case ProbabilityCalibrationMethod.PlattScaling:
                FitPlattScaling(probs, targets, weights);
                break;
            case ProbabilityCalibrationMethod.IsotonicRegression:
                FitIsotonicRegression(probs, targets, weights);
                break;
            case ProbabilityCalibrationMethod.BetaCalibration:
                FitBetaCalibration(probs, targets, weights);
                break;
            case ProbabilityCalibrationMethod.TemperatureScaling:
                FitTemperatureScaling(probs, targets, weights);
                break;
            case ProbabilityCalibrationMethod.Auto:
            case ProbabilityCalibrationMethod.None:
                // No calibration
                break;
        }
    }

    /// <summary>
    /// Fits Platt scaling (sigmoid calibration).
    /// </summary>
    private void FitPlattScaling(Vector<T> probs, Vector<T> targets, double[]? weights)
    {
        // Fit sigmoid: P_calibrated = 1 / (1 + exp(-(A * logit(P) + B))) by maximum likelihood (Newton) on the
        // design matrix [logit(P), 1] with parameters [A, B].
        // Decision values take the place of the logit. The targets are Platt's (1999, section 2.2), a little inside 0 and
        // 1, as in scikit-learn: a base classifier that separates the classes would otherwise get an infinite A.
        var logit = _calibratesDecisions ? probs : Logit(ClampForLogit(probs.AsTensor()));
        if (_calibratesDecisions || !_plainPlattTargets)
        {
            double[] given = DoubleArrays.From(targets);
            double positive = weights is null ? given.Sum() : given.Zip(weights, (target, weight) => target * weight).Sum();
            double all = weights is null ? given.Length : weights.Sum();
            double high = (positive + 1.0) / (positive + 2.0), low = 1.0 / (all - positive + 2.0);
            targets = DoubleArrays.ToVector<T>(Array.ConvertAll(given, target => target > 0.0 ? high : low));
        }

        var design = StackColumns(new[] { logit, FilledVector(probs.Length, NumOps.One) });
        var parameters = FitLogisticByNewton(design, targets, new Vector<T>(2), weights);

        _plattA = parameters[0];
        _plattB = parameters[1];
    }

    /// <summary>
    /// Fits isotonic regression calibration using PAVA.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Pool-adjacent-violators merges neighbouring blocks one at a time: each merge depends on the one before it.")]
    private void FitIsotonicRegression(Vector<T> probs, Vector<T> targets, double[]? weights)
    {
        int n = probs.Length;

        // Sort by predicted probability
        int[] used = Enumerable.Range(0, n).Where(i => weights is null || weights[i] > 0.0).ToArray();
        if (used.Length == 0)
        {
            throw new ArgumentException("Isotonic calibration needs at least one positive-weight row.", nameof(weights));
        }

        var counted = Array.ConvertAll(used, i => (prob: probs[i], target: targets[i], weight: weights is null ? 1.0 : weights[i]));
        n = counted.Length;
        Array.Sort(counted, (a, b) => NumOps.Compare(a.prob, b.prob));

        // Equal probabilities are one point whose target is their mean, weighted by how many they are: a function of
        // the probability cannot take two values at one probability. Left as separate points, their order after the
        // sort decided whether PAVA pooled them, and the mapping kept whichever came first (scikit-learn's
        // IsotonicRegression pools them the same way before fitting).
        var tied = new List<(T prob, T target, double weight)>();
        for (int i = 0; i < n; i++)
        {
            if (tied.Count > 0 && NumOps.Compare(tied[tied.Count - 1].prob, counted[i].prob) == 0)
            {
                var last = tied[tied.Count - 1];
                tied[tied.Count - 1] = (last.prob, NumOps.Add(last.target, Weighed(counted[i])), last.weight + counted[i].weight);
            }
            else
            {
                tied.Add((counted[i].prob, Weighed(counted[i]), counted[i].weight));
            }
        }

        T Weighed((T prob, T target, double weight) row) => NumOps.Multiply(row.target, NumOps.FromDouble(row.weight));
        n = tied.Count;
        var indexed = new (T prob, T target)[n];

        // Pool Adjacent Violators Algorithm (PAVA) - block-based implementation
        var blockValues = new Vector<T>(n);
        var blockWeights = new Vector<T>(n);
        var blockEnds = new int[n];

        for (int i = 0; i < n; i++)
        {
            T weight = NumOps.FromDouble(tied[i].weight);
            indexed[i] = (tied[i].prob, NumOps.Divide(tied[i].target, weight));
            blockValues[i] = indexed[i].target;
            blockWeights[i] = weight;
            blockEnds[i] = i;
        }

        // Forward pass: merge violating adjacent blocks
        int current = 0;
        var blockStarts = new List<int> { 0 };

        while (current < n - 1)
        {
            int next = blockEnds[current] + 1;
            if (next >= n) break;

            if (NumOps.GreaterThan(blockValues[current], blockValues[next]))
            {
                // Merge current and next blocks
                T totalWeight = NumOps.Add(blockWeights[current], blockWeights[next]);
                blockValues[current] = NumOps.Divide(
                    NumOps.Add(
                        NumOps.Multiply(blockValues[current], blockWeights[current]),
                        NumOps.Multiply(blockValues[next], blockWeights[next])),
                    totalWeight);
                blockWeights[current] = totalWeight;
                blockEnds[current] = blockEnds[next];

                // Check if we need to merge backwards
                while (blockStarts.Count > 1)
                {
                    int prev = blockStarts[^2];
                    if (NumOps.GreaterThan(blockValues[prev], blockValues[current]))
                    {
                        T tw = NumOps.Add(blockWeights[prev], blockWeights[current]);
                        blockValues[prev] = NumOps.Divide(
                            NumOps.Add(
                                NumOps.Multiply(blockValues[prev], blockWeights[prev]),
                                NumOps.Multiply(blockValues[current], blockWeights[current])),
                            tw);
                        blockWeights[prev] = tw;
                        blockEnds[prev] = blockEnds[current];
                        blockStarts.RemoveAt(blockStarts.Count - 1);
                        current = prev;
                    }
                    else
                    {
                        break;
                    }
                }
            }
            else
            {
                current = next;
                blockStarts.Add(current);
            }
        }

        // Expand blocks to per-element calibrated values
        var calibrated = new Vector<T>(n);
        foreach (int start in blockStarts)
        {
            int end = blockEnds[start];
            for (int i = start; i <= end; i++)
            {
                calibrated[i] = blockValues[start];
            }
        }

        // Store mapping for prediction (remove duplicates, keep unique probability bins)
        var uniqueMapping = new List<(T prob, T calibrated)>();
        T lastProb = NumOps.MinValue;
        T threshold = Tolerance(1e-10);
        for (int i = 0; i < n; i++)
        {
            if (NumOps.GreaterThan(NumOps.Subtract(indexed[i].prob, lastProb), threshold))
            {
                uniqueMapping.Add((indexed[i].prob, calibrated[i]));
                lastProb = indexed[i].prob;
            }
        }
        _isotonicMapping = uniqueMapping.ToArray();
    }

    /// <summary>
    /// Fits beta calibration.
    /// </summary>
    private void FitBetaCalibration(Vector<T> probs, Vector<T> targets, double[]? weights)
    {
        // Beta calibration: P_calibrated = sigmoid(a * log(P) - b * log(1-P) + c), fitted by maximum likelihood (Newton)
        // on the design matrix [log(P), -log(1-P), 1] with parameters [a, b, c].
        var engine = Engine;
        var p = ClampProbabilities(probs.AsTensor());
        var logP = engine.TensorLog(p).ToVector();
        var negLog1mP = engine.TensorNegate(engine.TensorLog(engine.ScalarMinusTensor(NumOps.One, p))).ToVector();
        var design = StackColumns(new[] { logP, negLog1mP, FilledVector(probs.Length, NumOps.One) });
        var initial = Vector<T>.Concatenate(FilledVector(2, NumOps.One), new Vector<T>(1));
        var parameters = FitLogisticByNewton(design, targets, initial, weights);

        _betaA = parameters[0];
        _betaB = parameters[1];
        _betaC = parameters[2];
    }

    /// <summary>
    /// Fits temperature scaling.
    /// </summary>
    private void FitTemperatureScaling(Vector<T> probs, Vector<T> targets, double[]? weights)
    {
        // Find temperature T that minimizes NLL via grid search over T = 0.1, 0.15, ..., 9.95 (or up to 10).
        int gridSize = 0;
        for (double tVal = 0.1; tVal <= 10.0; tVal += 0.05)
        {
            gridSize++;
        }

        int n = probs.Length;
        if (n == 0 || gridSize == 0)
        {
            _temperature = NumOps.One;
            return;
        }

        // Every grid temperature is evaluated at once: z[i, g] = logit(p_i) / T_g
        var engine = Engine;
        var temperatures = engine.TensorArange<T>(0.1, 0.1 + (gridSize - 0.5) * 0.05, 0.05);
        var logit = Logit(ClampProbabilities(probs.AsTensor()));
        var z = engine.TensorDivide(logit.AsTensor().Reshape(n, 1), temperatures.Reshape(1, gridSize));
        var calibrated = ClampProbabilities(engine.Sigmoid(z));

        // NLL per temperature: -sum_i (y_i log(q) + (1 - y_i) log(1 - q))
        var yColumn = targets.AsTensor().Reshape(n, 1);
        var oneMinusY = engine.ScalarMinusTensor(NumOps.One, yColumn);
        var perSample = engine.TensorAdd(
            engine.TensorMultiply(engine.TensorLog(calibrated), yColumn),
            engine.TensorMultiply(engine.TensorLog(engine.ScalarMinusTensor(NumOps.One, calibrated)), oneMinusY));
        if (weights is not null)
        {
            perSample = engine.TensorMultiply(
                perSample, engine.TensorBroadcastTo(DoubleArrays.ToVector<T>(weights).AsTensor().Reshape(n, 1), perSample.Shape.ToArray()));
        }

        var losses = engine.TensorNegate(engine.ReduceSum(perSample, new[] { 0 }, false));

        // First temperature with the smallest loss
        int best = engine.TensorArgMin(losses, 0).ToArray()[0];
        _temperature = engine.TensorGather(temperatures, new Tensor<int>(new[] { best }, new[] { 1 }), 0).ToArray()[0];
    }

    /// <summary>
    /// Clamps probabilities to [1e-10, 1 - 1e-10] (moved inward where float or Half cannot hold the bounds) so
    /// logarithms stay finite.
    /// </summary>
    private Tensor<T> ClampProbabilities(Tensor<T> probabilities)
    {
        // 1 - 1e-10 rounds to 1 in float and Half, which made logit(p) and log(1 - p) infinite for p = 1
        return Engine.TensorClamp(probabilities, Tolerance(1e-10), OneMinusTolerance(1e-10));
    }

    /// <summary>
    /// Clamps probabilities to machine precision before their logit is taken, as scikit-learn 1.10 does.
    /// </summary>
    private Tensor<T> ClampForLogit(Tensor<T> probabilities)
        => _plainPlattTargets
            ? ClampProbabilities(probabilities)
            : Engine.TensorClamp(probabilities, Tolerance(MachineEpsilon), OneMinusTolerance(MachineEpsilon));

    private const double MachineEpsilon = 2.220446049250313e-16;

    /// <summary>
    /// logit(p) = log(p / (1 - p)).
    /// </summary>
    private Vector<T> Logit(Tensor<T> p)
    {
        var engine = Engine;
        return engine.TensorLog(engine.TensorDivide(p, engine.ScalarMinusTensor(NumOps.One, p))).ToVector();
    }

    /// <summary>
    /// Fits sigmoid(design * w) to the 0/1 targets by maximum likelihood with Newton's method (IRLS) and a
    /// step-halving line search, to convergence.
    /// </summary>
    /// <remarks>
    /// Platt and beta calibration are 2- and 3-parameter logistic regressions, which Newton solves exactly in a
    /// handful of iterations (scikit-learn's <c>_sigmoid_calibration</c> also minimizes this likelihood to
    /// convergence). The former fixed-step gradient descent from zero stopped well short of the MLE (Platt
    /// intercept 0.146 where the MLE is 0.320). The arithmetic runs in double precision because the system is
    /// tiny and the Hessian must be accurate for the quadratic convergence.
    /// </remarks>
    private Vector<T> FitLogisticByNewton(Matrix<T> design, Vector<T> targets, Vector<T> initial, double[]? weights)
    {
        int n = design.Rows;
        int p = design.Columns;
        if (n == 0 || p == 0)
        {
            return initial;
        }

        double[] x = Tensor<T>.FromMatrix(design).Contiguous().Cast<double>().ToArray();
        double[] y = targets.AsTensor().Contiguous().Cast<double>().ToArray();
        double[] w = initial.AsTensor().Contiguous().Cast<double>().ToArray();
        if (weights is not null)
        {
            // Platt's smoothed targets already used the original counts. Only the
            // optimizer needs unit mean weight so its stopping tests are invariant
            // to the units of the counts. Scale by the maximum first to avoid
            // overflowing the sum or taking a reciprocal of a subnormal weight.
            double maximum = weights.Max();
            if (maximum <= 0.0)
                throw new ArgumentException("Logistic calibration needs at least one positive-weight row.", nameof(weights));
            weights = Array.ConvertAll(weights, value => value / maximum);
            double mean = weights.Sum() / n;
            for (int i = 0; i < n; i++) weights[i] /= mean;
        }

        double loss = LogisticNegativeLogLikelihood(x, y, w, n, p, weights);
        var gradient = new double[p];
        var hessian = new double[p * p];
        var candidate = new double[p];

        for (int iter = 0; iter < MaxNewtonIterations; iter++)
        {
            Array.Clear(gradient, 0, p);
            Array.Clear(hessian, 0, p * p);
            for (int i = 0; i < n; i++)
            {
                int row = i * p;
                double z = 0.0;
                for (int j = 0; j < p; j++) z += x[row + j] * w[j];
                double q = 1.0 / (1.0 + Math.Exp(-z));
                double count = weights is null ? 1.0 : weights[i];
                double residual = count * (q - y[i]);
                double weight = count * q * (1.0 - q);
                for (int j = 0; j < p; j++)
                {
                    gradient[j] += residual * x[row + j];
                    for (int k = 0; k <= j; k++) hessian[j * p + k] += weight * x[row + j] * x[row + k];
                }
            }

            double gradientNorm = 0.0;
            for (int j = 0; j < p; j++)
            {
                gradientNorm = Math.Max(gradientNorm, Math.Abs(gradient[j]));
                for (int k = 0; k < j; k++) hessian[k * p + j] = hessian[j * p + k];
            }

            if (gradientNorm < 1e-12 * Math.Max(1.0, n))
            {
                break;
            }

            // Newton direction H d = g; plain gradient when H is singular (e.g. a constant design column)
            double[] direction = SolveSymmetric(hessian, gradient, p) ?? (double[])gradient.Clone();

            bool improved = false;
            double stepSize = 1.0;
            double candidateLoss = loss;
            for (int halving = 0; halving < 60; halving++)
            {
                for (int j = 0; j < p; j++) candidate[j] = w[j] - stepSize * direction[j];
                candidateLoss = LogisticNegativeLogLikelihood(x, y, candidate, n, p, weights);
                if (candidateLoss <= loss && !double.IsNaN(candidateLoss))
                {
                    improved = true;
                    break;
                }

                stepSize /= 2.0;
            }

            if (!improved)
            {
                break;
            }

            double change = loss - candidateLoss;
            Array.Copy(candidate, w, p);
            loss = candidateLoss;
            if (change <= 1e-15 * Math.Max(1.0, Math.Abs(loss)))
            {
                break;
            }
        }

        return new Vector<double>(w).AsTensor().Cast<T>().ToVector();
    }

    // The most Newton iterations of a calibration fit (it converges in well under 20 on non-separable data).
    private const int MaxNewtonIterations = 100;

    /// <summary>
    /// Sum over samples of the logistic cross-entropy -[y log q + (1 - y) log(1 - q)], q = sigmoid(x . w),
    /// computed with the stable softplus form log(1 + e^z) - y z.
    /// </summary>
    private static double LogisticNegativeLogLikelihood(double[] x, double[] y, double[] w, int n, int p, double[]? weights)
    {
        double total = 0.0;
        for (int i = 0; i < n; i++)
        {
            int row = i * p;
            double z = 0.0;
            for (int j = 0; j < p; j++) z += x[row + j] * w[j];
            double softplus = z > 0 ? z + Math.Log(1.0 + Math.Exp(-z)) : Math.Log(1.0 + Math.Exp(z));
            total += (weights is null ? 1.0 : weights[i]) * (softplus - y[i] * z);
        }

        return total;
    }

    /// <summary>
    /// Solves the small dense system A d = b by Gaussian elimination with partial pivoting; null when A is singular.
    /// </summary>
    private static double[]? SolveSymmetric(double[] matrix, double[] rhs, int p)
    {
        var a = (double[])matrix.Clone();
        var b = (double[])rhs.Clone();
        double scale = 0.0;
        for (int j = 0; j < p; j++) scale = Math.Max(scale, Math.Abs(a[j * p + j]));
        if (scale <= 0.0)
        {
            return null;
        }

        for (int col = 0; col < p; col++)
        {
            int pivot = col;
            for (int r = col + 1; r < p; r++)
            {
                if (Math.Abs(a[r * p + col]) > Math.Abs(a[pivot * p + col])) pivot = r;
            }

            if (Math.Abs(a[pivot * p + col]) <= 1e-13 * scale)
            {
                return null;
            }

            if (pivot != col)
            {
                for (int c = 0; c < p; c++) (a[col * p + c], a[pivot * p + c]) = (a[pivot * p + c], a[col * p + c]);
                (b[col], b[pivot]) = (b[pivot], b[col]);
            }

            for (int r = col + 1; r < p; r++)
            {
                double factor = a[r * p + col] / a[col * p + col];
                if (factor == 0.0) continue;
                for (int c = col; c < p; c++) a[r * p + c] -= factor * a[col * p + c];
                b[r] -= factor * b[col];
            }
        }

        var solution = new double[p];
        for (int r = p - 1; r >= 0; r--)
        {
            double sum = b[r];
            for (int c = r + 1; c < p; c++) sum -= a[r * p + c] * solution[c];
            solution[r] = sum / a[r * p + r];
        }

        return solution;
    }

    /// <summary>
    /// Selects the elements of <paramref name="values"/> at <paramref name="indices"/>.
    /// </summary>
    private Vector<T> GatherElements(Vector<T> values, int[] indices)
    {
        if (indices.Length == 0)
        {
            return new Vector<T>(0);
        }

        return Engine.TensorGather(values.AsTensor(), new Tensor<int>(indices, new[] { indices.Length }), 0).ToVector();
    }

    /// <summary>
    /// Gets calibrated probability predictions.
    /// </summary>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (!_isTrained)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        if (_options.CalibrationMethod == ProbabilityCalibrationMethod.None
            || _options.CalibrationMethod == ProbabilityCalibrationMethod.Auto)
        {
            // No calibration, return raw probabilities
            return Uncalibrated(_baseClassifier, input);
        }

        if (input.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        if (_foldModels is not { } folds)
        {
            return NumClasses == 2
                ? Calibrated(_baseClassifier, input, PackParameters().ToArray(), new[] { _isotonicMapping }, 0)
                : Calibrated(_baseClassifier, input, _classCalibration, _classIsotonicMappings, 0);
        }

        int calibrators = NumClasses == 2 ? 1 : NumClasses;
        var sum = Tensor<T>.FromMatrix(Calibrated(folds[0], input, _classCalibration, _classIsotonicMappings, 0));
        for (int fold = 1; fold < folds.Length; fold++)
        {
            sum = Engine.TensorAdd(sum, Tensor<T>.FromMatrix(
                Calibrated(folds[fold], input, _classCalibration, _classIsotonicMappings, fold * calibrators)));
        }

        return Engine.TensorDivideScalar(sum, NumOps.FromDouble(folds.Length)).ToMatrix();
    }

    // The calibrated probabilities of one model, whose calibrators start at the given one.
    private Matrix<T> Calibrated(
        IClassifier<T> model, Matrix<T> input, T[] coefficients, (T prob, T calibrated)[]?[] mappings, int first)
    {
        var uncalibrated = Uncalibrated(model, input);
        if (NumClasses > 2)
        {
            // Each class's calibrated probability, divided by the row's total (uniform where every calibrator
            // gives zero), as scikit-learn's CalibratedClassifierCV.
            var columns = new Vector<T>[NumClasses];
            for (int c = 0; c < NumClasses; c++)
            {
                columns[c] = CalibrateProbabilities(uncalibrated.GetColumn(c), coefficients,
                    (first + c) * CoefficientsPerCalibrator, mappings[first + c]);
            }

            var engine = Engine;
            var stacked = Tensor<T>.FromMatrix(StackColumns(columns));
            var totals = engine.ReduceSum(stacked, new[] { 1 }, true);
            var positive = engine.TensorBroadcastTo(engine.TensorGreaterThan(totals, NumOps.Zero), stacked.Shape.ToArray());
            var divided = engine.TensorDivide(stacked, engine.TensorBroadcastTo(
                engine.TensorWhere(engine.TensorGreaterThan(totals, NumOps.Zero), totals, engine.TensorOnesLike(totals)),
                stacked.Shape.ToArray()));
            var uniform = engine.TensorMultiplyScalar(engine.TensorOnesLike(stacked), NumOps.FromDouble(1.0 / NumClasses));
            return engine.TensorWhere(positive, divided, uniform).ToMatrix();
        }

        // Binary classification: calibrate positive class
        var calibP = CalibrateProbabilities(
            uncalibrated.GetColumn(SecondClassColumn), coefficients, first * CoefficientsPerCalibrator, mappings[first]);
        var calibN = Engine.ScalarMinusTensor(NumOps.One, calibP.AsTensor()).ToVector();
        return StackColumns(new[] { calibN, calibP });
    }

    /// <summary>
    /// Applies the fitted calibration to every probability in <paramref name="probabilities"/>.
    /// </summary>
    // Calibrates with one calibrator: its six coefficients at offset in their packing order (Platt A and B, beta A,
    // B and C, temperature) and its isotonic mapping.
    private Vector<T> CalibrateProbabilities(Vector<T> probabilities, T[] coefficients, int offset,
        (T prob, T calibrated)[]? isotonicMapping)
    {
        var engine = Engine;
        var p = _calibratesDecisions ? probabilities.AsTensor()
            : _options.CalibrationMethod == ProbabilityCalibrationMethod.PlattScaling ? ClampForLogit(probabilities.AsTensor())
            : ClampProbabilities(probabilities.AsTensor());

        switch (_options.CalibrationMethod)
        {
            case ProbabilityCalibrationMethod.PlattScaling:
                return engine.Sigmoid(engine.TensorAddScalar(
                    engine.TensorMultiplyScalar(_calibratesDecisions ? p : Logit(p).AsTensor(), coefficients[offset]), coefficients[offset + 1])).ToVector();

            case ProbabilityCalibrationMethod.IsotonicRegression:
                return InterpolateIsotonic(p, isotonicMapping);

            case ProbabilityCalibrationMethod.BetaCalibration:
                var logP = engine.TensorMultiplyScalar(engine.TensorLog(p), coefficients[offset + 2]);
                var log1mP = engine.TensorMultiplyScalar(
                    engine.TensorLog(engine.ScalarMinusTensor(NumOps.One, p)), coefficients[offset + 3]);
                return engine.Sigmoid(engine.TensorAddScalar(engine.TensorSubtract(logP, log1mP), coefficients[offset + 4])).ToVector();

            case ProbabilityCalibrationMethod.TemperatureScaling:
                return engine.Sigmoid(engine.TensorDivideScalar(Logit(p).AsTensor(), coefficients[offset + 5])).ToVector();

            default:
                return p.ToVector();
        }
    }

    /// <summary>
    /// Interpolates isotonic regression mapping.
    /// </summary>
    private Vector<T> InterpolateIsotonic(Tensor<T> p, (T prob, T calibrated)[]? mapping)
    {
        if (mapping == null || mapping.Length == 0)
            return p.ToVector();

        var engine = Engine;
        int m = mapping.Length;
        var knotProbs = new T[m];
        var knotValues = new T[m];
        for (int k = 0; k < m; k++)
        {
            (knotProbs[k], knotValues[k]) = mapping[k];
        }

        var xs = new Tensor<T>(knotProbs, new[] { m });
        var ys = new Tensor<T>(knotValues, new[] { m });
        if (m == 1)
        {
            return FilledVector(p.Length, knotValues[0]);
        }

        // Bracketing knots: low = last knot with prob <= p (clamped so that low + 1 exists)
        var low = engine.TensorClamp(
            engine.TensorAddScalar(engine.TensorSearchSorted(xs, p, true), -1), 0, m - 2);
        var high = engine.TensorAddScalar(low, 1);
        var xLow = engine.TensorGather(xs, low, 0);
        var xHigh = engine.TensorGather(xs, high, 0);
        var yLow = engine.TensorGather(ys, low, 0);
        var yHigh = engine.TensorGather(ys, high, 0);

        // Linear interpolation (falls back to the low knot when the bracket is narrower than 1e-10)
        var range = engine.TensorSubtract(xHigh, xLow);
        var narrow = engine.TensorLessThan(range, Tolerance(1e-10));
        var safeRange = engine.TensorWhere(narrow, FilledVector(p.Length, NumOps.One).AsTensor(), range);
        var t = engine.TensorDivide(engine.TensorSubtract(p, xLow), safeRange);
        var interpolated = engine.TensorAdd(
            engine.TensorMultiply(yLow, engine.ScalarMinusTensor(NumOps.One, t)),
            engine.TensorMultiply(yHigh, t));
        var result = engine.TensorWhere(narrow, yLow, interpolated);

        // Boundary cases: at or below the first knot / at or above the last knot
        var belowFirst = engine.TensorLessEqual(p, FilledVector(p.Length, knotProbs[0]).AsTensor());
        var aboveLast = engine.TensorGreaterEqual(p, FilledVector(p.Length, knotProbs[m - 1]).AsTensor());
        result = engine.TensorWhere(belowFirst, FilledVector(p.Length, knotValues[0]).AsTensor(), result);
        result = engine.TensorWhere(aboveLast, FilledVector(p.Length, knotValues[m - 1]).AsTensor(), result);
        return result.ToVector();
    }

    /// <inheritdoc/>
    private Vector<T> PackParameters()
    {
        // The two-class calibrator's coefficients, then each class's calibrator for more than two classes
        var coefficients = new[] { _plattA, _plattB, _betaA, _betaB, _betaC, _temperature };
        return _classCalibration.Length == 0
            ? new Vector<T>(coefficients)
            : new Vector<T>(coefficients.Concat(_classCalibration).ToArray());
    }

    /// <inheritdoc/>
    private void UnpackParameters(Vector<T> parameters)
    {
        if (parameters.Length < 6)
        {
            // Accept silently for untrained models — calibration parameters come from training
            return;
        }

        _plattA = parameters[0];
        _plattB = parameters[1];
        _betaA = parameters[2];
        _betaB = parameters[3];
        _betaC = parameters[4];
        _temperature = parameters[5];
        int extra = parameters.Length - CoefficientsPerCalibrator;
        _classCalibration = extra > 0 && extra % CoefficientsPerCalibrator == 0
            ? parameters.ToArray().Skip(CoefficientsPerCalibrator).ToArray()
            : Array.Empty<T>();
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("CalibratedClassifier._calibratesDecisions", () => _calibratesDecisions = false);
        state.ResetWhenAbsent("CalibratedClassifier._foldModels", () => _foldModels = null);
        state.ResetWhenAbsent("CalibratedClassifier._plainPlattTargets", () => _plainPlattTargets = true);
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = Clone();
        if (newModel is CalibratedClassifier<T> calibrated)
        {
            calibrated.SetParameters(parameters);
        }
        return newModel;
    }

    private static T DeserializeValue(JToken? token, T defaultValue)
    {
        if (token is null || token.Type == JTokenType.Null)
            return defaultValue;

        var result = token.ToObject<T>();
        return result is not null ? result : defaultValue;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["CalibrationMethod"] = _options.CalibrationMethod.ToString();
        metadata.AdditionalInfo["CrossValidationFolds"] = _options.CrossValidationFolds;
        metadata.AdditionalInfo["Ensemble"] = _foldModels is not null;
        metadata.AdditionalInfo["PlattA"] = NumOps.ToDouble(_plattA);
        metadata.AdditionalInfo["PlattB"] = NumOps.ToDouble(_plattB);
        metadata.AdditionalInfo["BetaA"] = NumOps.ToDouble(_betaA);
        metadata.AdditionalInfo["BetaB"] = NumOps.ToDouble(_betaB);
        metadata.AdditionalInfo["BetaC"] = NumOps.ToDouble(_betaC);
        metadata.AdditionalInfo["Temperature"] = NumOps.ToDouble(_temperature);
        return metadata;
    }
}
