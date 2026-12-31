using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Classification.Boosting;

/// <summary>Histogram gradient boosting for classification, with the results of scikit-learn's.</summary>
/// <typeparam name="T">The numeric type of the data. Training computes in double precision for every type.</typeparam>
/// <remarks>
/// <para>
/// Each iteration adds a tree (with three classes or more, one per class) fitted to what the trees before it still get
/// wrong. Values are grouped into bins first, so a split search costs one pass over the bins. Missing values (NaN) are
/// accepted in training and prediction: every split learns which side they take.
/// </para>
/// <para><b>For Beginners:</b> Many small decision trees are trained one after another, each correcting the ones before.
/// This is a strong first choice for tables of numbers, from a few hundred rows to millions.</para>
/// </remarks>
/// <example>
/// <code>
/// // Prepare training data: 6 samples with 2 features
/// var features = new Matrix&lt;double&gt;(6, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 5.0; features[3, 1] = 5.1;
/// features[4, 0] = 5.2; features[4, 1] = 4.9;
/// features[5, 0] = 4.8; features[5, 1] = 5.0;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train through the facade: the builder configures the model, runs the training pipeline and
/// // returns a result to predict on.
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new HistGradientBoostingClassifier&lt;double&gt;(
///         new HistGradientBoostingClassifierOptions&lt;double&gt; { MinSamplesLeaf = 1 })) // the default of 20 needs more rows
///     .Build(features, labels);
///
/// // Predict class for new sample
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree")]
[ResearchPaper("XGBoost: A Scalable Tree Boosting System", "https://arxiv.org/abs/1603.02754", Year = 2016, Authors = "Tianqi Chen, Carlos Guestrin")]
public partial class HistGradientBoostingClassifier<T> : ProbabilisticClassifierBase<T>, IFeatureAware
{
    private readonly HistGradientBoostingClassifierOptions<T> _options;

    // Saved by RegisterState.
    [Scratch]
    private BoostedTreeModel? _model;

    // Filled only while a file of 0.236.1 or earlier loads.
    [Scratch]
    private readonly BoostedModelBinding.EarlierForest _earlier = new();

    /// <summary>Creates the classifier.</summary>
    /// <param name="options">The settings, or null for the defaults.</param>
    public HistGradientBoostingClassifier(HistGradientBoostingClassifierOptions<T>? options = null)
        : base(options ??= new HistGradientBoostingClassifierOptions<T>())
    {
        _options = options;
    }

    /// <summary>Trains the classifier, replacing any earlier fit.</summary>
    /// <param name="x">The features, one row per sample; NaN marks a missing value.</param>
    /// <param name="y">The class labels; any numbers.</param>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length) throw new ArgumentException($"There are {x.Rows} rows and {y.Length} labels.");
        // Class identity belongs to T. Adjacent long or decimal labels may have the same double representation.
        T[] labels = y.ToArray();
        if (AiDotNet.Helpers.NumericalStabilityHelper.ContainsNaN(y)) throw new ArgumentException("The class labels must not be NaN.");
        var comparer = Comparer<T>.Create((a, b) => NumOps.Compare(a, b));
        T[] known = labels.Distinct().OrderBy(label => label, comparer).ToArray();
        ValidateThreshold(known.Length);

        if (known.Length > 2 && _options.MonotonicConstraints?.Any(direction => direction != 0) == true)
        {
            throw new ArgumentException("Monotonic constraints need two classes; with more, no single score can be monotonic.");
        }

        double[] classes = labels.Select(label => (double)Array.BinarySearch(known, label, comparer)).ToArray();
        BoostingObjective objective = known.Length > 2 ? new MulticlassLogLossObjective(known.Length) : new BinaryLogLossObjective();
        _model = HistogramBooster.Fit(DecisionTreeRegression<T>.ToColumns(x), classes, null, objective, Settings(), stratify: true);
        NumFeatures = x.Columns;
        ClassLabels = new Vector<T>(known);
        NumClasses = known.Length;
        TaskType = InferTaskType(y);
    }

    /// <summary>
    /// Predicts the class of each row: the most likely one or, with two classes, the larger label when its probability
    /// reaches <see cref="ClassifierOptions{T}.DecisionThreshold"/> (at the default of 0.5: when it is above it).
    /// </summary>
    /// <param name="input">The features, one row per sample; NaN marks a missing value.</param>
    /// <returns>One of the training labels per row.</returns>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        T[] labels = ClassLabels?.ToArray() ?? throw new InvalidOperationException("Train the model before predicting.");
        double threshold = ValidateThreshold(labels.Length);
        double[][] raw = RawScores(input);
        int rows = input.Rows;
        var result = new T[rows];
        if (raw.Length > 1)
        {
            for (int row = 0; row < rows; row++)
            {
                result[row] = labels[Largest(raw, row)];
            }
        }
        else
        {
            double[] scores = raw[0];
            bool multiLabel = labels.Length > 1;
            T label0 = labels[0];
            T label1 = multiLabel ? labels[1] : label0;
            for (int row = 0; row < rows; row++)
            {
                result[row] = multiLabel && IsSecondClass(scores[row], threshold) ? label1 : label0;
            }
        }
        return new Vector<T>(result);
    }

    /// <summary>The probability of each class.</summary>
    /// <param name="input">The features, one row per sample; NaN marks a missing value.</param>
    /// <returns>One row per sample and one column per class, in the order of the class labels; each row adds up to 1.</returns>
    public override Matrix<T> PredictProbabilities(Matrix<T> input) => FromLogProbabilities(input, Math.Exp);

    /// <summary>
    /// The natural logarithm of each class's probability, computed from the scores, so it stays exact for probabilities
    /// too small to store.
    /// </summary>
    /// <param name="input">The features, one row per sample; NaN marks a missing value.</param>
    /// <returns>One row per sample and one column per class, in the order of the class labels.</returns>
    public override Matrix<T> PredictLogProbabilities(Matrix<T> input) => FromLogProbabilities(input, value => value);

    /// <summary>
    /// Each feature's share of the loss reduction over all splits; the shares add up to 1 unless no tree split.
    /// </summary>
    /// <returns>The shares by feature name; empty before training.</returns>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        double[] shares = _model?.Importances() ?? Array.Empty<double>();
        T[] values = shares.Select(NumOps.FromDouble).ToArray();
        return Enumerable.Range(0, shares.Length).ToDictionary(
            f => FeatureNames is { } names && f < names.Length ? names[f] : $"Feature_{f}", f => values[f]);
    }

    /// <summary>The features the trees split on, ascending.</summary>
    /// <returns>The feature indices; empty before training.</returns>
    public override IEnumerable<int> GetActiveFeatureIndices() => _model?.UsedFeatures() ?? Array.Empty<int>();

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex) => GetActiveFeatureIndices().Contains(featureIndex);

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        BoostedModelBinding.DeclareEarlier(state, "HistGradientBoostingClassifier", _earlier, classifier: true);
        BoostedModelBinding.Declare(state, GetType(), () => _model, model => _model = model,
            () => _options.CategoricalFeatures, value => _options.CategoricalFeatures = value,
            () => _options.MonotonicConstraints, value => _options.MonotonicConstraints = value,
            () => _options.InteractionConstraints, value => _options.InteractionConstraints = value,
            _earlier, () => _options.LearningRate, () => _options.UseSoftTree = false, classifier: true);
    }

    /// <summary>The parameters are the starting scores, then every leaf value in tree order.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(BoostedModelBinding.Parameters<T>(GetType(), () => _model, model => _model = model, _earlier));
    }

    // The caller may tune the threshold between predictions. Use one checked value for the entire batch.
    private double ValidateThreshold(int classCount)
    {
        double threshold = _options.DecisionThreshold;
        if (!(threshold >= 0 && threshold <= 1))
            throw new InvalidOperationException($"DecisionThreshold must be from 0 to 1; got {threshold}.");
        if (classCount > 2 && threshold != 0.5)
            throw new InvalidOperationException($"DecisionThreshold needs two classes; the labels have {classCount}.");
        return threshold;
    }

    // At the default threshold a tie goes to the first class, as in scikit-learn; a chosen threshold is itself enough.
    private static bool IsSecondClass(double score, double threshold) => threshold == 0.5
        ? score > 0
        : 1 / (1 + Math.Exp(-score)) >= threshold;

    // The first of equal scores wins, as in scikit-learn.
    private static int Largest(double[][] raw, int row)
    {
        int best = 0;
        for (int k = 1; k < raw.Length; k++)
        {
            if (raw[k][row] > raw[best][row]) best = k;
        }

        return best;
    }

    [AiDotNet.Attributes.ScalarKernel("Direct row-wise log-softmax conversion into output matrix.")]
    private Matrix<T> FromLogProbabilities(Matrix<T> input, Func<double, double> convert)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        double[][] raw = RawScores(input);
        int rows = input.Rows;
        int numClasses = NumClasses;
        if (rows == 0) return new Matrix<T>(0, numClasses);

        var result = new Matrix<T>(rows, numClasses);
        if (numClasses == 1)
        {
            T val = NumOps.FromDouble(convert(0.0));
            for (int row = 0; row < rows; row++) result[row, 0] = val;
            return result;
        }

        if (raw.Length == 1)
        {
            double[] s = raw[0];
            for (int row = 0; row < rows; row++)
            {
                double score = s[row];
                double largest = score > 0.0 ? score : 0.0;
                double logSum = largest + Math.Log(Math.Exp(-largest) + Math.Exp(score - largest));
                result[row, 0] = NumOps.FromDouble(convert(-logSum));
                result[row, 1] = NumOps.FromDouble(convert(score - logSum));
            }
            return result;
        }

        int kCount = raw.Length;
        for (int row = 0; row < rows; row++)
        {
            double largest = raw[0][row];
            for (int k = 1; k < kCount; k++)
            {
                double v = raw[k][row];
                if (v > largest) largest = v;
            }
            double sumExp = 0.0;
            for (int k = 0; k < kCount; k++)
            {
                sumExp += Math.Exp(raw[k][row] - largest);
            }
            double logSum = largest + Math.Log(sumExp);
            for (int k = 0; k < kCount; k++)
            {
                result[row, k] = NumOps.FromDouble(convert(raw[k][row] - logSum));
            }
        }

        return result;
    }

    private double[][] RawScores(Matrix<T> input)
    {
        if (_model is null) throw new InvalidOperationException("Train the model before predicting.");
        var soft = new SoftTreeSettings(_options.UseSoftTree, _options.SoftTreeTemperature, _options.ScaleSoftTreeTemperature,
            _options.SoftTreeSpread, _model.Spreads);
        return _model.RawScores(DecisionTreeRegression<T>.ToColumns(input), input.Rows,
            HistogramBooster.Threads(_options.NJobs), soft.Enabled ? soft.Gates() : null);
    }

    private HistogramBoostingSettings Settings() => new()
    {
        Seed = _options.Seed,
        MaxBins = _options.MaxBins,
        NumberOfIterations = _options.NumberOfIterations,
        LearningRate = _options.LearningRate,
        MaxDepth = _options.MaxDepth,
        MaxLeafNodes = _options.MaxLeafNodes,
        MinSamplesLeaf = _options.MinSamplesLeaf,
        L1Regularization = _options.L1Regularization,
        L2Regularization = _options.L2Regularization,
        MaxFeatures = _options.MaxFeatures,
        CategoricalFeatures = _options.CategoricalFeatures,
        MonotonicConstraints = _options.MonotonicConstraints,
        InteractionConstraints = _options.InteractionConstraints,
        UseEarlyStopping = _options.UseEarlyStopping,
        ValidationFraction = _options.ValidationFraction,
        EarlyStoppingRounds = _options.EarlyStoppingRounds,
        Tolerance = _options.Tolerance,
        NJobs = _options.NJobs,
    };
}
