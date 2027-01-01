using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Regression;

/// <summary>Histogram gradient boosting for regression, with the results of scikit-learn's.</summary>
/// <typeparam name="T">The numeric type of the data. Training computes in double precision for every type.</typeparam>
/// <remarks>
/// <para>
/// Each iteration adds a tree fitted to what the trees before it still get wrong. Values are grouped into bins first,
/// so a split search costs one pass over the bins instead of over the sorted values. Missing values (NaN) are accepted
/// in training and prediction: every split learns which side they take.
/// </para>
/// <para><b>For Beginners:</b> Many small decision trees are trained one after another, each correcting the ones before.
/// This is a strong first choice for tables of numbers, from a few hundred rows to millions.</para>
/// </remarks>
/// <example>
/// <code>
/// // Create a histogram-based gradient boosting regression for fast large-scale training
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train through the facade: the builder runs validation, preprocessing and the training pipeline,
/// // then hands back a result you predict on.
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new HistGradientBoostingRegression&lt;double&gt;(
///         new HistGradientBoostingOptions { MinSamplesLeaf = 1 })) // the default of 20 needs more rows
///     .Build(features, targets);
///
/// // Predict for a new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("LightGBM: A Highly Efficient Gradient Boosting Decision Tree", "https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree", Year = 2017, Authors = "Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, Tie-Yan Liu")]
[ResearchPaper("XGBoost: A Scalable Tree Boosting System", "https://arxiv.org/abs/1603.02754", Year = 2016, Authors = "Tianqi Chen, Carlos Guestrin")]
public partial class HistGradientBoostingRegression<T> : ModelBase<T, Matrix<T>, Vector<T>>, IConfigurableModel<T>, IDirectFitModel
{
    private readonly HistGradientBoostingOptions _options;
    private readonly ILossFunction<T> _defaultLossFunction = new MeanSquaredErrorLoss<T>();

    // Saved by RegisterState.
    [Scratch]
    private BoostedTreeModel? _model;

    // Filled only while a file of 0.236.1 or earlier loads.
    [Scratch]
    private readonly BoostedModelBinding.EarlierForest _earlier = new();

    // Prediction must keep using the objective of the successful fit, even when the options change.
    [Scratch]
    private HistGradientBoostingLoss? _fittedLoss;

    /// <summary>Creates the model.</summary>
    /// <param name="options">The settings, or null for the defaults.</param>
    public HistGradientBoostingRegression(HistGradientBoostingOptions? options = null)
    {
        _options = options ?? new HistGradientBoostingOptions();
    }

    /// <inheritdoc/>
    public ModelOptions GetOptions() => _options;

    bool IDirectFitModel.FitsInTrain => true;

    /// <summary>Gets or sets the names <see cref="GetFeatureImportance"/> uses, one per feature.</summary>
    public string[]? FeatureNames { get; set; }

    /// <inheritdoc/>
    public override ILossFunction<T> DefaultLossFunction => _defaultLossFunction;

    /// <summary>False: the trees come from <see cref="Train"/>, not from an optimizer.</summary>
    public override bool SupportsParameterInitialization => false;

    // The gamma and Poisson trees add up to the logarithm of the prediction.
    private bool PredictsLogarithm => _fittedLoss is HistGradientBoostingLoss.Gamma or HistGradientBoostingLoss.Poisson;

    /// <summary>Trains the model, replacing any earlier fit.</summary>
    /// <param name="x">The features, one row per sample; NaN marks a missing value.</param>
    /// <param name="y">The targets.</param>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x is null) throw new ArgumentNullException(nameof(x));
        if (y is null) throw new ArgumentNullException(nameof(y));
        if (x.Rows != y.Length) throw new ArgumentException($"There are {x.Rows} rows and {y.Length} targets.");

        BuildCancellation.ThrowIfRequested();
        double[] targets = DecisionTreeRegression<T>.ToDoubles(y);
        var loss = _options.Loss;
        _model = HistogramBooster.Fit(DecisionTreeRegression<T>.ToColumns(x), targets, null, Objective(targets, loss), Settings(), stratify: false);
        _fittedLoss = loss;
        _numFeatures = x.Columns;
    }

    private int _numFeatures;

    /// <summary>Predicts the target of each row.</summary>
    /// <param name="input">The features, one row per sample; NaN marks a missing value.</param>
    /// <returns>One prediction per row.</returns>
    [AiDotNet.Attributes.ScalarKernel("Direct double-to-T conversion from raw tree scores.")]
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        double[] scores = RawScores(input)[0];
        int n = scores.Length;
        bool exp = PredictsLogarithm;
        if (!exp && typeof(T) == typeof(double))
        {
            return new Vector<T>((T[])(object)scores);
        }

        var result = new T[n];
        if (exp)
        {
            for (int i = 0; i < n; i++) result[i] = NumOps.FromDouble(Math.Exp(scores[i]));
        }
        else
        {
            for (int i = 0; i < n; i++) result[i] = NumOps.FromDouble(scores[i]);
        }
        return new Vector<T>(result);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata() => new()
    {
        AdditionalInfo = new Dictionary<string, object>
        {
            { "NumberOfTrees", _model?.Trees.Count ?? 0 },
            { "Loss", (_fittedLoss ?? _options.Loss).ToString() },
            { "NumberOfIterations", _options.NumberOfIterations },
            { "LearningRate", _options.LearningRate },
            { "MaxBins", _options.MaxBins },
            { "MaxDepth", _options.MaxDepth ?? -1 },
            { "MaxLeafNodes", _options.MaxLeafNodes ?? -1 },
            { "MinSamplesLeaf", _options.MinSamplesLeaf },
            { "L1Regularization", _options.L1Regularization },
            { "L2Regularization", _options.L2Regularization },
        },
    };

    /// <summary>
    /// Each feature's share of the loss reduction over all splits; the shares add up to 1 unless no tree split.
    /// </summary>
    /// <returns>The shares by feature name; empty before training.</returns>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var result = new Dictionary<string, T>();
        if (_model is null) return result;

        T[] shares = _model.Importances().Select(NumOps.FromDouble).ToArray();
        for (int f = 0; f < shares.Length; f++)
        {
            result[FeatureNames is { } names && f < names.Length ? names[f] : $"Feature_{f}"] = shares[f];
        }

        return result;
    }

    /// <summary>The features the trees split on, ascending.</summary>
    /// <returns>The feature indices; empty before training.</returns>
    public override IEnumerable<int> GetActiveFeatureIndices() => _model?.UsedFeatures() ?? Array.Empty<int>();

    /// <inheritdoc/>
    public override bool IsFeatureUsed(int featureIndex) => GetActiveFeatureIndices().Contains(featureIndex);

    /// <summary>A copy of this trained model with other starting scores and leaf values.</summary>
    /// <param name="parameters">As many values as <c>GetParameters</c> returns, in that order.</param>
    /// <returns>The copy; this model does not change.</returns>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters) => CopyWithParameters(parameters);

    /// <inheritdoc/>
    protected override void RegisterState(ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        void RestoreLoss(int value)
        {
            var loss = (HistGradientBoostingLoss)value;
            if (!Enum.IsDefined(typeof(HistGradientBoostingLoss), loss))
                throw new InvalidDataException($"Unknown fitted-loss value {value} in the saved histogram boosting model.");
            _fittedLoss = loss;
        }

        state.DeclareInt32("fitted-loss", () => (int)(_fittedLoss ?? _options.Loss), RestoreLoss);
        state.ResetWhenAbsent("fitted-loss", () => RestoreLoss((int)_options.Loss));
        BoostedModelBinding.DeclareEarlier(state, "HistGradientBoostingRegression", _earlier, classifier: false);
        BoostedModelBinding.Declare(state, GetType(), () => _model, model => _model = model,
            () => _options.CategoricalFeatures, value => _options.CategoricalFeatures = value,
            () => _options.MonotonicConstraints, value => _options.MonotonicConstraints = value,
            () => _options.InteractionConstraints, value => _options.InteractionConstraints = value,
            _earlier, () => _options.LearningRate, () => _options.UseSoftTree = false, classifier: false);
    }

    /// <summary>The parameters are the starting scores, then every leaf value in tree order.</summary>
    protected override void RegisterComponents()
    {
        base.RegisterComponents();
        RegisterParameterComponent(BoostedModelBinding.Parameters<T>(GetType(), () => _model, model => _model = model, _earlier));
    }

    private BoostingObjective Objective(double[] targets, HistGradientBoostingLoss loss)
    {
        if (_options.Quantile.HasValue != (loss == HistGradientBoostingLoss.Quantile))
        {
            throw new InvalidOperationException(_options.Quantile.HasValue
                ? $"Quantile is set but Loss is {loss}. Set Loss to Quantile to use it."
                : "The quantile loss needs a Quantile between 0 and 1.");
        }

        switch (loss)
        {
            case HistGradientBoostingLoss.SquaredError:
                return new SquaredErrorObjective();
            case HistGradientBoostingLoss.AbsoluteError:
                return QuantileObjective.AbsoluteError();
            case HistGradientBoostingLoss.Quantile when _options.Quantile is > 0 and < 1:
                return QuantileObjective.ForLevel(_options.Quantile.Value);
            case HistGradientBoostingLoss.Quantile:
                throw new InvalidOperationException($"Quantile must be between 0 and 1; got {_options.Quantile}.");
            case HistGradientBoostingLoss.Gamma:
                if (targets.Any(value => value <= 0)) throw new ArgumentException("The gamma loss needs targets above 0.");
                return new GammaObjective();
            case HistGradientBoostingLoss.Poisson:
                if (targets.Any(value => value < 0) || targets.Sum() <= 0)
                {
                    throw new ArgumentException("The Poisson loss needs targets of 0 or more, not all of them 0.");
                }

                return new PoissonObjective();
            default:
                throw new InvalidOperationException($"Unknown loss {loss}.");
        }
    }

    private double[][] RawScores(Matrix<T> input)
    {
        if (_model is null) throw new InvalidOperationException("Train the model before predicting.");
        if (_numFeatures > 0 && input.Columns != _numFeatures)
        {
            throw new ArgumentException(
                $"Input has {input.Columns} features, but model was trained with {_numFeatures} features.",
                nameof(input));
        }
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
