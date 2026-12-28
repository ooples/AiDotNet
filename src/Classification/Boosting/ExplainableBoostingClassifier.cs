using AiDotNet.Attributes;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Classification.Boosting;

/// <summary>
/// Explainable Boosting Machine (EBM) for interpretable classification.
/// </summary>
/// <remarks>
/// <para>
/// EBM is a Generalized Additive Model (GAM) with boosting that provides glass-box
/// interpretability while maintaining high accuracy. It learns smooth functions for
/// each feature and optionally pairwise interactions.
/// </para>
/// <para>
/// <b>For Beginners:</b> EBM is special because it gives you the best of both worlds:
/// - High accuracy (comparable to gradient boosting and random forests)
/// - Full interpretability (you can see exactly why each prediction was made)
///
/// How it works:
/// 1. For each feature, EBM learns a "shape function" that shows how that feature
///    affects the prediction
/// 2. The final prediction is simply the sum of all these shape functions plus
///    an intercept, passed through sigmoid for probability
/// 3. You can plot these shape functions to understand exactly how the model
///    uses each feature
///
/// For example, in predicting loan defaults:
/// - The shape function for "income" might show higher income = lower risk
/// - The shape function for "debt_ratio" might show higher ratio = higher risk
/// - The prediction combines: intercept + f(income) + f(debt_ratio) + ...
///
/// This additive structure makes EBM uniquely interpretable while still being accurate.
/// </para>
/// <para>
/// Reference: Lou, Y., et al. "Intelligible Models for Healthcare: Predicting
/// Pneumonia Risk and Hospital 30-day Readmission" (2012).
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create EBM classifier for interpretable predictions
/// var options = new ExplainableBoostingClassifierOptions&lt;double&gt;();
///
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
/// // Train additive model with per-feature shape functions
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ExplainableBoostingClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict with full interpretability (shape function contributions visible)
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Interpretable)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("InterpretML: A Unified Framework for Machine Learning Interpretability", "https://arxiv.org/abs/1909.09223", Year = 2019, Authors = "Harsha Nori, Samuel Jenkins, Paul Koch, Rich Caruana")]
public partial class ExplainableBoostingClassifier<T> : EnsembleClassifierBase<T>
{
    /// <summary>
    /// Shape functions for each feature (additive terms).
    /// Indexed as: _shapeFunction[featureIndex][binIndex]
    /// </summary>
    private List<Vector<T>> _shapeFunctions;

    /// <summary>
    /// Bin edges for each feature.
    /// Indexed as: _binEdges[featureIndex][edgeIndex]
    /// </summary>
    [Buffer]
    private List<Vector<T>> _binEdges;

    /// <summary>
    /// Interaction terms: pairs of features and their joint effect.
    /// </summary>
    private Dictionary<(int, int), Matrix<T>> _interactionTerms;

    // Whether the loaded file lacks the interaction terms its model was trained with, as files of versions before 0.238.0
    // do. Saved, so that saving such a model again does not make it look complete.
    private bool _interactionTermsNotInFile;

    // Whether the pairs come from a version before 0.238.0, whose grids held the first bins of a feature one by one and
    // all further ones in the last cell. Such a caller can keep the pairs itself and put them back into InteractionTerms.
    private bool _lastPairCellHoldsRest;

    /// <summary>
    /// The intercept (baseline log-odds).
    /// </summary>
    private T _intercept;

    /// <summary>
    /// Number of features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly ExplainableBoostingClassifierOptions<T> _options;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random _random;

    /// <summary>
    /// Gets the intercept (baseline log-odds).
    /// </summary>
    public T Intercept => _intercept;

    /// <summary>
    /// Gets the shape functions for each feature.
    /// </summary>
    public IReadOnlyList<Vector<T>> ShapeFunctions => _shapeFunctions;

    /// <summary>
    /// Gets the bin edges for each feature.
    /// </summary>
    public IReadOnlyList<Vector<T>> BinEdges => _binEdges;

    /// <summary>
    /// Gets the interaction terms.
    /// </summary>
    public IReadOnlyDictionary<(int, int), Matrix<T>> InteractionTerms => _interactionTerms;

    /// <summary>
    /// Initializes a new instance of ExplainableBoostingClassifier.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    public ExplainableBoostingClassifier(
        ExplainableBoostingClassifierOptions<T>? options = null)
        : base(options ??= new ExplainableBoostingClassifierOptions<T>(), new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options;
        _shapeFunctions = [];
        _binEdges = [];
        _interactionTerms = new Dictionary<(int, int), Matrix<T>>();
        _intercept = NumOps.Zero;
        _numFeatures = 0;
        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Returns the model type identifier.
    /// </summary>

    /// <summary>
    /// Trains the EBM classifier using cyclic gradient boosting.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        AdditiveShapes.RequireStrength(_options.L1Regularization, nameof(_options.L1Regularization));
        AdditiveShapes.RequireStrength(_options.L2Regularization, nameof(_options.L2Regularization));
        AdditiveShapes.RequireStrength(_options.ShapeSmoothing, nameof(_options.ShapeSmoothing));
        ValidateBoostingOptions();

        _numFeatures = x.Columns;
        int n = x.Rows;
        NumFeatures = _numFeatures;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;

        if (NumClasses != 2)
        {
            throw new NotSupportedException(
                $"EBM classifier currently supports binary classification only (found {NumClasses} classes).");
        }

        TaskType = InferTaskType(y);

        _random = FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;

        var engine = Engine;

        // Convert to binary labels
        T positiveClass = ClassLabels[ClassLabels.Length - 1];
        var yBinary = engine.TensorEquals(y.AsTensor(), positiveClass).ToVector();

        // Create bins for each feature, and map the samples to them
        CreateBins(x);
        var sampleBins = new Tensor<int>[_numFeatures];
        for (int f = 0; f < _numFeatures; f++)
        {
            sampleBins[f] = GetBinIndices(x.GetColumn(f), f);
        }

        FitTerms(sampleBins.Select(bins => bins.ToArray()).ToArray(), ConversionsHelper.ToDoubles<T>(yBinary.AsSpan()));

        // Center shape functions (subtract mean to make intercept interpretable)
        CenterShapeFunctions(sampleBins, n);

        // Calculate feature importances
        CalculateFeatureImportances();
    }

    /// <summary>
    /// Predicts class labels for input samples.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        return PredictBinaryLabels(PredictProbabilities(input));
    }

    /// <summary>
    /// Predicts class probabilities for input samples.
    /// </summary>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (NumClasses != 2)
        {
            throw new NotSupportedException(
                $"EBM classifier currently supports binary classification only (NumClasses={NumClasses}).");
        }

        if (input.Columns != _numFeatures)
        {
            throw new ArgumentException(
                $"Input has {input.Columns} features, but model was trained with {_numFeatures} features.",
                nameof(input));
        }

        if (_interactionTermsNotInFile && _interactionTerms.Count == 0) throw AdditiveModelFitter.PairsNotInFile();

        int n = input.Rows;
        if (n == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        var engine = Engine;
        var bins = new Tensor<int>[_numFeatures];
        for (int f = 0; f < _numFeatures; f++)
        {
            bins[f] = GetBinIndices(input.GetColumn(f), f);
        }

        // Main effects
        var logOdds = ComputeLogOdds(bins, n);

        // Interaction effects
        foreach (var kvp in _interactionTerms)
        {
            var cells = InteractionCells(bins, kvp.Key, kvp.Value.Rows, kvp.Value.Columns);
            logOdds = engine.Add(logOdds, engine.TensorGather(FlattenMatrix(kvp.Value), cells, 0).ToVector());
        }

        return BinaryProbabilitiesFromLogOdds(logOdds);
    }

    /// <summary>
    /// Explains a single prediction by showing each feature's contribution.
    /// </summary>
    /// <param name="sample">A single input sample.</param>
    /// <returns>Dictionary mapping feature index to its contribution.</returns>
    public Dictionary<string, T> ExplainPrediction(Vector<T> sample)
    {
        if (_interactionTermsNotInFile && _interactionTerms.Count == 0) throw AdditiveModelFitter.PairsNotInFile();

        var contributions = new Dictionary<string, T>
        {
            // Include intercept so contributions sum to the full log-odds
            ["intercept"] = _intercept
        };

        var engine = Engine;
        var bins = new Tensor<int>[_numFeatures];
        for (int f = 0; f < _numFeatures; f++)
        {
            bins[f] = GetBinIndices(sample.GetSubVector(f, 1), f);
        }

        // Main effects
        for (int f = 0; f < _numFeatures; f++)
        {
            contributions[$"feature_{f}"] = engine.TensorGather(_shapeFunctions[f].AsTensor(), bins[f], 0).ToArray()[0];
        }

        // Interaction effects
        foreach (var kvp in _interactionTerms)
        {
            int f1 = kvp.Key.Item1;
            int f2 = kvp.Key.Item2;
            var cell = InteractionCells(bins, kvp.Key, kvp.Value.Rows, kvp.Value.Columns);
            contributions[$"interaction_{f1}x{f2}"] = engine.TensorGather(FlattenMatrix(kvp.Value), cell, 0).ToArray()[0];
        }

        return contributions;
    }

    // InterpretML fixes the intercept after averaging the bags with this many Newton steps of this size on all rows
    // (its develop options n_intercept_rounds_final and intercept_learning_rate).
    private const int FinalInterceptRounds = 100;
    private const double FinalInterceptLearningRate = 0.25;

    /// <summary>
    /// Boosts the curves and then the pairs with the log loss, averages the outer bags, and refits the intercept on all
    /// rows, as InterpretML's ExplainableBoostingClassifier does.
    /// </summary>
    private void FitTerms(int[][] bins, double[] targets)
    {
        var binCounts = _binEdges.Select(edges => edges.Length + 1).ToArray();
        var splits = Enumerable.Range(0, Math.Max(1, _options.OuterBags)).Select(_ => SplitRows(targets)).ToList();
        int pairCount = AdditiveModelFitter.PairCount(_options.MaxInteractions, _options.InteractionsPerFeature, _numFeatures);
        var fit = AdditiveModelFitter.Fit(bins, binCounts, targets, splits,
            BoostingSettings(_options.SmoothingRounds, _options.ShapeSmoothing),
            BoostingSettings(_options.InteractionSmoothingRounds, shapeSmoothing: 0), pairCount,
            _options.MaxInteractionFeatures, _options.MaxInteractionBins, _random);

        double intercept = fit.Intercept;
        double[] scores = _numFeatures == 0 ? new double[targets.Length] : fit.Scores(bins);
        for (int round = 0; round < FinalInterceptRounds; round++)
        {
            double gradient = 0, hessian = 0;
            for (int i = 0; i < scores.Length; i++)
            {
                double p = AdditiveTermBooster.Probability(intercept + scores[i]);
                gradient += p - targets[i];
                hessian += p * (1 - p);
            }

            if (hessian > 0) intercept -= FinalInterceptLearningRate * gradient / hessian;
        }

        _intercept = NumOps.FromDouble(intercept);
        _shapeFunctions = fit.Shapes.Select(shape => new Vector<T>(ConversionsHelper.FromDoubles<T>(shape))).ToList();
        _interactionTermsNotInFile = false;
        _lastPairCellHoldsRest = false;
        _interactionTerms = new Dictionary<(int, int), Matrix<T>>();
        for (int p = 0; p < fit.Pairs.Count; p++)
        {
            var (f1, f2) = fit.Pairs[p];
            _interactionTerms[(f1, f2)] = new Vector<T>(ConversionsHelper.FromDoubles<T>(fit.PairTerms[p])).AsTensor()
                .Reshape(fit.PairBins[f1], fit.PairBins[f2]).ToMatrix();
        }
    }

    /// <summary>The settings of a boosting stage: the main effects and the pairs differ in their smoothing only.</summary>
    private AdditiveBoostingSettings BoostingSettings(int smoothingRounds, double shapeSmoothing) => new()
    {
        LogLoss = true,
        LearningRate = _options.LearningRate,
        MaxLeaves = _options.MaxLeaves,
        MinSamplesLeaf = _options.MinSamplesLeaf,
        MinHessian = _options.MinHessian,
        L1 = _options.L1Regularization,
        L2 = _options.L2Regularization,
        ShapeSmoothing = shapeSmoothing,
        SmoothingRounds = smoothingRounds,
        GreedyRatio = _options.GreedyRatio,
        CyclicProgress = _options.CyclicProgress,
        MaxRounds = _options.MaxRounds,
        EarlyStoppingRounds = _options.EarlyStoppingRounds ?? 0,
        // As the regressor by default. Greedy rounds draw the order anew whatever this says.
        FixedOrder = true,
        EarlyStoppingTolerance = _options.EarlyStoppingTolerance,
        InnerBags = _options.InnerBags,
    };

    /// <summary>Refuses settings that the boosting cannot use, instead of quietly fitting something else.</summary>
    private void ValidateBoostingOptions()
    {
        var o = _options;
        AdditiveModelFitter.Require(o.SmoothingRounds >= 0, nameof(o.SmoothingRounds), o.SmoothingRounds, "at least 0");
        AdditiveModelFitter.Require(o.InteractionSmoothingRounds >= 0, nameof(o.InteractionSmoothingRounds), o.InteractionSmoothingRounds, "at least 0");
        AdditiveModelFitter.Require(o.InnerBags >= 0, nameof(o.InnerBags), o.InnerBags, "at least 0");
        AdditiveModelFitter.Require(o.GreedyRatio >= 0, nameof(o.GreedyRatio), o.GreedyRatio, "at least 0");
        AdditiveModelFitter.Require(o.CyclicProgress is >= 0 and <= 1, nameof(o.CyclicProgress), o.CyclicProgress, "between 0 and 1");
        AdditiveModelFitter.Require(!double.IsNaN(o.EarlyStoppingTolerance) && !double.IsInfinity(o.EarlyStoppingTolerance),
            nameof(o.EarlyStoppingTolerance), o.EarlyStoppingTolerance, "finite");
        AdditiveModelFitter.Require(o.MaxLeaves >= 2, nameof(o.MaxLeaves), o.MaxLeaves, "at least 2");
        AdditiveModelFitter.Require(o.MaxInteractionBins >= 2, nameof(o.MaxInteractionBins), o.MaxInteractionBins, "at least 2");
        AdditiveModelFitter.Require(o.MaxInteractions is not < 0, nameof(o.MaxInteractions), o.MaxInteractions, "at least 0, or null");
        AdditiveModelFitter.Require(o.InteractionsPerFeature >= 0 && !double.IsInfinity(o.InteractionsPerFeature),
            nameof(o.InteractionsPerFeature), o.InteractionsPerFeature, "finite and at least 0");
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        const string termsEntry = "ExplainableBoostingClassifier._interactionTerms";
        state.DeclarePairs(termsEntry, () => _interactionTerms,
            terms => _interactionTerms = terms ?? new Dictionary<(int, int), Matrix<T>>());
        state.ResetWhenAbsent(termsEntry, () =>
        {
            _interactionTerms = new Dictionary<(int, int), Matrix<T>>();
            _interactionTermsNotInFile = true;
        });
        state.ResetWhenAbsent("ExplainableBoostingClassifier._lastPairCellHoldsRest", () => _lastPairCellHoldsRest = false);
        state.DeclareLayoutVersion("ExplainableBoostingClassifier.$terms", 1, saved =>
        {
            if (saved >= 1) return;

            _lastPairCellHoldsRest = true;

            // With these settings a version before 0.238.0 always fitted a pair, for InnerBags rounds, and it saved none.
            _interactionTermsNotInFile = _interactionTermsNotInFile && _options.InnerBags > 0
                && _options.MaxInteractions is null or > 0
                && Math.Min(_numFeatures, _options.MaxInteractionFeatures) > 1;
            // It is the number of bags inside an outer bag now.
            _options.InnerBags = new ExplainableBoostingClassifierOptions<T>().InnerBags;
        });
    }

    /// <summary>One outer bag's training and validation rows; the validation rows are drawn per class.</summary>
    private (int[] Train, int[] Validation) SplitRows(double[] targets)
    {
        bool[] held = MakeValidationSplit(targets);
        var rows = Enumerable.Range(0, targets.Length).ToList();
        return (rows.Where(i => !held[i]).ToArray(), rows.Where(i => held[i]).ToArray());
    }

    /// <summary>
    /// Marks a stratified random ValidationSize share of the rows (floor of the share of all rows, split across the
    /// classes in proportion) as an outer bag's validation rows.
    /// </summary>
    private bool[] MakeValidationSplit(double[] y)
    {
        int n = y.Length;
        var isValidation = new bool[n];
        double size = _options.ValidationSize;
        int total = size >= 1 ? (int)size : (int)Math.Floor(n * Math.Max(0, size));
        if (total <= 0 || total >= n)
        {
            return isValidation;
        }

        var byClass = new[] { new List<int>(), new List<int>() };
        for (int i = 0; i < n; i++) byClass[y[i] > 0.5 ? 1 : 0].Add(i);

        var quota = new int[2];
        var remainder = new double[2];
        int assigned = 0;
        for (int c = 0; c < 2; c++)
        {
            double exact = (double)total * byClass[c].Count / n;
            quota[c] = (int)Math.Floor(exact);
            remainder[c] = exact - quota[c];
            assigned += quota[c];
        }

        while (assigned < total)
        {
            int c = remainder[1] > remainder[0] || (remainder[1] == remainder[0] && _random.Next(2) == 1) ? 1 : 0;
            if (quota[c] >= byClass[c].Count) c = 1 - c;
            quota[c]++;
            remainder[c] = -1;
            assigned++;
        }

        for (int c = 0; c < 2; c++)
        {
            var rows = byClass[c];
            for (int k = 0; k < quota[c]; k++)
            {
                int j = k + _random.Next(rows.Count - k);
                (rows[k], rows[j]) = (rows[j], rows[k]);
                isValidation[rows[k]] = true;
            }
        }

        return isValidation;
    }

    /// <summary>
    /// Creates bins for each feature using quantiles.
    /// </summary>
    private void CreateBins(Matrix<T> x)
    {
        _binEdges = new List<Vector<T>>(_numFeatures);
        var engine = Engine;

        for (int f = 0; f < _numFeatures; f++)
        {
            // Sorted distinct values of the feature
            var distinctValues = x.Rows == 0
                ? new Tensor<T>(new[] { 0 })
                : engine.TensorUnique(x.GetColumn(f).AsTensor(), sorted: true);
            int distinctCount = distinctValues.Length;

            // Create quantile-based bins
            int numBins = Math.Min(_options.MaxBins, distinctCount);
            if (numBins <= 1)
            {
                _binEdges.Add(new Vector<T>(0));
                continue;
            }

            // Edge b sits at the b/numBins quantile position of the distinct values, halfway between that value and
            // the one below it (as InterpretML cuts), so an unseen value falls in the bin of the nearer seen value
            var edgePositions = new int[numBins - 1];
            var belowPositions = new int[numBins - 1];
            for (int b = 1; b < numBins; b++)
            {
                int idx = (int)((double)b / numBins * distinctCount);
                edgePositions[b - 1] = Math.Max(1, Math.Min(idx, distinctCount - 1));
                belowPositions[b - 1] = edgePositions[b - 1] - 1;
            }

            var upper = engine.TensorGather(distinctValues, new Tensor<int>(edgePositions, new[] { edgePositions.Length }), 0);
            var lower = engine.TensorGather(distinctValues, new Tensor<int>(belowPositions, new[] { belowPositions.Length }), 0);
            var edges = engine.TensorMultiplyScalar(engine.TensorAdd(lower, upper), NumOps.FromDouble(0.5));

            // Deduplicate edges (they are sorted, so duplicates are consecutive)
            _binEdges.Add(engine.TensorUniqueConsecutive(edges).ToVector());
        }
    }

    /// <summary>
    /// Gets the bin index of every value: the number of bin edges that are &lt;= the value.
    /// </summary>
    private Tensor<int> GetBinIndices(Vector<T> values, int featureIndex)
    {
        var edges = _binEdges[featureIndex];
        if (edges.Length == 0 || values.Length == 0)
        {
            return new Tensor<int>(new[] { values.Length });
        }

        return Engine.TensorSearchSorted(edges.AsTensor(), values.AsTensor(), right: true);
    }

    /// <summary>
    /// Computes log-odds for all samples: intercept plus every feature's shape value at its bin.
    /// </summary>
    private Vector<T> ComputeLogOdds(Tensor<int>[] sampleBins, int n)
    {
        var engine = Engine;
        var logOdds = FilledVector(n, _intercept);
        if (n == 0)
        {
            return logOdds;
        }

        for (int f = 0; f < _numFeatures; f++)
        {
            logOdds = engine.Add(logOdds, engine.TensorGather(_shapeFunctions[f].AsTensor(), sampleBins[f], 0).ToVector());
        }

        return logOdds;
    }

    /// <summary>
    /// Flat cell index of each sample in a pair's grid, through the same map as the fit
    /// (<see cref="AdditiveModelFitter.CoarseBin"/>, or for the pairs of an older file the last cell for all bins past it).
    /// </summary>
    private Tensor<int> InteractionCells(Tensor<int>[] sampleBins, (int F1, int F2) pair, int rows, int columns)
    {
        int count1 = _binEdges[pair.F1].Length + 1, count2 = _binEdges[pair.F2].Length + 1;
        int[] cells = sampleBins[pair.F1].ToArray().Zip(sampleBins[pair.F2].ToArray(), (b1, b2) =>
            Cell(b1, count1, rows) * columns + Cell(b2, count2, columns)).ToArray();
        return new Tensor<int>(cells, new[] { cells.Length });

        int Cell(int bin, int bins, int cellCount)
            => _lastPairCellHoldsRest ? Math.Min(bin, cellCount - 1) : AdditiveModelFitter.CoarseBin(bin, bins, cellCount);
    }

    /// <summary>
    /// Row-major rank-1 view of a matrix's values.
    /// </summary>
    private static Tensor<T> FlattenMatrix(Matrix<T> matrix)
    {
        return Tensor<T>.FromMatrix(matrix).Reshape(matrix.Rows * matrix.Columns);
    }

    /// <summary>
    /// Centers shape functions by subtracting their weighted mean.
    /// </summary>
    private void CenterShapeFunctions(Tensor<int>[] sampleBins, int n)
    {
        var engine = Engine;
        var means = new List<T>(_numFeatures);
        for (int f = 0; f < _numFeatures; f++)
        {
            // Weighted mean of the shape function = mean of its value at each sample's bin
            var sf = _shapeFunctions[f];
            T mean = n == 0 ? NumOps.Zero : engine.TensorMean(engine.TensorGather(sf.AsTensor(), sampleBins[f], 0));

            // Subtract mean (the means are added to the intercept below)
            _shapeFunctions[f] = engine.TensorSubtractScalar(sf.AsTensor(), mean).ToVector();
            means.Add(mean);
        }

        if (means.Count > 0)
        {
            _intercept = NumOps.Add(_intercept, engine.Sum(Vector<T>.FromList(means)));
        }
    }

    /// <summary>
    /// Calculates feature importances based on shape function variability.
    /// </summary>
    private void CalculateFeatureImportances()
    {
        var engine = Engine;

        // Importance = range of shape function values
        var maxima = new List<T>(_numFeatures);
        var minima = new List<T>(_numFeatures);
        foreach (var sf in _shapeFunctions)
        {
            maxima.Add(engine.TensorMaxValue(sf.AsTensor()));
            minima.Add(engine.TensorMinValue(sf.AsTensor()));
        }

        var importances = engine.Subtract(Vector<T>.FromList(maxima), Vector<T>.FromList(minima));

        // Normalize
        T sum = _numFeatures == 0 ? NumOps.Zero : engine.Sum(importances);
        if (NumOps.GreaterThan(sum, NumOps.Zero))
        {
            importances = engine.Divide(importances, sum);
        }

        FeatureImportances = importances;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumFeatures", _numFeatures },
                { "MaxBins", _options.MaxBins },
                { "NumInteractions", _interactionTerms.Count },
                { "OuterBags", _options.OuterBags },
                { "InnerBags", _options.InnerBags }
            }
        };
    }
}
