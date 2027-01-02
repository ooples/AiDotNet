using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Regression;

/// <summary>
/// Explainable Boosting Machine (EBM) for interpretable regression.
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
///    an intercept
/// 3. You can plot these shape functions to understand exactly how the model
///    uses each feature
///
/// For example, in predicting house prices:
/// - The shape function for "square footage" might show a linear increase
/// - The shape function for "age" might show older houses have lower prices
/// - The prediction for a specific house is just: intercept + f(sqft) + f(age) + ...
///
/// This additive structure makes EBM uniquely interpretable while still being accurate.
/// </para>
/// <para>
/// Reference: Lou, Y., et al. "Intelligible Models for Healthcare: Predicting
/// Pneumonia Risk and Hospital 30-day Readmission" (2012).
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an Explainable Boosting Machine for interpretable regression
/// var options = new ExplainableBoostingMachineOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with per-feature shape functions for interpretability
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new ExplainableBoostingMachineRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (sum of per-feature contributions)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Interpretable)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Intelligible Models for HealthCare: Predicting Pneumonia Risk and Hospital 30-day Readmission", "https://doi.org/10.1145/2783258.2788613", Year = 2015, Authors = "Rich Caruana, Yin Lou, Johannes Gehrke, Paul Koch, Marc Sturm, Noemie Elhadad")]
public partial class ExplainableBoostingMachineRegression<T> : AsyncDecisionTreeRegressionBase<T>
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
    private List<Vector<T>> _binEdges;

    /// <summary>
    /// The interaction pairs, flattened as feat1, feat2, feat1, feat2, ...: pair k is (_interactionPairs[2k],
    /// _interactionPairs[2k + 1]) and its joint effect is _interactionMatrices[k][(coarse bin1, coarse bin2)]. Kept as an
    /// array and a list (not a tuple-keyed dictionary) so the fitted pairs are part of the model's declared state and
    /// survive serialization and Clone.
    /// </summary>
    private int[] _interactionPairs;

    /// <summary>
    /// The joint effect of each interaction pair in <see cref="_interactionPairs"/>, in the same order.
    /// </summary>
    private List<Matrix<T>> _interactionMatrices;

    // Whether the loaded file lacks the interaction terms its model was trained with, as files of versions before 0.238.0
    // do. Saved, so that saving such a model again does not make it look complete.
    private bool _interactionTermsNotInFile;

    /// <summary>
    /// The intercept (baseline prediction).
    /// </summary>
    private T _intercept;

    /// <summary>
    /// Number of features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly ExplainableBoostingMachineOptions _options;

    /// <summary>
    /// Gets the intercept (baseline prediction).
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
    public IReadOnlyDictionary<(int, int), Matrix<T>> InteractionTerms
        => Enumerable.Range(0, _interactionMatrices.Count)
            .ToDictionary(k => (_interactionPairs[2 * k], _interactionPairs[2 * k + 1]), k => _interactionMatrices[k]);

    /// <inheritdoc/>
    public override int NumberOfTrees => 1;  // EBM is not truly tree-based, but uses boosting

    /// <inheritdoc/>
    private protected override bool HasCustomParameters => true;

    /// <inheritdoc/>
    private protected override void VisitParameters(RegressionParameterVisitor<T> visitor)
    {
        visitor.Scalar(ref _intercept);
        visitor.Vectors(_shapeFunctions);
        visitor.Matrices(_interactionMatrices);
    }

    private protected override bool AcceptsMissingFeatures => true;

    private protected override bool AcceptsNoFeatures => true;

    /// <inheritdoc/>
    /// <remarks>
    /// Opt-in soft shape functions, after NODE-GAM (Chang, Caruana and Goldenberg, ICLR 2022): with
    /// <see cref="AsyncDecisionTreeRegressionBase{T}.UseSoftTree"/> set, each main-effect shape function, a step
    /// function <c>f(x) = s_0 + sum_k (s_{k+1} - s_k) 1[x &gt;= e_k]</c> over the bin edges <c>e_k</c>, is predicted
    /// with every step replaced by the sigmoid gate <c>sigma((x - e_k) / SoftTreeTemperature)</c>, so the prediction
    /// varies smoothly in each feature. The fit is unchanged (InterpretML's boosting of exact bins); pair terms keep
    /// their exact cells. The default is the exact step functions.
    /// </remarks>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
    {
        state.ResetWhenAbsent("ExplainableBoostingMachineRegression._interactionPairs", () => _interactionPairs = Array.Empty<int>());
        state.ResetWhenAbsent("ExplainableBoostingMachineRegression._interactionMatrices", () => _interactionMatrices = new List<Matrix<T>>());
    };

    /// <inheritdoc/>
    private protected override void RestoreEarlierVersion()
    {
        if (_interactionPairs.Length != 2L * _interactionMatrices.Count
            || _interactionPairs.Any(feature => feature < 0 || feature >= _numFeatures))
            throw new System.IO.InvalidDataException("The saved interaction pairs do not match their matrices or the model's features.");

        // MaxInteractionBins was the number of pairs, not the bins per feature in a pair.
        int pairs = _options.MaxInteractionBins;
        _options.MaxInteractionBins = new ExplainableBoostingMachineOptions().MaxInteractionBins;
        _options.MaxInteractions = Math.Max(0, pairs);
        // With these settings those versions always fitted a pair, and 0.236.1 and earlier saved none.
        _interactionTermsNotInFile = _interactionMatrices.Count == 0 && _options.DetectInteractions && pairs > 0 && _numFeatures > 1;
    }

    /// <summary>
    /// Initializes a new instance of ExplainableBoostingMachineRegression.
    /// </summary>
    /// <param name="options">Configuration options for the algorithm.</param>
    public ExplainableBoostingMachineRegression(
        ExplainableBoostingMachineOptions? options = null)
        : base(options ??= new ExplainableBoostingMachineOptions())
    {
        _options = options;
        _shapeFunctions = [];
        _binEdges = [];
        _interactionPairs = [];
        _interactionMatrices = [];
        _intercept = NumOps.Zero;
        _numFeatures = 0;
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// Gradient boosting of one curve per feature, as InterpretML 0.7.8 does it. The first
    /// <see cref="ExplainableBoostingMachineOptions.SmoothingRounds"/> rounds cut every feature in turn at random bins,
    /// which averages out to smooth curves. After them, each cyclic round only measures what a step on every feature
    /// would gain, and <see cref="ExplainableBoostingMachineOptions.GreedyRatio"/> rounds of steps go to the features
    /// with the largest gain. A step fits a tree of at most <see cref="ExplainableBoostingMachineOptions.MaxLeaves"/>
    /// leaves to the current residuals and moves every bin by the learning rate times its leaf's mean residual.
    /// </para>
    /// <para>
    /// The pairwise interactions are boosted the same way after the main effects, on each pair's grid of at most
    /// <see cref="ExplainableBoostingMachineOptions.MaxInteractionBins"/> bins per feature. A pair's tree has three
    /// leaves: one cut on one feature, then one cut on the other feature on one side of it. Each outer bag ranks the
    /// pairs on its own training rows by the gain of one cut through both features (FAST), the ranks are averaged over
    /// the bags, and the pairs of best mean rank are boosted in every bag.
    /// </para>
    /// <para>
    /// All randomness (feature order, subsamples, the validation splits) comes from one generator seeded by
    /// <see cref="ModelOptions.Seed"/> (42 when unset, InterpretML's default), so a seeded fit is reproducible.
    /// As in InterpretML's ExplainableBoostingRegressor, the model is the average of
    /// <see cref="ExplainableBoostingMachineOptions.OuterBags"/> boosting runs (14 by default). With
    /// <see cref="ExplainableBoostingMachineOptions.EarlyStoppingRounds"/> set (100 by default), each run holds out its
    /// own random <see cref="ExplainableBoostingMachineOptions.ValidationFraction"/> share of the rows (0.15), stops once
    /// that many rounds after the smoothing rounds bring no improvement of the held-out mean squared error, and keeps its
    /// best model. When nothing random separates the bags (no validation split, smoothing rounds, greedy rounds or row
    /// subsampling, and a fixed feature order), a single run is fitted, since every bag would repeat it.
    /// </para>
    /// </remarks>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        AdditiveShapes.RequireStrength(_options.L1Regularization, nameof(_options.L1Regularization));
        AdditiveShapes.RequireStrength(_options.L2Regularization, nameof(_options.L2Regularization));
        AdditiveShapes.RequireStrength(_options.ShapeSmoothing, nameof(_options.ShapeSmoothing));
        ValidateBoostingOptions();
        BuildCancellation.ThrowIfRequested();

        _numFeatures = x.Columns;
        int n = x.Rows;
        var random = FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        int bags = Math.Max(1, _options.OuterBags);

        var mainSettings = BoostingSettings(_options.SmoothingRounds, _options.ShapeSmoothing);
        var pairSettings = BoostingSettings(_options.InteractionSmoothingRounds, shapeSmoothing: 0);
        int pairCount = _options.DetectInteractions
            ? AdditiveModelFitter.PairCount(_options.MaxInteractions, _options.InteractionsPerFeature, _numFeatures)
            : 0;

        // Where the bags draw neither validation rows nor anything else at random, every bag repeats the same fit, so one
        // gives the same average.
        if (ValidationCount(n) == 0 && !AdditiveModelFitter.IsRandom(mainSettings)
            && (pairCount == 0 || !AdditiveModelFitter.IsRandom(pairSettings)))
        {
            bags = 1;
        }

        // The bin edges come from every row, as in InterpretML, which bins once before it draws the outer bags'
        // validation splits (each bag holds out different rows, so no one split may shape the shared bins).
        CreateBins(x);

        // Every sample's bin per feature (one searchsorted per feature)
        var bins = new int[_numFeatures][];
        var numBins = new int[_numFeatures];
        for (int f = 0; f < _numFeatures; f++)
        {
            bins[f] = BinIndices(f, Engine.GetColumn(x, f));
            numBins[f] = _binEdges[f].Length + 1;
        }

        double[] targets = y.AsTensor().Contiguous().Cast<double>().ToArray();

        var splits = Enumerable.Range(0, bags).Select(_ => SplitRows(n, random)).ToList();
        var fit = AdditiveModelFitter.Fit(bins, numBins, targets, splits, mainSettings, pairSettings, pairCount,
            _numFeatures, _options.MaxInteractionBins, random);
        _outerIterationsRun = fit.Rounds;
        var (shapes, pairs) = (fit.Shapes, fit.Pairs);

        // As in InterpretML, the intercept takes up the mean residual of the averaged model over every row. Penalties,
        // smoothing and held-out rows leave one.
        double correction = 0;
        double[] scores = _numFeatures == 0 ? new double[n] : fit.Scores(bins);
        for (int i = 0; i < scores.Length; i++) correction += (targets[i] - fit.Intercept - scores[i]) / n;

        _intercept = NumOps.FromDouble(fit.Intercept + correction);
        _shapeFunctions = new List<Vector<T>>(_numFeatures);
        for (int f = 0; f < _numFeatures; f++)
        {
            _shapeFunctions.Add(new Vector<double>(shapes[f]).AsTensor().Cast<T>().ToVector());
        }

        _interactionTermsNotInFile = false;
        _interactionPairs = new int[2 * pairs.Count];
        _interactionMatrices = new List<Matrix<T>>(pairs.Count);
        for (int p = 0; p < pairs.Count; p++)
        {
            var (f1, f2) = pairs[p];
            _interactionPairs[2 * p] = f1;
            _interactionPairs[2 * p + 1] = f2;
            _interactionMatrices.Add(new Vector<double>(fit.PairTerms[p]).AsTensor().Cast<T>()
                .Reshape(fit.PairBins[f1], fit.PairBins[f2]).ToMatrix());
        }

        RecordColumnSpreads(DecisionTreeRegression<T>.ToColumns(x));
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>The settings of a boosting stage: the main effects and the pairs differ in their smoothing only.</summary>
    private AdditiveBoostingSettings BoostingSettings(int smoothingRounds, double shapeSmoothing) => new()
    {
        LearningRate = _options.LearningRate,
        MaxLeaves = _options.MaxLeaves,
        MinSamplesLeaf = _options.MinSamplesLeaf,
        L1 = _options.L1Regularization,
        L2 = _options.L2Regularization,
        ShapeSmoothing = shapeSmoothing,
        SmoothingRounds = smoothingRounds,
        GreedyRatio = _options.GreedyRatio,
        CyclicProgress = _options.CyclicProgress,
        MaxRounds = _options.NumberOfOuterIterations,
        StepsPerTurn = _options.NumberOfInnerIterations,
        EarlyStoppingRounds = _options.EarlyStoppingRounds ?? 0,
        EarlyStoppingTolerance = _options.EarlyStoppingTolerance,
        SubsampleRatio = _options.SubsampleRatio,
        FixedOrder = _options.CyclicTraining,
    };

    /// <summary>Refuses settings that the boosting cannot use, instead of quietly fitting something else.</summary>
    private void ValidateBoostingOptions()
    {
        var o = _options;
        AdditiveModelFitter.Require(o.SmoothingRounds >= 0, nameof(o.SmoothingRounds), o.SmoothingRounds, "at least 0");
        AdditiveModelFitter.Require(o.InteractionSmoothingRounds >= 0, nameof(o.InteractionSmoothingRounds), o.InteractionSmoothingRounds, "at least 0");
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
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        return await ParallelProcessingHelper.Run(() => PredictBatch(input)).ConfigureAwait(false);
    }

    /// <summary>
    /// Intercept plus every main-effect and interaction contribution, gathered for all rows at once.
    /// Contributions are added in the same order as a per-row sum: features first, then interactions.
    /// </summary>
    private Vector<T> PredictBatch(Matrix<T> input)
    {
        if (_interactionTermsNotInFile) throw AdditiveModelFitter.PairsNotInFile();

        int rows = input.Rows;
        var prediction = Engine.Fill(rows, _intercept);
        if (rows == 0)
        {
            return prediction;
        }

        var binIndices = new int[_numFeatures][];
        for (int f = 0; f < _numFeatures; f++)
        {
            var column = Engine.GetColumn(input, f);
            binIndices[f] = BinIndices(f, column);
            prediction = Engine.Add(prediction, MainEffect(f, column, binIndices[f]));
        }

        for (int p = 0; p < _interactionMatrices.Count; p++)
        {
            int f1 = _interactionPairs[2 * p], f2 = _interactionPairs[2 * p + 1];
            var interactionMatrix = _interactionMatrices[p];
            // The same bin-to-cell map as the fit
            int[] cells = InteractionCells(binIndices[f1], binIndices[f2], _shapeFunctions[f1].Length,
                _shapeFunctions[f2].Length, interactionMatrix.Rows, interactionMatrix.Columns);
            prediction = Engine.Add(prediction,
                RegressionEngineOps.Gather(RegressionEngineOps.FlattenRowMajor(interactionMatrix), cells));
        }

        return prediction;
    }

    /// <summary>
    /// Flat row-major cell index of each (bin1, bin2) pair in a [rows1, rows2] grid of coarse bins, through the
    /// <see cref="AdditiveModelFitter.CoarseBin"/> map the fit used. (The fit used to wrap bins modulo the grid and the prediction to clamp
    /// them, so a bin was fitted into one cell and predicted from another.)
    /// </summary>
    private static int[] InteractionCells(int[] bins1, int[] bins2, int numBins1, int numBins2, int rows1, int rows2)
    {
        var cells = new int[bins1.Length];
        for (int i = 0; i < cells.Length; i++)
        {
            cells[i] = AdditiveModelFitter.CoarseBin(bins1[i], numBins1, rows1) * rows2 + AdditiveModelFitter.CoarseBin(bins2[i], numBins2, rows2);
        }

        return cells;
    }

    /// <summary>
    /// Predicts the contribution of each feature for a single sample.
    /// </summary>
    /// <param name="sample">Feature values for a single sample.</param>
    /// <returns>Dictionary mapping feature index to its contribution.</returns>
    /// <remarks>
    /// <para>
    /// This method is useful for explaining individual predictions. It shows
    /// exactly how much each feature contributed to the final prediction.
    /// </para>
    /// <para><b>For Beginners:</b> This tells you why the model made a specific prediction.
    /// For example, for a house price prediction of $300,000, it might show:
    /// - Base price: $200,000
    /// - Square footage contribution: +$80,000
    /// - Age contribution: -$20,000
    /// - Neighborhood contribution: +$40,000
    /// Total: $300,000
    /// </para>
    /// </remarks>
    public Dictionary<int, T> GetFeatureContributions(Vector<T> sample)
    {
        if (_interactionTermsNotInFile) throw AdditiveModelFitter.PairsNotInFile();

        if (_numFeatures == 0)
        {
            return new Dictionary<int, T>();
        }

        var contributions = Vector<T>.Concatenate(Enumerable.Range(0, _numFeatures)
            .Select(f =>
            {
                var value = sample.GetSubVector(f, 1);
                return MainEffect(f, value, BinIndices(f, value));
            })
            .ToList());

        return contributions.Select((value, f) => (f, value)).ToDictionary(entry => entry.f, entry => entry.value);
    }

    /// <summary>
    /// Gets the learned shape function for a specific feature.
    /// </summary>
    /// <param name="featureIndex">Index of the feature.</param>
    /// <returns>Tuple of (bin centers, shape function values).</returns>
    /// <remarks>
    /// This can be used to visualize how the model uses each feature.
    /// Plot the bin centers on the x-axis and shape values on the y-axis.
    /// </remarks>
    public (Vector<T> BinCenters, Vector<T> ShapeValues) GetShapeFunctionForPlot(int featureIndex)
    {
        if (featureIndex < 0 || featureIndex >= _numFeatures)
            throw new ArgumentOutOfRangeException(nameof(featureIndex));

        var shape = _shapeFunctions[featureIndex];
        int numBins = shape.Length;
        var edges = _binEdges[featureIndex];
        var values = new Vector<T>(shape);

        // Bin centers: the first bin uses the first edge, the last bin the last edge, middle bins
        // the midpoint of their two edges, and any bin past the edges 0.
        var parts = new List<Vector<T>>();
        if (numBins == 1)
        {
            parts.Add(edges.Length > 0 ? edges.GetSubVector(0, 1) : new Vector<T>(1));
        }
        else if (numBins > 1)
        {
            parts.Add(edges.Length > 0 ? edges.GetSubVector(0, 1) : new Vector<T>(1));
            int middle = numBins - 2;
            int withEdges = Math.Max(0, Math.Min(middle, edges.Length - 1));
            if (withEdges > 0)
            {
                parts.Add(RegressionEngineOps.AdjacentMidpoints(edges.GetSubVector(0, withEdges + 1)));
            }

            if (middle > withEdges)
            {
                parts.Add(new Vector<T>(middle - withEdges));
            }

            parts.Add(edges.GetSubVector(edges.Length - 1, 1));
        }

        var centers = parts.Count == 0 ? new Vector<T>(0) : Vector<T>.Concatenate(parts);
        return (centers, values);
    }

    /// <summary>
    /// Creates bins for each feature using quantile binning.
    /// </summary>
    private void CreateBins(Matrix<T> x)
    {
        _binEdges = new List<Vector<T>>(_numFeatures);

        for (int f = 0; f < _numFeatures; f++)
        {
            // Get unique values for this feature
            Vector<T> column = x.GetColumn(f);
            // Missing values shape no bin; they share the last one.
            double[] values = ConversionsHelper.ToDoubles<T>(column.AsSpan()).Where(value => !double.IsNaN(value)).ToArray();
            Array.Sort(values);

            // Determine number of bins: limit by unique values AND data size
            // to ensure each bin has enough samples for reliable gradient estimates
            int numUnique = values.Length > 0 ? 1 : 0;
            for (int i = 1; i < values.Length; i++)
            {
                if (values[i] != values[i - 1]) numUnique++;
            }
            int maxBinsForData = Math.Max(2, values.Length / Math.Max(1, _options.MinSamplesPerBin));
            int numBins = Math.Min(_options.MaxBins, Math.Min(numUnique, maxBinsForData));

            if (numBins <= 1)
            {
                _binEdges.Add(new Vector<T>(0));
                continue;
            }

            var edges = new List<double>();
            if (numUnique <= numBins)
            {
                // Room for a bin per distinct value, as in InterpretML. Quantiles would merge the rarer ones.
                for (int i = 1; i < values.Length; i++)
                {
                    if (values[i] != values[i - 1]) edges.Add(CutBefore(values, i));
                }

                _binEdges.Add(new Vector<T>(ConversionsHelper.FromDoubles<T>(edges.ToArray())));
                continue;
            }

            // Create quantile-based bin edges
            for (int b = 1; b < numBins; b++)
            {
                int idx = (int)((double)b / numBins * values.Length);
                idx = Math.Min(idx, values.Length - 1);

                // The cut goes below the first row with this value, so that equal values share a bin.
                while (idx > 0 && values[idx - 1] == values[idx]) idx--;
                if (idx == 0) continue;
                double edge = CutBefore(values, idx);
                if (edges.Count == 0 || edges[^1] < edge) edges.Add(edge);
            }

            _binEdges.Add(new Vector<T>(ConversionsHelper.FromDoubles<T>(edges.ToArray())));
        }
    }

    /// <summary>
    /// The cut between the sorted values <paramref name="index"/> - 1 and <paramref name="index"/>: halfway, as in
    /// InterpretML, so that an unseen value falls into the bin of the nearer one. Where no number of type T lies between
    /// the two, or one of them is infinite, the cut is the upper value itself.
    /// </summary>
    private double CutBefore(double[] values, int index)
    {
        double below = values[index - 1], above = values[index];
        double middle = NumOps.ToDouble(NumOps.FromDouble(below + (above - below) / 2));
        return middle > below && middle < above ? middle : above;
    }

    /// <summary>
    /// The main-effect contribution of feature <paramref name="featureIndex"/> for each of <paramref name="values"/>:
    /// the shape function's value in the value's bin, or with <see cref="AsyncDecisionTreeRegressionBase{T}.UseSoftTree"/>
    /// set, the shape function with every step at a bin edge replaced by a sigmoid gate.
    /// </summary>
    private Vector<T> MainEffect(int featureIndex, Vector<T> values, int[] bins)
    {
        var shape = _shapeFunctions[featureIndex];
        if (!UseSoftTree)
        {
            return RegressionEngineOps.Gather(shape, bins);
        }

        return new Vector<T>(SoftShape(
            DecisionTreeRegression<T>.ToDoubles(shape), DecisionTreeRegression<T>.ToDoubles(_binEdges[featureIndex]),
            DecisionTreeRegression<T>.ToDoubles(values), bins, SoftOptions.Gates().Of(featureIndex)).Select(NumOps.FromDouble));
    }

    /// <summary>
    /// The soft shape function <c>s_0 + sum_k (s_{k+1} - s_k) sigma((x - e_k) / temperature)</c> at each value. A
    /// missing value keeps its exact bin, as the hard shape function places it.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Per value, a sum of one sigmoid gate per bin edge; the shape functions are short and per-feature.")]
    private static double[] SoftShape(double[] shape, double[] edges, double[] values, int[] bins, double temperature)
    {
        var result = new double[values.Length];
        int steps = Math.Min(edges.Length, shape.Length - 1);
        for (int i = 0; i < values.Length; i++)
        {
            double x = values[i];
            if (double.IsNaN(x) || steps <= 0)
            {
                result[i] = shape[Math.Min(Math.Max(bins[i], 0), shape.Length - 1)];
                continue;
            }

            double value = shape[0];
            for (int k = 0; k < steps; k++)
            {
                // The gate toward the upper bin: 1 - sigma((e_k - x) / temperature) = sigma((x - e_k) / temperature).
                value += (shape[k + 1] - shape[k]) * (1.0 - SoftSplit.LeftWeight(edges[k], x, temperature, missingGoesLeft: false));
            }

            result[i] = value;
        }

        return result;
    }

    /// <summary>
    /// Bin of each value for the feature: the number of edges at or below it (NaN goes past the last edge).
    /// </summary>
    private int[] BinIndices(int featureIndex, Vector<T> values)
    {
        var edges = _binEdges[featureIndex];
        if (edges.Length == 0 || values.Length == 0)
        {
            return new int[values.Length];
        }

        return Engine.TensorSearchSorted(Tensor<T>.FromVector(edges), Tensor<T>.FromVector(values), right: true).ToArray();
    }

    /// <summary>
    /// Outer boosting rounds the last fit ran for the main effects (fewer than NumberOfOuterIterations when early
    /// stopping triggered).
    /// </summary>
    private int _outerIterationsRun;

    /// <summary>
    /// One outer bag's training and validation rows: a random ValidationFraction share is held out only when early
    /// stopping is on.
    /// </summary>
    private (int[] Train, int[] Validation) SplitRows(int n, Random random)
    {
        var all = Enumerable.Range(0, n).ToArray();
        int validationCount = ValidationCount(n);
        if (validationCount == 0)
        {
            return (all, Array.Empty<int>());
        }

        AdditiveTermBooster.Shuffle(all, validationCount, random);
        var validation = all.Take(validationCount).OrderBy(i => i).ToArray();
        var train = all.Skip(validationCount).OrderBy(i => i).ToArray();
        return (train, validation);
    }

    /// <summary>The number of rows each outer bag holds out for early stopping: none when early stopping is off.</summary>
    private int ValidationCount(int n)
    {
        int rounds = _options.EarlyStoppingRounds ?? 0;
        double fraction = _options.ValidationFraction;
        return rounds > 0 && fraction > 0 && fraction < 1 && n >= 2
            ? Math.Min(n - 1, Math.Max(1, (int)Math.Floor(n * fraction)))
            : 0;
    }

    /// <inheritdoc/>
    protected override Task CalculateFeatureImportancesAsync(int featureCount)
    {
        // Importance of a feature = range (max - min) of its shape function, normalized to sum to 1
        var shapes = _shapeFunctions.Take(_numFeatures).ToList();
        var importances = shapes.Count == 0
            ? new Vector<T>(_numFeatures)
            : Engine.Subtract(new Vector<T>(shapes.Select(sf => sf.Max())), new Vector<T>(shapes.Select(sf => sf.Min())));

        T sum = importances.Sum();
        if (NumOps.GreaterThan(sum, NumOps.Zero))
            importances.MultiplyInPlace(NumOps.Divide(NumOps.One, sum));

        FeatureImportances = importances;
        return Task.CompletedTask;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfFeatures", _numFeatures },
                { "NumberOfIterations", _options.NumberOfOuterIterations },
                { "OuterIterationsRun", _outerIterationsRun },
                { "LearningRate", _options.LearningRate },
                { "MaxBins", _options.MaxBins },
                { "NumberOfInteractions", _interactionMatrices.Count },
                { "DetectInteractions", _options.DetectInteractions }
            }
        };
    }
}
