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
    /// <remarks>
    /// Opt-in soft shape functions, after NODE-GAM (Chang, Caruana and Goldenberg, ICLR 2022): with
    /// <see cref="AsyncDecisionTreeRegressionBase{T}.UseSoftTree"/> set, each main-effect shape function, a step
    /// function <c>f(x) = s_0 + sum_k (s_{k+1} - s_k) 1[x &gt;= e_k]</c> over the bin edges <c>e_k</c>, is predicted
    /// with every step replaced by the sigmoid gate <c>sigma((x - e_k) / SoftTreeTemperature)</c>, so the prediction
    /// varies smoothly in each feature. The fit is unchanged (InterpretML's boosting of exact bins); pair terms keep
    /// their exact cells. The default is the exact step functions.
    /// </remarks>
    private protected override bool SupportsSoftTree => true;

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
    /// Cyclic gradient boosting of one shallow tree per feature (Lou et al. 2012; InterpretML's EBM boosts trees of at
    /// most three leaves on each feature's bins): every round fits, to the current residuals of the round's subsample,
    /// a tree with up to two cuts on the feature's bins, and moves every bin by the learning rate times its leaf's mean
    /// residual. A leaf pools neighbouring bins, so the shape function does not memorize each bin's own rows (the former
    /// per-bin update was a tree with one leaf per bin: training R-squared 1.0 on diabetes, test R-squared below zero).
    /// </para>
    /// <para>
    /// The pairwise interactions are boosted the same way after the main effects, on each pair's grid of at most
    /// <see cref="InteractionBinsPerFeature"/> coarse bins per feature, with trees of four leaves (one cut on one feature,
    /// then one cut on the other feature in each half). Fitting and prediction share one bin-to-cell map. As in
    /// InterpretML, each outer bag ranks the pairs on its own training rows, the ranks are averaged over the bags, and
    /// the <see cref="ExplainableBoostingMachineOptions.MaxInteractionBins"/> pairs of best mean rank are boosted in
    /// every bag.
    /// </para>
    /// <para>
    /// All randomness (feature order, subsamples, the validation splits) comes from one generator seeded by
    /// <see cref="ModelOptions.Seed"/> (42 when unset, InterpretML's default), so a seeded fit is reproducible.
    /// As in InterpretML's ExplainableBoostingRegressor, the model is the average of
    /// <see cref="ExplainableBoostingMachineOptions.OuterBags"/> boosting runs (14 by default). With
    /// <see cref="ExplainableBoostingMachineOptions.EarlyStoppingRounds"/> set (100 by default), each run holds out its
    /// own random <see cref="ExplainableBoostingMachineOptions.ValidationFraction"/> share of the rows (0.15), stops once
    /// that many rounds bring no improvement of the held-out mean squared error, and keeps its best model. When nothing
    /// random separates the bags (no validation split, cyclic feature order and no row subsampling), a single run is
    /// fitted, since every bag would repeat it.
    /// </para>
    /// </remarks>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        AdditiveShapes.RequireStrength(_options.L1Regularization, nameof(_options.L1Regularization));
        AdditiveShapes.RequireStrength(_options.L2Regularization, nameof(_options.L2Regularization));
        AdditiveShapes.RequireStrength(_options.ShapeSmoothing, nameof(_options.ShapeSmoothing));

        _numFeatures = x.Columns;
        int n = x.Rows;
        var random = RandomHelper.CreateSeededRandom(_options.Seed ?? 42);
        int bags = Math.Max(1, _options.OuterBags);

        // The bags differ only through their validation splits, shuffled feature orders and row subsamples. Without
        // any of those every bag repeats the same fit from the same rows, so one run gives the same average.
        if (ValidationCount(n) == 0 && _options.CyclicTraining && _options.SubsampleRatio >= 1.0)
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

        // ---- main effects, one boosting run per outer bag -----------------------------------------------------------
        var splits = new (int[] Train, int[] Validation)[bags];
        var bagShapes = new double[bags][][];
        var bagIntercepts = new double[bags];
        _outerIterationsRun = 0;
        for (int bag = 0; bag < bags; bag++)
        {
            splits[bag] = SplitRows(n, random);
            int rounds;
            (bagShapes[bag], bagIntercepts[bag], rounds) = BoostMainEffects(splits[bag].Train, splits[bag].Validation, bins, numBins, targets, random);
            _outerIterationsRun = Math.Max(_outerIterationsRun, rounds);
        }

        // The returned main effects and intercept: the bags' averages.
        var shapes = new double[_numFeatures][];
        for (int f = 0; f < _numFeatures; f++)
        {
            shapes[f] = new double[numBins[f]];
            for (int bag = 0; bag < bags; bag++)
            {
                for (int b = 0; b < numBins[f]; b++) shapes[f][b] += bagShapes[bag][f][b] / bags;
            }
        }

        // Each intercept is divided before the sum, so bag intercepts near the largest double do not overflow it.
        double intercept = bagIntercepts.Sum(bagIntercept => bagIntercept / bags);

        // ---- pairwise interactions ----------------------------------------------------------------------------------
        var pairs = new List<(int F1, int F2)>();
        var pairTerms = new List<double[]>();
        var coarse = new int[_numFeatures][];
        var coarseCount = new int[_numFeatures];
        for (int f = 0; f < _numFeatures; f++)
        {
            coarseCount[f] = Math.Min(numBins[f], InteractionBinsPerFeature);
            coarse[f] = new int[n];
            for (int i = 0; i < n; i++) coarse[f][i] = CoarseBin(bins[f][i], numBins[f], coarseCount[f]);
        }

        if (_options.DetectInteractions && _numFeatures > 1 && _options.MaxInteractionBins > 0 && n > 0)
        {
            // Each bag's pairs are fitted on top of that bag's own main effects, on its own training rows.
            var bagScores = new double[bags][];
            for (int bag = 0; bag < bags; bag++)
            {
                bagScores[bag] = new double[n];
                RecomputeScores(bagScores[bag], bagIntercepts[bag], bagShapes[bag], bins);
            }

            // InterpretML 0.7.8 (EBMModel.fit): every bag ranks every pair by its FAST strength on that bag's own
            // training rows (the interaction detector skips held-out rows), the per-bag ranks are averaged, and the
            // MaxInteractionBins pairs of lowest mean rank are boosted in every bag.
            var candidates = new List<(int F1, int F2)>();
            for (int f1 = 0; f1 < _numFeatures; f1++)
            {
                for (int f2 = f1 + 1; f2 < _numFeatures; f2++)
                {
                    if (coarseCount[f1] >= 2 && coarseCount[f2] >= 2) candidates.Add((f1, f2));
                }
            }

            var bagGains = new double[bags][];
            for (int bag = 0; bag < bags; bag++)
            {
                bagGains[bag] = new double[candidates.Count];
                if (splits[bag].Train.Length == 0) continue;
                for (int c = 0; c < candidates.Count; c++)
                {
                    var (f1, f2) = candidates[c];
                    bagGains[bag][c] = FitPairTree(coarse[f1], coarse[f2], coarseCount[f1], coarseCount[f2], splits[bag].Train, targets, bagScores[bag]).Gain;
                }
            }

            foreach (var pair in PoolPairRanks(candidates, bagGains, _options.MaxInteractionBins))
            {
                pairs.Add(pair);
                pairTerms.Add(new double[coarseCount[pair.F1] * coarseCount[pair.F2]]);
            }

            for (int bag = 0; bag < bags && pairs.Count > 0; bag++)
            {
                var bagPairTerms = BoostPairs(pairs, splits[bag].Train, splits[bag].Validation, coarse, coarseCount, targets, bagScores[bag], random);
                for (int p = 0; p < pairs.Count; p++)
                {
                    for (int c = 0; c < bagPairTerms[p].Length; c++) pairTerms[p][c] += bagPairTerms[p][c] / bags;
                }
            }
        }

        // As in InterpretML, the intercept takes up the mean residual of the averaged model over every row. Penalties,
        // smoothing and held-out rows leave one.
        double correction = 0;
        for (int i = 0; i < n; i++)
        {
            double score = intercept;
            for (int f = 0; f < _numFeatures; f++) score += shapes[f][bins[f][i]];
            for (int p = 0; p < pairs.Count; p++)
            {
                var (f1, f2) = pairs[p];
                score += pairTerms[p][coarse[f1][i] * coarseCount[f2] + coarse[f2][i]];
            }

            correction += (targets[i] - score) / n;
        }

        _intercept = NumOps.FromDouble(intercept + correction);
        _shapeFunctions = new List<Vector<T>>(_numFeatures);
        for (int f = 0; f < _numFeatures; f++)
        {
            _shapeFunctions.Add(new Vector<double>(shapes[f]).AsTensor().Cast<T>().ToVector());
        }

        _interactionPairs = new int[2 * pairs.Count];
        _interactionMatrices = new List<Matrix<T>>(pairs.Count);
        for (int p = 0; p < pairs.Count; p++)
        {
            var (f1, f2) = pairs[p];
            _interactionPairs[2 * p] = f1;
            _interactionPairs[2 * p + 1] = f2;
            _interactionMatrices.Add(new Vector<double>(pairTerms[p]).AsTensor().Cast<T>()
                .Reshape(coarseCount[f1], coarseCount[f2]).ToMatrix());
        }

        RecordColumnSpreads(DecisionTreeRegression<T>.ToColumns(x));
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    /// <summary>
    /// One outer bag's main effects: cyclic (or shuffled) per-feature tree boosting from the mean of the bag's training
    /// rows, early-stopped on the bag's validation rows when it has any. The checkpoints are scored as the model will
    /// return them, with the shape smoothing applied, and round 0 (the intercept alone) is a checkpoint too, so a first
    /// round that worsens the held-out error is not kept. Returns the selected checkpoint smoothed once, the bag's
    /// intercept and the number of rounds run.
    /// </summary>
    private (double[][] Shapes, double Intercept, int Rounds) BoostMainEffects(
        int[] trainRows, int[] validationRows, int[][] bins, int[] numBins, double[] targets, Random random)
    {
        int n = targets.Length;
        double intercept = 0.0;
        foreach (int i in trainRows) intercept += targets[i];
        intercept = trainRows.Length > 0 ? intercept / trainRows.Length : 0.0;

        var scores = new double[n];
        for (int i = 0; i < n; i++) scores[i] = intercept;

        var shapes = new double[_numFeatures][];
        for (int f = 0; f < _numFeatures; f++) shapes[f] = new double[numBins[f]];

        int[] featureOrder = Enumerable.Range(0, _numFeatures).ToArray();
        int rounds = 0;

        var stopper = new EarlyStopping(_options.EarlyStoppingRounds, validationRows.Length > 0);
        var bestShapes = CopyTerms(shapes);
        if (stopper.Enabled)
        {
            stopper.Record(SmoothedValidationError(validationRows, targets, intercept, shapes, bins));
        }

        for (int outer = 0; outer < _options.NumberOfOuterIterations && _numFeatures > 0; outer++)
        {
            if (!_options.CyclicTraining)
            {
                Shuffle(featureOrder, featureOrder.Length, random);
            }

            int[] sample = Subsample(trainRows, random);
            foreach (int f in featureOrder)
            {
                for (int inner = 0; inner < _options.NumberOfInnerIterations; inner++)
                {
                    double[] update = FitFeatureTree(bins[f], numBins[f], sample, targets, scores);
                    for (int b = 0; b < update.Length; b++) shapes[f][b] += update[b];
                    for (int i = 0; i < n; i++) scores[i] += update[bins[f][i]];
                }
            }

            rounds++;
            if (stopper.Enabled)
            {
                var (improved, stop) = stopper.Record(SmoothedValidationError(validationRows, targets, intercept, shapes, bins));
                if (improved) bestShapes = CopyTerms(shapes);
                if (stop) break;
            }
        }

        return (SmoothShapes(stopper.Enabled ? bestShapes : shapes), intercept, rounds);
    }

    /// <summary>
    /// The pairs to boost, as InterpretML 0.7.8 merges its bags' FAST rankings: each bag orders the pairs by strength,
    /// strongest first (ties: larger feature indices first, Python's reverse tuple sort), a pair's rank in each bag is
    /// averaged with a running mean, and the <paramref name="count"/> pairs of lowest mean rank are kept (ties: smaller
    /// feature indices first).
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A running mean over permutation-indexed ranks; each bag scatters one rank per pair.")]
    internal static List<(int F1, int F2)> PoolPairRanks(IReadOnlyList<(int F1, int F2)> candidates, IReadOnlyList<double[]> bagGains, int count)
    {
        var meanRank = new double[candidates.Count];
        for (int bag = 0; bag < bagGains.Count; bag++)
        {
            var gains = bagGains[bag];
            var order = Enumerable.Range(0, candidates.Count)
                .OrderByDescending(c => gains[c]).ThenByDescending(c => candidates[c].F1).ThenByDescending(c => candidates[c].F2)
                .ToArray();
            for (int rank = 0; rank < order.Length; rank++)
            {
                int c = order[rank];
                meanRank[c] += (rank - meanRank[c]) / (bag + 1);
            }
        }

        return Enumerable.Range(0, candidates.Count)
            .OrderBy(c => meanRank[c]).ThenBy(c => candidates[c].F1).ThenBy(c => candidates[c].F2)
            .Take(Math.Max(0, count)).Select(c => candidates[c]).ToList();
    }

    /// <summary>
    /// One outer bag's pair terms, boosted on top of the bag's main-effect scores (which this updates) and
    /// early-stopped on the bag's validation rows when it has any; returns the best checkpoint.
    /// </summary>
    private double[][] BoostPairs(List<(int F1, int F2)> pairs, int[] trainRows, int[] validationRows, int[][] coarse,
        int[] coarseCount, double[] targets, double[] scores, Random random)
    {
        int n = targets.Length;
        var pairTerms = new double[pairs.Count][];
        for (int p = 0; p < pairs.Count; p++) pairTerms[p] = new double[coarseCount[pairs[p].F1] * coarseCount[pairs[p].F2]];
        if (trainRows.Length == 0)
        {
            return pairTerms;
        }

        var stopper = new EarlyStopping(_options.EarlyStoppingRounds, validationRows.Length > 0);
        var bestPairTerms = CopyTerms(pairTerms);
        if (stopper.Enabled)
        {
            // Round 0: the main effects with every pair term zero.
            stopper.Record(ValidationError(validationRows, targets, scores));
        }

        for (int outer = 0; outer < _options.NumberOfOuterIterations; outer++)
        {
            int[] sample = Subsample(trainRows, random);
            for (int p = 0; p < pairs.Count; p++)
            {
                var (f1, f2) = pairs[p];
                var (update, _) = FitPairTree(coarse[f1], coarse[f2], coarseCount[f1], coarseCount[f2], sample, targets, scores);
                var term = pairTerms[p];
                for (int c = 0; c < term.Length; c++) term[c] += update[c];
                for (int i = 0; i < n; i++) scores[i] += update[coarse[f1][i] * coarseCount[f2] + coarse[f2][i]];
            }

            if (stopper.Enabled)
            {
                var (improved, stop) = stopper.Record(ValidationError(validationRows, targets, scores));
                if (improved) bestPairTerms = CopyTerms(pairTerms);
                if (stop) break;
            }
        }

        return stopper.Enabled ? bestPairTerms : pairTerms;
    }

    /// <inheritdoc/>
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        return await Task.Run(() => PredictBatch(input)).ConfigureAwait(false);
    }

    /// <summary>
    /// Intercept plus every main-effect and interaction contribution, gathered for all rows at once.
    /// Contributions are added in the same order as a per-row sum: features first, then interactions.
    /// </summary>
    private Vector<T> PredictBatch(Matrix<T> input)
    {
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
    /// <see cref="CoarseBin"/> map the fit used. (The fit used to wrap bins modulo the grid and the prediction to clamp
    /// them, so a bin was fitted into one cell and predicted from another.)
    /// </summary>
    private static int[] InteractionCells(int[] bins1, int[] bins2, int numBins1, int numBins2, int rows1, int rows2)
    {
        var cells = new int[bins1.Length];
        for (int i = 0; i < cells.Length; i++)
        {
            cells[i] = CoarseBin(bins1[i], numBins1, rows1) * rows2 + CoarseBin(bins2[i], numBins2, rows2);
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
            parts.Add(edges.Length > 0 ? edges.GetSubVector(0, 1) : edges.GetSubVector(edges.Length - 1, 1));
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
            double[] values = ConversionsHelper.ToDoubles<T>(column.AsSpan());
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
                    if (values[i] != values[i - 1] && !double.IsNaN(values[i])) edges.Add(values[i]);
                }

                _binEdges.Add(new Vector<T>(ConversionsHelper.FromDoubles<T>(edges.ToArray())));
                continue;
            }

            // Create quantile-based bin edges
            for (int b = 1; b < numBins; b++)
            {
                int idx = (int)((double)b / numBins * values.Length);
                idx = Math.Min(idx, values.Length - 1);
                double edge = values[idx];

                // Avoid duplicate edges
                if (edges.Count == 0 || edges[^1] < edge - 1e-10)
                {
                    edges.Add(edge);
                }
            }

            _binEdges.Add(new Vector<T>(ConversionsHelper.FromDoubles<T>(edges.ToArray())));
        }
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
    /// The most coarse bins per feature of an interaction term's grid (InterpretML's max_interaction_bins).
    /// </summary>
    private const int InteractionBinsPerFeature = 32;

    /// <summary>
    /// Outer boosting rounds the last fit ran for the main effects (fewer than NumberOfOuterIterations when early
    /// stopping triggered).
    /// </summary>
    private int _outerIterationsRun;

    /// <summary>
    /// The coarse interaction bin of a feature bin: the bins are split into <paramref name="coarseCount"/> contiguous,
    /// near-equal groups. Fitting and prediction both use this map, so a cell is the same set of bins in both.
    /// </summary>
    private static int CoarseBin(int bin, int numBins, int coarseCount)
    {
        if (numBins <= 0 || coarseCount <= 0) return 0;
        int clamped = Math.Min(Math.Max(bin, 0), numBins - 1);
        return (int)((long)clamped * coarseCount / numBins);
    }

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

        Shuffle(all, validationCount, random);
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

    /// <summary>
    /// The round's rows: all training rows, or a SubsampleRatio share drawn without replacement from the model's generator.
    /// </summary>
    private int[] Subsample(int[] trainRows, Random random)
    {
        if (_options.SubsampleRatio >= 1.0 || trainRows.Length == 0)
        {
            return trainRows;
        }

        int size = Math.Max(1, (int)(trainRows.Length * _options.SubsampleRatio));
        var copy = (int[])trainRows.Clone();
        Shuffle(copy, size, random);
        var sample = new int[size];
        Array.Copy(copy, sample, size);
        return sample;
    }

    /// <summary>
    /// Partial Fisher-Yates: after the call the first <paramref name="count"/> entries are a uniform random selection.
    /// </summary>
    private static void Shuffle(int[] array, int count, Random random)
    {
        int limit = Math.Min(count, array.Length - 1);
        for (int i = 0; i < limit; i++)
        {
            int j = i + random.Next(array.Length - i);
            (array[i], array[j]) = (array[j], array[i]);
        }
    }

    /// <summary>
    /// One boosting step for a feature: a tree of at most three leaves on its bins, fitted to the residuals
    /// y - score of <paramref name="rows"/>, grown best-first (the best cut, then the better of the best cuts in its two
    /// halves). Each leaf needs MinSamplesPerBin rows. Returns the per-bin update: learning rate times the leaf's mean
    /// residual.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Histogram boosting: residuals are summed into data-dependent bins and the cuts are found by prefix sums over the bins.")]
    private double[] FitFeatureTree(int[] featureBins, int numBins, int[] rows, double[] targets, double[] scores)
    {
        var sums = new double[numBins];
        var counts = new double[numBins];
        foreach (int i in rows)
        {
            int b = featureBins[i];
            sums[b] += targets[i] - scores[i];
            counts[b] += 1.0;
        }

        double minLeaf = Math.Max(1, _options.MinSamplesPerBin);
        double l1 = _options.L1Regularization, l2 = _options.L2Regularization;
        var update = new double[numBins];
        if (rows.Length < minLeaf)
        {
            // Too few rows for even one leaf: no update this round (a single row must not move the whole feature).
            return update;
        }

        var (cut, _) = BestCut(sums, counts, 0, numBins, minLeaf, l1, l2);
        if (cut < 0)
        {
            FillLeaf(update, sums, counts, 0, numBins);
            return update;
        }

        var (leftCut, leftGain) = BestCut(sums, counts, 0, cut, minLeaf, l1, l2);
        var (rightCut, rightGain) = BestCut(sums, counts, cut, numBins, minLeaf, l1, l2);
        if (leftCut >= 0 && (rightCut < 0 || leftGain >= rightGain))
        {
            FillLeaf(update, sums, counts, 0, leftCut);
            FillLeaf(update, sums, counts, leftCut, cut);
            FillLeaf(update, sums, counts, cut, numBins);
        }
        else if (rightCut >= 0)
        {
            FillLeaf(update, sums, counts, 0, cut);
            FillLeaf(update, sums, counts, cut, rightCut);
            FillLeaf(update, sums, counts, rightCut, numBins);
        }
        else
        {
            FillLeaf(update, sums, counts, 0, cut);
            FillLeaf(update, sums, counts, cut, numBins);
        }

        return update;
    }

    /// <summary>
    /// The cut c in (lo, hi) of largest squared-error gain S_L^2/C_L + S_R^2/C_R - S^2/C over bins [lo, c) and [c, hi),
    /// both holding at least <paramref name="minLeaf"/> rows; -1 when no cut qualifies or none has positive gain.
    /// </summary>
    private static (int Cut, double Gain) BestCut(double[] sums, double[] counts, int lo, int hi, double minLeaf,
        double l1, double l2)
    {
        double total = 0, totalCount = 0;
        for (int b = lo; b < hi; b++)
        {
            total += sums[b];
            totalCount += counts[b];
        }

        if (totalCount <= 0)
        {
            return (-1, 0.0);
        }

        double parent = Score(total, totalCount, l1, l2);
        double left = 0, leftCount = 0;
        int bestCut = -1;
        double bestGain = 0.0;
        for (int c = lo + 1; c < hi; c++)
        {
            left += sums[c - 1];
            leftCount += counts[c - 1];
            double rightCount = totalCount - leftCount;
            if (leftCount < minLeaf || rightCount < minLeaf)
            {
                continue;
            }

            double right = total - left;
            double children = Score(left, leftCount, l1, l2) + Score(right, rightCount, l1, l2);
            double gain = children - parent;

            // A relative rounding tolerance, so the decision does not depend on the units of the target.
            if (gain > bestGain && gain > 1e-12 * children)
            {
                bestGain = gain;
                bestCut = c;
            }
        }

        return (bestCut, bestCut < 0 ? 0.0 : bestGain);
    }

    /// <summary>
    /// Sets bins [lo, hi) of <paramref name="update"/> to the learning rate times the mean residual of those bins' rows.
    /// </summary>
    private void FillLeaf(double[] update, double[] sums, double[] counts, int lo, int hi)
    {
        double s = 0, c = 0;
        for (int b = lo; b < hi; b++)
        {
            s += sums[b];
            c += counts[b];
        }

        double value = c > 0
            ? _options.LearningRate * LeafValue(s, c, _options.L1Regularization, _options.L2Regularization)
            : 0.0;
        for (int b = lo; b < hi; b++) update[b] = value;
    }

    /// <summary>
    /// One boosting step for a pair: a tree of at most four leaves on the pair's [rows1, rows2] grid of coarse bins, a
    /// cut on one feature and then the best cut on the other feature in each half (both orders tried), fitted to the
    /// residuals of <paramref name="rows"/>. Returns the per-cell update (learning rate times the leaf's mean residual,
    /// row-major) and the tree's squared-error gain over a single leaf.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Histogram boosting: residuals are summed into the pair's grid cells and the cuts are found by prefix sums over the grid.")]
    private (double[] Update, double Gain) FitPairTree(int[] bins1, int[] bins2, int rows1, int rows2, int[] rows,
        double[] targets, double[] scores)
    {
        var sums = new double[rows1 * rows2];
        var counts = new double[rows1 * rows2];
        foreach (int i in rows)
        {
            int cell = bins1[i] * rows2 + bins2[i];
            sums[cell] += targets[i] - scores[i];
            counts[cell] += 1.0;
        }

        double minLeaf = Math.Max(1, _options.MinSamplesPerBin);
        var first = BestPairSplit(sums, counts, rows1, rows2, transpose: false, minLeaf,
            _options.L1Regularization, _options.L2Regularization);
        var second = BestPairSplit(sums, counts, rows1, rows2, transpose: true, minLeaf,
            _options.L1Regularization, _options.L2Regularization);
        // The two orientations can describe the same partition of the occupied cells (they then differ only on empty
        // cells); their gains are then equal up to rounding, and rounding must not pick the orientation, or a shifted or
        // rescaled target would give a different model. The transposed split wins only by more than rounding.
        var best = second.Gain > first.Gain + 1e-9 * Math.Abs(first.Gain) ? second : first;

        var update = new double[rows1 * rows2];
        if (best.Gain <= 0 || best.Cut < 0)
        {
            // No admissible split: the pair has nothing to add beyond the main effects this round.
            return (update, 0.0);
        }

        for (int a = 0; a < rows1; a++)
        {
            for (int b = 0; b < rows2; b++)
            {
                int outerIndex = best.Transposed ? b : a;
                int innerIndex = best.Transposed ? a : b;
                bool lowSide = outerIndex < best.Cut;
                int innerCut = lowSide ? best.LowCut : best.HighCut;
                bool lowInner = innerCut < 0 || innerIndex < innerCut;
                double leaf = lowSide
                    ? (lowInner ? best.Leaves[0] : best.Leaves[1])
                    : (lowInner ? best.Leaves[2] : best.Leaves[3]);
                update[a * rows2 + b] = _options.LearningRate * leaf;
            }
        }

        return (update, best.Gain);
    }

    /// <summary>
    /// The best "cut the outer feature, then cut the inner feature in each half" split of a pair's grid. With
    /// <paramref name="transpose"/> the outer feature is the second one. Leaves are the mean residuals of
    /// (low outer, low inner), (low outer, high inner), (high outer, low inner), (high outer, high inner); a half
    /// without an admissible inner cut is one leaf (LowCut / HighCut = -1, its two leaf slots equal).
    /// </summary>
    private static (int Cut, int LowCut, int HighCut, double Gain, double[] Leaves, bool Transposed) BestPairSplit(
        double[] sums, double[] counts, int rows1, int rows2, bool transpose, double minLeaf, double l1, double l2)
    {
        int outerCount = transpose ? rows2 : rows1;
        int innerCount = transpose ? rows1 : rows2;
        double At(double[] values, int outer, int inner) =>
            transpose ? values[inner * rows2 + outer] : values[outer * rows2 + inner];

        double total = 0, totalCount = 0;
        for (int k = 0; k < sums.Length; k++) { total += sums[k]; totalCount += counts[k]; }
        var none = (-1, -1, -1, 0.0, new double[4], transpose);
        if (totalCount <= 0)
        {
            return none;
        }

        double parent = Score(total, totalCount, l1, l2);

        // Inner-feature profiles of the low (outer < cut) and high halves, updated as the outer cut moves right.
        var lowSums = new double[innerCount];
        var lowCounts = new double[innerCount];
        var highSums = new double[innerCount];
        var highCounts = new double[innerCount];
        for (int o = 0; o < outerCount; o++)
        {
            for (int i = 0; i < innerCount; i++)
            {
                highSums[i] += At(sums, o, i);
                highCounts[i] += At(counts, o, i);
            }
        }

        var best = none;
        double bestGain = 0.0;
        for (int cut = 1; cut < outerCount; cut++)
        {
            for (int i = 0; i < innerCount; i++)
            {
                double s = At(sums, cut - 1, i), c = At(counts, cut - 1, i);
                lowSums[i] += s;
                lowCounts[i] += c;
                highSums[i] -= s;
                highCounts[i] -= c;
            }

            var low = SideSplit(lowSums, lowCounts, minLeaf, l1, l2);
            var high = SideSplit(highSums, highCounts, minLeaf, l1, l2);
            if (low.Count < minLeaf || high.Count < minLeaf)
            {
                continue;
            }

            double children = low.Score + high.Score;
            double gain = children - parent;

            // A relative rounding tolerance, so the decision does not depend on the units of the target.
            if (gain > bestGain && gain > 1e-12 * children)
            {
                bestGain = gain;
                best = (cut, low.Cut, high.Cut, gain,
                    new[] { low.LowMean, low.HighMean, high.LowMean, high.HighMean }, transpose);
            }
        }

        return best;
    }

    /// <summary>
    /// The best single cut of one half's inner profile: its score sum S^2/C over the (one or two) leaves, the cut (-1 for
    /// none), the two leaf means and the half's row count.
    /// </summary>
    private static (int Cut, double Score, double LowMean, double HighMean, double Count) SideSplit(
        double[] sums, double[] counts, double minLeaf, double l1, double l2)
    {
        double total = 0, totalCount = 0;
        for (int i = 0; i < sums.Length; i++) { total += sums[i]; totalCount += counts[i]; }
        if (totalCount <= 0)
        {
            return (-1, 0.0, 0.0, 0.0, 0.0);
        }

        double mean = LeafValue(total, totalCount, l1, l2);
        double bestScore = Score(total, totalCount, l1, l2);
        int bestCut = -1;
        double lowMean = mean, highMean = mean;
        double left = 0, leftCount = 0;
        for (int c = 1; c < sums.Length; c++)
        {
            left += sums[c - 1];
            leftCount += counts[c - 1];
            double rightCount = totalCount - leftCount;
            if (leftCount < minLeaf || rightCount < minLeaf)
            {
                continue;
            }

            double right = total - left;
            double score = Score(left, leftCount, l1, l2) + Score(right, rightCount, l1, l2);
            if (score > bestScore * (1 + 1e-12))
            {
                bestScore = score;
                bestCut = c;
                lowMean = LeafValue(left, leftCount, l1, l2);
                highMean = LeafValue(right, rightCount, l1, l2);
            }
        }

        return (bestCut, bestScore, lowMean, highMean, totalCount);
    }

    /// <summary>
    /// Mean squared error of the validation rows.
    /// </summary>
    private static double ValidationError(int[] rows, double[] targets, double[] scores)
    {
        double total = 0;
        foreach (int i in rows)
        {
            double r = targets[i] - scores[i];
            total += r * r;
        }

        return rows.Length > 0 ? total / rows.Length : 0.0;
    }

    /// <summary>
    /// Recomputes every row's score from the intercept and the main-effect terms.
    /// </summary>
    private static void RecomputeScores(double[] scores, double intercept, double[][] shapes, int[][] bins)
    {
        for (int i = 0; i < scores.Length; i++)
        {
            double score = intercept;
            for (int f = 0; f < shapes.Length; f++) score += shapes[f][bins[f][i]];
            scores[i] = score;
        }
    }

    private static double[][] CopyTerms(double[][] terms)
    {
        var copy = new double[terms.Length][];
        for (int t = 0; t < terms.Length; t++) copy[t] = (double[])terms[t].Clone();
        return copy;
    }

    /// <summary>
    /// Early stopping on the validation error: stops once <c>rounds</c> consecutive rounds bring no improvement.
    /// </summary>
    private sealed class EarlyStopping
    {
        private readonly int _rounds;
        private double _best = double.PositiveInfinity;
        private int _sinceBest;

        public EarlyStopping(int? rounds, bool hasValidation)
        {
            _rounds = rounds ?? 0;
            Enabled = hasValidation && _rounds > 0;
        }

        public bool Enabled { get; }

        public (bool Improved, bool Stop) Record(double error)
        {
            if (error < _best)
            {
                _best = error;
                _sinceBest = 0;
                return (true, false);
            }

            _sinceBest++;
            return (false, _sinceBest >= _rounds);
        }
    }

    private double[][] SmoothShapes(double[][] shapes)
        => shapes.Select(shape => AdditiveShapes.Smooth(shape, _options.ShapeSmoothing)).ToArray();

    // A leaf's value from its residual sum and row count, and how much the squared error drops when it takes that value.
    private static double LeafValue(double sum, double count, double l1, double l2) => TreeGrower.Shrink(sum, l1) / (count + l2);

    private static double Score(double sum, double count, double l1, double l2)
    {
        double shrunk = TreeGrower.Shrink(sum, l1);
        return shrunk * shrunk / (count + l2);
    }

    /// <summary>
    /// Mean squared error of the validation rows under the intercept and the smoothed main effects, the main-effect
    /// part of the model as it would be returned.
    /// </summary>
    private double SmoothedValidationError(int[] rows, double[] targets, double intercept, double[][] shapes, int[][] bins)
    {
        var smoothed = SmoothShapes(shapes);
        double total = 0;
        foreach (int i in rows)
        {
            double score = intercept;
            for (int f = 0; f < smoothed.Length; f++) score += smoothed[f][bins[f][i]];
            double r = targets[i] - score;
            total += r * r;
        }

        return rows.Length > 0 ? total / rows.Length : 0.0;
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
