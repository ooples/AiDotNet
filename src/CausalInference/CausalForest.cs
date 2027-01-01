using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;

using AiDotNet.Models.Parameters;

namespace AiDotNet.CausalInference;

#pragma warning disable CS8618 // Generic T properties use default(T) - always used with value types
/// <summary>
/// Causal Forest for heterogeneous treatment effect estimation using random forests.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Causal Forests extend the random forest framework to estimate Conditional Average
/// Treatment Effects (CATE) - how treatment effects vary across individuals.
/// </para>
/// <para>
/// <b>For Beginners:</b> Causal Forests are like regular random forests, but instead
/// of predicting outcomes, they predict how much the treatment CHANGES the outcome
/// for each individual.
///
/// Key concepts:
/// 1. CATE (Conditional Average Treatment Effect): The expected treatment effect
///    for individuals with specific characteristics.
/// 2. Honest estimation: Using separate data for building trees vs estimating effects.
/// 3. Heterogeneity: Treatment effects can vary across the population.
///
/// How it works:
/// 1. Build many decision trees on bootstrap samples
/// 2. At each node, split to maximize treatment effect heterogeneity
/// 3. For prediction, average treatment effect estimates across trees
///
/// Example interpretation:
/// - CATE = +5 for young patients: Treatment increases outcome by 5 for young patients
/// - CATE = -2 for elderly: Treatment decreases outcome by 2 for elderly patients
/// - This helps target treatments to those who benefit most
///
/// References:
/// - Athey &amp; Imbens (2016). "Recursive Partitioning for Heterogeneous Causal Effects"
/// - Wager &amp; Athey (2018). "Estimation and Inference of Heterogeneous Treatment Effects using Random Forests"
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var covariates = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 }
/// });
/// var treatment = new Vector&lt;int&gt;(new int[] { 0, 1, 0, 1, 0, 1 });   // who was treated
/// var outcome = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 2.8, 8.0, 3.4, 7.6 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new CausalForest&lt;double&gt;(numTrees: 100, maxDepth: 10))
///     .Build(covariates, treatment, outcome);
///
/// // One effect per person, over the covariates alone.
/// Vector&lt;double&gt; cate = result.EstimateTreatmentEffect(covariates);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelDomain(ModelDomain.Healthcare)]
[ModelCategory(ModelCategory.CausalModel)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Estimation and Inference of Heterogeneous Treatment Effects using Random Forests", "https://doi.org/10.1080/01621459.2017.1319839", Year = 2018, Authors = "Stefan Wager, Susan Athey")]
public partial class CausalForest<T> : CausalModelBase<T>
{

    /// <inheritdoc />
    /// <remarks>The propensity-score coefficients. This also FIXES a measured mismatch: ParameterCount came from CausalModelBase as NumFeatures, which SetParameters set to length - 1 for the intercept, so the count reported 5 against a 6-element vector after any restore and a saved vector could not be reloaded. Count and vector now both fold this one source; NumFeatures keeps its old meaning for everything else that reads it.</remarks>
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VectorFieldParameterSource<T>(
            () => _propensityCoefficients,
            value =>
            {
                _propensityCoefficients = value;
                NumFeatures = value.Length - 1;   // -1 for the intercept, as before
            }));
    }
    // The forest's configuration. Not readonly: LoadAdditionalModelData restores it, because the bootstrap standard
    // errors refit copies of this forest and a restored forest must refit the forest it was saved as.

    /// <summary>
    /// Number of trees in the forest.
    /// </summary>
    private int _numTrees;

    /// <summary>
    /// Maximum depth of each tree.
    /// </summary>
    private int _maxDepth;

    /// <summary>
    /// Minimum samples required in a leaf node.
    /// </summary>
    private int _minSamplesLeaf;

    /// <summary>
    /// Number of features to consider at each split.
    /// </summary>
    private int? _maxFeatures;

    // Bound extreme propensity residuals and regularize the local outcome model.
    private const double PropensityFloor = 0.01;
    private const double OutcomeRidgePenalty = 0.01;
    private const double ResidualDenominatorTolerance = 1e-12;

    /// <summary>
    /// Whether to use honest estimation (separate data for structure vs estimation).
    /// </summary>
    private bool _honest;

    /// <summary>
    /// Fraction of data to use for tree building when honest=true.
    /// </summary>
    private double _honestFraction;

    /// <summary>
    /// Fraction of the rows each tree subsamples without replacement.
    /// </summary>
    private double _sampleFraction;

    /// <summary>
    /// Random number generator for reproducibility.
    /// </summary>
    private Random _random;

    /// <summary>
    /// The trained causal trees.
    /// </summary>
    private List<CausalTree>? _trees;
    // The ATE and ATT bootstrap standard errors of one (x, treatment, outcome), computed together from one set of
    // refits and kept with a private copy of that data; cleared by Fit and by a restore.
    private BootstrapErrors? _bootstrapErrors;

    /// <summary>
    /// Propensity score coefficients for overlap adjustment.
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _propensityCoefficients;

    /// <summary>
    /// Cached treatment vector from fitting.
    /// </summary>
    [Scratch]
    private Vector<int>? _cachedTreatment;

    /// <summary>
    /// Cached outcome vector from fitting.
    /// </summary>
    [Scratch]
    private Vector<T>? _cachedOutcome;

    /// <summary>
    /// Cached feature matrix from fitting.
    /// </summary>
    [Scratch]
    private Matrix<T>? _cachedFeatures;

    private Vector<T>? _outcomeWeights;
    private T _outcomeBias;
    private bool _hasOutcomeNuisance;

    /// <summary>
    /// Gets the model type.
    /// </summary>

    /// <summary>
    /// Initializes a new instance of the CausalForest class.
    /// </summary>
    /// <param name="numTrees">Number of trees in the forest. Default is 100.</param>
    /// <param name="maxDepth">Maximum depth of each tree. Default is 10.</param>
    /// <param name="minSamplesLeaf">Minimum samples in leaf. Default is 5.</param>
    /// <param name="maxFeatures">Max features per split. Default is sqrt(n_features).</param>
    /// <param name="honest">Whether to use honest estimation. Default is true.</param>
    /// <param name="honestFraction">Fraction for tree building when honest. Default is 0.5.</param>
    /// <param name="seed">Random seed for reproducibility.</param>
    /// <param name="sampleFraction">Fraction of the rows each tree subsamples without replacement. Default is 0.5 (grf's default).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Parameters control the forest structure:
    ///
    /// - numTrees: More trees = more stable estimates but slower
    /// - maxDepth: Deeper trees = more complex patterns but risk overfitting
    /// - minSamplesLeaf: Larger values = more stable leaf estimates
    /// - honest: Recommended! Uses separate data for building vs estimating
    ///
    /// Honest estimation splits data:
    /// - Half for deciding where to split (structure)
    /// - Half for estimating treatment effects (estimation)
    /// This reduces overfitting and provides valid confidence intervals.
    /// </para>
    /// </remarks>
    public CausalForest(
        int numTrees = 100,
        int maxDepth = 10,
        int minSamplesLeaf = 5,
        int? maxFeatures = null,
        bool honest = true,
        double honestFraction = 0.5,
        int? seed = null,
        double sampleFraction = 0.5)
        : base(seed)
    {
        if (!(sampleFraction > 0 && sampleFraction <= 1))
            throw new ArgumentOutOfRangeException(nameof(sampleFraction), "sampleFraction must be in (0, 1].");

        _numTrees = numTrees;
        _maxDepth = maxDepth;
        _minSamplesLeaf = minSamplesLeaf;
        _maxFeatures = maxFeatures;
        _honest = honest;
        _honestFraction = honestFraction;
        _sampleFraction = sampleFraction;
        _outcomeBias = NumOps.Zero;
        // Sample previews must draw the same sequence as a fit with this seed.
        // FitForest restarts the stream and records the seed used by the actual fit.
        _random = AiDotNet.Helpers.FitSeed.Start(seed, out _);
    }

    /// <summary>
    /// Fits the causal forest to the data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Fitting builds the forest by:
    /// 1. For each tree, draw a subsample without replacement
    /// 2. If honest, split it into disjoint structure and estimation samples
    /// 3. Build tree by recursively splitting to maximize treatment effect heterogeneity
    /// 4. Store leaf treatment effects for prediction
    /// </para>
    /// <para>
    /// The subsample is drawn without replacement, as in Wager &amp; Athey's causal forest (and grf, whose default
    /// sample fraction is 0.5). A bootstrap sample with replacement, as used before, put copies of the same subject in
    /// both the structure and the estimation halves, which defeats honesty.
    /// </para>
    /// </remarks>
    public void Fit(Matrix<T> x, Vector<int> treatment, Vector<T> outcome) => FitForest(x, treatment, outcome, null);

    /// <summary>
    /// A bootstrap resample repeats subjects, so the honest split partitions its subjects, not its rows: every copy of
    /// a subject goes to the same side.
    /// </summary>
    private protected override void FitResample(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int[] sourceRows)
        => FitForest(x, treatment, outcome, sourceRows);

    /// <summary>
    /// Fits the forest. <paramref name="subjects"/>, when given, names the subject of each row (rows with the same
    /// value are copies of one subject); null means every row is its own subject.
    /// </summary>
    private void FitForest(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int[]? subjects)
    {
        ValidateCausalData(x, treatment, outcome);
        _random = AiDotNet.Helpers.FitSeed.Start(RandomSeed, out int usedSeed);
        UsedSeed = usedSeed;
        _bootstrapErrors = null;

        NumFeatures = x.Columns;
        int n = x.Rows;

        // Cache data for predictions
        _cachedFeatures = x;
        _cachedTreatment = treatment;
        _cachedOutcome = outcome;

        // Fit propensity model for overlap adjustment
        _propensityCoefficients = FitLogisticRegression(x, treatment);

        // Fit marginal outcome nuisance m(X) = E[Y | X] for Robinson / GRF local centering (Athey, Tibshirani & Wager 2019).
        FitOutcomeNuisance(x, outcome);

        var propensities = EstimatePropensityScoresCore(x).AsTensor().Cast<double>().ToArray();
        var marginalOutcomes = _outcomeWeights is not null
            ? PredictLinear(x, _outcomeWeights, _outcomeBias)
            : Constant(n, NumOps.Zero);
        var centeredOutcome = Engine.Subtract(outcome, marginalOutcomes).AsTensor().Cast<double>().ToArray();
        var treatmentArray = treatment.ToArray();

        var centeredTreatment = new double[n];
        for (int i = 0; i < n; i++)
        {
            double e = Math.Max(PropensityFloor, Math.Min(1.0 - PropensityFloor, propensities[i]));
            centeredTreatment[i] = treatmentArray[i] - e;
        }

        // Initialize trees
        _trees = new List<CausalTree>();

        int featuresPerSplit = _maxFeatures ?? (int)Math.Sqrt(NumFeatures);
        var data = new TreeData(x, treatment, outcome, centeredTreatment, centeredOutcome);

        // Every tree estimates a treated-minus-control contrast from each partition of its subsample, so each
        // partition needs room for both groups; a smaller one made every tree predict exactly zero.
        int size = TreeSampleSize(n);
        int structureSize = _honest ? (int)(size * _honestFraction) : size;
        if (structureSize < 2 || size - structureSize < (_honest ? 2 : 0))
        {
            throw new ArgumentException(
                $"Each tree subsamples {size} of {n} row(s) (sampleFraction {_sampleFraction}), split " +
                $"{structureSize}/{size - structureSize} into structure/estimation rows; every partition needs at " +
                "least 2 rows to hold both a treated and a control row. Use more rows or a larger sampleFraction.",
                nameof(x));
        }

        for (int t = 0; t < _numTrees; t++)
        {
            var (structureIndices, estimationIndices) = DrawUsableTreeSamples(data, n, subjects);

            CausalTree tree;
            if (_honest)
            {
                // Neither half may use the other half's outcomes. The full fit
                // above remains available for potential-outcome prediction only.
                CenterPartition(data, x, outcome, structureIndices);
                CenterPartition(data, x, outcome, estimationIndices);
                tree = BuildHonestTree(data, structureIndices, estimationIndices, featuresPerSplit);
            }
            else
            {
                tree = BuildTree(data, structureIndices, featuresPerSplit, 0);
            }

            _trees.Add(tree);
        }

        IsFitted = true;
    }

    /// <summary>
    /// Draws one tree's subsample without replacement (a partial Fisher–Yates shuffle) and, when honest, splits it
    /// into the structure sample (the first <c>honestFraction</c>) and the estimation sample (the rest). The two are
    /// disjoint; without honesty the whole subsample is the structure sample and the estimation sample is empty.
    /// </summary>
    internal (Tensor<int> Structure, Tensor<int> Estimation) DrawTreeSamples(int n)
    {
        int size = TreeSampleSize(n);
        var permutation = new int[n];
        for (int i = 0; i < n; i++) permutation[i] = i;
        for (int i = 0; i < size; i++)
        {
            int j = i + _random.Next(n - i);
            (permutation[i], permutation[j]) = (permutation[j], permutation[i]);
        }

        int splitPoint = _honest ? (int)(size * _honestFraction) : size;
        var structureArr = new int[splitPoint];
        Array.Copy(permutation, 0, structureArr, 0, splitPoint);
        int estLen = size - splitPoint;
        var estimationArr = new int[estLen];
        if (estLen > 0) Array.Copy(permutation, splitPoint, estimationArr, 0, estLen);
        var structure = new Tensor<int>(structureArr, new[] { splitPoint });
        var estimation = new Tensor<int>(estimationArr, new[] { estLen });
        return (structure, estimation);
    }

    /// <summary>
    /// <see cref="DrawTreeSamples"/> over subjects instead of rows, for data in which a subject has several rows (a
    /// bootstrap resample): subjects are drawn without replacement and each brings all its rows to one partition,
    /// structure until it holds its <c>honestFraction</c> share of the subsample, estimation after. No subject is in
    /// both, which is what honesty needs; splitting the rows instead could put one copy of a subject in each.
    /// </summary>
    /// <param name="subjects">The subject of each row; rows with the same value are copies of one subject.</param>
    internal (int[] Structure, int[] Estimation) DrawSubjectTreeSamples(int[] subjects)
    {
        int n = subjects.Length;
        int size = TreeSampleSize(n);
        int structureSize = (int)(size * _honestFraction);

        var rowsOf = new Dictionary<int, List<int>>();
        var order = new List<int>();
        for (int row = 0; row < n; row++)
        {
            if (!rowsOf.TryGetValue(subjects[row], out var rows))
            {
                rows = new List<int>();
                rowsOf.Add(subjects[row], rows);
                order.Add(subjects[row]);
            }

            rows.Add(row);
        }

        var structure = new List<int>(structureSize);
        var estimation = new List<int>(size - structureSize);
        for (int i = 0; i < order.Count && structure.Count + estimation.Count < size; i++)
        {
            int j = i + _random.Next(order.Count - i);
            (order[i], order[j]) = (order[j], order[i]);
            (structure.Count < structureSize ? structure : estimation).AddRange(rowsOf[order[i]]);
        }

        return (structure.ToArray(), estimation.ToArray());
    }

    /// <summary>Rows each tree subsamples: <c>sampleFraction</c> of <paramref name="n"/>, at least one.</summary>
    private int TreeSampleSize(int n) => Math.Max(1, Math.Min(n, (int)(n * _sampleFraction)));

    /// <summary>
    /// Draws a tree's samples until every partition it estimates from holds both treatment groups. A partition
    /// with one group has no contrast to estimate; with imbalanced treatment a random subsample can miss the rarer
    /// group, so it is redrawn rather than silently estimated as zero.
    /// </summary>
    private (int[] Structure, int[] Estimation) DrawUsableTreeSamples(TreeData data, int n, int[]? subjects)
    {
        const int maxDraws = 100;
        for (int draw = 0; draw < maxDraws; draw++)
        {
            // Without honesty there is one partition, so rows of one subject cannot end up on both sides of anything.
            var samples = _honest && subjects is not null
                ? DrawSubjectTreeSamples(subjects)
                : ToArrays(DrawTreeSamples(n));
            if (HasBothGroups(data, samples.Structure) && (!_honest || HasBothGroups(data, samples.Estimation)))
                return samples;
        }

        throw new ArgumentException(
            $"{maxDraws} subsamples in a row lacked a treated or a control row in a structure or estimation " +
            "partition. The treatment is too imbalanced for this sampleFraction; use more rows or a larger one.");
    }

    private static (int[] Structure, int[] Estimation) ToArrays((Tensor<int> Structure, Tensor<int> Estimation) samples)
        => (samples.Structure.ToArray(), samples.Estimation.ToArray());

    /// <summary>True when <paramref name="indices"/> holds at least one treated and one control row.</summary>
    private static bool HasBothGroups(TreeData data, int[] indices)
    {
        if (indices.Length < 2) return false;
        int treated = data.CountTreated(indices);
        return treated > 0 && treated < indices.Length;
    }

    /// <summary>
    /// Fits the causal model using the ICausalModel interface signature.
    /// </summary>
    /// <param name="features">The feature matrix (covariates).</param>
    /// <param name="treatment">Treatment indicators as generic type (0 or 1).</param>
    /// <param name="outcome">The outcome variable.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method converts the generic treatment vector to integer format
    /// and then fits the causal forest. Causal forests are particularly good at finding
    /// heterogeneous treatment effects - where treatment helps some people more than others.
    /// </para>
    /// </remarks>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
    {
        // Convert treatment vector to int
        var treatmentInt = Engine.TensorRound(treatment.AsTensor()).Cast<int>().ToVector();

        // Call the original fit method
        Fit(features, treatmentInt, outcome);
    }

    /// <summary>
    /// Estimates treatment effects for individuals using the causal forest.
    /// </summary>
    /// <param name="features">The feature matrix for which to estimate effects.</param>
    /// <returns>A vector of estimated treatment effects (CATE for each individual).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Causal forests excel at estimating Conditional Average Treatment
    /// Effects (CATE) - how much the treatment would change the outcome for each person.
    /// Unlike simpler methods that give everyone the same effect estimate, causal forests
    /// provide personalized effect estimates based on each person's features.
    /// </para>
    /// </remarks>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features)
    {
        return PredictTreatmentEffect(features);
    }

    /// <summary>
    /// Predicts outcomes under treatment for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if treated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This estimates what the outcome would be if each individual received treatment.
    /// It uses the control outcome prediction plus the estimated treatment effect:
    /// Y(1) = Y(0) + CATE
    /// </para>
    /// </remarks>
    public override Vector<T> PredictTreated(Matrix<T> features)
    {
        EnsureFitted();

        var controlPredictions = PredictControl(features);
        var treatmentEffects = EstimateTreatmentEffect(features);
        return Engine.Add(controlPredictions, treatmentEffects);
    }

    /// <summary>
    /// Predicts outcomes under control for the given features.
    /// </summary>
    /// <param name="features">The feature matrix.</param>
    /// <returns>Predicted outcomes if not treated.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This estimates what the outcome would be if each individual did NOT receive treatment.
    /// We use k-nearest neighbors weighted by propensity scores to estimate control outcomes
    /// from the training data control group.
    /// </para>
    /// </remarks>
    private void FitOutcomeNuisance(Matrix<T> x, Vector<T> outcome)
    {
        (_outcomeWeights, _outcomeBias) = FitRidgeRegression(x, outcome, lambda: OutcomeRidgePenalty);
        _hasOutcomeNuisance = true;
    }

    public override Vector<T> PredictControl(Matrix<T> features)
    {
        EnsureFitted();

        if (!_hasOutcomeNuisance || _outcomeWeights is null)
        {
            throw new InvalidOperationException("Model must be fitted with outcome data for control predictions.");
        }

        // Exact GRF identity: E[Y | X] = mu_0(X) + e(X) * tau(X) => mu_0(X) = m(X) - e(X) * tau(X).
        var marginalOutcome = PredictLinear(features, _outcomeWeights, _outcomeBias);
        var propensity = EstimatePropensityScores(features);
        var cate = EstimateTreatmentEffect(features);
        var expectedEffect = Engine.Multiply(propensity, cate);
        return Engine.Subtract(marginalOutcome, expectedEffect);
    }

    /// <summary>
    /// The training data a tree is grown on, as flat double arrays. A tree is grown node by node over row subsets of a
    /// few hundred rows; as tensors every node ran dozens of small engine operations (index selects, sorts, cumulative
    /// sums, masks), and a refitting bootstrap grows thousands of trees, which took minutes. The values are T's exactly
    /// (every T the forest supports converts to double without rounding), so splits compare the same numbers.
    /// </summary>
    private sealed class TreeData
    {
        public TreeData(
            Matrix<T> features,
            Vector<int> treatment,
            Vector<T> outcome,
            double[] centeredTreatment,
            double[] centeredOutcome)
        {
            Rows = features.Rows;
            Columns = features.Columns;
            Features = Tensor<T>.FromMatrix(features).Cast<double>().ToArray();
            Treatment = treatment.ToArray();
            Outcome = outcome.AsTensor().Cast<double>().ToArray();
            CenteredTreatment = centeredTreatment;
            CenteredOutcome = centeredOutcome;
            FeatureBuf = new int[Columns];
            YResBuf = new double[Rows];
            WResBuf = new double[Rows];
            TreatedBuf = new int[Rows];
            ValuesBuf = new double[Rows];
            OrderBuf = new int[Rows];
            SortedBuf = new double[Rows];
            PartLeftBuf = new int[Rows];
            PartRightBuf = new int[Rows];
        }

        public int Rows { get; }

        public int Columns { get; }

        /// <summary>[n, p] covariates, row-major.</summary>
        public double[] Features { get; }

        /// <summary>[n] 0/1 treatment.</summary>
        public int[] Treatment { get; }

        /// <summary>[n] outcomes.</summary>
        public double[] Outcome { get; }

        /// <summary>[n] locally centered treatment residuals W - e(X).</summary>
        public double[] CenteredTreatment { get; }

        /// <summary>[n] locally centered outcome residuals Y - m(X).</summary>
        public double[] CenteredOutcome { get; }

        // Reusable scratch buffers for FindBestSplit / Partition to eliminate per-node allocations.
        public int[] FeatureBuf { get; }
        public double[] YResBuf { get; }
        public double[] WResBuf { get; }
        public int[] TreatedBuf { get; }
        public double[] ValuesBuf { get; }
        public int[] OrderBuf { get; }
        public double[] SortedBuf { get; }
        public int[] PartLeftBuf { get; }
        public int[] PartRightBuf { get; }

        public double Value(int row, int feature) => Features[(row * Columns) + feature];

        public int CountTreated(int[] rows)
        {
            int treated = 0;
            foreach (int row in rows)
            {
                if (Treatment[row] == 1) treated++;
            }

            return treated;
        }
    }

    private void CenterPartition(TreeData data, Matrix<T> x, Vector<T> outcome, int[] rows)
    {
        int cols = x.Columns;
        var features = new Matrix<T>(rows.Length, cols);
        var targets = new Vector<T>(rows.Length);
        var xSpan = x.AsSpan();
        var featSpan = features.AsWritableSpan();
        var outcomeSpan = outcome.AsSpan();
        var targetSpan = targets.AsWritableSpan();
        for (int i = 0; i < rows.Length; i++)
        {
            int row = rows[i];
            targetSpan[i] = outcomeSpan[row];
            xSpan.Slice(row * cols, cols).CopyTo(featSpan.Slice(i * cols, cols));
        }

        var (weights, bias) = FitRidgeRegression(features, targets, lambda: OutcomeRidgePenalty);
        var residuals = Engine.Subtract(targets, PredictLinear(features, weights, bias)).AsTensor().Cast<double>().ToArray();
        for (int i = 0; i < rows.Length; i++)
            data.CenteredOutcome[rows[i]] = residuals[i];
    }

    /// <summary>
    /// Builds a causal tree using honest estimation.
    /// </summary>
    private CausalTree BuildHonestTree(
        TreeData data,
        int[] structureIndices,
        int[] estimationIndices,
        int featuresPerSplit)
    {
        // Build tree structure using structure data
        var tree = BuildTree(data, structureIndices, featuresPerSplit, 0);

        // Re-estimate treatment effects using estimation data
        EstimateHonestly(tree, data, estimationIndices);

        return tree;
    }

    /// <summary>
    /// Builds a causal tree recursively.
    /// </summary>
    private CausalTree BuildTree(
        TreeData data,
        int[] indices,
        int featuresPerSplit,
        int depth)
    {
        var tree = new CausalTree();
        int count = indices.Length;

        // Check stopping conditions
        if (depth >= _maxDepth || count < 2 * _minSamplesLeaf)
        {
            return MakeLeaf(tree, data, indices);
        }

        // Count treated and control in this node
        int numTreated = data.CountTreated(indices);
        if (numTreated < _minSamplesLeaf || count - numTreated < _minSamplesLeaf)
        {
            return MakeLeaf(tree, data, indices);
        }

        // Find best split
        var (bestFeature, bestThreshold, found) = FindBestSplit(data, indices, featuresPerSplit);
        if (!found)
        {
            return MakeLeaf(tree, data, indices);
        }

        // Split the data
        var (leftIndices, rightIndices) = Partition(data, indices, bestFeature, bestThreshold);
        if (leftIndices.Length < _minSamplesLeaf || rightIndices.Length < _minSamplesLeaf)
        {
            return MakeLeaf(tree, data, indices);
        }

        // Build child nodes
        tree.IsLeaf = false;
        tree.FeatureIndex = bestFeature;
        tree.Threshold = bestThreshold;
        tree.NumSamples = count;
        tree.TreatmentEffect = EstimateLeafEffect(data, indices);
        tree.Left = BuildTree(data, leftIndices, featuresPerSplit, depth + 1);
        tree.Right = BuildTree(data, rightIndices, featuresPerSplit, depth + 1);

        return tree;
    }

    /// <summary>Turns <paramref name="tree"/> into a leaf holding the effect of <paramref name="indices"/>.</summary>
    private CausalTree MakeLeaf(CausalTree tree, TreeData data, int[] indices)
    {
        tree.IsLeaf = true;
        tree.TreatmentEffect = EstimateLeafEffect(data, indices);
        tree.NumSamples = indices.Length;
        return tree;
    }

    /// <summary>The rows of <paramref name="indices"/> with feature ≤ threshold (or NaN), and the rest, in order.</summary>
    private (int[] Left, int[] Right) Partition(TreeData data, int[] indices, int feature, T threshold)
    {
        double cut = NumOps.ToDouble(threshold);
        var leftBuf = data.PartLeftBuf;
        var rightBuf = data.PartRightBuf;
        int leftCount = 0;
        int rightCount = 0;
        for (int i = 0; i < indices.Length; i++)
        {
            int row = indices[i];
            if (data.Value(row, feature) > cut) rightBuf[rightCount++] = row;
            else leftBuf[leftCount++] = row;
        }

        var left = leftCount == 0 ? Array.Empty<int>() : new int[leftCount];
        if (leftCount > 0) Array.Copy(leftBuf, left, leftCount);
        var right = rightCount == 0 ? Array.Empty<int>() : new int[rightCount];
        if (rightCount > 0) Array.Copy(rightBuf, right, rightCount);
        return (left, right);
    }

    /// <summary>
    /// Finds the best split that maximizes treatment effect heterogeneity.
    /// </summary>
    /// <remarks>
    /// Every threshold of every candidate feature is scored: each feature's values are sorted (stably, NaN last), the
    /// treated and control counts and outcome sums are prefix sums along the sort, and a threshold sits midway between
    /// consecutive distinct values. The gain is the size-weighted squared deviation of the child effects from the
    /// parent's; the first best (in feature order, then ascending threshold) wins.
    /// </remarks>
    private (int Feature, T Threshold, bool Found) FindBestSplit(
        TreeData data,
        int[] indices,
        int featuresPerSplit)
    {
        int m = indices.Length;

        // Randomly select features to consider (exact same Fisher-Yates shuffle sequence as Shuffle(List))
        var featureBuf = data.FeatureBuf;
        for (int i = 0; i < NumFeatures; i++) featureBuf[i] = i;
        for (int i = NumFeatures - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (featureBuf[i], featureBuf[j]) = (featureBuf[j], featureBuf[i]);
        }

        int f = Math.Min(featuresPerSplit, NumFeatures);
        if (m < 2 || f == 0)
            return (-1, NumOps.Zero, false);

        // Node locally-centered residuals scaled by peak outcome residual (nothing squared overflows).
        double peak = 0.0;
        for (int i = 0; i < m; i++)
        {
            double absY = Math.Abs(data.CenteredOutcome[indices[i]]);
            if (absY > peak) peak = absY;
        }
        if (!(peak > 0.0)) peak = 1.0;
        var yRes = data.YResBuf;
        var wRes = data.WResBuf;
        var treated = data.TreatedBuf;
        int totalTreated = 0;
        double totalWY = 0.0, totalWW = 0.0;
        for (int i = 0; i < m; i++)
        {
            int rowIdx = indices[i];
            double yi = data.CenteredOutcome[rowIdx] / peak;
            double wi = data.CenteredTreatment[rowIdx];
            yRes[i] = yi;
            wRes[i] = wi;
            int tr = data.Treatment[rowIdx] == 1 ? 1 : 0;
            treated[i] = tr;
            totalTreated += tr;
            totalWY += wi * yi;
            totalWW += wi * wi;
        }

        // Parent node Robinson / GRF orthogonalized treatment effect
        double parentEffect = totalWW > ResidualDenominatorTolerance ? totalWY / totalWW : 0.0;

        int k = m - 1;
        double invM = 1.0 / m;
        double bestGain = double.NegativeInfinity;
        int bestRow = -1;
        double bestLower = 0.0, bestUpper = 0.0;
        var values = data.ValuesBuf;
        var order = data.OrderBuf;
        var sorted = data.SortedBuf;
        for (int r = 0; r < f; r++)
        {
            int feature = featureBuf[r];
            for (int i = 0; i < m; i++)
            {
                values[i] = data.Value(indices[i], feature);
                order[i] = i;
            }

            // Ascending, NaN last, ties in position order: the engine's stable argsort.
            Array.Sort(order, 0, m, Comparer<int>.Create((a, b) =>
            {
                int byValue = CompareNaNLast(values[a], values[b]);
                return byValue != 0 ? byValue : a.CompareTo(b);
            }));
            for (int i = 0; i < m; i++) sorted[i] = values[order[i]];

            // Left child after position i holds sorted rows 0..i
            int leftTreatedCount = 0;
            double cumWY = 0.0, cumWW = 0.0;

            for (int position = 0; position < k; position++)
            {
                int row = order[position];
                leftTreatedCount += treated[row];
                double wi = wRes[row];
                cumWY += wi * yRes[row];
                cumWW += wi * wi;

                int leftCount = position + 1;
                int rightCount = m - leftCount;
                int leftControlCount = leftCount - leftTreatedCount;
                int rightTreatedCount = totalTreated - leftTreatedCount;
                int rightControlCount = rightCount - rightTreatedCount;
                double rightWW = totalWW - cumWW;
                if (sorted[position] == sorted[position + 1]
                    || leftCount < _minSamplesLeaf || rightCount < _minSamplesLeaf
                    || leftTreatedCount < 1 || leftControlCount < 1 || rightTreatedCount < 1 || rightControlCount < 1
                    || cumWW <= ResidualDenominatorTolerance || rightWW <= ResidualDenominatorTolerance)
                {
                    continue;
                }

                double leftEffect = cumWY / cumWW;
                double rightEffect = (totalWY - cumWY) / rightWW;
                double leftDeviation = leftEffect - parentEffect;
                double rightDeviation = rightEffect - parentEffect;
                double gain = (leftCount * invM * (leftDeviation * leftDeviation))
                    + (rightCount * invM * (rightDeviation * rightDeviation));
                if (gain > bestGain)
                {
                    bestGain = gain;
                    bestRow = r;
                    bestLower = sorted[position];
                    bestUpper = sorted[position + 1];
                }
            }
        }

        if (bestRow < 0 || !(bestGain > 0.0))
            return (-1, NumOps.Zero, false);

        // a/2 + b/2 cannot overflow; if rounding lands the midpoint on the upper value, Partition would route both
        // values left, so fall back to the lower one (scikit-learn's rule).
        T lower = NumOps.FromDouble(bestLower), upper = NumOps.FromDouble(bestUpper);
        T half = NumOps.FromDouble(0.5);
        T threshold = NumOps.Add(NumOps.Multiply(lower, half), NumOps.Multiply(upper, half));
        if (!NumOps.LessThan(threshold, upper))
            threshold = lower;
        return (featureBuf[bestRow], threshold, true);
    }

    /// <summary>Ascending order with NaN after every number; -0 equals +0.</summary>
    private static int CompareNaNLast(double a, double b)
    {
        bool aNaN = double.IsNaN(a), bNaN = double.IsNaN(b);
        if (aNaN || bNaN) return aNaN == bNaN ? 0 : (aNaN ? 1 : -1);
        return a < b ? -1 : (a > b ? 1 : 0);
    }

    /// <summary>
    /// Estimates the treatment effect in a leaf node using Robinson / GRF local centering:
    /// <c>tau(L) = sum(w_tilde * y_tilde) / sum(w_tilde^2)</c>, scaled by peak outcome residual so a narrow T cannot overflow.
    /// </summary>
    private T EstimateLeafEffect(TreeData data, int[] indices)
    {
        double peak = 0.0;
        foreach (int row in indices) peak = Math.Max(peak, Math.Abs(data.CenteredOutcome[row]));
        if (!(peak > 0.0)) peak = 1.0;

        double sumWY = 0.0, sumWW = 0.0;
        for (int i = 0; i < indices.Length; i++)
        {
            int row = indices[i];
            double wi = data.CenteredTreatment[row];
            double yi = data.CenteredOutcome[row] / peak;
            sumWY += wi * yi;
            sumWW += wi * wi;
        }

        return sumWW > ResidualDenominatorTolerance ? NumOps.FromDouble(peak * (sumWY / sumWW)) : NumOps.Zero;
    }

    /// <summary>
    /// Honest estimation: every node's effect comes from the estimation rows that reach it, never from the structure
    /// rows that chose its split. A split whose estimation rows leave either child without both treatment groups is
    /// pruned, and the node predicts its own estimate, as grf's honesty pruning does. Keeping the structure estimate
    /// in such a leaf (or zeroing it) leaked the split-selecting outcomes into predictions.
    /// </summary>
    /// <param name="indices">Estimation rows reaching <paramref name="node"/>; they hold both groups.</param>
    private void EstimateHonestly(CausalTree node, TreeData data, int[] indices)
    {
        node.TreatmentEffect = EstimateLeafEffect(data, indices);
        node.NumSamples = indices.Length;
        if (node.IsLeaf) return;

        var (leftIndices, rightIndices) = Partition(data, indices, node.FeatureIndex, node.Threshold);
        if (node.Left is null || node.Right is null
            || !HasBothGroups(data, leftIndices) || !HasBothGroups(data, rightIndices))
        {
            node.IsLeaf = true;
            node.Left = null;
            node.Right = null;
            return;
        }

        EstimateHonestly(node.Left, data, leftIndices);
        EstimateHonestly(node.Right, data, rightIndices);
    }

    /// <summary>
    /// Shuffles a list in place.
    /// </summary>
    private void Shuffle<TItem>(List<TItem> list)
    {
        int n = list.Count;
        for (int i = n - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
    }

    #region ICausalModel Implementation

    /// <summary>
    /// Estimates the Average Treatment Effect (ATE).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ATE is the average of CATE across all individuals.
    /// It represents the overall average treatment effect in the population.
    /// </para>
    /// </remarks>
    public override (T estimate, T standardError) EstimateATE(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        // ATE is average of CATE
        T ate = Engine.Mean(EstimateCATEPerIndividual(x, treatment, outcome));

        // Bootstrap standard error
        // Each resample regrows the forest (issue #2842): resampling the CATE of one fitted forest leaves out the
        // forest's own estimation error
        return (ate, BootstrapStandardErrors(x, treatment, outcome).Ate);
    }

    /// <summary>
    /// Estimates the Average Treatment Effect on the Treated (ATT).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> ATT is the average treatment effect among those who
    /// actually received treatment. This is relevant when treatment effects differ
    /// between treated and control groups.
    /// </para>
    /// </remarks>
    public override (T estimate, T standardError) EstimateATT(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        // ATT is average CATE among treated
        T att = MeanOverTreated(EstimateCATEPerIndividual(x, treatment, outcome), treatment);

        // Bootstrap standard error
        return (att, BootstrapStandardErrors(x, treatment, outcome).Att);
    }

    /// <summary>
    /// The refit-bootstrap standard errors of the ATE and the ATT over 50 resamples, from one set of refits shared by
    /// both: each is what refitting for it alone gives (same seeded resamples, same forests), at half the cost. The
    /// pair is kept with a private copy of the data it was computed from, so EstimateATE then EstimateATT on the same
    /// values regrows the 50 forests once. The copy is compared by value, never by reference: data edited in place
    /// after the first call, or new arrays with other values, are validated and refitted afresh.
    /// </summary>
    private BootstrapErrors BootstrapStandardErrors(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        // Every call validates its data, cached or not.
        ValidateCausalData(x, treatment, outcome);

        var cached = _bootstrapErrors;
        if (cached is not null && cached.Matches(x, treatment, outcome))
        {
            return cached;
        }

        var errors = RefitBootstrapStandardErrors<CausalForest<T>>(
            new Func<CausalForest<T>, Matrix<T>, Vector<int>, Vector<T>, T>[]
            {
                (model, xBoot, treatBoot, outBoot) => Engine.Mean(model.EstimateCATEPerIndividual(xBoot, treatBoot, outBoot)),
                (model, xBoot, treatBoot, outBoot) =>
                    model.MeanOverTreated(model.EstimateCATEPerIndividual(xBoot, treatBoot, outBoot), treatBoot),
            },
            x, treatment, outcome, 50);
        _bootstrapErrors = new BootstrapErrors(x, treatment, outcome, errors[0], errors[1]);
        return _bootstrapErrors;
    }

    /// <summary>
    /// The ATE and ATT bootstrap standard errors of one dataset, with a private copy of its values: the caller's
    /// matrix and vectors are mutable, so only their contents identify the data the errors belong to.
    /// </summary>
    private sealed class BootstrapErrors
    {
        private readonly int _columns;
        private readonly T[] _x;
        private readonly int[] _treatment;
        private readonly T[] _outcome;

        public BootstrapErrors(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, T ate, T att)
        {
            _columns = x.Columns;
            // Cloned so the snapshot can never share storage with the caller's data.
            _x = (T[])Tensor<T>.FromMatrix(x).ToArray().Clone();
            _treatment = (int[])treatment.ToArray().Clone();
            _outcome = (T[])outcome.ToArray().Clone();
            Ate = ate;
            Att = att;
        }

        public T Ate { get; }
        public T Att { get; }

        /// <summary>Whether the data holds exactly the values these errors were computed from.</summary>
        public bool Matches(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
            => x.Columns == _columns
               && SameValues(_x, Tensor<T>.FromMatrix(x).ToArray())
               && SameValues(_treatment, treatment.ToArray())
               && SameValues(_outcome, outcome.ToArray());

        private static bool SameValues<TValue>(TValue[] snapshot, TValue[] current)
        {
            if (snapshot.Length != current.Length) return false;
            var comparer = EqualityComparer<TValue>.Default;
            for (int i = 0; i < snapshot.Length; i++)
            {
                if (!comparer.Equals(snapshot[i], current[i])) return false;
            }

            return true;
        }
    }

    /// <summary>Mean of <paramref name="values"/> over the treated (0 when there are none).</summary>
    private T MeanOverTreated(Vector<T> values, Vector<int> treatment)
    {
        T mean = WeightedMean(values.AsTensor(), Engine.TensorEquals(treatment.AsTensor(), 1).Cast<T>(), out bool any);
        return any ? mean : NumOps.Zero;
    }

    /// <summary>
    /// Estimates CATE for each individual.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> CATE (Conditional Average Treatment Effect) is the
    /// expected treatment effect for individuals with specific characteristics.
    /// Causal Forest's main strength is providing individual-level CATE estimates.
    ///
    /// Each individual gets their own treatment effect estimate based on their
    /// features, enabling personalized treatment decisions.
    /// </para>
    /// </remarks>
    public override Vector<T> EstimateCATEPerIndividual(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        if (!IsFitted)
        {
            Fit(x, treatment, outcome);
        }

        return PredictTreatmentEffect(x);
    }

    /// <summary>
    /// Predicts treatment effects for new individuals.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> For each new individual, averages the treatment effect
    /// predictions across all trees in the forest. This ensemble approach provides
    /// robust, stable estimates.
    /// </para>
    /// </remarks>
    public override Vector<T> PredictTreatmentEffect(Matrix<T> x)
    {
        EnsureFitted();

        if (_trees is null || _trees.Count == 0)
        {
            throw new InvalidOperationException("Causal forest has no trees.");
        }

        // The trees read the input as a flat row-major array, so a narrower matrix would route each row by the next
        // row's values and a wider one by the wrong columns.
        if (x.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"The forest was fitted on {NumFeatures} feature(s) but the input has {x.Columns} column(s).",
                nameof(x));
        }

        var sums = SumOfTreeEffects(_trees, x);
        return Engine.TensorDivideScalar(new Tensor<T>(sums, new[] { x.Rows }), NumOps.FromDouble(_trees.Count)).ToVector();
    }

    /// <summary>
    /// Each row's leaf effects summed over <paramref name="trees"/> in order: a row goes right where its split feature
    /// is above the threshold and left otherwise (NaN included), and a node missing that child predicts its own effect.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Each row walks one root-to-leaf path per tree, a few comparisons; partitioning row-index tensors at every node and scatter-adding a copy of the running sums per leaf made prediction a fifth of every bootstrap refit.")]
    private T[] SumOfTreeEffects(List<CausalTree> trees, Matrix<T> x)
    {
        int n = x.Rows;
        int p = x.Columns;
        var values = Tensor<T>.FromMatrix(x).ToArray();
        var sums = new T[n];
        for (int i = 0; i < n; i++) sums[i] = NumOps.Zero;
        foreach (var tree in trees)
        {
            for (int i = 0; i < n; i++)
            {
                var node = tree;
                while (!node.IsLeaf)
                {
                    var child = NumOps.GreaterThan(values[(i * p) + node.FeatureIndex], node.Threshold) ? node.Right : node.Left;
                    if (child is null) break;
                    node = child;
                }

                sums[i] = NumOps.Add(sums[i], node.TreatmentEffect);
            }
        }

        return sums;
    }

    /// <summary>
    /// Estimates propensity scores.
    /// </summary>
    protected override Vector<T> EstimatePropensityScoresCore(Matrix<T> x)
    {
        if (_propensityCoefficients is null)
        {
            throw new InvalidOperationException("Propensity model not fitted.");
        }

        return PredictPropensityWithCoefficients(x, _propensityCoefficients);
    }

    /// <summary>
    /// Standard prediction - returns treatment effect predictions.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        // Train takes [treatment | covariates]; Predict accepts that layout or the covariates alone, as the other
        // causal models do. Passed through whole, the treatment column shifted every split onto its neighbour.
        return PredictTreatmentEffect(ExtractCovariates(input));
    }

    #endregion

    /// <inheritdoc />
    /// <remarks>
    /// The configuration and seed: the bootstrap standard errors refit copies of this forest, so a forest loaded into
    /// a default-constructed instance must refit with the settings and resamples it was saved with.
    /// </remarks>
    protected override Dictionary<string, object> GetAdditionalModelData()
    {
        var data = base.GetAdditionalModelData();
        data["NumTrees"] = _numTrees;
        data["MaxDepth"] = _maxDepth;
        data["MinSamplesLeaf"] = _minSamplesLeaf;
        // Nullable values are written as an empty string when unset, as the meta-learners write their seed.
        data["MaxFeatures"] = _maxFeatures.HasValue ? _maxFeatures.Value : (object)string.Empty;
        data["Honest"] = _honest;
        data["HonestFraction"] = _honestFraction;
        data["SampleFraction"] = _sampleFraction;
        data["RandomSeed"] = RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty;
        if (_propensityCoefficients is not null)
        {
            data["PropensityCoefficients"] = _propensityCoefficients.ToArray();
        }

        data["HasOutcomeNuisance"] = _hasOutcomeNuisance;
        if (_hasOutcomeNuisance && _outcomeWeights is not null)
        {
            data["OutcomeWeights"] = _outcomeWeights.ToArray();
            data["OutcomeBias"] = NumOps.ToDouble(_outcomeBias);
        }

        if (_trees is not null)
        {
            var serializedTrees = new List<Dictionary<string, object>>(_trees.Count);
            foreach (var tree in _trees)
            {
                serializedTrees.Add(SerializeTree(tree));
            }
            data["Trees"] = serializedTrees;
        }

        return data;
    }

    private Dictionary<string, object> SerializeTree(CausalTree node)
    {
        var dict = new Dictionary<string, object>
        {
            { "L", node.IsLeaf },
            { "F", node.FeatureIndex },
            { "T", NumOps.ToDouble(node.Threshold) },
            { "E", NumOps.ToDouble(node.TreatmentEffect) },
            { "N", node.NumSamples }
        };
        if (node.Left is not null) dict["A"] = SerializeTree(node.Left);
        if (node.Right is not null) dict["B"] = SerializeTree(node.Right);
        return dict;
    }

    private CausalTree DeserializeTree(Newtonsoft.Json.Linq.JObject obj)
    {
        if (obj["L"]?.Type != Newtonsoft.Json.Linq.JTokenType.Boolean ||
            obj["F"]?.Type != Newtonsoft.Json.Linq.JTokenType.Integer ||
            obj["N"]?.Type != Newtonsoft.Json.Linq.JTokenType.Integer)
            throw new System.IO.InvalidDataException("Invalid causal tree node metadata.");

        T ReadValue(string key)
        {
            var token = obj[key];
            if (token is null || (token.Type != Newtonsoft.Json.Linq.JTokenType.Float &&
                token.Type != Newtonsoft.Json.Linq.JTokenType.Integer))
                throw new System.IO.InvalidDataException($"Missing or invalid causal tree field {key}.");
            double value = token.ToObject<double>();
            if (double.IsNaN(value) || double.IsInfinity(value))
                throw new System.IO.InvalidDataException($"Non-finite causal tree field {key}.");
            return NumOps.FromDouble(value);
        }

        var node = new CausalTree
        {
            IsLeaf = obj["L"]!.ToObject<bool>(),
            FeatureIndex = obj["F"]!.ToObject<int>(),
            Threshold = ReadValue("T"),
            TreatmentEffect = ReadValue("E"),
            NumSamples = obj["N"]!.ToObject<int>()
        };
        if (node.NumSamples < 0)
            throw new System.IO.InvalidDataException("Invalid causal tree sample count.");
        if (node.IsLeaf)
        {
            if (obj["A"] is not null || obj["B"] is not null)
                throw new System.IO.InvalidDataException("Causal tree leaf has children.");
            return node;
        }
        if (node.FeatureIndex < 0 || node.FeatureIndex >= NumFeatures ||
            obj["A"] is not Newtonsoft.Json.Linq.JObject left || obj["B"] is not Newtonsoft.Json.Linq.JObject right)
            throw new System.IO.InvalidDataException("Invalid causal tree split.");
        node.Left = DeserializeTree(left);
        node.Right = DeserializeTree(right);
        return node;
    }

    /// <inheritdoc />
    /// <remarks>A legacy payload without a setting keeps this instance's value for it.</remarks>
    protected override void LoadAdditionalModelData(Newtonsoft.Json.Linq.JObject modelDataObj)
    {
        base.LoadAdditionalModelData(modelDataObj);
        _bootstrapErrors = null;
        if (modelDataObj["NumTrees"] is { } numTrees) _numTrees = numTrees.ToObject<int>();
        if (modelDataObj["MaxDepth"] is { } maxDepth) _maxDepth = maxDepth.ToObject<int>();
        if (modelDataObj["MinSamplesLeaf"] is { } minSamplesLeaf) _minSamplesLeaf = minSamplesLeaf.ToObject<int>();
        if (modelDataObj["MaxFeatures"] is { } maxFeatures)
        {
            _maxFeatures = maxFeatures.Type == Newtonsoft.Json.Linq.JTokenType.Integer ? maxFeatures.ToObject<int>() : null;
        }

        if (modelDataObj["Honest"] is { } honest) _honest = honest.ToObject<bool>();
        if (modelDataObj["HonestFraction"] is { } honestFraction) _honestFraction = honestFraction.ToObject<double>();
        if (modelDataObj["SampleFraction"] is { } sampleFraction) _sampleFraction = sampleFraction.ToObject<double>();
        if (modelDataObj["RandomSeed"] is { } seed)
        {
            RestoreRandomSeed(seed.Type == Newtonsoft.Json.Linq.JTokenType.Integer ? seed.ToObject<int>() : null);
        }

        if (modelDataObj["PropensityCoefficients"] is { } coeffsToken)
        {
            var coeffs = coeffsToken.ToObject<T[]>();
            if (coeffs is not null && coeffs.Length > 0)
            {
                _propensityCoefficients = new Vector<T>(coeffs);
                NumFeatures = coeffs.Length - 1;
            }
        }

        _hasOutcomeNuisance = modelDataObj["HasOutcomeNuisance"]?.ToObject<bool>() ?? false;
        _outcomeWeights = null;
        _outcomeBias = NumOps.Zero;
        if (_hasOutcomeNuisance && modelDataObj["OutcomeWeights"]?.ToObject<T[]>() is { } outcomeWeights)
        {
            _outcomeWeights = new Vector<T>(outcomeWeights);
            _outcomeBias = NumOps.FromDouble(modelDataObj["OutcomeBias"]?.ToObject<double>() ?? 0.0);
        }
        else
        {
            _hasOutcomeNuisance = false;
        }

        if (modelDataObj["Trees"] is Newtonsoft.Json.Linq.JArray treesArray)
        {
            var trees = new List<CausalTree>(treesArray.Count);
            foreach (var item in treesArray)
            {
                if (item is not Newtonsoft.Json.Linq.JObject treeObj)
                    throw new System.IO.InvalidDataException("Expected a causal tree object.");
                trees.Add(DeserializeTree(treeObj));
            }
            _trees = trees;
        }
    }

    #region IFullModel Implementation

    /// <summary>
    /// Creates a new instance with specified parameters.
    /// </summary>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = new CausalForest<T>(_numTrees, _maxDepth, _minSamplesLeaf, _maxFeatures, _honest, _honestFraction, sampleFraction: _sampleFraction);
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <summary>
    /// Gets feature importance based on split frequency.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Features that appear more often in tree splits are
    /// considered more important for predicting treatment effect heterogeneity.
    /// </para>
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();

        if (_trees is null)
        {
            return base.GetFeatureImportance();
        }

        // Count feature splits across all trees
        var splitCounts = new int[NumFeatures];
        foreach (var tree in _trees)
        {
            CountFeatureSplits(tree, splitCounts);
        }

        int totalSplits = splitCounts.Sum();
        if (totalSplits == 0) totalSplits = 1;

        var shares = Engine.TensorDivideScalar(
            new Tensor<int>(splitCounts, new[] { NumFeatures }).Cast<T>(), NumOps.FromDouble(totalSplits)).ToArray();
        for (int i = 0; i < NumFeatures; i++)
        {
            string name = FeatureNames is not null && i < FeatureNames.Length
                ? FeatureNames[i]
                : $"Feature_{i}";
            importance[name] = shares[i];
        }

        return importance;
    }

    /// <summary>
    /// Counts feature splits in a tree.
    /// </summary>
    private void CountFeatureSplits(CausalTree tree, int[] counts)
    {
        if (tree.IsLeaf) return;

        if (tree.FeatureIndex >= 0 && tree.FeatureIndex < counts.Length)
        {
            counts[tree.FeatureIndex]++;
        }

        if (tree.Left is not null)
        {
            CountFeatureSplits(tree.Left, counts);
        }

        if (tree.Right is not null)
        {
            CountFeatureSplits(tree.Right, counts);
        }
    }

    #endregion

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    public int NumTrees => _trees?.Count ?? 0;

    /// <summary>
    /// Internal class representing a causal tree node.
    /// </summary>
    private class CausalTree
    {
        [System.Diagnostics.CodeAnalysis.SetsRequiredMembers]
        public CausalTree() { }

        public bool IsLeaf { get; set; }
        public int FeatureIndex { get; set; }
        public required T Threshold { get; set; }
        public required T TreatmentEffect { get; set; }
        public int NumSamples { get; set; }
        public CausalTree? Left { get; set; }
        public CausalTree? Right { get; set; }
    }
}
