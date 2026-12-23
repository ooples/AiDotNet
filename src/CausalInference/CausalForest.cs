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
/// 1. Remove what the features explain from the outcome and from the treatment, so that who gets treated does not pass for
///    an effect of the treatment
/// 2. Build many trees on random parts of the people; each split separates people with different effects
/// 3. For a new person, estimate the effect from the people who share leaves with that person
///
/// Example interpretation:
/// - CATE = +5 for young patients: Treatment increases outcome by 5 for young patients
/// - CATE = -2 for elderly: Treatment decreases outcome by 2 for elderly patients
/// - This helps target treatments to those who benefit most
///
/// References:
/// - Athey &amp; Imbens (2016). "Recursive Partitioning for Heterogeneous Causal Effects"
/// - Wager &amp; Athey (2018). "Estimation and Inference of Heterogeneous Treatment Effects using Random Forests"
/// - Athey, Tibshirani &amp; Wager (2019). "Generalized Random Forests"
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var covariates = new Matrix&lt;double&gt;(new double[,]
/// {
///     { 45, 1 }, { 52, 0 }, { 38, 1 }, { 61, 0 }, { 47, 1 }, { 55, 0 }, { 49, 1 }, { 58, 0 }, { 41, 0 }, { 44, 1 }
/// });
/// var treatment = new Vector&lt;int&gt;(new int[] { 0, 1, 0, 1, 1, 0, 0, 1, 1, 0 });   // who was treated
/// var outcome = new Vector&lt;double&gt;(new double[] { 3.1, 7.2, 2.8, 8.0, 7.4, 3.6, 3.3, 7.9, 6.9, 3.0 });
///
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new CausalForest&lt;double&gt;())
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
    /// <summary>The trees that share one half of the rows, from which the error of a prediction is estimated.</summary>
    private const int GroupSize = 4;

    /// <summary>Values closer than this don't separate rows.</summary>
    private const double SameValue = 1e-7;

    // The forest's configuration. Not readonly: LoadAdditionalModelData restores it, so that a loaded forest is fitted again with
    // the settings it was saved with.
    private int _numTrees;
    private int? _maxDepth;
    private int _minSamplesLeaf;
    private int? _maxFeatures;
    private bool _honest;
    private double _honestFraction;
    private double _sampleFraction;
    private int _minSamplesSplit;
    private double _maxSplitImbalance;
    private int _residualFolds;

    /// <summary>Draws the folds, the rows of each tree and the features of each split; drawn once when no seed is given.</summary>
    private int _forestSeed;

    /// <summary>The supplied models, which every fit copies; null uses the built-in ones.</summary>
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _outcomeModel;
    [ExternalState]
    private IFullModel<T, Matrix<T>, Vector<T>>? _treatmentModel;

    /// <summary>The copies of the supplied models trained on all rows; empty with the built-in models.</summary>
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedOutcomeModel = new();
    private List<IFullModel<T, Matrix<T>, Vector<T>>> _fittedTreatmentModel = new();

    /// <summary>The intercept and slopes of the logistic regression of the treatment; zero with a supplied model.</summary>
    private Vector<T>? _propensityCoefficients;

    /// <summary>The intercept and slopes of the linear regression of the outcome; zero with a supplied model.</summary>
    private Vector<T>? _outcomeCoefficients;

    /// <summary>
    /// The trained causal trees.
    /// </summary>
    private List<CausalTree>? _trees;

    /// <summary>
    /// The average effect, its error, and both for the treated rows, on the rows the forest was fitted on. They need the trees
    /// that did not see each row, so they are computed with the fit.
    /// </summary>
    private double[] _trainingAverages = Array.Empty<double>();

    /// <summary>Identifies the rows <see cref="_trainingAverages"/> belong to.</summary>
    private string _trainingRowsHash = string.Empty;

    /// <inheritdoc />
    protected override void RegisterComponents()
    {
        RegisterParameterComponent(new VariableLengthParameterSource<T>(
            () => PackParameters().Length, PackParameters, UnpackParameters));
    }

    /// <summary>The coefficients of the propensity model, then those of the outcome model. The trees are not a vector.</summary>
    private Vector<T> PackParameters()
        => _propensityCoefficients is null || _outcomeCoefficients is null
            ? new Vector<T>(0)
            : Engine.TensorConcatenate(new[] { _propensityCoefficients.AsTensor(), _outcomeCoefficients.AsTensor() }, 0).ToVector();

    private void UnpackParameters(Vector<T> parameters)
    {
        if (parameters.Length == 0) return;
        if (parameters.Length % 2 != 0)
        {
            throw new ArgumentException(
                "The parameters of a causal forest are the coefficients of the propensity and of the outcome model, as many of each; "
                + $"{parameters.Length} values do not split in two.", nameof(parameters));
        }

        int half = parameters.Length / 2;
        _propensityCoefficients = parameters.GetSubVector(0, half);
        _outcomeCoefficients = parameters.GetSubVector(half, half);
        NumFeatures = half - 1;
    }

    /// <summary>
    /// Initializes a new instance of the CausalForest class.
    /// </summary>
    /// <param name="numTrees">Number of trees in the forest. Default is 100. Intervals need a multiple of 4.</param>
    /// <param name="maxDepth">Maximum depth of each tree. Default is null, no limit.</param>
    /// <param name="minSamplesLeaf">Minimum rows in a leaf, for the rows that choose the splits and for those that estimate the effect. Default is 5.</param>
    /// <param name="maxFeatures">Features tried per split. Default is null, all of them.</param>
    /// <param name="honest">Whether some rows choose the splits and others estimate the effects. Default is true.</param>
    /// <param name="honestFraction">Share of a tree's rows that choose the splits when honest. Default is 0.5.</param>
    /// <param name="seed">Random seed for reproducibility.</param>
    /// <param name="sampleFraction">Share of the rows each tree sees, drawn without replacement. Default is 0.45. Intervals need at most 0.5.</param>
    /// <param name="minSamplesSplit">Minimum rows in a node that is split. Default is 10.</param>
    /// <param name="maxSplitImbalance">
    /// How far a split may be from the middle: each side keeps at least 0.5 minus this share of the rows. Default is 0.45; 0.5
    /// allows any split.
    /// </param>
    /// <param name="residualFolds">
    /// The number of parts the rows are split into to predict each row's outcome and treatment from the others. Default is 2.
    /// </param>
    /// <param name="outcomeModel">Predicts the outcome from the covariates. Every fit trains copies of it. Null uses linear regression.</param>
    /// <param name="treatmentModel">
    /// Gives the probability of treatment from the covariates: a classifier with probabilities, or a model that predicts the
    /// probability. Null uses logistic regression with scikit-learn's default penalty.
    /// </param>
    /// <remarks>
    /// <para>
    /// The forest and its defaults are those of EconML's CausalForestDML. When no models are given, EconML picks a random forest
    /// or a penalized linear model for the outcome and the treatment by cross-validation, where this class uses a linear and a
    /// logistic regression. Give both the same models to compare the results, and supply a flexible outcome model when the
    /// outcome depends on the covariates in curves.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> More trees give steadier estimates and narrower intervals but take longer. Larger leaves give
    /// steadier estimates that differ less between people.
    /// </para>
    /// </remarks>
    public CausalForest(
        int numTrees = 100,
        int? maxDepth = null,
        int minSamplesLeaf = 5,
        int? maxFeatures = null,
        bool honest = true,
        double honestFraction = 0.5,
        int? seed = null,
        double sampleFraction = 0.45,
        int minSamplesSplit = 10,
        double maxSplitImbalance = 0.45,
        int residualFolds = 2,
        IFullModel<T, Matrix<T>, Vector<T>>? outcomeModel = null,
        IFullModel<T, Matrix<T>, Vector<T>>? treatmentModel = null)
        : base(seed)
    {
        if (numTrees < 1) throw new ArgumentOutOfRangeException(nameof(numTrees), numTrees, "A forest needs at least one tree.");
        if (maxDepth < 0) throw new ArgumentOutOfRangeException(nameof(maxDepth), maxDepth, "The depth cannot be negative.");
        if (minSamplesLeaf < 1) throw new ArgumentOutOfRangeException(nameof(minSamplesLeaf), minSamplesLeaf, "A leaf needs at least one row.");
        if (maxFeatures < 1) throw new ArgumentOutOfRangeException(nameof(maxFeatures), maxFeatures, "A split needs at least one feature.");
        if (!(honestFraction > 0 && honestFraction < 1))
            throw new ArgumentOutOfRangeException(nameof(honestFraction), honestFraction, "honestFraction must be between 0 and 1.");
        if (!(sampleFraction > 0 && sampleFraction <= 1))
            throw new ArgumentOutOfRangeException(nameof(sampleFraction), sampleFraction, "sampleFraction must be in (0, 1].");
        if (minSamplesSplit < 2) throw new ArgumentOutOfRangeException(nameof(minSamplesSplit), minSamplesSplit, "A node needs at least two rows to split.");
        if (!(maxSplitImbalance >= 0 && maxSplitImbalance <= 0.5))
            throw new ArgumentOutOfRangeException(nameof(maxSplitImbalance), maxSplitImbalance, "maxSplitImbalance must be from 0 to 0.5.");
        if (residualFolds < 2) throw new ArgumentOutOfRangeException(nameof(residualFolds), residualFolds, "At least two folds are needed.");

        _numTrees = numTrees;
        _maxDepth = maxDepth;
        _minSamplesLeaf = minSamplesLeaf;
        _maxFeatures = maxFeatures;
        _honest = honest;
        _honestFraction = honestFraction;
        _sampleFraction = sampleFraction;
        _minSamplesSplit = minSamplesSplit;
        _maxSplitImbalance = maxSplitImbalance;
        _residualFolds = residualFolds;
        _outcomeModel = outcomeModel;
        _treatmentModel = treatmentModel;
        _forestSeed = seed ?? RandomHelper.CreateSecureRandom().Next();
    }

    /// <summary>
    /// Fits the causal forest to the data.
    /// </summary>
    public void Fit(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        ValidateCausalData(x, treatment, outcome);
        var random = RandomHelper.CreateSeededRandom(_forestSeed);
        var folds = StratifiedFolds(treatment, _residualFolds, random);
        var samples = DrawSamples(x.Rows, random);
        FitForest(x, treatment, outcome, folds, samples, Enumerable.Range(0, _numTrees).Select(_ => random.Next()).ToArray());
    }

    /// <summary>
    /// Fits the causal model using the ICausalModel interface signature.
    /// </summary>
    /// <param name="features">The feature matrix (covariates).</param>
    /// <param name="treatment">Treatment indicators as generic type (0 or 1).</param>
    /// <param name="outcome">The outcome variable.</param>
    public override void Fit(Matrix<T> features, Vector<T> treatment, Vector<T> outcome)
        => Fit(features, Engine.TensorRound(treatment.AsTensor()).Cast<int>().ToVector(), outcome);

    /// <summary>Whether the trees come in groups that share half of the rows, which the intervals need.</summary>
    private bool HasGroups(int rows) => _numTrees % GroupSize == 0 && SampleSize(rows) <= rows / 2;

    private int SampleSize(int rows) => (int)Math.Floor(rows * _sampleFraction);

    /// <summary>
    /// The rows of each tree, first those that choose the splits, then those that estimate the effects; both are the same rows
    /// without honesty.
    /// </summary>
    internal (int[] Structure, int[] Estimation)[] DrawSamples(int rows, Random random)
    {
        int size = SampleSize(rows);
        int structure = _honest ? (int)(size * _honestFraction) : size;
        if (structure < _minSamplesLeaf || (_honest && size - structure < _minSamplesLeaf))
        {
            throw new ArgumentException(
                $"Each tree would see {size} of the {rows} rows, which does not fill one leaf of minSamplesLeaf rows. Use more rows, a larger sampleFraction or smaller leaves.");
        }

        bool groups = HasGroups(rows);
        var pool = Array.Empty<int>();
        var samples = new (int[], int[])[_numTrees];
        for (int tree = 0; tree < _numTrees; tree++)
        {
            if (!groups) pool = Draw(Enumerable.Range(0, rows).ToArray(), size);
            else if (tree % GroupSize == 0) pool = Draw(Enumerable.Range(0, rows).ToArray(), rows / 2);

            var chosen = groups ? Draw(pool, size) : pool;
            samples[tree] = _honest ? (chosen.Take(structure).ToArray(), chosen.Skip(structure).ToArray()) : (chosen, chosen);
        }

        return samples;

        // The first draws of a shuffle: a sample without replacement, in random order.
        int[] Draw(int[] from, int count)
        {
            var values = (int[])from.Clone();
            for (int i = 0; i < count; i++)
            {
                int j = i + random.Next(values.Length - i);
                (values[i], values[j]) = (values[j], values[i]);
            }

            return values.Take(count).ToArray();
        }
    }

    /// <summary>Fits with the given fold of each row and the given rows of each tree.</summary>
    internal void FitForest(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int[] folds,
        (int[] Structure, int[] Estimation)[] samples, int[] treeSeeds)
    {
        NumFeatures = x.Columns;
        var (propensity, expected) = CrossFittedPredictions(x, treatment, outcome, folds);
        var data = new TreeData(x, treatment, outcome.AsTensor().Cast<double>().ToArray(), propensity, expected);

        var trees = new CausalTree[samples.Length];
        System.Threading.Tasks.Parallel.For(0, samples.Length, tree =>
            trees[tree] = Grow(data, samples[tree].Structure, samples[tree].Estimation, new Random(treeSeeds[tree]), 0));
        _trees = trees.ToList();

        var models = FitModels(x, treatment, outcome);
        _propensityCoefficients = models.PropensityCoefficients;
        _outcomeCoefficients = models.OutcomeCoefficients;
        _fittedTreatmentModel = AsList(models.Treatment);
        _fittedOutcomeModel = AsList(models.Outcome);

        _trainingAverages = Averages(data, treatment, UnseenEffects(data, samples));
        _trainingRowsHash = Hash(x, treatment, outcome);
        IsFitted = true;

        static List<IFullModel<T, Matrix<T>, Vector<T>>> AsList(IFullModel<T, Matrix<T>, Vector<T>>? model)
            => model is null ? new() : new() { model };
    }

    #region Outcome and treatment models

    private readonly record struct Models(
        Vector<T> PropensityCoefficients,
        Vector<T> OutcomeCoefficients,
        IFullModel<T, Matrix<T>, Vector<T>>? Treatment,
        IFullModel<T, Matrix<T>, Vector<T>>? Outcome);

    private Models FitModels(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var treatmentModel = _treatmentModel is null ? null : TrainCopy(_treatmentModel, x, treatment.AsTensor().Cast<T>().ToVector());
        var outcomeModel = _outcomeModel is null ? null : TrainCopy(_outcomeModel, x, outcome);
        var propensity = treatmentModel is null ? FitLogisticRegression(x, treatment) : new Vector<T>(x.Columns + 1);
        var linear = new Vector<T>(x.Columns + 1);
        if (outcomeModel is null)
        {
            var (slopes, intercept) = FitRidgeRegression(x, outcome, 0);
            linear = Engine.TensorConcatenate(new[] { Tensor<T>.CreateDefault(new[] { 1 }, intercept), slopes.AsTensor() }, 0).ToVector();
        }

        return new Models(propensity, linear, treatmentModel, outcomeModel);
    }

    private Vector<T> Propensity(Models models, Matrix<T> x)
        => models.Treatment is null ? PredictPropensityWithCoefficients(x, models.PropensityCoefficients) : PredictProbability(models.Treatment, x);

    private Vector<T> ExpectedOutcome(Models models, Matrix<T> x)
        => models.Outcome?.Predict(x) ?? PredictLinear(x, models.OutcomeCoefficients.GetSubVector(1, x.Columns), models.OutcomeCoefficients[0]);

    /// <summary>The models fitted on all rows.</summary>
    private Models Fitted
    {
        get
        {
            EnsureFitted();
            if (_propensityCoefficients is null || _outcomeCoefficients is null)
                throw new InvalidOperationException("The outcome and treatment models are not fitted.");
            return new Models(_propensityCoefficients, _outcomeCoefficients,
                _fittedTreatmentModel.Count > 0 ? _fittedTreatmentModel[0] : null,
                _fittedOutcomeModel.Count > 0 ? _fittedOutcomeModel[0] : null);
        }
    }

    /// <summary>The probability of treatment and the expected outcome of each row, from models trained on the other folds.</summary>
    private (double[] Propensity, double[] Outcome) CrossFittedPredictions(
        Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int[] folds)
    {
        var propensity = new double[x.Rows];
        var expected = new double[x.Rows];
        foreach (int fold in folds.Distinct())
        {
            var training = RowsWhere(folds.Length, row => folds[row] != fold);
            var held = RowsWhere(folds.Length, row => folds[row] == fold);
            var models = FitModels(SelectRows(x, training),
                Engine.TensorIndexSelect(treatment.AsTensor(), training, 0).ToVector(), SelectElements(outcome, training));
            var covariates = SelectRows(x, held);
            var probabilities = Propensity(models, covariates);
            var outcomes = ExpectedOutcome(models, covariates);
            for (int k = 0; k < held.Length; k++)
            {
                propensity[held[k]] = NumOps.ToDouble(probabilities[k]);
                expected[held[k]] = NumOps.ToDouble(outcomes[k]);
            }
        }

        return (propensity, expected);
    }

    #endregion

    #region Trees

    /// <summary>
    /// The rows the trees are grown on: the covariates, and what is left of the treatment and of the outcome after their
    /// predictions from the covariates.
    /// </summary>
    private sealed class TreeData
    {
        public TreeData(Matrix<T> features, Vector<int> treatment, double[] outcome, double[] propensity, double[] expected)
        {
            Columns = features.Columns;
            Features = Tensor<T>.FromMatrix(features).Cast<double>().ToArray();
            Propensity = propensity;
            Treatment = new double[features.Rows];
            Outcome = new double[features.Rows];
            for (int row = 0; row < features.Rows; row++)
            {
                Treatment[row] = treatment[row] - propensity[row];
                Outcome[row] = outcome[row] - expected[row];
            }
        }

        public int Columns { get; }

        /// <summary>[n, p] covariates, row-major.</summary>
        public double[] Features { get; }

        /// <summary>[n] the predicted probability of treatment.</summary>
        public double[] Propensity { get; }

        /// <summary>[n] the treatment minus its prediction.</summary>
        public double[] Treatment { get; }

        /// <summary>[n] the outcome minus its prediction.</summary>
        public double[] Outcome { get; }

        public double Value(int row, int feature) => Features[(row * Columns) + feature];
    }

    /// <summary>Sums over rows for the regression of the outcome on the treatment with an intercept.</summary>
    private struct Moments
    {
        public double Count, Treatment, TreatmentSquare, Outcome, Product;

        public void Add(TreeData data, int row)
        {
            double t = data.Treatment[row], y = data.Outcome[row];
            Count++;
            Treatment += t;
            TreatmentSquare += t * t;
            Outcome += y;
            Product += t * y;
        }

        public readonly Moments Minus(Moments other) => new()
        {
            Count = Count - other.Count,
            Treatment = Treatment - other.Treatment,
            TreatmentSquare = TreatmentSquare - other.TreatmentSquare,
            Outcome = Outcome - other.Outcome,
            Product = Product - other.Product,
        };

        /// <summary>The sum of squares the regression explains, by which splits are compared.</summary>
        public readonly double Explained()
        {
            double determinant = (TreatmentSquare * Count) - (Treatment * Treatment);
            if (Math.Abs(determinant) < 1e-6) determinant = 1e-6;
            double effect = ((Count * Product) - (Treatment * Outcome)) / determinant;
            double intercept = ((TreatmentSquare * Outcome) - (Treatment * Product)) / determinant;
            return (effect * effect * TreatmentSquare) + (2 * effect * intercept * Treatment) + (intercept * intercept * Count);
        }
    }

    /// <summary>
    /// Grows a node and all below it. The structure rows choose the split, and both kinds of rows must leave enough on each side.
    /// </summary>
    private CausalTree Grow(TreeData data, int[] structure, int[] estimation, Random random, int depth)
    {
        var node = new CausalTree { IsLeaf = true, NumSamples = estimation.Length };
        foreach (int row in estimation)
        {
            double t = data.Treatment[row], y = data.Outcome[row], share = 1.0 / estimation.Length;
            node.MeanProduct += share * t * y;
            node.MeanOutcome += share * y;
            node.MeanTreatmentSquare += share * t * t;
            node.MeanTreatment += share * t;
        }

        int needed = Math.Max(_minSamplesSplit, 2 * _minSamplesLeaf);
        if (depth >= (_maxDepth ?? int.MaxValue) || structure.Length < needed || estimation.Length < needed) return node;

        var (feature, threshold) = FindSplit(data, structure, estimation, random);
        if (feature < 0) return node;

        var (structureLeft, structureRight) = Partition(structure);
        var (estimationLeft, estimationRight) = Partition(estimation);
        node.IsLeaf = false;
        node.FeatureIndex = feature;
        node.Threshold = threshold;
        node.Left = Grow(data, structureLeft, estimationLeft, random, depth + 1);
        node.Right = Grow(data, structureRight, estimationRight, random, depth + 1);
        return node;

        (int[] Left, int[] Right) Partition(int[] rows)
        {
            var left = Array.FindAll(rows, row => data.Value(row, feature) <= threshold);
            var right = Array.FindAll(rows, row => !(data.Value(row, feature) <= threshold));
            return (left, right);
        }
    }

    /// <summary>
    /// The split whose two sides explain the most of the outcome with an effect of their own, or feature -1 when none is allowed.
    /// </summary>
    private (int Feature, double Threshold) FindSplit(TreeData data, int[] structure, int[] estimation, Random random)
    {
        int size = structure.Length, estimationSize = estimation.Length;
        double least = 0.5 - _maxSplitImbalance;
        var total = default(Moments);
        foreach (int row in structure) total.Add(data, row);

        // All features are tried in order; a limit takes a random part of those that differ between the rows.
        var features = Enumerable.Range(0, data.Columns).ToArray();
        int limit = Math.Min(_maxFeatures ?? data.Columns, data.Columns);
        if (limit < data.Columns)
        {
            for (int i = 0; i < features.Length - 1; i++)
            {
                int j = i + random.Next(features.Length - i);
                (features[i], features[j]) = (features[j], features[i]);
            }
        }

        int bestFeature = -1, visited = 0, differing = 0;
        double bestThreshold = 0, best = double.NegativeInfinity;
        var values = new double[size];
        var order = new int[size];
        var estimationValues = new double[estimationSize];
        foreach (int feature in features)
        {
            if (visited >= limit && differing > 0) break;
            visited++;
            for (int k = 0; k < size; k++)
            {
                order[k] = structure[k];
                values[k] = data.Value(structure[k], feature);
            }

            Array.Sort(values, order);
            if (values[size - 1] <= values[0] + SameValue) continue;
            differing++;
            for (int k = 0; k < estimationSize; k++) estimationValues[k] = data.Value(estimation[k], feature);
            Array.Sort(estimationValues);

            var left = default(Moments);
            int added = 0, estimationLeft = 0;
            int position = Math.Max(0, (int)Math.Floor(least * size) - 1);
            while (position < size && estimationLeft < estimationSize)
            {
                // Rows with the same value stay together.
                while (position + 1 < size && values[position + 1] <= values[position] + SameValue) position++;
                position++;
                if (position >= size) break;

                double threshold = (values[position] / 2) + (values[position - 1] / 2);
                if (threshold == values[position]) threshold = values[position - 1];
                while (estimationLeft < estimationSize && estimationValues[estimationLeft] <= threshold) estimationLeft++;
                if (estimationLeft >= estimationSize) break;

                if (size - position < least * size || estimationSize - estimationLeft < least * estimationSize
                    || size - position < _minSamplesLeaf || estimationSize - estimationLeft < _minSamplesLeaf) break;
                if (estimationLeft < least * estimationSize || position < _minSamplesLeaf || estimationLeft < _minSamplesLeaf) continue;

                for (; added < position; added++) left.Add(data, order[added]);
                double explained = left.Explained() + total.Minus(left).Explained();
                if (explained > best)
                {
                    best = explained;
                    bestFeature = feature;
                    bestThreshold = threshold;
                }
            }
        }

        return (bestFeature, bestThreshold);
    }

    /// <summary>The leaf of a row of a row-major array.</summary>
    private static CausalTree Leaf(CausalTree tree, double[] values, int offset)
    {
        var node = tree;
        while (!node.IsLeaf && node.Left is not null && node.Right is not null)
            node = values[offset + node.FeatureIndex] <= node.Threshold ? node.Left : node.Right;
        return node;
    }

    /// <summary>
    /// The regression of the outcome on the treatment with an intercept, from means that are averaged over leaves: every leaf
    /// weighs its rows alike.
    /// </summary>
    private struct LocalRegression
    {
        private double _product, _outcome, _square, _treatment;
        private int _leaves;

        public void Add(CausalTree leaf)
        {
            _product += leaf.MeanProduct;
            _outcome += leaf.MeanOutcome;
            _square += leaf.MeanTreatmentSquare;
            _treatment += leaf.MeanTreatment;
            _leaves++;
        }

        public readonly int Leaves => _leaves;

        /// <summary>
        /// The effect, the intercept, and the row of the inverse with which an error of the equations becomes an error of the effect.
        /// </summary>
        public readonly (double Effect, double Intercept, double FromProduct, double FromOutcome) Solve()
        {
            double product = _product / _leaves, outcome = _outcome / _leaves, square = _square / _leaves, treatment = _treatment / _leaves;
            double determinant = square - (treatment * treatment);

            // Without any variation of the treatment there is no effect to estimate; the smallest solution has none.
            if (!(determinant > 1e-15 * (square + 1)))
            {
                double norm = (treatment * treatment) + 1;
                double fromOutcome = treatment / norm;
                return (fromOutcome * outcome, outcome / norm, 0, fromOutcome);
            }

            return ((product - (treatment * outcome)) / determinant, ((square * outcome) - (treatment * product)) / determinant,
                1 / determinant, -treatment / determinant);
        }
    }

    private double[] CheckedValues(Matrix<T> x)
    {
        EnsureFitted();
        if (_trees is null || _trees.Count == 0) throw new InvalidOperationException("Causal forest has no trees.");
        if (x.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"The forest was fitted on {NumFeatures} feature(s) but the input has {x.Columns} column(s).", nameof(x));
        }

        return Tensor<T>.FromMatrix(x).Cast<double>().ToArray();
    }

    /// <summary>The effect for each row.</summary>
    private double[] Effects(Matrix<T> x)
    {
        var values = CheckedValues(x);
        var trees = _trees ?? new List<CausalTree>();
        var effects = new double[x.Rows];
        System.Threading.Tasks.Parallel.For(0, effects.Length, row =>
        {
            var local = default(LocalRegression);
            foreach (var tree in trees) local.Add(Leaf(tree, values, row * NumFeatures));
            effects[row] = local.Solve().Effect;
        });
        return effects;
    }

    /// <summary>The effect for each training row from the trees that did not see it; NaN when every tree did.</summary>
    private double[] UnseenEffects(TreeData data, (int[] Structure, int[] Estimation)[] samples)
    {
        var trees = _trees ?? new List<CausalTree>();
        int rows = data.Outcome.Length;
        var seen = new bool[samples.Length][];
        for (int tree = 0; tree < samples.Length; tree++)
        {
            seen[tree] = new bool[rows];
            foreach (int row in samples[tree].Structure) seen[tree][row] = true;
            foreach (int row in samples[tree].Estimation) seen[tree][row] = true;
        }

        var effects = new double[rows];
        System.Threading.Tasks.Parallel.For(0, rows, row =>
        {
            var local = default(LocalRegression);
            for (int tree = 0; tree < trees.Count; tree++)
                if (!seen[tree][row]) local.Add(Leaf(trees[tree], data.Features, row * data.Columns));
            effects[row] = local.Leaves > 0 ? local.Solve().Effect : double.NaN;
        });
        return effects;
    }

    #endregion

    #region Average effects

    /// <summary>
    /// The average effect and its standard error, and both over the treated rows. Each row's effect is corrected by its own
    /// prediction error, weighted by how unusual its treatment is, which keeps the average right when the forest smooths.
    /// </summary>
    private static double[] Averages(TreeData data, Vector<int> treatment, double[] effects)
    {
        var terms = new double[effects.Length];
        for (int row = 0; row < terms.Length; row++)
        {
            double variance = Math.Max(data.Propensity[row] * (1 - data.Propensity[row]), 0.01);
            double residual = data.Outcome[row] - (effects[row] * data.Treatment[row]);
            terms[row] = effects[row] + (residual * data.Treatment[row] / variance);
        }

        var all = MeanAndError(terms.Where(term => !double.IsNaN(term)).ToArray());
        var treated = MeanAndError(terms.Where((term, row) => treatment[row] == 1 && !double.IsNaN(term)).ToArray());
        return new[] { all.Mean, all.Error, treated.Mean, treated.Error };

        static (double Mean, double Error) MeanAndError(double[] values)
        {
            if (values.Length == 0) return (double.NaN, double.NaN);
            double mean = values.Average();
            return (mean, Math.Sqrt(values.Sum(value => (value - mean) * (value - mean)) / values.Length / values.Length));
        }
    }

    private (T Estimate, T Error) AverageEffect(Matrix<T> x, Vector<int> treatment, Vector<T> outcome, int first)
    {
        if (!IsFitted) Fit(x, treatment, outcome);
        ValidateCausalData(x, treatment, outcome);
        x = ExtractCovariates(x);

        var averages = _trainingAverages;
        if (averages.Length != 4 || Hash(x, treatment, outcome) != _trainingRowsHash)
        {
            // Other rows than those of the fit: no tree saw them.
            var folds = StratifiedFolds(treatment, _residualFolds, RandomHelper.CreateSeededRandom(_forestSeed));
            var (propensity, expected) = CrossFittedPredictions(x, treatment, outcome, folds);
            averages = Averages(new TreeData(x, treatment, outcome.AsTensor().Cast<double>().ToArray(), propensity, expected), treatment, Effects(x));
        }

        if (double.IsNaN(averages[first]))
        {
            throw new InvalidOperationException(
                "Every tree saw every row, so no tree can judge a row it has not seen. Use more trees or a smaller sampleFraction.");
        }

        return (NumOps.FromDouble(averages[first]), NumOps.FromDouble(averages[first + 1]));
    }

    private static string Hash(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
    {
        var values = Tensor<T>.FromMatrix(x).Cast<double>().ToArray()
            .Concat(treatment.ToArray().Select(t => (double)t))
            .Concat(outcome.AsTensor().Cast<double>().ToArray()).ToArray();
        var bytes = new byte[values.Length * sizeof(double)];
        Buffer.BlockCopy(values, 0, bytes, 0, bytes.Length);
        using var sha = System.Security.Cryptography.SHA256.Create();
        return Convert.ToBase64String(sha.ComputeHash(bytes)) + ":" + x.Columns;
    }

    /// <summary>
    /// Estimates the Average Treatment Effect (ATE).
    /// </summary>
    /// <remarks>
    /// On the rows of the fit, each row's effect comes from the trees that did not see it. The estimate and its standard error are
    /// EconML's <c>ate_</c> and <c>ate_stderr_</c>.
    /// </remarks>
    public override (T estimate, T standardError) EstimateATE(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
        => AverageEffect(x, treatment, outcome, 0);

    /// <summary>
    /// Estimates the Average Treatment Effect on the Treated (ATT), like <see cref="EstimateATE"/> over the treated rows.
    /// </summary>
    public override (T estimate, T standardError) EstimateATT(Matrix<T> x, Vector<int> treatment, Vector<T> outcome)
        => AverageEffect(x, treatment, outcome, 2);

    #endregion

    #region ICausalModel Implementation

    /// <summary>
    /// Estimates treatment effects for individuals using the causal forest.
    /// </summary>
    public override Vector<T> EstimateTreatmentEffect(Matrix<T> features) => PredictTreatmentEffect(features);

    /// <summary>
    /// Predicts outcomes under treatment: the expected outcome plus the effect times the probability of not being treated.
    /// </summary>
    public override Vector<T> PredictTreated(Matrix<T> features) => PredictOutcome(features, 1);

    /// <summary>
    /// Predicts outcomes under control: the expected outcome minus the effect times the probability of being treated.
    /// </summary>
    public override Vector<T> PredictControl(Matrix<T> features) => PredictOutcome(features, 0);

    private Vector<T> PredictOutcome(Matrix<T> features, int treatment)
    {
        var models = Fitted;
        var effects = Effects(features);
        var expected = ExpectedOutcome(models, features);
        var propensity = Propensity(models, features);
        var outcomes = new T[effects.Length];
        for (int row = 0; row < outcomes.Length; row++)
        {
            outcomes[row] = NumOps.FromDouble(
                NumOps.ToDouble(expected[row]) + ((treatment - NumOps.ToDouble(propensity[row])) * effects[row]));
        }

        return new Vector<T>(outcomes);
    }

    /// <summary>
    /// Estimates CATE for each individual.
    /// </summary>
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
    /// Predicts treatment effects for new individuals, from the training rows that share leaves with each of them.
    /// </summary>
    public override Vector<T> PredictTreatmentEffect(Matrix<T> x)
        => new(Array.ConvertAll(Effects(x), NumOps.FromDouble));

    /// <summary>
    /// The interval that holds the effect of each person with the given probability.
    /// </summary>
    /// <param name="x">The covariates, one row per person.</param>
    /// <param name="confidenceLevel">The probability, between 0 and 1. Default is 0.95.</param>
    /// <returns>The lower and the upper end for each row.</returns>
    /// <remarks>
    /// <para>
    /// The error comes from how much groups of trees disagree that were grown on different halves of the rows (Athey, Tibshirani and
    /// Wager 2019), as in EconML. It needs a number of trees that is a multiple of 4 and a sampleFraction of at most 0.5. The
    /// intervals cover the smoothed effect the forest estimates; near sharp changes of the effect they can miss the true one.
    /// </para>
    /// <para>
    /// <b>For Beginners:</b> A wide interval says that the data has few people like this one. An interval that contains zero says
    /// that the data does not show whether the treatment helps this person.
    /// </para>
    /// </remarks>
    public (Vector<T> lower, Vector<T> upper) PredictTreatmentEffectInterval(Matrix<T> x, double confidenceLevel = 0.95)
    {
        if (!(confidenceLevel > 0 && confidenceLevel < 1))
            throw new ArgumentOutOfRangeException(nameof(confidenceLevel), confidenceLevel, "The confidence level must be between 0 and 1.");
        if (_numTrees % GroupSize != 0 || _sampleFraction > 0.5)
        {
            throw new InvalidOperationException(
                $"Intervals need a number of trees that is a multiple of {GroupSize} and a sampleFraction of at most 0.5; this forest has "
                + $"{_numTrees} trees and a sampleFraction of {_sampleFraction}.");
        }

        var values = CheckedValues(x);
        var trees = _trees ?? new List<CausalTree>();
        double reach = StatisticsHelper<double>.CalculateInverseNormalCDF((1 + confidenceLevel) / 2);
        var lower = new T[x.Rows];
        var upper = new T[x.Rows];
        System.Threading.Tasks.Parallel.For(0, x.Rows, row =>
        {
            var leaves = trees.Select(tree => Leaf(tree, values, row * NumFeatures)).ToArray();
            var local = default(LocalRegression);
            foreach (var leaf in leaves) local.Add(leaf);
            double effect = local.Solve().Effect;
            double error = Math.Sqrt(Math.Max(Variance(leaves, local), 1e-32));
            lower[row] = NumOps.FromDouble(effect - (reach * error));
            upper[row] = NumOps.FromDouble(effect + (reach * error));
        });
        return (new Vector<T>(lower), new Vector<T>(upper));
    }

    /// <summary>
    /// The variance of an effect: how much the groups of trees differ, minus the part that only comes from having few trees in a
    /// group. That difference can fall below zero, so its expected value given that a variance is positive is used.
    /// </summary>
    private static double Variance(CausalTree[] leaves, LocalRegression local)
    {
        var (effect, intercept, fromProduct, fromOutcome) = local.Solve();
        int groups = leaves.Length / GroupSize;
        double mean = 0, betweenSquare = 0, square = 0;
        for (int group = 0; group < groups; group++)
        {
            double groupMean = 0;
            for (int k = 0; k < GroupSize; k++)
            {
                // What the solution leaves of this leaf's two equations, in units of the effect.
                var leaf = leaves[(group * GroupSize) + k];
                double error = (fromProduct * (leaf.MeanProduct - (leaf.MeanTreatmentSquare * effect) - (leaf.MeanTreatment * intercept)))
                    + (fromOutcome * (leaf.MeanOutcome - (leaf.MeanTreatment * effect) - intercept));
                groupMean += error / GroupSize;
                square += error * error / leaves.Length;
            }

            mean += groupMean / groups;
            betweenSquare += groupMean * groupMean / groups;
        }

        double between = betweenSquare - (mean * mean);
        double correction = (square - betweenSquare) / (GroupSize - 1);
        double estimate = between - correction;
        double spread = Math.Max(between, correction) * Math.Sqrt(2.0 / groups);
        double ratio = estimate / Math.Max(spread, 1e-10);
        double density = Math.Exp(-ratio * ratio / 2) / Math.Sqrt(2 * Math.PI);
        return estimate + (spread * density / StatisticsHelper<double>.CalculateNormalCDF(0, 1, ratio));
    }

    /// <summary>
    /// Estimates propensity scores.
    /// </summary>
    protected override Vector<T> EstimatePropensityScoresCore(Matrix<T> x) => Propensity(Fitted, x);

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
    protected override Dictionary<string, object> GetAdditionalModelData()
    {
        var data = base.GetAdditionalModelData();
        data["NumTrees"] = _numTrees;
        // Nullable values are written as an empty string when unset, as the meta-learners write their seed.
        data["MaxDepth"] = _maxDepth.HasValue ? _maxDepth.Value : (object)string.Empty;
        data["MinSamplesLeaf"] = _minSamplesLeaf;
        data["MaxFeatures"] = _maxFeatures.HasValue ? _maxFeatures.Value : (object)string.Empty;
        data["Honest"] = _honest;
        data["HonestFraction"] = _honestFraction;
        data["SampleFraction"] = _sampleFraction;
        data["MinSamplesSplit"] = _minSamplesSplit;
        data["MaxSplitImbalance"] = _maxSplitImbalance;
        data["ResidualFolds"] = _residualFolds;
        data["ForestSeed"] = _forestSeed;
        data["RandomSeed"] = RandomSeed.HasValue ? RandomSeed.Value : (object)string.Empty;
        return data;
    }

    /// <inheritdoc />
    /// <remarks>A payload without a setting keeps this instance's value for it.</remarks>
    protected override void LoadAdditionalModelData(Newtonsoft.Json.Linq.JObject modelDataObj)
    {
        base.LoadAdditionalModelData(modelDataObj);
        if (modelDataObj["NumTrees"] is { } numTrees) _numTrees = numTrees.ToObject<int>();
        if (modelDataObj["MaxDepth"] is { } maxDepth) _maxDepth = OptionalInteger(maxDepth);
        if (modelDataObj["MinSamplesLeaf"] is { } minSamplesLeaf) _minSamplesLeaf = minSamplesLeaf.ToObject<int>();
        if (modelDataObj["MaxFeatures"] is { } maxFeatures) _maxFeatures = OptionalInteger(maxFeatures);
        if (modelDataObj["Honest"] is { } honest) _honest = honest.ToObject<bool>();
        if (modelDataObj["HonestFraction"] is { } honestFraction) _honestFraction = honestFraction.ToObject<double>();
        if (modelDataObj["SampleFraction"] is { } sampleFraction) _sampleFraction = sampleFraction.ToObject<double>();
        if (modelDataObj["MinSamplesSplit"] is { } minSamplesSplit) _minSamplesSplit = minSamplesSplit.ToObject<int>();
        if (modelDataObj["MaxSplitImbalance"] is { } imbalance) _maxSplitImbalance = imbalance.ToObject<double>();
        if (modelDataObj["ResidualFolds"] is { } folds) _residualFolds = folds.ToObject<int>();
        if (modelDataObj["ForestSeed"] is { } forestSeed) _forestSeed = forestSeed.ToObject<int>();
        if (modelDataObj["RandomSeed"] is { } seed) RestoreRandomSeed(OptionalInteger(seed));

        static int? OptionalInteger(Newtonsoft.Json.Linq.JToken token)
            => token.Type == Newtonsoft.Json.Linq.JTokenType.Integer ? token.ToObject<int>() : null;
    }

    #region IFullModel Implementation

    /// <summary>
    /// A copy of this forest with other coefficients of its outcome and treatment models.
    /// </summary>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = (CausalForest<T>)DeepCopy();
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
        if (_trees is null)
        {
            return base.GetFeatureImportance();
        }

        var splits = new int[NumFeatures];
        var nodes = new Stack<CausalTree>(_trees);
        while (nodes.Count > 0)
        {
            var node = nodes.Pop();
            if (node.IsLeaf || node.Left is null || node.Right is null) continue;
            splits[node.FeatureIndex]++;
            nodes.Push(node.Left);
            nodes.Push(node.Right);
        }

        double total = Math.Max(1, splits.Sum());
        var importance = new Dictionary<string, T>();
        for (int i = 0; i < NumFeatures; i++)
        {
            string name = FeatureNames is not null && i < FeatureNames.Length ? FeatureNames[i] : $"Feature_{i}";
            importance[name] = NumOps.FromDouble(splits[i] / total);
        }

        return importance;
    }

    #endregion

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    public int NumTrees => _trees?.Count ?? 0;

    /// <summary>
    /// A node of a causal tree, with the means over its estimation rows of the products and squares from which effects are solved.
    /// </summary>
    private class CausalTree
    {
        public bool IsLeaf { get; set; }
        public int FeatureIndex { get; set; }
        public double Threshold { get; set; }
        public int NumSamples { get; set; }

        /// <summary>The mean of treatment times outcome.</summary>
        public double MeanProduct { get; set; }
        public double MeanOutcome { get; set; }
        public double MeanTreatmentSquare { get; set; }
        public double MeanTreatment { get; set; }
        public CausalTree? Left { get; set; }
        public CausalTree? Right { get; set; }
    }
}
