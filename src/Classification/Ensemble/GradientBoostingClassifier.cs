using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Regression;
using AiDotNet.Models.Options;
using AiDotNet.Regularization;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.Ensemble;



/// <summary>
/// Gradient Boosting classifier that builds trees sequentially to correct errors.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// Gradient Boosting builds an additive model in a forward stage-wise fashion.
/// At each stage, a regression tree is fit on the negative gradient of the loss function.
/// For classification, this uses log loss (deviance) or exponential loss.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// Gradient Boosting is one of the most powerful machine learning algorithms:
///
/// How it works:
/// 1. Start with an initial prediction
/// 2. Calculate how wrong we are
/// 3. Train a tree to predict our mistakes
/// 4. Add a fraction of this tree's predictions
/// 5. Repeat, each time correcting remaining errors
///
/// Key insight: Each tree fixes what previous trees got wrong!
///
/// Tips for best results:
/// - Use lower learning_rate with more n_estimators
/// - Keep max_depth small (3-5) unlike Random Forest
/// - Consider subsample less than 1.0 for regularization
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create gradient boosting classifier
/// var options = new GradientBoostingClassifierOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train by sequentially fitting trees to negative gradients of loss
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GradientBoostingClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict class for new sample
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Classifier)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.BinaryClassification)]
[ModelTask(ModelTask.MultiClassClassification)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Greedy Function Approximation: A Gradient Boosting Machine",
    "https://doi.org/10.1214/aos/1013203451",
    Year = 2001,
    Authors = "Jerome H. Friedman")]
public partial class GradientBoostingClassifier<T> : EnsembleClassifierBase<T>, ITreeBasedClassifier<T>
{
    /// <summary>
    /// Gets the Gradient Boosting specific options.
    /// </summary>
    protected new GradientBoostingClassifierOptions<T> Options => (GradientBoostingClassifierOptions<T>)base.Options;

    /// <summary>
    /// Initial raw score of each output: the log-odds of the positive class for two classes,
    /// or the log prior of every class for more than two.
    /// </summary>
    private Vector<T>? _initialScores;

    /// <summary>
    /// Regression trees, one per output per boosting stage, stage-major: tree <c>m * outputs + k</c>
    /// is stage m's tree for output k. Each leaf holds the Newton step for the rows that reached it.
    /// </summary>
    private readonly List<DecisionTreeRegression<T>> _trees = new();

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random? _random;

    /// <inheritdoc/>
    public int MaxDepth => Options.MaxDepth;

    /// <inheritdoc/>
    public int LeafCount => _trees.Sum(tree => tree.CountTreeNodes().Leaves);

    /// <inheritdoc/>
    public int NodeCount => _trees.Sum(tree => tree.CountTreeNodes().Nodes);

    /// <summary>
    /// The number of boosting stages in the fitted model.
    /// </summary>
    public override int NEstimators => _trees.Count / OutputCount;

    /// <summary>
    /// Raw-score columns the model keeps: one log-odds column for two classes, one score per class otherwise.
    /// </summary>
    private int OutputCount => NumClasses > 2 ? NumClasses : 1;

    /// <summary>
    /// Initializes a new instance of the GradientBoostingClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for Gradient Boosting.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public GradientBoostingClassifier(GradientBoostingClassifierOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new GradientBoostingClassifierOptions<T>(), regularization, new CrossEntropyWithLogitsLoss<T>())
    {
    }

    /// <summary>
    /// Trains the Gradient Boosting classifier on the provided data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Follows Friedman (2001) and scikit-learn's <c>GradientBoostingClassifier</c> with log loss. Two classes
    /// boost a single log-odds score. More than two classes boost one score per class under the softmax
    /// (multinomial deviance), fitting K regression trees per stage, one to each class's residual
    /// <c>y_k - p_k</c>.
    /// </para>
    /// <para>
    /// Each tree's structure is fitted to the residuals by squared error, then every leaf's value is replaced by
    /// a single Newton step for the rows that reached it: <c>sum(r) / sum(|r| (1 - |r|))</c>, scaled by
    /// <c>(K - 1) / K</c> for K classes.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        _random = Options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(Options.Seed.Value)
            : RandomHelper.CreateSeededRandom(42);

        Estimators.Clear();
        _trees.Clear();

        int n = x.Rows;
        int outputs = OutputCount;
        bool multiclass = outputs > 1;

        // One-hot targets: column k is 1 where the label is class k. Two classes keep only the positive
        // (last) class, the column whose log-odds the single score models.
        var targets = new double[outputs][];
        var classOf = GetClassIndicesFromLabels(y);
        for (int k = 0; k < outputs; k++)
        {
            int classIndex = multiclass ? k : NumClasses - 1;
            targets[k] = new double[n];
            for (int i = 0; i < n; i++)
            {
                targets[k][i] = classOf[i] == classIndex ? 1.0 : 0.0;
            }
        }

        var initial = new double[outputs];
        for (int k = 0; k < outputs; k++)
        {
            double prior = Math.Max(1e-10, Math.Min(1 - 1e-10, targets[k].Average()));
            initial[k] = multiclass ? Math.Log(prior) : Math.Log(prior / (1 - prior));
        }

        _initialScores = FromDoubles(initial);

        var scores = new double[outputs][];
        for (int k = 0; k < outputs; k++)
        {
            scores[k] = Enumerable.Repeat(initial[k], n).ToArray();
        }

        double lr = Options.LearningRate;
        double leafScale = multiclass ? (outputs - 1.0) / outputs : 1.0;
        var residual = new double[n];
        var probabilities = new double[outputs][];
        var columns = DecisionTreeRegression<T>.ToColumns(x);

        for (int m = 0; m < Options.NEstimators; m++)
        {
            Probabilities(scores, probabilities);
            int[] sampleIndices = SampleRows(n);
            for (int k = 0; k < outputs; k++)
            {
                for (int i = 0; i < n; i++)
                {
                    residual[i] = targets[k][i] - probabilities[k][i];
                }

                var tree = new DecisionTreeRegression<T>(new DecisionTreeOptions
                {
                    MaxDepth = Options.MaxDepth,
                    MinSamplesSplit = Options.MinSamplesSplit,
                    MinSamplesLeaf = Options.MinSamplesLeaf,
                    MaxFeatures = Options.MaxFeatures,
                    SplitCriterion = SplitCriterion.VarianceReduction,
                    Seed = _random.Next()
                });
                tree.MinImpurityDecrease = Options.MinImpurityDecrease;
                tree.TrainOnColumns(columns, residual, sampleIndices);
                SetNewtonLeafValues(tree, x, sampleIndices, residual, leafScale);
                _trees.Add(tree);

                AddScaled(scores[k], ToDoubles(tree.Predict(x)), lr);
            }
        }

        AggregateTreeFeatureImportances();
    }

    /// <summary>
    /// Replaces each leaf's value with the Newton step sum(r) / sum(|r| (1 - |r|)) over the sampled rows in it.
    /// </summary>
    private void SetNewtonLeafValues(DecisionTreeRegression<T> tree, Matrix<T> x, int[] sampleIndices,
        double[] residual, double scale)
    {
        var leaves = tree.ApplyLeaves(x);
        var sums = new Dictionary<DecisionTreeNode<T>, (double Numerator, double Denominator)>();
        foreach (int row in sampleIndices)
        {
            var leaf = leaves[row];
            if (leaf is null)
            {
                continue;
            }

            double r = residual[row];
            double absR = Math.Abs(r);
            sums.TryGetValue(leaf, out var sum);
            sums[leaf] = (sum.Numerator + r, sum.Denominator + absR * (1 - absR));
        }

        var leafNodes = sums.Keys.ToArray();
        var values = new double[leafNodes.Length];
        for (int l = 0; l < leafNodes.Length; l++)
        {
            // Same guard as scikit-learn: a leaf whose rows are all predicted with certainty takes no step
            var sum = sums[leafNodes[l]];
            values[l] = sum.Denominator < 1e-150 ? 0.0 : scale * sum.Numerator / sum.Denominator;
        }

        var converted = FromDoubles(values).ToArray();
        for (int l = 0; l < leafNodes.Length; l++)
        {
            leafNodes[l].Prediction = converted[l];
        }
    }

    /// <summary>
    /// target[i] += scale * values[i].
    /// </summary>
    private static void AddScaled(double[] target, double[] values, double scale)
    {
        for (int i = 0; i < target.Length; i++)
        {
            target[i] += scale * values[i];
        }
    }

    private static double[] ToDoubles(Vector<T> values) => values.AsTensor().Cast<double>().ToArray();

    private static Vector<T> FromDoubles(double[] values)
        => new Tensor<double>(new[] { values.Length }, new Vector<double>(values)).Cast<T>().ToVector();

    /// <summary>
    /// Row indices for one stage: every row, or a draw without replacement when Subsample is below 1.
    /// </summary>
    private int[] SampleRows(int n)
    {
        if (Options.Subsample >= 1.0 || _random is null)
        {
            return Enumerable.Range(0, n).ToArray();
        }

        int sampleSize = Math.Max(1, (int)(n * Options.Subsample));
        var order = Enumerable.Range(0, n).ToArray();
        for (int i = 0; i < sampleSize; i++)
        {
            int j = i + _random.Next(n - i);
            (order[i], order[j]) = (order[j], order[i]);
        }

        var sample = order.Take(sampleSize).ToArray();
        Array.Sort(sample);
        return sample;
    }

    /// <summary>
    /// Probabilities from raw scores: the sigmoid for one log-odds column, the softmax across columns otherwise.
    /// </summary>
    private static void Probabilities(double[][] scores, double[][] probabilities)
    {
        int outputs = scores.Length;
        int n = scores[0].Length;
        for (int k = 0; k < outputs; k++)
        {
            if (probabilities[k] is null || probabilities[k].Length != n)
            {
                probabilities[k] = new double[n];
            }
        }

        for (int i = 0; i < n; i++)
        {
            if (outputs == 1)
            {
                probabilities[0][i] = 1.0 / (1.0 + Math.Exp(-scores[0][i]));
                continue;
            }

            double max = double.NegativeInfinity;
            for (int k = 0; k < outputs; k++) max = Math.Max(max, scores[k][i]);
            double total = 0;
            for (int k = 0; k < outputs; k++)
            {
                probabilities[k][i] = Math.Exp(scores[k][i] - max);
                total += probabilities[k][i];
            }

            for (int k = 0; k < outputs; k++) probabilities[k][i] /= total;
        }
    }

    /// <summary>
    /// Raw scores of every row: the initial score plus the learning rate times every stage's tree output.
    /// </summary>
    private double[][] RawScores(Matrix<T> input)
    {
        if (_initialScores is null || _trees.Count == 0)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        var initial = ToDoubles(_initialScores);
        int outputs = initial.Length;
        int n = input.Rows;
        double lr = Options.LearningRate;
        var scores = new double[outputs][];
        for (int k = 0; k < outputs; k++)
        {
            scores[k] = Enumerable.Repeat(initial[k], n).ToArray();
        }

        for (int t = 0; t < _trees.Count; t++)
        {
            AddScaled(scores[t % outputs], ToDoubles(_trees[t].Predict(input)), lr);
        }

        return scores;
    }

    /// <summary>
    /// Averages the trees' feature importances.
    /// </summary>
    private void AggregateTreeFeatureImportances()
    {
        var importances = new double[NumFeatures];
        int treeCount = 0;
        foreach (var tree in _trees)
        {
            if (tree.FeatureImportances is null)
            {
                continue;
            }

            var treeImportances = ToDoubles(tree.FeatureImportances);
            Array.Resize(ref treeImportances, NumFeatures);
            AddScaled(importances, treeImportances, 1.0);
            treeCount++;
        }

        FeatureImportances = FromDoubles(importances.Select(v => treeCount > 0 ? v / treeCount : 0.0).ToArray());
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (_trees.Count == 0 || ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        return input.Rows == 0 ? new Vector<T>(0) : base.Predict(input);
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_trees.Count == 0)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        int n = input.Rows;
        if (n == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        var scores = RawScores(input);
        var probabilities = new double[scores.Length][];
        Probabilities(scores, probabilities);

        var flat = new double[n * NumClasses];
        for (int i = 0; i < n; i++)
        {
            if (scores.Length == 1)
            {
                // Column 0 = negative class, last column = positive class
                flat[i * NumClasses + NumClasses - 1] = probabilities[0][i];
                if (NumClasses > 1)
                {
                    flat[i * NumClasses] = 1.0 - probabilities[0][i];
                }

                continue;
            }

            for (int k = 0; k < NumClasses; k++)
            {
                flat[i * NumClasses + k] = probabilities[k][i];
            }
        }

        return new Tensor<double>(new[] { n, NumClasses }, new Vector<double>(flat)).Cast<T>().ToMatrix();
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["NEstimators"] = Options.NEstimators;
        metadata.AdditionalInfo["LearningRate"] = Options.LearningRate;
        metadata.AdditionalInfo["MaxDepth"] = Options.MaxDepth;
        metadata.AdditionalInfo["Subsample"] = Options.Subsample;
        metadata.AdditionalInfo["Loss"] = Options.Loss.ToString();
        metadata.AdditionalInfo["TotalNodes"] = NodeCount;
        metadata.AdditionalInfo["TotalLeaves"] = LeafCount;
        return metadata;
    }
}
