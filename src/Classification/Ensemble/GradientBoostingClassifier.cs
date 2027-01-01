using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Classification.Trees;
using AiDotNet.Regression;
using AiDotNet.Models.Options;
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
/// For classification, this uses log loss (deviance), for any number of classes, or exponential loss, for two.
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
    /// The initial raw score of each output: one log-odds for two classes, one log-prior per class for more.
    /// </summary>
    private double[] _initialScores = Array.Empty<double>();

    /// <summary>
    /// The fitted stages. Each stage holds one regression tree per output: a single tree for two classes, one per
    /// class for more (Friedman 2001, Algorithm 6).
    /// </summary>
    private readonly List<DecisionTreeRegression<T>[]> _stages = new();

    /// <summary>
    /// Only for a two-class model saved by 0.236.1 or earlier: what every tree of <c>Estimators</c>, a classifier of the
    /// residuals' signs, adds to the score where it answers 0 and where it answers 1. Empty otherwise.
    /// </summary>
    private List<T[]> _leafResidualMeans = new();

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random? _random;

    /// <inheritdoc/>
    public int MaxDepth => Options.MaxDepth;

    /// <inheritdoc/>
    public int LeafCount => _stages.Sum(stage => stage.Sum(tree => tree.CountLeaves()));

    /// <inheritdoc/>
    public int NodeCount => _stages.Sum(stage => stage.Sum(tree => tree.CountNodes()));

    /// <summary>
    /// Gets the number of boosting stages fitted. Each stage holds one tree for two classes and one tree per class
    /// for more.
    /// </summary>
    public override int NEstimators => _stages.Count + _leafResidualMeans.Count;

    /// <summary>
    /// Initializes a new instance of the GradientBoostingClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for Gradient Boosting.</param>
    public GradientBoostingClassifier(GradientBoostingClassifierOptions<T>? options = null)
        : base(options ?? new GradientBoostingClassifierOptions<T>(), new CrossEntropyWithLogitsLoss<T>())
    {
    }

    /// <summary>
    /// Trains the Gradient Boosting classifier on the provided data.
    /// </summary>
    /// <param name="x">The feature matrix, one row per sample.</param>
    /// <param name="y">The class label of each sample.</param>
    /// <remarks>
    /// <para>
    /// This is Friedman's gradient tree boosting (2001), the algorithm scikit-learn's
    /// <c>GradientBoostingClassifier</c> implements:
    /// </para>
    /// <list type="number">
    /// <item><description>Start every sample at the prior: the log-odds of the positive class for two classes, the
    /// log of each class's share for more.</description></item>
    /// <item><description>At each stage compute the negative gradient of the loss, which for the deviance is
    /// <c>y - p</c> per class.</description></item>
    /// <item><description>Fit a regression tree to it, one tree per class when there are more than two
    /// classes.</description></item>
    /// <item><description>Replace each leaf's value with the one-step Newton estimate for its region:
    /// <c>sum(r) / sum(p(1-p))</c> for two classes, <c>(K-1)/K * sum(r) / sum(|r|(1-|r|))</c> for K
    /// classes.</description></item>
    /// <item><description>Add the tree's output, times the learning rate, to every sample's score.</description></item>
    /// </list>
    /// <para><b>For Beginners:</b> Each round looks at where the current model is most wrong and grows a small tree
    /// that corrects it. With three or more classes it grows one small tree per class each round, so every class is
    /// learned, not only one of them.</para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        if (x.Rows == 0)
        {
            // Refused before any fitted state changes: with no rows there is no class to learn.
            throw new ArgumentException("Training data must contain at least one sample.", nameof(x));
        }

        var classLabels = ExtractClassLabels(y);
        if (Options.Loss == GradientBoostingLoss.Exponential && classLabels.Length > 2)
        {
            throw new InvalidOperationException(
                $"The exponential loss is defined for two classes; the training labels hold {classLabels.Length}. " +
                "Use GradientBoostingLoss.Deviance for multi-class problems.");
        }

        NumFeatures = x.Columns;
        ClassLabels = classLabels;
        NumClasses = classLabels.Length;
        TaskType = InferTaskType(y);

        _random = Options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(Options.Seed.Value)
            : RandomHelper.CreateSeededRandom(42);

        Estimators.Clear();
        _stages.Clear();
        _leafResidualMeans = new List<T[]>();

        int n = x.Rows;
        int numClasses = NumClasses;
        int outputs = numClasses > 2 ? numClasses : 1;
        _initialScores = new double[outputs];
        var importances = new double[x.Columns];
        if (n == 0 || numClasses < 2)
        {
            // Nothing to separate: a single class is predicted with certainty.
            FeatureImportances = ToVector(importances);
            return;
        }

        // indicator[c][i] is 1 when sample i belongs to class c.
        var engine = Engine;
        var labels = y.AsTensor();
        var labelValues = classLabels.ToArray();
        var indicator = new double[numClasses][];
        for (int c = 0; c < numClasses; c++)
        {
            indicator[c] = DecisionTreeRegression<T>.ToDoubles(engine.TensorEquals(labels, labelValues[c]).ToVector());
        }

        bool exponential = Options.Loss == GradientBoostingLoss.Exponential;
        InitializeScores(indicator, n, exponential);

        // score[k][i] is the raw score of output k for sample i.
        var score = new double[outputs][];
        for (int k = 0; k < outputs; k++)
        {
            score[k] = new double[n];
            score[k].AsSpan().Fill(_initialScores[k]);
        }

        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var allRows = new int[n];
        for (int i = 0; i < n; i++) allRows[i] = i;
        int sampleSize = Options.Subsample < 1.0 ? Math.Max(1, (int)(n * Options.Subsample)) : n;
        int[]? samplePool = sampleSize < n ? new int[n] : null;
        int[]? sampleBuffer = sampleSize < n ? new int[sampleSize] : null;
        double[]? multiclassProb = outputs > 1 ? new double[numClasses] : null;

        double learningRate = Options.LearningRate;
        var gradient = new double[outputs][];
        var hessian = new double[outputs][];
        for (int k = 0; k < outputs; k++)
        {
            gradient[k] = new double[n];
            hessian[k] = new double[n];
        }

        // The leaf estimate of the K-class deviance carries Friedman's (K-1)/K factor; two classes use plain Newton.
        double leafScale = outputs > 1 ? (numClasses - 1.0) / numClasses : 1.0;

        for (int m = 0; m < Options.NEstimators; m++)
        {
            BuildCancellation.ThrowIfRequested();
            // Every output's gradient is taken from the scores as they stood at the start of the stage.
            if (outputs == 1)
            {
                BinaryGradient(indicator[1], score[0], gradient[0], hessian[0], exponential);
            }
            else if (multiclassProb is not null)
            {
                MulticlassGradient(indicator, score, gradient, hessian, multiclassProb);
            }

            // One row sample per stage, drawn without replacement and shared by the stage's trees.
            int[] rows = sampleSize < n && samplePool is not null && sampleBuffer is not null
                ? SampleRows(allRows, sampleSize, samplePool, sampleBuffer)
                : allRows;

            var stage = new DecisionTreeRegression<T>[outputs];
            for (int k = 0; k < outputs; k++)
            {
                var tree = new DecisionTreeRegression<T>(new DecisionTreeOptions
                {
                    MaxDepth = Options.MaxDepth,
                    MinSamplesSplit = Options.MinSamplesSplit,
                    MinSamplesLeaf = Options.MinSamplesLeaf,
                    MaxFeatures = Options.MaxFeatures,
                    MinImpurityDecrease = Options.MinImpurityDecrease,
                    Seed = _random.Next()
                });
                tree.TrainOnColumns(columns, gradient[k], rows);
                AccumulateImportances(tree.ImpurityDecreases(importances.Length), importances);
                tree.RefitLeaves(columns, rows, gradient[k], hessian[k], leafScale);
                stage[k] = tree;
            }

            // Scores move only after every tree of the stage is fitted, for all rows, sampled or not.
            if (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            {
                for (int k = 0; k < outputs; k++)
                {
                    stage[k].AddPredictionsFromColumns(columns, learningRate, score[k]);
                }
            }
            else
            {
                for (int k = 0; k < outputs; k++)
                {
                    var preds = DecisionTreeRegression<T>.ToDoubles(stage[k].Predict(x));
                    for (int i = 0; i < n; i++)
                    {
                        score[k][i] += learningRate * preds[i];
                    }
                }
            }

            _stages.Add(stage);
        }

        double total = 0.0;
        foreach (double importance in importances) total += importance;
        if (total > 0.0)
        {
            for (int f = 0; f < importances.Length; f++) importances[f] /= total;
        }

        FeatureImportances = ToVector(importances);
    }

    /// <summary>The prior every sample starts from, in the raw-score space of the loss.</summary>
    private void InitializeScores(double[][] indicator, int n, bool exponential)
    {
        const double floor = 1e-10;
        if (_initialScores.Length == 1)
        {
            // Two classes: the positive class is the larger label.
            double p = Math.Min(1.0 - floor, Math.Max(floor, Sum(indicator[1]) / n));
            double logOdds = Math.Log(p / (1.0 - p));
            _initialScores[0] = exponential ? 0.5 * logOdds : logOdds;
            return;
        }

        for (int c = 0; c < _initialScores.Length; c++)
        {
            _initialScores[c] = Math.Log(Math.Max(floor, Sum(indicator[c]) / n));
        }
    }

    private static double Sum(double[] values)
    {
        double sum = 0.0;
        foreach (double value in values) sum += value;
        return sum;
    }

    /// <summary>
    /// The negative gradient of the two-class loss and the per-sample denominator of its Newton leaf estimate.
    /// </summary>
    private static void BinaryGradient(double[] positive, double[] score, double[] gradient, double[] hessian, bool exponential)
    {
        for (int i = 0; i < score.Length; i++)
        {
            if (exponential)
            {
                // L = exp(-y' F) with y' in {-1, +1}: negative gradient y' exp(-y' F), leaf sum(y' w) / sum(w).
                double signed = 2.0 * positive[i] - 1.0;
                double weight = Math.Exp(-signed * score[i]);
                gradient[i] = signed * weight;
                hessian[i] = weight;
            }
            else
            {
                // Deviance: negative gradient y - p, second derivative p (1 - p).
                double p = 1.0 / (1.0 + Math.Exp(-score[i]));
                gradient[i] = positive[i] - p;
                hessian[i] = p * (1.0 - p);
            }
        }
    }

    /// <summary>
    /// The negative gradient of the K-class deviance, <c>y_k - p_k</c>, and the denominator term
    /// <c>|r|(1 - |r|)</c> of Friedman's leaf estimate (2001, eq. 32).
    /// </summary>
    private static void MulticlassGradient(double[][] indicator, double[][] score, double[][] gradient, double[][] hessian, double[] probability)
    {
        int numClasses = score.Length;
        int n = score[0].Length;
        for (int i = 0; i < n; i++)
        {
            Softmax(score, i, probability);
            for (int k = 0; k < numClasses; k++)
            {
                double residual = indicator[k][i] - probability[k];
                double magnitude = Math.Abs(residual);
                gradient[k][i] = residual;
                hessian[k][i] = magnitude * (1.0 - magnitude);
            }
        }
    }

    /// <summary>Softmax of row <paramref name="row"/> of the per-class scores, shifted by the row maximum for stability.</summary>
    private static void Softmax(double[][] score, int row, double[] probability)
    {
        double max = double.NegativeInfinity;
        for (int k = 0; k < score.Length; k++) max = Math.Max(max, score[k][row]);
        double sum = 0.0;
        for (int k = 0; k < score.Length; k++)
        {
            probability[k] = Math.Exp(score[k][row] - max);
            sum += probability[k];
        }

        for (int k = 0; k < score.Length; k++) probability[k] /= sum;
    }

    private static void AddScaled(double[] source, double scale, double[] destination)
    {
        for (int i = 0; i < destination.Length; i++) destination[i] += scale * source[i];
    }

    private static void AccumulateImportances(double[] treeImportances, double[] importances)
    {
        for (int f = 0; f < importances.Length; f++) importances[f] += treeImportances[f];
    }

    /// <summary>A sample of <paramref name="size"/> distinct rows (a partial Fisher-Yates shuffle into reusable buffers).</summary>
    private int[] SampleRows(int[] allRows, int size, int[] pool, int[] sample)
    {
        if (_random is null)
        {
            throw new InvalidOperationException("Random number generator not initialized.");
        }

        Array.Copy(allRows, pool, allRows.Length);
        for (int i = 0; i < size; i++)
        {
            int j = i + _random.Next(pool.Length - i);
            (pool[i], pool[j]) = (pool[j], pool[i]);
        }

        Array.Copy(pool, sample, size);
        return sample;
    }

    private Vector<T> ToVector(double[] values)
    {
        return values.Length == 0 ? new Vector<T>(0) : new Vector<double>(values).AsTensor().Cast<T>().ToVector();
    }

    /// <summary>The raw score of every output for every row of <paramref name="input"/>.</summary>
    [AiDotNet.Attributes.ScalarKernel("Each row walks flat tree arrays; double uses zero-copy span, other T falls back to scalar conversion.")]
    private double[][] RawScores(Matrix<T> input)
    {
        int n = input.Rows;
        double learningRate = Options.LearningRate;
        var score = new double[_initialScores.Length][];
        for (int k = 0; k < score.Length; k++)
        {
            score[k] = new double[n];
            score[k].AsSpan().Fill(_initialScores[k]);
        }

        int cols = input.Columns;
        if (NumFeatures > 0 && cols != NumFeatures)
        {
            throw new ArgumentException(
                $"Input feature count ({cols}) does not match expected NumFeatures ({NumFeatures}).",
                nameof(input));
        }

        bool canUseFlat = typeof(T) == typeof(double) || typeof(T) == typeof(float);
#if NET7_0_OR_GREATER
        bool isDouble = typeof(T) == typeof(double);
#else
        bool isDouble = false;
#endif
        double[]? convertedRows = null;
        if (canUseFlat && !isDouble && _stages.Count > 0)
        {
            convertedRows = new double[n * cols];
            for (int i = 0; i < n; i++)
            {
                var src = input.GetRowReadOnlySpan(i);
                int offset = i * cols;
                for (int c = 0; c < cols; c++)
                {
                    convertedRows[offset + c] = NumOps.ToDouble(src[c]);
                }
            }
        }

        for (int s = 0; s < _stages.Count; s++)
        {
            var stage = _stages[s];
            for (int k = 0; k < stage.Length; k++)
            {
                var flat = canUseFlat ? stage[k].Flatten() : null;
                if (flat is not null)
                {
                    var dest = score[k];
                    for (int i = 0; i < n; i++)
                    {
                        ReadOnlySpan<double> rowSpan;
#if NET7_0_OR_GREATER
                        if (isDouble)
                        {
                            var src = input.GetRowReadOnlySpan(i);
                            rowSpan = System.Runtime.InteropServices.MemoryMarshal.CreateReadOnlySpan(
                                ref System.Runtime.CompilerServices.Unsafe.As<T, double>(
                                    ref System.Runtime.InteropServices.MemoryMarshal.GetReference(src)), src.Length);
                        }
                        else
#endif
                        {
                            rowSpan = convertedRows.AsSpan(i * cols, cols);
                        }

                        dest[i] += learningRate * flat.PredictRow(rowSpan);
                    }
                }
                else
                {
                    AddScaled(DecisionTreeRegression<T>.ToDoubles(stage[k].Predict(input)), learningRate, score[k]);
                }
            }
        }

        for (int m = 0; m < _leafResidualMeans.Count; m++)
        {
            double[] leaf = DecisionTreeRegression<T>.ToDoubles(new Vector<T>(_leafResidualMeans[m]));
            double[] sign = DecisionTreeRegression<T>.ToDoubles(Estimators[m].Predict(input));
            for (int i = 0; i < n; i++) score[0][i] += learningRate * (sign[i] == 1.0 ? leaf[1] : leaf[0]);
        }

        return score;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        const string startEntry = "GradientBoostingClassifier._initPrediction";
        const string leavesEntry = "GradientBoostingClassifier._leafResidualMeans";
        double? start = null;
        state.DeclareScalar(startEntry, () => NumOps.Zero, value => start = NumOps.ToDouble(value));
        state.ReadOnlyFromLegacyPayloads(startEntry);
        state.ResetWhenAbsent(startEntry, () => start = null);
        state.ResetWhenAbsent(leavesEntry, () => _leafResidualMeans = new List<T[]>());
        state.DeclareLayoutVersion("GradientBoostingClassifier.$stages", 1, saved =>
        {
            if (saved >= 1 || start is not { } logOdds) return;
            if (NumClasses > 2)
            {
                throw SavedModelFormat.EarlierVersion(GetType(),
                    $"It was trained on {NumClasses} classes, but that version only learned the last one against the rest.");
            }

            _stages.Clear();
            _initialScores = new[] { logOdds };
        });
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        int n = input.Rows;
        if (n == 0)
        {
            return new Vector<T>(0);
        }

        // Those versions gave a tie to the larger label.
        if (_leafResidualMeans.Count > 0) return PredictBinaryLabels(PredictProbabilities(input));

        int numClasses = Math.Max(1, NumClasses);
        var result = new T[n];
        if (numClasses == 1)
        {
            T label0 = ClassLabels[0];
            for (int i = 0; i < n; i++) result[i] = label0;
            return new Vector<T>(result);
        }

        double[][] score = RawScores(input);
        if (score.Length == 1)
        {
            T label0 = ClassLabels[0];
            T label1 = ClassLabels[1];
            double[] s0 = score[0];
            for (int i = 0; i < n; i++)
            {
                // p = 1/(1 + exp(-slope * s)) > 0.5 iff s > 0 (since slope > 0); tie goes to index 0 (ArgMaxRows).
                result[i] = s0[i] > 0.0 ? label1 : label0;
            }
        }
        else
        {
            int outputs = score.Length;
            var labels = ClassLabels.ToArray();
            for (int i = 0; i < n; i++)
            {
                int best = 0;
                double bestScore = score[0][i];
                for (int k = 1; k < outputs; k++)
                {
                    double s = score[k][i];
                    if (s > bestScore)
                    {
                        bestScore = s;
                        best = k;
                    }
                }
                result[i] = labels[best];
            }
        }

        return new Vector<T>(result);
    }

    /// <inheritdoc/>
    [AiDotNet.Attributes.ScalarKernel("Direct sigmoid/softmax into output matrix from double raw scores.")]
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        int n = input.Rows;
        if (n == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        int numClasses = Math.Max(1, NumClasses);
        var result = new Matrix<T>(n, numClasses);

        if (numClasses == 1)
        {
            // A single class (or no data) was seen in training: it is predicted with certainty.
            T one = NumOps.One;
            for (int i = 0; i < n; i++) result[i, 0] = one;
            return result;
        }

        double[][] score = RawScores(input);
        if (score.Length == 1)
        {
            // Column 0 is the smaller label, column 1 the larger. The exponential loss models half the log-odds.
            // Models saved by 0.236.1 and earlier were fitted with the deviance whatever the setting.
            double slope = Options.Loss == GradientBoostingLoss.Exponential && _leafResidualMeans.Count == 0 ? 2.0 : 1.0;
            double[] s0 = score[0];
            for (int i = 0; i < n; i++)
            {
                double p = 1.0 / (1.0 + Math.Exp(-slope * s0[i]));
                result[i, 0] = NumOps.FromDouble(1.0 - p);
                result[i, 1] = NumOps.FromDouble(p);
            }
        }
        else
        {
            var row = new double[score.Length];
            for (int i = 0; i < n; i++)
            {
                Softmax(score, i, row);
                for (int k = 0; k < row.Length; k++)
                {
                    result[i, k] = NumOps.FromDouble(row[k]);
                }
            }
        }

        return result;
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
