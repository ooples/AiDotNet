using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Classification.Trees;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.Ensemble;

/// <summary>
/// AdaBoost (Adaptive Boosting) classifier that combines weak learners.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// AdaBoost iteratively trains weak classifiers on re-weighted versions of the data,
/// where incorrectly classified samples receive higher weights in subsequent iterations.
/// The final prediction is a weighted vote of all weak learners.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// AdaBoost works like a learning system that focuses on its mistakes:
///
/// 1. Train a simple classifier on the data
/// 2. See which samples were misclassified
/// 3. Give those samples higher importance
/// 4. Train another classifier with the new importance weights
/// 5. Repeat many times
/// 6. Combine all classifiers with voting
///
/// This creates a powerful classifier from many weak ones.
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create AdaBoost classifier that combines weak learners
/// var options = new AdaBoostClassifierOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train by iteratively re-weighting misclassified samples
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new AdaBoostClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using weighted vote of all weak learners
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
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
[ResearchPaper("A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting", "https://doi.org/10.1006/jcss.1997.1504", Year = 1997, Authors = "Yoav Freund, Robert E. Schapire")]
public partial class AdaBoostClassifier<T> : EnsembleClassifierBase<T>
{
    /// <summary>
    /// Gets the AdaBoost specific options.
    /// </summary>
    protected new AdaBoostClassifierOptions<T> Options => (AdaBoostClassifierOptions<T>)base.Options;

    /// <summary>
    /// Weights for each estimator (based on their accuracy).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _estimatorWeights;

    /// <summary>
    /// True for a model saved by 0.236.1 or earlier: whatever its algorithm setting, every stump casts one weighted vote,
    /// and the probabilities are the shares of the votes.
    /// </summary>
    private bool _countsVotes;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random? _random;

    /// <summary>
    /// Initializes a new instance of the AdaBoostClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for AdaBoost.</param>
    public AdaBoostClassifier(AdaBoostClassifierOptions<T>? options = null)
        // PR #1404 review: AdaBoostClassifier outputs probabilities via
        // PredictProbabilities() (weighted normalized votes). Pass the
        // probability-input cross-entropy so any future code path that
        // evaluates DefaultLossFunction against the classifier's outputs
        // gets the right gradient. AdaBoost's own training doesn't consume
        // this loss but design-time consistency matters.
        : base(options ?? new AdaBoostClassifierOptions<T>(), new CrossEntropyLoss<T>())
    {
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains the AdaBoost classifier on the provided data.
    /// </summary>
    public override void Train(Matrix<T> x, Vector<T> y) => Train(x, y, treeDepth: 1);

    /// <summary>Boosts trees of the given depth, scikit-learn's estimator=DecisionTreeClassifier(max_depth).</summary>
    internal void Train(Matrix<T> x, Vector<T> y, int treeDepth)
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
        _estimatorWeights = null;
        _countsVotes = false;
        int n = x.Rows, classes = NumClasses;
        bool real = Options.Algorithm == AdaBoostAlgorithm.SAMME_R;
        var classIndex = ClassIndexOf(y);
        var estimatorWeights = new List<double>(Options.NEstimators);

        // Boosting by reweighting (Zhu, Zou, Rosset and Hastie 2009, as scikit-learn): every stump sees every row,
        // each counted with its weight, starting uniform.
        var sampleWeights = Enumerable.Repeat(1.0 / n, n).ToArray();
        for (int m = 0; m < Options.NEstimators; m++)
        {
            BuildCancellation.ThrowIfRequested();
            // Keep tiny positive weights representable (scikit-learn clips them at machine epsilon).
            for (int i = 0; i < n; i++)
                if (sampleWeights[i] > 0 && sampleWeights[i] < DoubleEpsilon) sampleWeights[i] = DoubleEpsilon;

            var stump = new DecisionTreeClassifier<T>(new DecisionTreeClassifierOptions<T>
            {
                MaxDepth = treeDepth,
                Seed = _random.Next()
            });
            stump.TrainWeightedStump(x, ClassLabels, classIndex, sampleWeights, treeDepth);

            var probabilities = ToDoubles(stump.PredictProbabilities(x));
            double weightSum = 0.0, wrongWeight = 0.0;
            var incorrect = new bool[n];
            for (int i = 0; i < n; i++)
            {
                incorrect[i] = ArgMax(probabilities, i, classes) != classIndex[i];
                weightSum += sampleWeights[i];
                if (incorrect[i]) wrongWeight += sampleWeights[i];
            }

            double error = wrongWeight / weightSum;
            if (error <= 0)
            {
                // A perfect stump ends boosting with weight 1.
                Estimators.Add(stump);
                estimatorWeights.Add(1.0);
                break;
            }

            bool last = m == Options.NEstimators - 1;
            double estimatorWeight;
            if (real)
            {
                // SAMME.R: w_i *= exp(-lr (K - 1) / K * y_i . log p(x_i)), y coded 1 for the class, -1/(K - 1) else.
                estimatorWeight = 1.0;
                if (!last)
                {
                    for (int i = 0; i < n; i++)
                    {
                        double dot = 0.0;
                        for (int c = 0; c < classes; c++)
                        {
                            double coding = c == classIndex[i] ? 1.0 : -1.0 / (classes - 1);
                            dot += coding * Math.Log(Math.Max(probabilities[i, c], DoubleEpsilon));
                        }

                        double exponent = -Options.LearningRate * (classes - 1.0) / classes * dot;
                        if (sampleWeights[i] > 0 || exponent < 0) sampleWeights[i] *= Math.Exp(exponent);
                    }
                }
            }
            else
            {
                // SAMME stops when the stump is no better than guessing among K classes.
                if (error >= 1.0 - 1.0 / classes)
                {
                    if (Estimators.Count == 0)
                    {
                        throw new InvalidOperationException(
                            "The first AdaBoost stump is no better than random guessing; the ensemble cannot be fit.");
                    }

                    break;
                }

                // alpha = lr (ln((1 - err) / err) + ln(K - 1)); misclassified rows gain a factor exp(alpha).
                estimatorWeight = Options.LearningRate * (Math.Log((1.0 - error) / error) + Math.Log(classes - 1.0));
                if (!last)
                {
                    double factor = Math.Exp(estimatorWeight);
                    for (int i = 0; i < n; i++)
                        if (incorrect[i] && sampleWeights[i] > 0) sampleWeights[i] *= factor;
                }
            }

            Estimators.Add(stump);
            estimatorWeights.Add(estimatorWeight);

            double total = sampleWeights.Sum();
            if (double.IsNaN(total) || double.IsInfinity(total) || total <= 0) break;
            if (!last)
                for (int i = 0; i < n; i++) sampleWeights[i] /= total;
        }

        _estimatorWeights = new Tensor<double>(estimatorWeights.ToArray(), [estimatorWeights.Count]).Cast<T>().ToVector();

        AggregateFeatureImportances();
    }

    private const double DoubleEpsilon = 2.220446049250313e-16;

    /// <summary>The index into <see cref="ClassifierBase{T}.ClassLabels"/> of each label.</summary>
    [AiDotNet.Attributes.ScalarKernel("One dictionary lookup per training label, once per fit.")]
    private int[] ClassIndexOf(Vector<T> y)
    {
        var labels = ClassLabels ?? throw new InvalidOperationException("Class labels are not set.");
        var index = new Dictionary<double, int>();
        for (int c = 0; c < labels.Length; c++) index[NumOps.ToDouble(labels[c])] = c;
        var result = new int[y.Length];
        for (int i = 0; i < y.Length; i++) result[i] = index[NumOps.ToDouble(y[i])];
        return result;
    }

    [AiDotNet.Attributes.ScalarKernel("Copies a probability matrix out once per stump for the double-precision boosting arithmetic.")]
    private double[,] ToDoubles(Matrix<T> matrix)
    {
        var result = new double[matrix.Rows, matrix.Columns];
        for (int i = 0; i < matrix.Rows; i++)
            for (int c = 0; c < matrix.Columns; c++)
                result[i, c] = NumOps.ToDouble(matrix[i, c]);
        return result;
    }

    /// <summary>The first column holding the row's largest value, as numpy's argmax.</summary>
    private static int ArgMax(double[,] values, int row, int columns)
    {
        int best = 0;
        for (int c = 1; c < columns; c++)
            if (values[row, c] > values[row, best]) best = c;
        return best;
    }

    /// <inheritdoc/>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (Estimators.Count == 0 || _estimatorWeights is null || ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        // Class with the maximum weighted vote
        return ClassIndicesToLabels(ArgMaxRows(ComputeDecision(input).ToMatrix()));
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (Estimators.Count == 0 || _estimatorWeights is null || ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        // softmax(decision / (K - 1)), scikit-learn's AdaBoost probabilities (with K = 2 the same as its binary form).
        var decision = ComputeDecision(input);
        if (_countsVotes) return decision.ToMatrix();
        if (NumClasses == 1)
        {
            var ones = new Tensor<T>(new[] { input.Rows, 1 });
            Engine.TensorFill(ones, NumOps.One);
            return ones.ToMatrix();
        }

        return Engine.Softmax(Engine.TensorDivideScalar(decision, NumOps.FromDouble(NumClasses - 1.0)), 1).ToMatrix();
    }

    /// <summary>
    /// The SAMME decision: per class, the weighted share of stumps voting for it, minus 1 / (K - 1) of the weighted
    /// share voting against it, over the total weight. SAMME.R: the mean over stumps of
    /// (K - 1) (log p_c - mean_k log p_k), probabilities clipped at machine epsilon.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Per-stump vote accumulation in double over a handful of classes.")]
    private Tensor<T> ComputeDecision(Matrix<T> input)
    {
        if (_countsVotes) return VoteShares(input);
        var weights = _estimatorWeights ?? throw new InvalidOperationException("Model has not been trained.");
        int n = input.Rows, classes = NumClasses, count = Estimators.Count;
        bool real = Options.Algorithm == AdaBoostAlgorithm.SAMME_R;
        var decision = new double[n, classes];
        double totalWeight = 0.0;
        for (int m = 0; m < count; m++)
        {
            double w = NumOps.ToDouble(weights[m]);
            totalWeight += w;
            var probabilities = ToDoubles(((DecisionTreeClassifier<T>)Estimators[m]).PredictProbabilities(input));
            for (int i = 0; i < n; i++)
            {
                if (real)
                {
                    double meanLog = 0.0;
                    for (int c = 0; c < classes; c++) meanLog += Math.Log(Math.Max(probabilities[i, c], DoubleEpsilon));
                    meanLog /= classes;
                    for (int c = 0; c < classes; c++)
                        decision[i, c] += (classes - 1) * (Math.Log(Math.Max(probabilities[i, c], DoubleEpsilon)) - meanLog);
                }
                else
                {
                    int vote = ArgMax(probabilities, i, classes);
                    for (int c = 0; c < classes; c++)
                        decision[i, c] += c == vote ? w : -w / Math.Max(1, classes - 1);
                }
            }
        }

        double scale = real ? count : totalWeight;
        var result = new T[n * classes];
        for (int i = 0; i < n; i++)
            for (int c = 0; c < classes; c++)
                result[i * classes + c] = NumOps.FromDouble(scale > 0 ? decision[i, c] / scale : 0.0);
        return new Tensor<T>(result, new[] { n, classes });
    }

    // Each class's share of the stumps' weighted votes; equal shares when no stump carries weight.
    private Tensor<T> VoteShares(Matrix<T> input)
    {
        var weights = (_estimatorWeights ?? throw new InvalidOperationException("Model has not been trained."))
            .GetSubVector(0, Estimators.Count);
        T total = Engine.TensorSum(Engine.TensorAbs(weights.AsTensor()));
        var votes = new Tensor<T>(new[] { input.Rows, NumClasses });
        if (!NumOps.GreaterThan(total, NumOps.Zero))
        {
            Engine.TensorFill(votes, NumOps.Divide(NumOps.One, NumOps.FromDouble(NumClasses)));
            return votes;
        }

        T[] estimatorWeights = weights.ToArray();
        for (int m = 0; m < Estimators.Count; m++)
        {
            votes = Engine.TensorAdd(votes,
                Engine.TensorMultiplyScalar(ClassMembership(Estimators[m].Predict(input)), estimatorWeights[m]));
        }

        return Engine.TensorClampMin(Engine.TensorDivideScalar(votes, total), NumOps.Zero);
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("AdaBoostClassifier.$votes", 1, saved =>
        {
            // 0.236.1 used votes for either setting. Weights that are all exactly 1 are SAMME.R's, from a later version.
            if (saved < 1)
                _countsVotes = Options.Algorithm != AdaBoostAlgorithm.SAMME_R || _estimatorWeights is not { Length: > 0 } weights
                    || ConversionsHelper.ToDoubles<T>(weights.AsSpan()).Any(weight => weight != 1.0);
        });
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["NEstimators"] = Options.NEstimators;
        metadata.AdditionalInfo["LearningRate"] = Options.LearningRate;
        metadata.AdditionalInfo["Algorithm"] = Options.Algorithm.ToString();
        metadata.AdditionalInfo["ActualEstimators"] = Estimators.Count;
        return metadata;
    }
}
