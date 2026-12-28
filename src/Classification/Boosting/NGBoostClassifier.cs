using AiDotNet.Attributes;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Trees;
using AiDotNet.Distributions;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;
using AiDotNet.Scoring;

namespace AiDotNet.Classification.Boosting;

/// <summary>
/// NGBoost (Natural Gradient Boosting) classifier for probabilistic classification.
/// </summary>
/// <remarks>
/// <para>
/// NGBoost is an algorithm for probabilistic prediction that uses natural gradients
/// to efficiently and directly optimize a proper scoring rule. For classification,
/// it predicts class probabilities that are well-calibrated.
/// </para>
/// <para>
/// <b>For Beginners:</b> Traditional classifiers give you a class prediction like
/// "this email is spam" with maybe a confidence score. But NGBoost gives you
/// properly calibrated probabilities - if it says "70% spam", then about 70% of
/// similar predictions will actually be spam.
///
/// Key benefits:
/// - Well-calibrated probability estimates
/// - Quantifies prediction uncertainty
/// - Uses natural gradients for stable, efficient learning
/// - Works well for both binary and multi-class problems
/// </para>
/// <para>
/// Reference: Duan, T., et al. "NGBoost: Natural Gradient Boosting for Probabilistic
/// Prediction" (2019). https://arxiv.org/abs/1910.03225
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create NGBoost classifier for well-calibrated probabilistic predictions
/// var options = new NGBoostClassifierOptions&lt;double&gt;();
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
/// // Train using natural gradient boosting for calibrated probabilities
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new NGBoostClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict with calibrated probability estimates
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 1.1; newSample[0, 1] = 1.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("NGBoost: Natural Gradient Boosting for Probabilistic Prediction", "https://arxiv.org/abs/1910.03225", Year = 2020, Authors = "Tony Duan, Avati Anand, Daisy Yi Ding, Khanh K. Thai, Sanjay Basu, Andrew Y. Ng, Alejandro Schuler")]
public partial class NGBoostClassifier<T> : EnsembleClassifierBase<T>
{
    /// <summary>
    /// Trees per boosting iteration: one per distribution parameter, the logits of classes 1..K-1 (class 0's logit
    /// is fixed at 0, as in ngboost's k_categorical).
    /// </summary>
    private readonly List<DecisionTreeRegression<T>[]> _trees;

    /// <summary>
    /// The line-search scaling of every iteration.
    /// </summary>
    private readonly List<double> _scalings;

    /// <summary>
    /// Initial logit of every class, fitted to the marginal: log p_k - log p_0 (so class 0's is 0).
    /// </summary>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _initialLogOdds;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly NGBoostClassifierOptions<T> _options;

    /// <summary>
    /// Number of classes.
    /// </summary>
    private int _numClasses;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random _random;

    // ngboost's tol: the line search stops halving once the mean step norm falls below it.
    private const double LineSearchTolerance = 1e-4;

    /// <summary>
    /// Gets the number of trees in the ensemble.
    /// </summary>
    public int NumberOfTrees => _trees.Count * Math.Max(0, _numClasses - 1);

    /// <summary>
    /// Initializes a new instance of NGBoostClassifier.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    public NGBoostClassifier(NGBoostClassifierOptions<T>? options = null)
        : base(options ??= new NGBoostClassifierOptions<T>(), new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options;
        _trees = [];
        _scalings = [];
        _initialLogOdds = new Vector<T>(0);
        _numClasses = 0;
        _random = RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Trains the NGBoost classifier.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This follows ngboost's NGBClassifier with the k_categorical distribution and the log score. The
    /// distribution has K - 1 parameters, the logits of classes 1..K-1 with class 0's fixed at 0, started at the
    /// marginal fit log p_k - log p_0. Every iteration draws a minibatch of floor(SubsampleRatio * n) rows without
    /// replacement and takes the natural gradient there: the log score's gradient (p_k - y_k) premultiplied by the
    /// inverse Fisher information diag(p) - p p^T of the categorical, which works out to y_0/p_0 - y_k/p_k. One
    /// regression tree per parameter is fitted to it on the minibatch; a line search picks the scaling (doubling
    /// from 1 while the minibatch score does not rise, then halving until it falls or the step norm drops below
    /// 1e-4); and every row's parameters move by learning rate * scaling * tree output.
    /// </para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        int n = x.Rows;
        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        _numClasses = ClassLabels.Length;
        NumClasses = _numClasses;
        TaskType = InferTaskType(y);

        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        var yIndices = GetClassIndexTensor(y).ToArray();
        int unknownAt = Array.IndexOf(yIndices, -1);
        if (unknownAt >= 0)
            throw new InvalidOperationException(
                $"Label value at index {unknownAt} does not match any known class label. " +
                "Ensure all training labels are present in ClassLabels.");

        int classes = _numClasses;
        int parameters = classes - 1;

        // The marginal fit: log p_k - log p_0 for every class (0 for class 0).
        var counts = new double[classes];
        foreach (int label in yIndices) counts[label]++;
        var initial = new double[classes];
        for (int c = 1; c < classes; c++)
        {
            initial[c] = Math.Log(Math.Max(counts[c], 1e-10) / n) - Math.Log(Math.Max(counts[0], 1e-10) / n);
        }

        _initialLogOdds = ToVector(initial);
        _trees.Clear();
        _scalings.Clear();
        Estimators.Clear();

        // logits[i * classes + c]: the current logit of class c for row i.
        var logits = new double[n * classes];
        for (int i = 0; i < n; i++) Array.Copy(initial, 0, logits, i * classes, classes);

        double bestScore = double.MaxValue;
        int roundsWithoutImprovement = 0;
        double learningRate = _options.LearningRate;
        BuildCancellation.ThrowIfRequested();
        for (int iter = 0; iter < _options.NumberOfIterations && parameters > 0; iter++)
        {
            BuildCancellation.ThrowIfRequested();
            int[] batch = SampleRows(n);
            int m = batch.Length;
            var batchLabels = new int[m];
            var start = new double[m * classes];
            for (int b = 0; b < m; b++)
            {
                batchLabels[b] = yIndices[batch[b]];
                Array.Copy(logits, batch[b] * classes, start, b * classes, classes);
            }

            double[] gradients = ParameterGradients(start, batchLabels, classes);
            var xBatch = x.GetRows(batch);
            var trees = new DecisionTreeRegression<T>[parameters];
            var fitted = new double[m * classes];
            for (int k = 0; k < parameters; k++)
            {
                var target = new double[m];
                for (int b = 0; b < m; b++) target[b] = gradients[b * parameters + k];
                var tree = new DecisionTreeRegression<T>(new DecisionTreeOptions
                {
                    MaxDepth = _options.MaxDepth,
                    MinSamplesSplit = _options.MinSamplesSplit,
                    MinSamplesLeaf = _options.MinSamplesLeaf,
                    MaxFeatures = _options.MaxFeatures,
                    SplitCriterion = _options.SplitCriterion,
                    Seed = _random.Next()
                });
                tree.Train(xBatch, ToVector(target));
                trees[k] = tree;
                double[] batchOutput = DecisionTreeRegression<T>.ToDoubles(tree.Predict(xBatch));
                for (int b = 0; b < m; b++) fitted[b * classes + k + 1] = batchOutput[b];
            }

            double scale = LineSearch(fitted, start, batchLabels, classes);
            if (scale == 0.0)
            {
                // No usable step (the natural gradient overflowed where a class probability underflowed to zero):
                // the round is dropped, as a zero-scaled tree would only add 0 * infinity to the logits.
                continue;
            }

            _trees.Add(trees);
            _scalings.Add(scale);

            for (int k = 0; k < parameters; k++)
            {
                double[] output = DecisionTreeRegression<T>.ToDoubles(trees[k].Predict(x));
                double step = learningRate * scale;
                for (int i = 0; i < n; i++) logits[i * classes + k + 1] -= step * output[i];
            }

            if (_options.EarlyStoppingRounds.HasValue || (_options.Verbose && (iter + 1) % _options.VerboseEval == 0))
            {
                double score = MeanLogScore(logits, yIndices, classes);
                if (_options.Verbose && (iter + 1) % _options.VerboseEval == 0)
                {
                    Console.WriteLine($"[{iter + 1}] Log score: {score:F6}");
                }

                if (_options.EarlyStoppingRounds.HasValue)
                {
                    if (score < bestScore)
                    {
                        bestScore = score;
                        roundsWithoutImprovement = 0;
                    }
                    else if (++roundsWithoutImprovement >= _options.EarlyStoppingRounds.Value)
                    {
                        break;
                    }
                }
            }
        }

        CalculateFeatureImportances(x.Columns);
    }

    // ngboost's minibatch: floor(fraction * n) rows drawn without replacement (all rows when the fraction is 1).
    private int[] SampleRows(int n)
    {
        var all = Enumerable.Range(0, n).ToArray();
        if (_options.SubsampleRatio >= 1.0)
        {
            return all;
        }

        int size = Math.Max(1, Math.Min(n, (int)(_options.SubsampleRatio * n)));
        for (int i = 0; i < size; i++)
        {
            int pick = i + _random.Next(n - i);
            (all[i], all[pick]) = (all[pick], all[i]);
        }

        return all.Take(size).ToArray();
    }

    // The gradient of the log score in the K - 1 free logits, [row * (K - 1) + k] for class k + 1: natural
    // (y_0/p_0 - y_k/p_k, the inverse Fisher information applied to p_k - y_k) or ordinary (p_k - y_k).
    private double[] ParameterGradients(double[] logits, int[] labels, int classes)
    {
        int m = labels.Length;
        int parameters = classes - 1;
        var gradients = new double[m * parameters];
        var p = new double[classes];
        for (int b = 0; b < m; b++)
        {
            Softmax(logits, b * classes, classes, p);
            int label = labels[b];
            bool finite = true;
            for (int k = 0; k < parameters; k++)
            {
                int c = k + 1;
                double yc = label == c ? 1.0 : 0.0;
                double gradient = _options.UseNaturalGradient
                    ? (label == 0 ? 1.0 / p[0] : 0.0) - yc / p[c]
                    : p[c] - yc;
                gradients[b * parameters + k] = gradient;
                finite &= !double.IsNaN(gradient) && !double.IsInfinity(gradient);
            }

            if (!finite && _options.UseNaturalGradient)
            {
                PseudoInverseNaturalGradient(p, label, gradients, b * parameters, parameters);
            }
        }

        return gradients;
    }

    // The closed form divides by p_0 and p_k, so a probability that underflows to 0 gives an infinite gradient; the
    // Fisher information diag(q) - q q^T (q = p_1..p_{K-1}) is then singular, and ngboost's natural gradient falls
    // back to its pseudo-inverse: pinv(F) (q - y_{1..K-1}). An infinite gradient fitted the next trees to NaN, and the
    // line search then halved its scaling forever (a NaN step norm is never below the tolerance).
    private static void PseudoInverseNaturalGradient(double[] p, int label, double[] gradients, int offset, int parameters)
    {
        var fisher = new double[parameters * parameters];
        for (int i = 0; i < parameters; i++)
        {
            for (int j = 0; j < parameters; j++)
            {
                fisher[i * parameters + j] = (i == j ? p[i + 1] : 0.0) - p[i + 1] * p[j + 1];
            }
        }

        // F is symmetric positive semi-definite, so its pseudo-inverse is V diag(1 / lambda) V^T over the eigenvalues
        // above numpy's pinv cutoff (1e-15 times the largest).
        var (values, vectors) = LinalgDispatch<double>.Eigh(new Tensor<double>(fisher, new[] { parameters, parameters }));
        var lambda = values.ToArray();
        var v = vectors.ToArray();
        double cutoff = 1e-15 * Math.Max(0.0, lambda.Max());
        for (int i = 0; i < parameters; i++)
        {
            double sum = 0.0;
            for (int e = 0; e < parameters; e++)
            {
                if (!(lambda[e] > cutoff)) continue;
                double projection = 0.0;
                for (int j = 0; j < parameters; j++)
                {
                    projection += v[j * parameters + e] * (p[j + 1] - (label == j + 1 ? 1.0 : 0.0));
                }

                sum += v[i * parameters + e] * projection / lambda[e];
            }

            gradients[offset + i] = sum;
        }
    }

    // ngboost's line search over the minibatch.
    internal static double LineSearch(double[] fitted, double[] start, int[] labels, int classes)
    {
        int m = labels.Length;

        // Only a direction that is itself non-finite (the natural gradient overflowed where a class probability
        // underflowed to zero) has no usable step: no scale makes infinity or NaN finite. A finite direction, however
        // large, is halved until it is small enough (issue #2886: the halving never ended on Iris before).
        for (int i = 0; i < fitted.Length; i++)
        {
            if (double.IsNaN(fitted[i]) || double.IsInfinity(fitted[i])) return 0.0;
        }

        // Each row's Euclidean norm at scale 1, computed as max|v| * sqrt(sum (v / max|v|)^2) so that squaring a
        // finite value above ~1.34e154 does not overflow. The two factors are kept apart, and the scale is applied to
        // max|v| first, so that the product overflows only when the scaled norm itself is out of range.
        var largests = new double[m];
        var roots = new double[m];
        for (int b = 0; b < m; b++)
        {
            double largest = 0.0;
            for (int c = 0; c < classes; c++) largest = Math.Max(largest, Math.Abs(fitted[b * classes + c]));
            if (largest == 0.0) continue;
            double squares = 0.0;
            for (int c = 0; c < classes; c++)
            {
                double v = fitted[b * classes + c] / largest;
                squares += v * v;
            }

            largests[b] = largest;
            roots[b] = Math.Sqrt(squares);
        }

        double initialScore = MeanLogScore(start, labels, classes);
        var moved = new double[start.Length];
        double scale = 1.0;
        while (true)
        {
            double score = MovedScore(fitted, start, labels, classes, scale, moved);
            if (double.IsNaN(score) || double.IsInfinity(score) || score > initialScore || scale > 256) break;
            scale *= 2;
        }

        while (true)
        {
            double score = MovedScore(fitted, start, labels, classes, scale, moved);
            // The rows' norms at this scale. Each halving shrinks them, so this ends: at the latest when the scale
            // underflows to zero, which returns no step.
            if (scale == 0.0) break;
            double norm = 0.0;
            for (int b = 0; b < m; b++) norm += largests[b] * scale * roots[b];
            if (norm / Math.Max(1, m) < LineSearchTolerance) break;
            // A NaN step never shrinks below the tolerance, nor does any step once the scaling underflows to 0.
            if (scale == 0.0 || double.IsNaN(norm)) break;
            if (!double.IsNaN(score) && !double.IsInfinity(score) && score < initialScore) break;
            scale *= 0.5;
        }

        return scale;
    }

    private static double MovedScore(double[] fitted, double[] start, int[] labels, int classes, double scale, double[] moved)
    {
        for (int i = 0; i < moved.Length; i++) moved[i] = start[i] - scale * fitted[i];
        return MeanLogScore(moved, labels, classes);
    }

    // The mean log score -log p_y of the rows' logits.
    private static double MeanLogScore(double[] logits, int[] labels, int classes)
    {
        int m = labels.Length;
        if (m == 0) return 0.0;
        double total = 0.0;
        for (int b = 0; b < m; b++)
        {
            int offset = b * classes;
            double largest = double.NegativeInfinity;
            for (int c = 0; c < classes; c++) largest = Math.Max(largest, logits[offset + c]);
            double sum = 0.0;
            for (int c = 0; c < classes; c++) sum += Math.Exp(logits[offset + c] - largest);
            total += largest + Math.Log(sum) - logits[offset + labels[b]];
        }

        return total / m;
    }

    private static void Softmax(double[] logits, int offset, int classes, double[] probabilities)
    {
        double largest = double.NegativeInfinity;
        for (int c = 0; c < classes; c++) largest = Math.Max(largest, logits[offset + c]);
        double total = 0.0;
        for (int c = 0; c < classes; c++)
        {
            probabilities[c] = Math.Exp(logits[offset + c] - largest);
            total += probabilities[c];
        }

        for (int c = 0; c < classes; c++) probabilities[c] /= total;
    }

    private static Vector<T> ToVector(double[] values) =>
        values.Length == 0 ? new Vector<T>(0) : new Vector<double>(values).AsTensor().Cast<T>().ToVector();

    /// <summary>
    /// Predicts class labels for input samples.
    /// </summary>
    /// <param name="input">Feature matrix.</param>
    /// <returns>Predicted class labels.</returns>
    public override Vector<T> Predict(Matrix<T> input)
    {
        var probs = PredictProbabilities(input);
        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model must be trained before making predictions.");
        }

        // Class with highest probability
        return ClassIndicesToLabels(ArgMaxRows(probs));
    }

    /// <summary>
    /// Predicts class probabilities for input samples.
    /// </summary>
    /// <param name="input">Feature matrix.</param>
    /// <returns>Probability matrix of shape [n_samples, n_classes].</returns>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_numClasses == 0 || _initialLogOdds.Length == 0)
            throw new InvalidOperationException(
                "Model has not been trained. Call Train() before PredictProbabilities().");

        int n = input.Rows;
        int classes = _numClasses;
        if (n == 0)
        {
            return new Matrix<T>(0, classes);
        }

        double[] initial = DecisionTreeRegression<T>.ToDoubles(_initialLogOdds);
        var logits = new double[n * classes];
        for (int i = 0; i < n; i++) Array.Copy(initial, 0, logits, i * classes, classes);
        double learningRate = _options.LearningRate;
        for (int t = 0; t < _trees.Count; t++)
        {
            var trees = _trees[t];
            // Models saved by 0.236.1 and earlier hold a tree for every class, which was added without a line search.
            // This version has none for the first class.
            int first = classes - trees.Length;
            double step = first == 0 ? -learningRate : learningRate * _scalings[t];
            for (int k = 0; k < trees.Length; k++)
            {
                double[] output = DecisionTreeRegression<T>.ToDoubles(trees[k].Predict(input));
                for (int i = 0; i < n; i++) logits[i * classes + k + first] -= step * output[i];
            }
        }

        var probabilities = new double[n * classes];
        var row = new double[classes];
        for (int i = 0; i < n; i++)
        {
            Softmax(logits, i * classes, classes, row);
            Array.Copy(row, 0, probabilities, i * classes, classes);
        }

        return new Vector<double>(probabilities).AsTensor().Cast<T>().Reshape(n, classes).ToMatrix();
    }

    /// <summary>
    /// Predicts log probabilities for the input samples.
    /// </summary>
    /// <returns>Matrix of shape [n_samples, n_classes] with log probability estimates.</returns>
    public override Matrix<T> PredictLogProbabilities(Matrix<T> input)
    {
        var probs = PredictProbabilities(input);
        if (probs.Rows == 0 || probs.Columns == 0)
        {
            return new Matrix<T>(probs.Rows, probs.Columns);
        }

        var engine = Engine;
        return engine.TensorLog(engine.TensorClampMin(Tensor<T>.FromMatrix(probs), Tolerance(1e-10))).ToMatrix();
    }

    /// <summary>
    /// Calculates feature importances from all trees.
    /// </summary>
    private void CalculateFeatureImportances(int featureCount)
    {
        var importances = new Vector<T>(featureCount);
        foreach (var iterTrees in _trees)
        {
            foreach (var tree in iterTrees)
            {
                importances = Engine.Add(importances, FitToLength(tree.FeatureImportances, featureCount));
            }
        }

        T sum = importances.Sum();
        if (NumOps.GreaterThan(sum, NumOps.Zero))
            importances.MultiplyInPlace(NumOps.Divide(NumOps.One, sum));

        FeatureImportances = importances;
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfIterations", _trees.Count },
                { "NumberOfClasses", _numClasses },
                { "LearningRate", _options.LearningRate },
                { "MaxDepth", _options.MaxDepth },
                { "UseNaturalGradient", _options.UseNaturalGradient }
            }
        };
    }
}
