using System.IO;
using AiDotNet.Attributes;
using AiDotNet.Classification.Ensemble;
using AiDotNet.Classification.Trees;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Regression;

namespace AiDotNet.Classification.Boosting;

/// <summary>
/// DART (Dropouts meet Multiple Additive Regression Trees) classifier.
/// </summary>
/// <remarks>
/// <para>
/// DART applies dropout regularization to gradient boosting for classification. During each
/// iteration, a random subset of existing trees is dropped, and the new tree is fitted to
/// residuals computed only from the non-dropped trees. This prevents overfitting.
/// </para>
/// <para>
/// <b>For Beginners:</b> DART is like gradient boosting classifier with a twist - it randomly
/// "forgets" some of its trees when learning new ones. This prevents the model from becoming
/// too specialized and helps it work better on new data.
///
/// Key concepts:
/// - Dropout: Randomly removing trees during training (like dropout in neural networks)
/// - Normalization: Adjusting predictions after dropout to maintain correct scale
/// - Ensemble: The final prediction uses all trees (no dropout at prediction time)
///
/// When to use DART over regular gradient boosting:
/// - Your model overfits (training error low, validation error high)
/// - You want more robust predictions
/// - You have enough time (DART is slower than regular boosting)
/// </para>
/// <para>
/// Reference: Rashmi, K.V. &amp; Gilad-Bachrach, R. (2015). "DART: Dropouts meet Multiple
/// Additive Regression Trees". AISTATS 2015.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create DART classifier with dropout regularization for gradient boosting
/// var options = new DARTClassifierOptions&lt;double&gt;();
///
/// // Prepare training data
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 1.1 }, { 1.2, 0.9 }, { 0.8, 1.0 }, { 5.0, 5.1 }, { 5.2, 4.9 }, { 4.8, 5.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 1, 1, 1 });
///
/// // Train with dropout applied to tree ensemble during boosting
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DARTClassifier&lt;double&gt;(options))
///     .Build(features, labels);
///
/// // Predict using all trees (no dropout at inference)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.1, 1.0 } });
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("DART: Dropouts meet Multiple Additive Regression Trees", "https://arxiv.org/abs/1505.01866", Year = 2015, Authors = "K. V. Rashmi, Ran Gilad-Bachrach")]
public partial class DARTClassifier<T> : EnsembleClassifierBase<T>
{
    // The fitted forest, flattened: one second-order tree per output and round (one output for two classes, one
    // per class otherwise), tree t = round * outputs + output rooted at _treeRoots[t]. Node i splits on
    // _nodeFeature[i] (a row goes to _nodeLeft[i] when its value is at most _nodeThreshold[i], else to
    // _nodeRight[i]) or, with feature -1, is a leaf outputting _nodeValue[i]. The leaves already carry the round's
    // shrinkage, and the first round's leaves also carry the initial score, as LightGBM folds it into its first trees.
    private int[] _nodeFeature = [];
    private double[] _nodeThreshold = [];
    private int[] _nodeLeft = [];
    private int[] _nodeRight = [];
    private double[] _nodeValue = [];
    private int[] _treeRoots = [];

    // The DART normalization factor of every round, applied on top of its leaves (1 until the round is dropped).
    private double[] _roundScales = [];

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly DARTClassifierOptions<T> _options;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random _random;

    /// <summary>
    /// The number of tree outputs: 1 for a binary task, the class count otherwise.
    /// </summary>
    private int _outputs;

    // A model saved by 0.236.1 or earlier: values strictly below the threshold go left and missing ones right, and the
    // first tree is its starting score.
    private bool _earlierSplits;

    /// <summary>
    /// Gets the number of trees in the ensemble.
    /// </summary>
    public int NumberOfTrees => _treeRoots.Length - (_earlierSplits ? 1 : 0);

    /// <summary>
    /// Initializes a new instance of DART classifier.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    public DARTClassifier(DARTClassifierOptions<T>? options = null)
        : base(options ??= new DARTClassifierOptions<T>(), new CrossEntropyWithLogitsLoss<T>())
    {
        _options = options;
        _random = RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Trains the DART classifier with dropout regularization.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The boosting follows LightGBM's DART booster. Every round first drops a random subset of the earlier rounds
    /// (unless the whole round skips dropout, with probability <see cref="DARTClassifierOptions{T}.SkipDropRate"/>),
    /// takes the gradient and hessian of the log loss at the scores of the rounds that remain, and fits one
    /// second-order tree per output: splits maximize G_L^2/H_L + G_R^2/H_R and each leaf is the Newton step -G/H.
    /// The softmax hessian carries LightGBM's K/(K-1) factor. With k rounds dropped and learning rate lr the
    /// new round is shrunk by lr / (k + lr) and every dropped round is scaled by k / (k + lr), as XGBoost and LightGBM's
    /// xgboost_dart_mode do; <see cref="DARTNormalizationType.Forest"/> puts 1 in the place of k. At the default rate of 1
    /// these are the factors 1 / (k + 1) and k / (k + 1) of the DART paper. The initial score (the log prior
    /// of every class, or the log odds of the positive class) is added to the first round's leaves, so it is
    /// dropped and rescaled with that round, as in LightGBM.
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
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        _random = _options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(_options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        Estimators.Clear();
        var rounds = new List<NewtonHistogramTree[]>();
        var roundScales = new List<double>();
        var dropRandom = new LightGbmRandom(LightGbmRandom.DropSeed(_options.Seed ?? _random.Next()));

        int classes = NumClasses;
        _outputs = classes > 2 ? classes : 1;
        _earlierSplits = false;
        int outputs = _outputs;

        // target[k][i] is 1 where row i belongs to output k's class (the last class for a binary task).
        var labels = y.AsTensor();
        var labelValues = ClassLabels.ToArray();
        var target = new double[outputs][];
        for (int k = 0; k < outputs; k++)
        {
            T classValue = outputs == 1 ? labelValues[labelValues.Length - 1] : labelValues[k];
            target[k] = DecisionTreeRegression<T>.ToDoubles(Engine.TensorEquals(labels, classValue).ToVector());
        }

        var initial = InitialScores(target, n);
        var builder = new NewtonHistogramTreeBuilder(DecisionTreeRegression<T>.ToColumns(x), _options);
        double hessianFactor = outputs > 1 ? classes / (classes - 1.0) : 1.0;

        // score[k][i]: the current raw score; roundOutputs[r][k][i]: what round r (before its scale) gives row i.
        var score = new double[outputs][];
        for (int k = 0; k < outputs; k++)
        {
            score[k] = new double[n];
            score[k].AsSpan().Fill(initial[k]);
        }

        var roundOutputs = new List<double[][]>();
        var dropWeights = new List<double>();
        var gradient = new double[outputs][];
        var hessian = new double[outputs][];
        for (int k = 0; k < outputs; k++)
        {
            gradient[k] = new double[n];
            hessian[k] = new double[n];
        }

        double bestLoss = double.MaxValue;
        int roundsWithoutImprovement = 0;
        for (int iter = 0; iter < _options.NumberOfIterations; iter++)
        {
            var dropped = SelectDroppedRounds(dropWeights, dropRandom);
            foreach (int round in dropped)
            {
                AddRound(score, roundOutputs[round], -roundScales[round]);
            }

            ComputeGradients(score, target, gradient, hessian, hessianFactor);

            // DART normalization as XGBoost and LightGBM's xgboost_dart_mode do it, with learning rate lr and k dropped
            // rounds: Tree gives the new round lr / (k + lr) and keeps k / (k + lr) of every dropped one, Forest
            // lr / (1 + lr) and 1 / (1 + lr). At lr = 1 Tree is the rule of the DART paper, which has no learning rate.
            double learningRate = _options.LearningRate;
            double droppedShare = _options.NormalizationType == DARTNormalizationType.Forest ? 1.0 : dropped.Count;
            double shrinkage = dropped.Count == 0 ? learningRate : learningRate / (droppedShare + learningRate);

            var trees = new NewtonHistogramTree[outputs];
            var outputsOfRound = new double[outputs][];
            for (int k = 0; k < outputs; k++)
            {
                double bias = iter == 0 ? initial[k] : 0.0;
                trees[k] = builder.Build(gradient[k], hessian[k], shrinkage, bias, _random);
                outputsOfRound[k] = trees[k].TrainingOutputs;
            }

            foreach (int round in dropped)
            {
                double factor = droppedShare / (droppedShare + learningRate);
                roundScales[round] *= factor;
                dropWeights[round] *= factor;
                AddRound(score, roundOutputs[round], roundScales[round]);
            }

            rounds.Add(trees);
            roundScales.Add(1.0);
            dropWeights.Add(shrinkage);
            roundOutputs.Add(outputsOfRound);
            if (iter == 0)
            {
                // The first round's leaves carry the initial score from here on, so it must not be counted twice.
                foreach (double[] values in score) Array.Clear(values, 0, n);
            }

            AddRound(score, outputsOfRound, 1.0);

            if (_options.EarlyStoppingRounds.HasValue)
            {
                double loss = TrainingLogLoss(score, target, n);
                if (loss < bestLoss)
                {
                    bestLoss = loss;
                    roundsWithoutImprovement = 0;
                }
                else if (++roundsWithoutImprovement >= _options.EarlyStoppingRounds.Value)
                {
                    break;
                }
            }
        }

        CalculateFeatureImportances(rounds, x.Columns);
        StoreForest(rounds, roundScales);
    }

    // Flattens the fitted rounds into the persisted node arrays.
    private void StoreForest(List<NewtonHistogramTree[]> rounds, List<double> roundScales)
    {
        var feature = new List<int>();
        var threshold = new List<double>();
        var left = new List<int>();
        var right = new List<int>();
        var value = new List<double>();
        var roots = new List<int>();
        foreach (var round in rounds)
        {
            foreach (var tree in round)
            {
                roots.Add(tree.AppendTo(feature, threshold, left, right, value));
            }
        }

        _nodeFeature = feature.ToArray();
        _nodeThreshold = threshold.ToArray();
        _nodeLeft = left.ToArray();
        _nodeRight = right.ToArray();
        _nodeValue = value.ToArray();
        _treeRoots = roots.ToArray();
        _roundScales = roundScales.ToArray();
    }

    // LightGBM's BoostFromScore: the log odds of the positive class for a binary task, the log prior of every class
    // for the softmax.
    private static double[] InitialScores(double[][] target, int n)
    {
        var initial = new double[target.Length];
        for (int k = 0; k < target.Length; k++)
        {
            double count = 0.0;
            foreach (double v in target[k]) count += v;
            double p = Math.Max(1e-15, Math.Min(1 - 1e-15, count / Math.Max(1, n)));
            initial[k] = target.Length == 1 ? Math.Log(p / (1 - p)) : Math.Log(p);
        }

        return initial;
    }

    private static void AddRound(double[][] score, double[][] outputs, double scale)
    {
        for (int k = 0; k < score.Length; k++)
        {
            var s = score[k];
            var o = outputs[k];
            for (int i = 0; i < s.Length; i++) s[i] += scale * o[i];
        }
    }

    // The log loss gradient p - y and hessian p (1 - p), scaled by K / (K - 1) for the softmax as LightGBM does.
    private static void ComputeGradients(double[][] score, double[][] target, double[][] gradient, double[][] hessian,
        double hessianFactor)
    {
        int outputs = score.Length;
        int n = score[0].Length;
        if (outputs == 1)
        {
            for (int i = 0; i < n; i++)
            {
                double p = 1.0 / (1.0 + Math.Exp(-score[0][i]));
                gradient[0][i] = p - target[0][i];
                hessian[0][i] = p * (1.0 - p);
            }

            return;
        }

        var row = new double[outputs];
        for (int i = 0; i < n; i++)
        {
            double largest = double.NegativeInfinity;
            for (int k = 0; k < outputs; k++) largest = Math.Max(largest, score[k][i]);
            double total = 0.0;
            for (int k = 0; k < outputs; k++)
            {
                row[k] = Math.Exp(score[k][i] - largest);
                total += row[k];
            }

            for (int k = 0; k < outputs; k++)
            {
                double p = row[k] / total;
                gradient[k][i] = p - target[k][i];
                hessian[k][i] = hessianFactor * p * (1.0 - p);
            }
        }
    }

    private static double TrainingLogLoss(double[][] score, double[][] target, int n)
    {
        var probabilities = OutputProbabilities(score, n);
        double loss = 0.0;
        int classes = probabilities.Length;
        for (int i = 0; i < n; i++)
        {
            for (int c = 0; c < classes; c++)
            {
                double t = classes == 2 ? (c == 1 ? target[0][i] : 1.0 - target[0][i]) : target[c][i];
                if (t > 0.5) loss -= Math.Log(Math.Max(probabilities[c][i], 1e-15));
            }
        }

        return loss / Math.Max(1, n);
    }

    // Class probabilities from raw scores: the sigmoid's two columns for one output, the softmax otherwise.
    private static double[][] OutputProbabilities(double[][] score, int n)
    {
        int outputs = score.Length;
        if (outputs == 1)
        {
            var negative = new double[n];
            var positive = new double[n];
            for (int i = 0; i < n; i++)
            {
                positive[i] = 1.0 / (1.0 + Math.Exp(-score[0][i]));
                negative[i] = 1.0 - positive[i];
            }

            return new[] { negative, positive };
        }

        var probabilities = new double[outputs][];
        for (int k = 0; k < outputs; k++) probabilities[k] = new double[n];
        for (int i = 0; i < n; i++)
        {
            double largest = double.NegativeInfinity;
            for (int k = 0; k < outputs; k++) largest = Math.Max(largest, score[k][i]);
            double total = 0.0;
            for (int k = 0; k < outputs; k++)
            {
                probabilities[k][i] = Math.Exp(score[k][i] - largest);
                total += probabilities[k][i];
            }

            for (int k = 0; k < outputs; k++) probabilities[k][i] /= total;
        }

        return probabilities;
    }

    /// <summary>
    /// Picks the rounds to drop, as LightGBM's DART does: the whole round skips dropout with probability
    /// <see cref="DARTClassifierOptions{T}.SkipDropRate"/>; otherwise each earlier round is dropped independently,
    /// with probability DropoutRate (Binomial) or DropoutRate times its weight over the mean weight (Weighted),
    /// stopping at <see cref="DARTClassifierOptions{T}.MaxDrop"/> rounds. Uniform drops a fixed
    /// max(1, floor(rounds * DropoutRate)) rounds chosen at random. If the draws select none,
    /// <see cref="DARTClassifierOptions{T}.OneDrop"/> drops a random one.
    /// </summary>
    /// <remarks>
    /// The draws come from LightGBM's own dropout generator, seeded as LightGBM derives its drop_seed from its
    /// seed, and in LightGBM's order (the skip draw every round, then one draw per earlier round), so a seed
    /// drops the same rounds as LightGBM's DART with that random_state.
    /// </remarks>
    private List<int> SelectDroppedRounds(List<double> weights, LightGbmRandom random)
    {
        var dropped = new List<int>();
        int rounds = weights.Count;
        bool skip = random.NextFloat() < _options.SkipDropRate;
        if (skip || rounds == 0 || _options.DropoutRate <= 0)
        {
            return dropped;
        }

        int maxDrop = _options.MaxDrop > 0 ? _options.MaxDrop : int.MaxValue;
        double rate = _options.DropoutRate;
        switch (_options.DropoutType)
        {
            case DARTDropoutType.Weighted:
            {
                double sum = 0.0;
                foreach (double w in weights) sum += w;
                double inverseMean = rounds / sum;
                if (_options.MaxDrop > 0) rate = Math.Min(rate, _options.MaxDrop * inverseMean / sum);
                for (int i = 0; i < rounds && dropped.Count < maxDrop; i++)
                {
                    if (random.NextFloat() < rate * weights[i] * inverseMean) dropped.Add(i);
                }

                break;
            }

            case DARTDropoutType.Binomial:
            {
                if (_options.MaxDrop > 0) rate = Math.Min(rate, _options.MaxDrop / (double)rounds);
                for (int i = 0; i < rounds && dropped.Count < maxDrop; i++)
                {
                    if (random.NextFloat() < rate) dropped.Add(i);
                }

                break;
            }

            default:
            {
                int count = Math.Min(Math.Min(rounds, maxDrop), Math.Max(1, (int)(rounds * rate)));
                var candidates = Enumerable.Range(0, rounds).ToList();
                for (int d = 0; d < count; d++)
                {
                    int pick = random.NextInt(candidates.Count);
                    dropped.Add(candidates[pick]);
                    candidates.RemoveAt(pick);
                }

                dropped.Sort();
                break;
            }
        }

        // The paper's Algorithm 1 drops a random tree when the draws select none.
        if (_options.OneDrop && dropped.Count == 0) dropped.Add(random.NextInt(rounds));
        return dropped;
    }

    // The raw score of every output for every row: the scaled sum of that output's trees.
    private double[][] RawScores(Matrix<T> input)
    {
        int n = input.Rows;
        var columns = DecisionTreeRegression<T>.ToColumns(input);
        var score = new double[_outputs][];
        for (int k = 0; k < _outputs; k++) score[k] = new double[n];
        int trees = _outputs == 0 ? 0 : Math.Min(_treeRoots.Length, _roundScales.Length * _outputs);
        for (int t = 0; t < trees; t++)
        {
            double scale = _roundScales[t / _outputs];
            int root = _treeRoots[t];
            var s = score[t % _outputs];
            for (int i = 0; i < n; i++) s[i] += scale * PredictTree(root, columns, i);
        }

        return score;
    }

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        const string startEntry = "DARTClassifier._initPrediction";
        const string treesEntry = "DARTClassifier._trees";
        const string weightsEntry = "DARTClassifier._treeWeights";
        double start = 0;
        List<DecisionTreeRegression<T>>? trees = null;
        List<T>? weights = null;
        state.DeclareScalar(startEntry, () => NumOps.Zero, value => start = NumOps.ToDouble(value));
        state.ReadOnlyFromLegacyPayloads(startEntry);
        state.DeclareChildList(treesEntry, () => trees, value => trees = value);
        state.ReadOnlyFromLegacyPayloads(treesEntry);
        state.ResetWhenAbsent(treesEntry, () => trees = null);
        state.DeclareObject(weightsEntry, () => weights, value => weights = value);
        state.ReadOnlyFromLegacyPayloads(weightsEntry);
        state.ResetWhenAbsent(weightsEntry, () => weights = null);
        state.DeclareLayoutVersion("DARTClassifier.$forest", 1, saved =>
        {
            if (saved < 1 && trees is not null && weights is not null) StoreEarlierForest(start, trees, weights);
            trees = null;
            weights = null;
        });
    }

    // Models saved by 0.236.1 and earlier: two classes, one regression tree with a weight per round, and a starting score.
    private void StoreEarlierForest(double start, List<DecisionTreeRegression<T>> trees, List<T> weights)
    {
        if (trees.Count != weights.Count)
        {
            throw new InvalidDataException($"The saved DART model holds {trees.Count} trees and {weights.Count} weights.");
        }

        var feature = new List<int> { -1 };
        var threshold = new List<double> { 0.0 };
        var left = new List<int> { -1 };
        var right = new List<int> { -1 };
        var value = new List<double> { start };
        int Append(DecisionTreeNode<T> node)
        {
            int index = feature.Count;
            bool split = !node.IsLeaf && node.Left is not null && node.Right is not null;
            feature.Add(split ? node.FeatureIndex : -1);
            threshold.Add(NumOps.ToDouble(node.SplitValue));
            left.Add(-1);
            right.Add(-1);
            value.Add(NumOps.ToDouble(node.Prediction));
            if (split && node.Left is { } l && node.Right is { } r)
            {
                left[index] = Append(l);
                right[index] = Append(r);
            }

            return index;
        }

        // The starting score comes first, as a tree of one leaf.
        var roots = new List<int> { 0 };
        var scales = new List<double> { 1.0 };
        double[] treeWeights = ConversionsHelper.ToDoubles<T>(weights.ToArray());
        for (int t = 0; t < trees.Count; t++)
        {
            var root = trees[t].GetRoot() ?? throw new InvalidDataException($"Tree {t} of the saved DART model is empty.");
            roots.Add(Append(root));
            scales.Add(treeWeights[t] * _options.LearningRate);
        }

        _nodeFeature = feature.ToArray();
        _nodeThreshold = threshold.ToArray();
        _nodeLeft = left.ToArray();
        _nodeRight = right.ToArray();
        _nodeValue = value.ToArray();
        _treeRoots = roots.ToArray();
        _roundScales = scales.ToArray();
        _outputs = 1;
        _earlierSplits = true;
    }

    private double PredictTree(int node, double[][] columns, int row)
    {
        while (_nodeFeature[node] >= 0)
        {
            double value = columns[_nodeFeature[node]][row];
            if (_earlierSplits)
            {
                node = value < _nodeThreshold[node] ? _nodeLeft[node] : _nodeRight[node];
                continue;
            }

            if (double.IsNaN(value)) value = 0.0;
            node = value <= _nodeThreshold[node] ? _nodeLeft[node] : _nodeRight[node];
        }

        return _nodeValue[node];
    }

    /// <summary>
    /// Predicts class labels for input samples.
    /// </summary>
    public override Vector<T> Predict(Matrix<T> input)
    {
        var labels = ClassLabels ?? throw new InvalidOperationException("Model has not been trained.");
        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"Input has {input.Columns} features, but model was trained with {NumFeatures} features.",
                nameof(input));
        }

        if (input.Rows == 0)
        {
            return new Vector<T>(0);
        }

        var probabilities = PredictProbabilities(input);
        if (NumClasses > 2)
        {
            // The class with the largest probability; the first one on a tie.
            var winners = ArgMaxRows(probabilities);
            return Engine.TensorGather(labels.AsTensor(), winners.Reshape(winners.Length), 0).AsVector();
        }

        // Binary classification: P(positive) >= 0.5 selects the last label, otherwise the first.
        return PredictBinaryLabels(probabilities);
    }

    /// <summary>
    /// Predicts class probabilities for input samples.
    /// </summary>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        if (input.Columns != NumFeatures)
        {
            throw new ArgumentException(
                $"Input has {input.Columns} features, but model was trained with {NumFeatures} features.",
                nameof(input));
        }

        int rows = input.Rows;
        if (rows == 0)
        {
            return new Matrix<T>(0, NumClasses);
        }

        var score = RawScores(input);
        if (_outputs == 1)
        {
            return BinaryProbabilitiesFromLogOdds(ToVector(score[0]));
        }

        var probabilities = OutputProbabilities(score, rows);
        var flat = new double[rows * _outputs];
        for (int i = 0; i < rows; i++)
        {
            for (int k = 0; k < _outputs; k++) flat[i * _outputs + k] = probabilities[k][i];
        }

        return new Vector<double>(flat).AsTensor().Cast<T>().Reshape(rows, _outputs).ToMatrix();
    }

    private static Vector<T> ToVector(double[] values) =>
        values.Length == 0 ? new Vector<T>(0) : new Vector<double>(values).AsTensor().Cast<T>().ToVector();

    /// <summary>
    /// Feature importances: the total split gain of every feature over all trees, normalized to sum to 1.
    /// </summary>
    private void CalculateFeatureImportances(List<NewtonHistogramTree[]> rounds, int featureCount)
    {
        var importances = new double[featureCount];
        foreach (var round in rounds)
        {
            foreach (var tree in round)
            {
                tree.AddGains(importances);
            }
        }

        double sum = 0.0;
        foreach (double v in importances) sum += v;
        if (sum > 0)
        {
            for (int j = 0; j < featureCount; j++) importances[j] /= sum;
        }

        FeatureImportances = ToVector(importances);
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfTrees", NumberOfTrees },
                { "DropoutRate", _options.DropoutRate },
                { "DropoutType", _options.DropoutType.ToString() },
                { "LearningRate", _options.LearningRate },
                { "MaxDepth", _options.MaxDepth }
            }
        };
    }
}
