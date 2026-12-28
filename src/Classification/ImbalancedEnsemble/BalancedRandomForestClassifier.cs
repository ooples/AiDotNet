using System.Text;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.Tensors.Helpers;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.Classification.ImbalancedEnsemble;

/// <summary>
/// Balanced Random Forest Classifier for imbalanced datasets.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> When you have imbalanced data (e.g., 1000 normal transactions vs
/// 10 fraudulent ones), regular classifiers often ignore the minority class. Balanced Random Forest
/// fixes this by training each tree on a balanced subset of data.</para>
///
/// <para><b>How it works:</b> For each tree in the forest:
/// <list type="number">
/// <item>Randomly sample from the minority class with replacement</item>
/// <item>Randomly undersample the majority class to match minority count</item>
/// <item>Train a decision tree on this balanced bootstrap</item>
/// </list>
/// </para>
///
/// <para><b>Key advantages:</b>
/// <list type="bullet">
/// <item>Better detection of minority class compared to standard Random Forest</item>
/// <item>Maintains the ensemble benefits (reduced variance, robustness)</item>
/// <item>No need to manually balance your dataset</item>
/// </list>
/// </para>
///
/// <para><b>When to use:</b>
/// <list type="bullet">
/// <item>Fraud detection where fraud cases are rare</item>
/// <item>Medical diagnosis where positive cases are uncommon</item>
/// <item>Any binary classification with significant class imbalance</item>
/// </list>
/// </para>
///
/// <para><b>References:</b>
/// <list type="bullet">
/// <item>Chen, C., Liaw, A., &amp; Breiman, L. (2004). "Using Random Forest to Learn Imbalanced Data"</item>
/// </list>
/// </para>
/// </remarks>
/// <para><b>Recommended:</b> Use <c>AiModelBuilder</c> for the simplest entry point.</para>
/// <example>
/// <code>
/// // Create balanced random forest for imbalanced fraud detection
///
/// // Prepare imbalanced training data: 8 samples, 6 majority (class 0), 2 minority (class 1)
/// var features = new Matrix&lt;double&gt;(8, 2);
/// features[0, 0] = 1.0; features[0, 1] = 1.1;
/// features[1, 0] = 1.2; features[1, 1] = 0.9;
/// features[2, 0] = 0.8; features[2, 1] = 1.0;
/// features[3, 0] = 1.3; features[3, 1] = 0.7;
/// features[4, 0] = 1.1; features[4, 1] = 0.8;
/// features[5, 0] = 0.9; features[5, 1] = 1.2;
/// features[6, 0] = 5.0; features[6, 1] = 5.1;
/// features[7, 0] = 5.2; features[7, 1] = 4.9;
/// var labels = new Vector&lt;double&gt;(new double[] { 0, 0, 0, 0, 0, 0, 1, 1 });
///
/// // Train trees on balanced bootstrap samples with random feature subsets
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new BalancedRandomForestClassifier&lt;double&gt;())
///     .Build(features, labels);
///
/// // Predict using ensemble vote
/// var newSample = new Matrix&lt;double&gt;(1, 2);
/// newSample[0, 0] = 5.1; newSample[0, 1] = 5.0;
/// var prediction = result.Predict(newSample);
/// // Result is available in the returned value
/// </code>
/// </example>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.Classifier)]
[ModelTask(ModelTask.Classification)]
[ModelTask(ModelTask.BinaryClassification)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Using Random Forest to Learn Imbalanced Data",
    "https://statistics.berkeley.edu/sites/default/files/tech-reports/666.pdf",
    Year = 2004,
    Authors = "Chao Chen, Andy Liaw, Leo Breiman")]
public partial class BalancedRandomForestClassifier<T> : ClassifierBase<T>
{

    // Returned _trees.Count. Same as BalancedBaggingClassifier: a count is not a weight.
    /// <summary>
    /// The ensemble of decision trees.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each tree is trained on a different balanced subset of data.
    /// The final prediction combines all trees' votes.</para>
    /// </remarks>
    private readonly List<DecisionTreeNode> _trees;

    /// <summary>
    /// Number of trees in the forest.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> More trees generally means better and more stable predictions,
    /// but also longer training time. 100-500 trees is typical.</para>
    /// </remarks>
    private readonly int _nEstimators;

    /// <summary>
    /// Maximum depth of each tree.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Deeper trees can capture complex patterns but may overfit.
    /// Use None (unlimited) or values like 10-20 for random forests.</para>
    /// </remarks>
    private readonly int? _maxDepth;

    /// <summary>
    /// Number of features to consider for best split.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> At each split, we randomly select this many features and find
    /// the best split among them. Using sqrt(n_features) introduces randomness for diversity.</para>
    /// </remarks>
    private readonly int? _maxFeatures;

    /// <summary>
    /// Minimum samples required to split a node.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Nodes with fewer samples won't be split further. Higher values
    /// prevent overfitting.</para>
    /// </remarks>
    private readonly int _minSamplesSplit;

    /// <summary>
    /// Minimum samples required in a leaf node.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Every leaf must have at least this many samples. Higher values
    /// create simpler, more generalizable trees.</para>
    /// </remarks>
    private readonly int _minSamplesLeaf;

    /// <summary>
    /// Sampling strategy for the minority class.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Controls how minority class samples are selected:
    /// "all" uses all minority samples, "auto" samples same as majority.</para>
    /// </remarks>
    private readonly string _samplingStrategy;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random _random;

    // A file from before every fit started its own stream holds the stream but no seed. Such a model trains on with that
    // stream, as the version that saved it did.
    private bool _continuesStream;

    /// <inheritdoc/>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.ResetWhenAbsent("BalancedRandomForestClassifier._continuesStream", () => _continuesStream = true);
    }

    /// <summary>
    /// Whether to use bootstrap sampling (with replacement).
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Bootstrap sampling means the same sample can be picked multiple
    /// times. This creates diverse training sets for each tree.</para>
    /// </remarks>
    private readonly bool _bootstrap;

    /// <summary>
    /// Initializes a new instance of BalancedRandomForestClassifier.
    /// </summary>
    /// <param name="nEstimators">Number of trees. Default is 100.</param>
    /// <param name="maxDepth">Maximum tree depth. Default is null (unlimited).</param>
    /// <param name="maxFeatures">Features to consider per split. Default is sqrt(n_features).</param>
    /// <param name="minSamplesSplit">Minimum samples to split. Default is 2.</param>
    /// <param name="minSamplesLeaf">Minimum samples per leaf. Default is 1.</param>
    /// <param name="samplingStrategy">How to sample. Default is "auto".</param>
    /// <param name="bootstrap">Whether each tree draws its rows with replacement, as in Chen, Liaw and Breiman (2004) and
    /// imbalanced-learn (replacement=True). Default is true; false uses every row at most once per tree.</param>
    /// <param name="seed">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Default parameters work well for most cases. Key tuning:
    /// <list type="bullet">
    /// <item>Increase nEstimators for better accuracy (at cost of speed)</item>
    /// <item>Adjust maxDepth if overfitting (reduce) or underfitting (increase)</item>
    /// <item>Increase minSamplesLeaf to reduce overfitting</item>
    /// </list>
    /// </para>
    /// </remarks>
    public BalancedRandomForestClassifier(
        int nEstimators = 100,
        int? maxDepth = null,
        int? maxFeatures = null,
        int minSamplesSplit = 2,
        int minSamplesLeaf = 1,
        string samplingStrategy = "auto",
        bool bootstrap = true,
        int? seed = null)
        : base()
    {
        _nEstimators = nEstimators;
        _maxDepth = maxDepth;
        _maxFeatures = maxFeatures;
        _minSamplesSplit = minSamplesSplit;
        _minSamplesLeaf = minSamplesLeaf;
        _samplingStrategy = samplingStrategy;
        _bootstrap = bootstrap;
        _trees = [];
        Options.Seed = seed;
        _random = AiDotNet.Helpers.FitSeed.Start(seed, out _);
    }

    /// <summary>
    /// Gets the model type.
    /// </summary>
    /// <returns>ModelType.BalancedRandomForestClassifier.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This identifier helps the system track what type of model this is.</para>
    /// </remarks>

    /// <summary>
    /// Class index of every training sample (computed once per Train call).
    /// </summary>
    private int[] _sampleClasses = Array.Empty<int>();

    /// <summary>
    /// Trains the balanced random forest classifier.
    /// </summary>
    /// <param name="x">Feature matrix [n_samples, n_features].</param>
    /// <param name="y">Class labels.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Training creates multiple trees, each trained on a balanced
    /// bootstrap sample. This ensures minority class patterns are well-represented in all trees.</para>
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples must match number of labels.");
        }

        // Every fit starts its own stream from the seed in the options, so one seed always gives the same model.
        // A seed set after loading ends the stream of an older file.
        _continuesStream &= Options.Seed is null;
        if (!_continuesStream)
        {
            _random = AiDotNet.Helpers.FitSeed.Start(Options.Seed, out int usedSeed);
            UsedSeed = usedSeed;
        }


        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        _sampleClasses = GetClassIndicesFromLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        _trees.Clear();

        // Group samples by class
        var classSamples = new Dictionary<int, List<int>>();
        for (int c = 0; c < NumClasses; c++)
        {
            classSamples[c] = [];
        }

        for (int i = 0; i < y.Length; i++)
        {
            int classIdx = _sampleClasses[i];
            if (classIdx >= 0 && classIdx < NumClasses)
            {
                classSamples[classIdx].Add(i);
            }
        }

        // Find minority class size
        int minoritySize = classSamples.Values.Min(v => v.Count);

        // Compute number of features to consider at each split
        int actualMaxFeatures = _maxFeatures ?? (int)Math.Sqrt(NumFeatures);
        actualMaxFeatures = Math.Max(1, Math.Min(actualMaxFeatures, NumFeatures));

        // Build trees
        var features = Tensor<T>.FromMatrix(x);
        for (int t = 0; t < _nEstimators; t++)
        {
            BuildCancellation.ThrowIfRequested();
            // Create balanced bootstrap sample
            var sampleIndices = CreateBalancedBootstrap(classSamples, minoritySize);

            // Build tree on balanced sample
            var tree = BuildTree(features, y, sampleIndices, 0, actualMaxFeatures);
            _trees.Add(tree);
        }
    }

    /// <summary>
    /// Creates a balanced bootstrap sample.
    /// </summary>
    /// <param name="classSamples">Samples grouped by class.</param>
    /// <param name="samplesPerClass">Number of samples per class.</param>
    /// <returns>Indices of selected samples.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> This creates a dataset where each class has the same number
    /// of samples. For minority class, we sample with replacement (might repeat samples).
    /// For majority class, we undersample (use fewer samples).</para>
    /// </remarks>
    private int[] CreateBalancedBootstrap(Dictionary<int, List<int>> classSamples, int samplesPerClass)
    {
        var selected = new List<int>();

        foreach (var (classIdx, samples) in classSamples)
        {
            if (!_bootstrap)
            {
                // Every row at most once: the first draws of a shuffle.
                int[] rows = samples.ToArray();
                for (int i = 0; i < samplesPerClass; i++)
                {
                    int pick = i + _random.Next(rows.Length - i);
                    (rows[i], rows[pick]) = (rows[pick], rows[i]);
                    selected.Add(rows[i]);
                }

                continue;
            }

            for (int i = 0; i < samplesPerClass; i++)
            {
                int idx = _random.Next(samples.Count);
                selected.Add(samples[idx]);
            }
        }

        return [.. selected];
    }

    /// <summary>
    /// Builds a decision tree recursively.
    /// </summary>
    /// <param name="x">Feature matrix.</param>
    /// <param name="y">Labels.</param>
    /// <param name="sampleIndices">Indices of samples to use.</param>
    /// <param name="depth">Current depth.</param>
    /// <param name="maxFeatures">Features to consider per split.</param>
    /// <returns>Root node of the tree.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Builds the tree by finding the best split at each node:
    /// <list type="number">
    /// <item>Randomly select maxFeatures features to consider</item>
    /// <item>For each feature, find the best split point using Gini impurity</item>
    /// <item>Split the data and recursively build child nodes</item>
    /// </list>
    /// </para>
    /// </remarks>
    private DecisionTreeNode BuildTree(Tensor<T> x, Vector<T> y, int[] sampleIndices,
        int depth, int maxFeatures)
    {
        if (!DeepRecursion.HasRoom()) return DeepRecursion.OnNewStack(() => BuildTree(x, y, sampleIndices, depth, maxFeatures));

        // Class distribution, majority class (the first wins ties) and class probabilities
        var engine = Engine;
        var sampleClasses = new Tensor<int>(_sampleClasses, new[] { _sampleClasses.Length });
        var classCounts = CountClassSamples(sampleClasses, sampleIndices);
        int majorityClass = NumClasses == 0 ? 0 : engine.TensorArgMax(classCounts, 0).ToArray()[0];
        int total = sampleIndices.Length;
        var classProbs = CountFractions(classCounts, total).ToVector();

        // Stopping conditions
        bool isPure = engine.TensorCountNonzero(classCounts) <= 1;
        bool maxDepthReached = _maxDepth.HasValue && depth >= _maxDepth.Value;
        bool tooFewSamples = sampleIndices.Length < _minSamplesSplit;

        if (isPure || maxDepthReached || tooFewSamples)
        {
            return new DecisionTreeNode
            {
                PredictedClass = majorityClass,
                ClassProbabilities = classProbs
            };
        }

        // Randomly select features to consider
        var featureIndices = Enumerable.Range(0, NumFeatures).ToArray();
        ShuffleArray(featureIndices);
        var selectedFeatures = featureIndices.Take(maxFeatures).ToArray();

        // Find best split
        var (bestFeature, bestThreshold) = BestGiniSplit(x, sampleClasses, sampleIndices, selectedFeatures, _minSamplesLeaf);

        // No valid split found
        if (bestFeature < 0)
        {
            return new DecisionTreeNode
            {
                PredictedClass = majorityClass,
                ClassProbabilities = classProbs
            };
        }

        var (bestLeftIndices, bestRightIndices) = PartitionByThreshold(x, sampleIndices, bestFeature, bestThreshold);

        // Recursively build children
        var leftChild = BuildTree(x, y, bestLeftIndices, depth + 1, maxFeatures);
        var rightChild = BuildTree(x, y, bestRightIndices, depth + 1, maxFeatures);

        return new DecisionTreeNode
        {
            FeatureIndex = bestFeature,
            Threshold = bestThreshold,
            LeftChild = leftChild,
            RightChild = rightChild,
            PredictedClass = majorityClass,
            ClassProbabilities = classProbs
        };
    }

    /// <summary>
    /// Shuffles an array in place.
    /// </summary>
    /// <param name="array">Array to shuffle.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Fisher-Yates shuffle - creates a random permutation of the array.</para>
    /// </remarks>
    private void ShuffleArray<TArray>(TArray[] array)
    {
        for (int i = array.Length - 1; i > 0; i--)
        {
            int j = _random.Next(i + 1);
            (array[i], array[j]) = (array[j], array[i]);
        }
    }

    /// <summary>
    /// Predicts class labels for the given input data.
    /// </summary>
    /// <param name="input">Feature matrix.</param>
    /// <returns>Predicted class labels.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each tree votes for a class. The final prediction is the
    /// class with the most votes (majority voting).</para>
    /// </remarks>
    public override Vector<T> Predict(Matrix<T> input)
    {
        if (ClassLabels is null)
        {
            throw new InvalidOperationException("Model has not been trained.");
        }

        // Majority vote over the trees (the first class wins ties)
        int rows = input.Rows;
        var features = Tensor<T>.FromMatrix(input);
        var allRows = Enumerable.Range(0, rows).ToArray();
        var votes = new Tensor<int>(new[] { rows, NumClasses });
        foreach (var tree in _trees)
        {
            var predicted = new int[rows];
            AssignPredictions(tree, features, allRows, predicted);
            votes = AddVotes(votes, predicted);
        }

        return MajorityVoteLabels(votes);
    }

    /// <summary>
    /// Gets prediction from a single tree.
    /// </summary>
    /// <param name="node">Tree root node.</param>
    /// <param name="x">Features [n_samples, n_features].</param>
    /// <param name="rows">The rows that reach this node.</param>
    /// <param name="predicted">Receives the predicted class index of every row.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Traverses the tree from root to leaf by comparing feature
    /// values to thresholds at each node.</para>
    /// </remarks>
    private void AssignPredictions(DecisionTreeNode node, Tensor<T> x, int[] rows, int[] predicted)
    {
        if (!DeepRecursion.HasRoom())
        {
            DeepRecursion.OnNewStack(() => AssignPredictions(node, x, rows, predicted));
            return;
        }

        if (rows.Length == 0)
        {
            return;
        }

        if (node.LeftChild is null || node.RightChild is null)
        {
            foreach (int i in rows)
            {
                predicted[i] = node.PredictedClass;
            }

            return;
        }

        var (left, right) = PartitionByThreshold(x, rows, node.FeatureIndex, node.Threshold);
        AssignPredictions(node.LeftChild, x, left, predicted);
        AssignPredictions(node.RightChild, x, right, predicted);
    }

    /// <summary>
    /// Creates a new instance with the specified parameters.
    /// </summary>
    /// <param name="parameters">Parameters (limited support).</param>
    /// <returns>New model instance.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Creates a new untrained model with same hyperparameters.</para>
    /// </remarks>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        return new BalancedRandomForestClassifier<T>(_nEstimators, _maxDepth, _maxFeatures,
            _minSamplesSplit, _minSamplesLeaf, _samplingStrategy, _bootstrap);
    }

    /// <summary>
    /// Gets feature importance based on split usage.
    /// </summary>
    /// <returns>Dictionary mapping feature names to importance scores.</returns>
    /// <remarks>
    /// <para><b>For Beginners:</b> Features that appear in more splits across all trees are
    /// considered more important. Values are normalized to sum to 1.</para>
    /// </remarks>
    public override Dictionary<string, T> GetFeatureImportance()
    {
        // Collect the feature of every split across all trees
        var splitFeatures = new List<int>();
        foreach (var tree in _trees)
        {
            CountFeatureUsage(tree, splitFeatures);
        }

        // Usage count per feature, normalized to sum to 1
        var importance = FeatureUsageFractions(splitFeatures, NumFeatures);

        var values = importance.ToArray();
        var result = new Dictionary<string, T>();
        for (int i = 0; i < NumFeatures; i++)
        {
            string name = FeatureNames is not null && i < FeatureNames.Length
                ? FeatureNames[i]
                : $"Feature_{i}";
            result[name] = values[i];
        }

        return result;
    }

    /// <summary>
    /// Counts feature usage in a tree.
    /// </summary>
    /// <param name="node">Tree node.</param>
    /// <param name="splitFeatures">Receives the feature index of every split.</param>
    /// <remarks>
    /// <para><b>For Beginners:</b> Recursively counts how many times each feature is used for splits.</para>
    /// </remarks>
    private void CountFeatureUsage(DecisionTreeNode node, List<int> splitFeatures)
    {
        if (!DeepRecursion.HasRoom())
        {
            DeepRecursion.OnNewStack(() => CountFeatureUsage(node, splitFeatures));
            return;
        }

        if (node.LeftChild is null || node.RightChild is null)
        {
            return;
        }

        splitFeatures.Add(node.FeatureIndex);
        CountFeatureUsage(node.LeftChild, splitFeatures);
        CountFeatureUsage(node.RightChild, splitFeatures);
    }

    private static Dictionary<string, object?> SerializeTreeNode(DecisionTreeNode node)
    {
        var dict = new Dictionary<string, object?>
        {
            ["FeatureIndex"] = node.FeatureIndex,
            ["Threshold"] = node.Threshold,
            ["PredictedClass"] = node.PredictedClass,
            ["ClassProbabilities"] = node.ClassProbabilities?.ToArray()
        };

        if (node.LeftChild is not null)
            dict["LeftChild"] = SerializeTreeNode(node.LeftChild);
        if (node.RightChild is not null)
            dict["RightChild"] = SerializeTreeNode(node.RightChild);

        return dict;
    }

    private static DecisionTreeNode DeserializeTreeNode(JObject jObj)
    {
        var node = new DecisionTreeNode
        {
            FeatureIndex = jObj["FeatureIndex"]?.ToObject<int>() ?? 0,
            Threshold = jObj["Threshold"] is JToken threshold
                ? threshold.ToObject<T>() ?? MathHelper.GetNumericOperations<T>().Zero
                : MathHelper.GetNumericOperations<T>().Zero,
            PredictedClass = jObj["PredictedClass"]?.ToObject<int>() ?? 0,
            ClassProbabilities = jObj["ClassProbabilities"]?.ToObject<T[]>() is T[] probabilities ? Vector<T>.Wrap(probabilities) : null
        };

        if (jObj["LeftChild"] is JObject leftObj)
            node.LeftChild = DeserializeTreeNode(leftObj);
        if (jObj["RightChild"] is JObject rightObj)
            node.RightChild = DeserializeTreeNode(rightObj);

        return node;
    }

    /// <summary>
    /// Internal decision tree node structure.
    /// </summary>
    /// <remarks>
    /// <para><b>For Beginners:</b> Each node either splits on a feature (internal node) or
    /// makes a prediction (leaf node).</para>
    /// </remarks>
    private class DecisionTreeNode
    {
        /// <summary>
        /// Feature index used for splitting.
        /// </summary>
        public int FeatureIndex { get; set; }

        /// <summary>
        /// Threshold value for the split.
        /// </summary>
        public T Threshold { get; set; } = MathHelper.GetNumericOperations<T>().Zero;

        /// <summary>
        /// Left child (values &lt;= threshold).
        /// </summary>
        public DecisionTreeNode? LeftChild { get; set; }

        /// <summary>
        /// Right child (values > threshold).
        /// </summary>
        public DecisionTreeNode? RightChild { get; set; }

        /// <summary>
        /// Predicted class for leaf nodes.
        /// </summary>
        public int PredictedClass { get; set; }

        /// <summary>
        /// Class probabilities for leaf nodes.
        /// </summary>
        public Vector<T>? ClassProbabilities { get; set; }
    }
}
