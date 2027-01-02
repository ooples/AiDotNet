using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Interpretability.Helpers;
using AiDotNet.LinearAlgebra;
using AiDotNet.Validation;

namespace AiDotNet.Interpretability.Explainers;

/// <summary>
/// TreeSHAP explainer for computing exact SHAP values for tree-based models.
/// Implements the exact O(TLD²) algorithm from the Lundberg paper.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> TreeSHAP is a fast, exact algorithm for computing SHAP values
/// specifically designed for tree-based models (decision trees, random forests, gradient boosting).
///
/// Unlike Kernel SHAP which approximates SHAP values through sampling, TreeSHAP computes
/// the exact Shapley values by efficiently traversing the tree structure.
///
/// Key advantages over Kernel SHAP:
/// - <b>Exact values</b>: No approximation, mathematically precise results
/// - <b>Fast</b>: O(TLD²) complexity where T=trees, L=leaves, D=depth
/// - <b>No background data needed</b>: Uses the tree structure itself
///
/// This implementation follows the algorithm from:
/// Lundberg, Lee, et al. "Consistent Individualized Feature Attribution for Tree Ensembles"
/// arXiv:1802.03888 (2018)
///
/// TreeSHAP satisfies important properties:
/// - <b>Local accuracy</b>: SHAP values sum to (prediction - expected_prediction)
/// - <b>Consistency</b>: If a feature's contribution increases, its SHAP value increases
/// - <b>Missingness</b>: Missing features get zero attribution
/// </para>
/// </remarks>
public class TreeSHAPExplainer<T> : ILocalExplainer<T, TreeSHAPExplanation<T>>, IGPUAcceleratedExplainer<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly DecisionTreeNode<T>? _singleTree;
    private readonly List<DecisionTreeNode<T>>? _ensemble;
    private readonly int _numFeatures;
    private readonly string[]? _featureNames;
    private readonly T _expectedValue;
    private GPUExplainerHelper<T>? _gpuHelper;

    /// <inheritdoc/>
    public string MethodName => "TreeSHAP";

    /// <inheritdoc/>
    public bool SupportsLocalExplanations => true;

    /// <inheritdoc/>
    public bool SupportsGlobalExplanations => true;

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When GPU acceleration is enabled, batch explanations are computed
    /// in parallel for multiple instances.
    /// </para>
    /// </remarks>
    public bool IsGPUAccelerated => _gpuHelper?.IsGPUEnabled ?? false;

    /// <inheritdoc/>
    public void SetGPUHelper(GPUExplainerHelper<T>? helper)
    {
        _gpuHelper = helper;
    }

    /// <summary>
    /// Initializes a new TreeSHAP explainer for a single decision tree.
    /// </summary>
    /// <param name="tree">The decision tree root node.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="expectedValue">Expected (baseline) prediction value.</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor when you have a single decision tree model.
    /// The expectedValue is typically the average prediction across your training data.
    /// </para>
    /// </remarks>
    public TreeSHAPExplainer(
        DecisionTreeNode<T> tree,
        int numFeatures,
        T expectedValue,
        string[]? featureNames = null)
    {
        Guard.NotNull(tree);
        _singleTree = tree;
        _ensemble = null;
        _numFeatures = numFeatures > 0 ? numFeatures : throw new ArgumentException("Number of features must be positive.", nameof(numFeatures));
        _expectedValue = expectedValue;
        _featureNames = featureNames;
    }

    /// <summary>
    /// Initializes a new TreeSHAP explainer for an ensemble of trees.
    /// </summary>
    /// <param name="trees">The collection of decision tree root nodes.</param>
    /// <param name="numFeatures">Number of input features.</param>
    /// <param name="expectedValue">Expected (baseline) prediction value.</param>
    /// <param name="featureNames">Optional names for features.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Use this constructor for Random Forests or Gradient Boosting models
    /// which use multiple trees. The ensemble's SHAP values are computed by averaging across all trees.
    /// </para>
    /// </remarks>
    public TreeSHAPExplainer(
        IEnumerable<DecisionTreeNode<T>> trees,
        int numFeatures,
        T expectedValue,
        string[]? featureNames = null)
    {
        Guard.NotNull(trees);
        _ensemble = trees.ToList();
        if (_ensemble.Count == 0)
            throw new ArgumentException("Ensemble must contain at least one tree.", nameof(trees));

        _singleTree = null;
        _numFeatures = numFeatures > 0 ? numFeatures : throw new ArgumentException("Number of features must be positive.", nameof(numFeatures));
        _expectedValue = expectedValue;
        _featureNames = featureNames;
    }

    /// <summary>
    /// Computes TreeSHAP values for an input instance.
    /// </summary>
    /// <param name="instance">The input instance to explain.</param>
    /// <returns>TreeSHAP explanation with feature attributions.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method computes how much each feature contributed to
    /// the prediction for this specific input, compared to the expected (average) prediction.
    ///
    /// - Positive SHAP value: feature pushed prediction higher than baseline
    /// - Negative SHAP value: feature pushed prediction lower than baseline
    /// - SHAP values sum to (prediction - expected_value)
    /// </para>
    /// </remarks>
    public TreeSHAPExplanation<T> Explain(Vector<T> instance)
    {
        if (instance.Length != _numFeatures)
            throw new ArgumentException($"Instance has {instance.Length} features but expected {_numFeatures}.");

        double[] shapValues;

        if (_singleTree is not null)
        {
            shapValues = ComputeTreeSHAP(_singleTree, instance);
        }
        else
        {
            // Average SHAP values across ensemble
            shapValues = new double[_numFeatures];

            foreach (var tree in (_ensemble ?? throw new InvalidOperationException("_ensemble is null where it is required.")))
            {
                var treeShap = ComputeTreeSHAP(tree, instance);
                for (int i = 0; i < _numFeatures; i++)
                {
                    shapValues[i] += treeShap[i];
                }
            }

            // Average across trees
            double invNumTrees = 1.0 / _ensemble.Count;
            for (int i = 0; i < _numFeatures; i++)
            {
                shapValues[i] *= invNumTrees;
            }
        }

        // Compute prediction
        T prediction = PredictInstance(instance);

        // Convert to T
        var shapVector = new Tensor<double>(shapValues, new[] { _numFeatures }).Cast<T>().ToVector();

        return new TreeSHAPExplanation<T>
        {
            ShapValues = shapVector,
            ExpectedValue = _expectedValue,
            Prediction = prediction,
            Instance = instance,
            FeatureNames = _featureNames ?? Enumerable.Range(0, _numFeatures).Select(i => $"Feature {i}").ToArray()
        };
    }

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> When GPU acceleration is enabled, batch explanations are computed
    /// in parallel for improved performance on large datasets.
    /// </para>
    /// </remarks>
    public TreeSHAPExplanation<T>[] ExplainBatch(Matrix<T> instances)
    {
        var explanations = new TreeSHAPExplanation<T>[instances.Rows];

        if (_gpuHelper != null && _gpuHelper.IsGPUEnabled && instances.Rows > 1)
        {
            Parallel.For(0, instances.Rows, new ParallelOptions
            {
                MaxDegreeOfParallelism = _gpuHelper.MaxParallelism
            }, i =>
            {
                explanations[i] = Explain(instances.GetRow(i));
            });
        }
        else
        {
            for (int i = 0; i < instances.Rows; i++)
            {
                explanations[i] = Explain(instances.GetRow(i));
            }
        }

        return explanations;
    }

    /// <summary>
    /// One element of the unique feature path of TreeSHAP.
    /// </summary>
    private struct PathElement
    {
        public int FeatureIndex;
        public double ZeroFraction;
        public double OneFraction;
        public double Weight;
    }

    /// <summary>
    /// Exact TreeSHAP for one tree: Algorithm 2 of Lundberg, Erion and Lee (2018), "Consistent Individualized Feature
    /// Attribution for Tree Ensembles" (EXTEND, UNWIND and the unwound sum), as shap's tree_shap_recursive runs it.
    /// The values add up to f(x) minus the cover-weighted mean leaf value of the tree.
    /// </summary>
    private double[] ComputeTreeSHAP(DecisionTreeNode<T> tree, Vector<T> instance)
    {
        var shapValues = new double[_numFeatures];
        double[] x = instance.AsTensor().Cast<double>().ToArray();

        // The open nodes are kept here and not on the thread's stack, which a tree without a depth limit can outgrow.
        var pending = new Stack<ShapVisit>();
        pending.Push(new ShapVisit(tree, new PathElement[1], 0, 1.0, 1.0, -1));
        while (pending.Count > 0) VisitNode(pending.Pop(), x, shapValues, pending);
        return shapValues;
    }

    private readonly record struct ShapVisit(DecisionTreeNode<T> Node, PathElement[] ParentPath, int UniqueDepth,
        double ZeroFraction, double OneFraction, int FeatureIndex);

    private void VisitNode(ShapVisit visit, double[] x, double[] shapValues, Stack<ShapVisit> pending)
    {
        var (node, parentPath, uniqueDepth, parentZeroFraction, parentOneFraction, parentFeatureIndex) = visit;

        // Each node works on its own copy of the path, one element longer than its parent's.
        var path = new PathElement[uniqueDepth + 1];
        Array.Copy(parentPath, path, Math.Min(uniqueDepth, parentPath.Length));
        ExtendPath(path, uniqueDepth, parentZeroFraction, parentOneFraction, parentFeatureIndex);

        if (node.IsLeaf || (node.Left is null && node.Right is null))
        {
            double leafValue = NumOps.ToDouble(node.Prediction);
            for (int i = 1; i <= uniqueDepth; i++)
            {
                double weight = UnwoundPathSum(path, uniqueDepth, i);
                var element = path[i];
                shapValues[element.FeatureIndex] += weight * (element.OneFraction - element.ZeroFraction) * leafValue;
            }

            return;
        }

        int splitFeature = node.FeatureIndex;
        bool goesLeft = x[splitFeature] <= NumOps.ToDouble(node.SplitValue)
            || (node.MissingGoesLeft && double.IsNaN(x[splitFeature]));
        var hot = goesLeft ? node.Left : node.Right;
        var cold = goesLeft ? node.Right : node.Left;
        double total = node.LeftSampleCount + node.RightSampleCount;
        double leftFraction = total > 0 ? node.LeftSampleCount / total : 0.5;
        double hotZeroFraction = goesLeft ? leftFraction : 1.0 - leftFraction;
        double coldZeroFraction = 1.0 - hotZeroFraction;

        // A feature already on the path is unwound first and re-extended with the product of its fractions.
        double incomingZeroFraction = 1.0, incomingOneFraction = 1.0;
        int pathIndex = 1;
        while (pathIndex <= uniqueDepth && path[pathIndex].FeatureIndex != splitFeature) pathIndex++;
        if (pathIndex <= uniqueDepth)
        {
            incomingZeroFraction = path[pathIndex].ZeroFraction;
            incomingOneFraction = path[pathIndex].OneFraction;
            UnwindPath(path, uniqueDepth, pathIndex);
            uniqueDepth--;
        }

        // A branch with zero zero-fraction and zero one-fraction contributes nothing to any attribution, and entering it
        // would let a later UNWIND of a repeated feature divide 0 by 0: skip it. A zero-cover hot branch still carries
        // the instance (one-fraction nonzero) and is entered.
        double hotZero = hotZeroFraction * incomingZeroFraction, coldZero = coldZeroFraction * incomingZeroFraction;
        // The hot branch is pushed last, so it is visited first.
        if (cold is not null && coldZero != 0.0)
            pending.Push(new ShapVisit(cold, path, uniqueDepth + 1, coldZero, 0.0, splitFeature));
        if (hot is not null && (hotZero != 0.0 || incomingOneFraction != 0.0))
            pending.Push(new ShapVisit(hot, path, uniqueDepth + 1, hotZero, incomingOneFraction, splitFeature));
    }

    /// <summary>EXTEND: appends a feature to the path and updates the permutation weights.</summary>
    private static void ExtendPath(PathElement[] path, int uniqueDepth, double zeroFraction, double oneFraction, int featureIndex)
    {
        path[uniqueDepth] = new PathElement
        {
            FeatureIndex = featureIndex,
            ZeroFraction = zeroFraction,
            OneFraction = oneFraction,
            Weight = uniqueDepth == 0 ? 1.0 : 0.0,
        };

        for (int i = uniqueDepth - 1; i >= 0; i--)
        {
            path[i + 1].Weight += oneFraction * path[i].Weight * (i + 1) / (uniqueDepth + 1);
            path[i].Weight = zeroFraction * path[i].Weight * (uniqueDepth - i) / (uniqueDepth + 1);
        }
    }

    /// <summary>UNWIND: removes the feature at <paramref name="pathIndex"/>, undoing its EXTEND.</summary>
    private static void UnwindPath(PathElement[] path, int uniqueDepth, int pathIndex)
    {
        double oneFraction = path[pathIndex].OneFraction;
        double zeroFraction = path[pathIndex].ZeroFraction;
        double nextOnePortion = path[uniqueDepth].Weight;

        for (int i = uniqueDepth - 1; i >= 0; i--)
        {
            if (oneFraction != 0)
            {
                double previous = path[i].Weight;
                path[i].Weight = nextOnePortion * (uniqueDepth + 1) / ((i + 1) * oneFraction);
                nextOnePortion = previous - path[i].Weight * zeroFraction * (uniqueDepth - i) / (uniqueDepth + 1);
            }
            else
            {
                path[i].Weight = path[i].Weight * (uniqueDepth + 1) / (zeroFraction * (uniqueDepth - i));
            }
        }

        for (int i = pathIndex; i < uniqueDepth; i++)
        {
            path[i].FeatureIndex = path[i + 1].FeatureIndex;
            path[i].ZeroFraction = path[i + 1].ZeroFraction;
            path[i].OneFraction = path[i + 1].OneFraction;
        }
    }

    /// <summary>The total permutation weight of the path with the feature at <paramref name="pathIndex"/> unwound.</summary>
    private static double UnwoundPathSum(PathElement[] path, int uniqueDepth, int pathIndex)
    {
        double oneFraction = path[pathIndex].OneFraction;
        double zeroFraction = path[pathIndex].ZeroFraction;
        double nextOnePortion = path[uniqueDepth].Weight;
        double total = 0;

        for (int i = uniqueDepth - 1; i >= 0; i--)
        {
            if (oneFraction != 0)
            {
                double weight = nextOnePortion * (uniqueDepth + 1) / ((i + 1) * oneFraction);
                total += weight;
                nextOnePortion = path[i].Weight - weight * zeroFraction * ((uniqueDepth - i) / (double)(uniqueDepth + 1));
            }
            else if (zeroFraction != 0)
            {
                total += path[i].Weight / zeroFraction / ((uniqueDepth - i) / (double)(uniqueDepth + 1));
            }
        }

        return total;
    }

    /// <summary>
    /// Predicts the output for an instance using the tree(s).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This traverses the tree following the instance's feature values
    /// to reach a leaf node, then returns that leaf's prediction value.
    /// For ensembles, it averages predictions across all trees.
    /// </para>
    /// </remarks>
    private T PredictInstance(Vector<T> instance)
    {
        if (_singleTree is not null)
        {
            return PredictTree(_singleTree, instance);
        }
        else
        {
            var ensemble = _ensemble ?? throw new InvalidOperationException("_ensemble is null where it is required.");
            var treePredictions = new Vector<T>(ensemble.Select(tree => PredictTree(tree, instance)));
            return AiDotNetEngine.Current.Mean(treePredictions);
        }
    }

    /// <summary>
    /// Predicts the output for a single tree.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Starting at the root, we follow the tree by comparing
    /// feature values to split thresholds. At each internal node, we go left if the
    /// feature value is less than or equal to the threshold, otherwise right.
    /// We continue until reaching a leaf, which contains the prediction.
    /// </para>
    /// </remarks>
    private T PredictTree(DecisionTreeNode<T> node, Vector<T> instance)
    {
        double[] x = instance.AsTensor().Cast<double>().ToArray();
        return TraverseTree(node, x);
    }

    private static T TraverseTree(DecisionTreeNode<T> node, double[] x)
    {
        if (node.IsLeaf)
            return node.Prediction;

        double featureValue = x[node.FeatureIndex];
        double splitValue = NumOps.ToDouble(node.SplitValue);

        if (featureValue <= splitValue || (node.MissingGoesLeft && double.IsNaN(featureValue)))
        {
            return node.Left is null ? node.Prediction : TraverseTree(node.Left, x);
        }

        return node.Right is null ? node.Prediction : TraverseTree(node.Right, x);
    }
}

/// <summary>
/// Represents the result of a TreeSHAP analysis.
/// </summary>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class TreeSHAPExplanation<T> : AiDotNet.Interpretability.IFeatureAttribution<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Gets or sets the SHAP values for each feature.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These values show how much each feature contributed to pushing
    /// the prediction away from the expected (baseline) value.
    /// - Positive value: feature increased the prediction
    /// - Negative value: feature decreased the prediction
    /// - Sum of all SHAP values = Prediction - ExpectedValue
    /// </para>
    /// </remarks>
    public Vector<T> ShapValues { get; set; } = new Vector<T>(0);

    /// <inheritdoc />
    public Vector<T> GetFeatureAttributions() => ShapValues;

    /// <summary>
    /// Gets or sets the expected (baseline) prediction value.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This is the average prediction the model would make if we
    /// didn't know any feature values - essentially the model's "default" prediction.
    /// SHAP values explain how knowing feature values changes this default.
    /// </para>
    /// </remarks>
    public required T ExpectedValue { get; set; }

    /// <summary>
    /// Gets or sets the actual prediction for this instance.
    /// </summary>
    public required T Prediction { get; set; }

    /// <summary>
    /// Gets or sets the input instance.
    /// </summary>
    public Vector<T> Instance { get; set; } = new Vector<T>(0);

    /// <summary>
    /// Gets or sets the feature names.
    /// </summary>
    public string[] FeatureNames { get; set; } = Array.Empty<string>();

    /// <summary>
    /// Gets attributions sorted by absolute value (most important first).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This returns features sorted by how much they affected
    /// the prediction, regardless of direction. Features at the top had the biggest
    /// impact (either positive or negative).
    /// </para>
    /// </remarks>
    public List<(string name, T value, T shapValue)> GetSortedAttributions()
    {
        var shapArr = ShapValues.ToArray();
        var instArr = Instance.ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(
            AiDotNetEngine.Current.TensorAbs(Tensor<T>.FromVector(ShapValues)));
        var result = new List<(string name, T value, T shapValue)>(order.Length);
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            result.Add((FeatureNames[idx], instArr[idx], shapArr[idx]));
        }
        return result;
    }

    /// <summary>
    /// Gets features that pushed the prediction higher.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These are the features that made the prediction higher
    /// than the baseline. They "contributed positively" to the final prediction.
    /// </para>
    /// </remarks>
    public List<(string name, T value, T shapValue)> GetPositiveContributions()
    {
        var shapArr = ShapValues.ToArray();
        var instArr = Instance.ToArray();
        var engine = AiDotNetEngine.Current;
        var shapTensor = Tensor<T>.FromVector(ShapValues);
        var posFlags = engine.TensorGreaterThan(shapTensor, NumOps.Zero).Cast<int>().ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(engine.TensorAbs(shapTensor));
        var result = new List<(string name, T value, T shapValue)>();
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            if (posFlags[idx] != 0)
                result.Add((FeatureNames[idx], instArr[idx], shapArr[idx]));
        }
        return result;
    }

    /// <summary>
    /// Gets features that pushed the prediction lower.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> These are the features that made the prediction lower
    /// than the baseline. They "contributed negatively" to the final prediction.
    /// </para>
    /// </remarks>
    public List<(string name, T value, T shapValue)> GetNegativeContributions()
    {
        var shapArr = ShapValues.ToArray();
        var instArr = Instance.ToArray();
        var engine = AiDotNetEngine.Current;
        var shapTensor = Tensor<T>.FromVector(ShapValues);
        var negFlags = engine.TensorLessThan(shapTensor, NumOps.Zero).Cast<int>().ToArray();
        var order = ExplainerTensorOps<T>.StableDescendingOrder(engine.TensorNegate(shapTensor));
        var result = new List<(string name, T value, T shapValue)>();
        for (int i = 0; i < order.Length; i++)
        {
            int idx = order[i];
            if (negFlags[idx] != 0)
                result.Add((FeatureNames[idx], instArr[idx], shapArr[idx]));
        }
        return result;
    }

    /// <summary>
    /// Verifies that SHAP values sum to (prediction - expected_value).
    /// </summary>
    /// <returns>The sum error (should be close to zero for exact TreeSHAP).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> One of the key properties of SHAP values is that they should
    /// add up to the difference between the actual prediction and the expected prediction.
    /// This method checks that property - a small error indicates correct computation.
    /// </para>
    /// </remarks>
    public T GetSumError()
    {
        T shapSum = AiDotNetEngine.Current.Sum(ShapValues);
        T expectedDiff = NumOps.Subtract(Prediction, ExpectedValue);
        return NumOps.Abs(NumOps.Subtract(shapSum, expectedDiff));
    }

    /// <summary>
    /// Returns a human-readable summary.
    /// </summary>
    public override string ToString()
    {
        var lines = new List<string>
        {
            "TreeSHAP Explanation:",
            $"  Expected value: {ExpectedValue:F4}",
            $"  Prediction: {Prediction:F4}",
            $"  Sum error: {GetSumError():F6} (should be ~0 for exact TreeSHAP)",
            "",
            "Top Positive Contributions:"
        };

        var positive = GetPositiveContributions().Take(5);
        foreach (var (name, value, shap) in positive)
        {
            lines.Add($"  {name} = {value:F4}: +{shap:F4}");
        }

        lines.Add("");
        lines.Add("Top Negative Contributions:");

        var negative = GetNegativeContributions().Take(5);
        foreach (var (name, value, shap) in negative)
        {
            lines.Add($"  {name} = {value:F4}: {shap:F4}");
        }

        return string.Join(Environment.NewLine, lines);
    }
}
