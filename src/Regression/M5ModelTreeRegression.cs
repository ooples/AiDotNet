using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Regression;

/// <summary>
/// Represents an M5 model tree for regression problems, combining decision tree structure with linear models at the leaves.
/// </summary>
/// <remarks>
/// <para>
/// The M5 model tree is an advanced regression technique that combines the benefits of decision trees and linear regression.
/// Instead of using a single value at each leaf node (as in standard regression trees), M5 model trees fit linear regression
/// models at each leaf. This allows the tree to capture both global patterns through its structure and local patterns through
/// the linear models, often resulting in more accurate predictions compared to standard regression trees.
/// </para>
/// <para><b>For Beginners:</b> An M5 model tree is like a smart decision-making system for predicting numbers.
/// 
/// Think of it like a flowchart for home price prediction:
/// - The tree asks questions about the home (Is it bigger than 2000 sq ft? Is it in neighborhood A?)
/// - Based on the answers, you follow different paths down the tree
/// - When you reach the end (a leaf), instead of getting a single price value, you get a mini-calculator (linear model)
/// - This mini-calculator uses the home's features to make a more precise prediction for that specific group of homes
/// 
/// For example, for small homes in urban areas, the price might depend more on location,
/// while for large homes in suburbs, the number of bathrooms might be more important.
/// The M5 model tree captures these different patterns for different groups of data.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// // Create an M5 model tree with linear models at leaves
/// var options = new M5ModelTreeOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train tree structure with linear regression at each leaf
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new M5ModelTree&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict using the appropriate leaf's linear model
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations, typically float or double.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelCategory(ModelCategory.Linear)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Learning with Continuous Classes", "https://doi.org/10.1007/BF00153760", Year = 1992, Authors = "J. Ross Quinlan")]
public partial class M5ModelTree<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <summary>
    /// The configuration options for the M5 model tree algorithm.
    /// </summary>
    /// <remarks>
    /// <para>
    /// These options control the behavior of the M5 model tree during training and prediction, including parameters
    /// such as the maximum tree depth, minimum number of instances per leaf, pruning settings, and whether to use
    /// linear regression models at the leaves.
    /// </para>
    /// <para><b>For Beginners:</b> These are the settings that control how the tree grows and makes predictions.
    /// 
    /// Key settings include:
    /// - How deep the tree can grow (MaxDepth)
    /// - How many data points must be in each leaf (MinInstancesPerLeaf)
    /// - Whether to simplify the tree after building it (UsePruning)
    /// - Whether to use mini-calculators (linear models) at the leaves
    /// 
    /// These settings help balance between a model that fits your training data perfectly
    /// and one that will work well on new, unseen data.
    /// </para>
    /// </remarks>
    private readonly M5ModelTreeOptions _options;

    private readonly IRegularization<T, Matrix<T>, Vector<T>> _regularization;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new instance of the <see cref="M5ModelTree{T}"/> class with optional custom options and regularization.
    /// </summary>
    /// <param name="options">Custom options for the M5 model tree algorithm. If null, default options are used.</param>
    /// <param name="regularization">Regularization method to prevent overfitting. If null, no regularization is applied.</param>
    /// <remarks>
    /// <para>
    /// This constructor creates a new M5 model tree with the specified options and regularization. If no options are provided,
    /// default values are used. Regularization helps prevent overfitting by penalizing complex models.
    /// </para>
    /// <para><b>For Beginners:</b> This creates a new M5 model tree with your chosen settings.
    /// 
    /// When creating an M5 model tree:
    /// - You can provide custom settings (options) or use the defaults
    /// - You can add regularization, which helps prevent the model from memorizing the training data too closely
    /// 
    /// Regularization is like adding guardrails that prevent the model from becoming too complex
    /// or fitting too closely to the training data, which helps it perform better on new data.
    /// </para>
    /// </remarks>
    public M5ModelTree(M5ModelTreeOptions? options = null, IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options)
    {
        _options = options ?? new M5ModelTreeOptions();
        _regularization = regularization ?? new NoRegularization<T, Matrix<T>, Vector<T>>();
    }

    /// <summary>
    /// Per leaf, in depth-first order, the smoothed linear model <c>[intercept, coefficient_0, ...]</c> it predicts with.
    /// </summary>
    private List<Vector<T>> _leafModels = new List<Vector<T>>();

    /// <inheritdoc/>
    /// <remarks>
    /// With <see cref="AsyncDecisionTreeRegressionBase{T}.UseSoftTree"/> set, a row reaches every leaf with the
    /// product of the sigmoid gates on its path and the prediction is the gate-weighted sum of the leaves' smoothed
    /// linear models, so it varies smoothly across a split instead of jumping between two linear models.
    /// </remarks>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    private protected override Action<AiDotNet.Models.ModelStateRegistry<T>>? EarlierState => state =>
    {
        state.ResetWhenAbsent("M5ModelTree._leafModels", () => _leafModels = new List<Vector<T>>());
    };

    /// <summary>The models of 0.236.1 and earlier sat on the leaves; this version keeps them in leaf order.</summary>
    private protected override void RestoreEarlierVersion()
    {
        var leaves = new Dictionary<DecisionTreeNode<T>, int>();
        NumberLeaves(Root, leaves);
        // Files from after 0.236.1 can lack the header too, but have the models in leaf order: they need no change.
        if (_leafModels.Count > 0)
        {
            if (_leafModels.Count != leaves.Count || _leafModels.Any(model => model.Length != FeatureImportances.Length + 1))
                throw new System.IO.InvalidDataException("The saved leaf models do not match the tree's leaves or features.");
            return;
        }

        _leafModels = leaves.OrderBy(leaf => leaf.Value).Select(leaf =>
        {
            var model = new T[FeatureImportances.Length + 1];
            model[0] = leaf.Key.Prediction;
            if (_options.UseLinearRegressionAtLeaves && leaf.Key.LinearModel is { } linear)
            {
                model[0] = linear.Intercept;
                linear.Coefficients.AsSpan().CopyTo(model.AsSpan(1));
            }

            return new Vector<T>(model);
        }).ToList();
    }

    /// <summary>Training-time facts about one node of the growing tree.</summary>
    private sealed class M5NodeInfo
    {
        public int[] Rows = Array.Empty<int>();
        public SortedSet<int> SubtreeAttributes = new SortedSet<int>();
        public double[] Model = Array.Empty<double>();
        public double ModelError;
    }

    /// <summary>
    /// Trains the M5 model tree (Quinlan 1992) on the provided data.
    /// </summary>
    /// <param name="x">The feature matrix.</param>
    /// <param name="y">The target vector.</param>
    /// <returns>A task that represents the asynchronous training operation.</returns>
    /// <remarks>
    /// <para>
    /// <b>Growing.</b> A node splits on the feature and midpoint threshold that maximize the standard deviation
    /// reduction <c>SDR = sd(T) - sum_i |T_i| / |T| sd(T_i)</c> (population standard deviations) over splits leaving at
    /// least <see cref="M5ModelTreeOptions.MinInstancesPerLeaf"/> cases on each side; it stays a leaf when no such split
    /// reduces the deviation, when its deviation is below 5% of the root's, or at <see cref="DecisionTreeOptions.MaxDepth"/>.
    /// </para>
    /// <para>
    /// <b>Models.</b> Every node gets a least-squares linear model of its cases on the attributes tested in its subtree
    /// (none at a leaf, so a grown leaf predicts its mean), simplified by greedily dropping the attribute whose removal
    /// most lowers the estimated error <c>(n + v) / (n - v) * mean|residual|</c> (v = parameters) while that error
    /// falls. With <see cref="M5ModelTreeOptions.UseLinearRegressionAtLeaves"/> off every model is the node mean.
    /// </para>
    /// <para>
    /// <b>Pruning.</b> Bottom-up, a subtree is replaced by its node's model when the model's estimated error is at most
    /// (1 + <see cref="M5ModelTreeOptions.PruningFactor"/>) times the subtree's (the case-weighted error of its
    /// children); a factor of 0 is Quinlan's rule.
    /// </para>
    /// <para>
    /// <b>Smoothing.</b> A leaf's value is passed up to the root, at each step blended with the parent's model as
    /// <c>(n * PV + k * M) / (n + k)</c>, n the cases at the child and k = <see cref="M5ModelTreeOptions.SmoothingConstant"/>.
    /// All the models are linear, so each leaf's smoothed prediction is itself one linear model, stored per leaf.
    /// </para>
    /// </remarks>
    public override Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException(
                $"Target count ({y.Length}) must match the number of feature rows ({x.Rows}).", nameof(y));
        }

        var columns = DecisionTreeRegression<T>.ToColumns(x);
        var target = DecisionTreeRegression<T>.ToDoubles(y);
        var rows = Enumerable.Range(0, x.Rows).ToArray();
        var info = new Dictionary<DecisionTreeNode<T>, M5NodeInfo>();
        double rootDeviation = Deviation(target, rows);

        Root = Grow(columns, target, rows, 0, rootDeviation, info);
        foreach (var pair in info)
        {
            FitNodeModel(columns, target, pair.Value);
        }

        if (_options.UsePruning)
        {
            Prune(Root, info);
        }

        _leafModels = new List<Vector<T>>();
        CompileLeaves(Root, info, null, x.Columns);
        RecordColumnSpreads(columns);
        CalculateFeatureImportancesAsync(x.Columns).GetAwaiter().GetResult();
        return Task.CompletedTask;
    }

    /// <summary>
    /// Generates predictions: each row follows the tree (values not above a threshold go left) to a leaf and takes the
    /// leaf's smoothed linear model.
    /// </summary>
    /// <param name="input">The rows to predict.</param>
    /// <returns>A task containing the predictions.</returns>
    public override Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        var leafNumbers = new Dictionary<DecisionTreeNode<T>, int>();
        NumberLeaves(Root, leafNumbers);
        var models = _leafModels.Select(model => DecisionTreeRegression<T>.ToDoubles(model)).ToArray();
        var columns = DecisionTreeRegression<T>.ToColumns(input);
        var result = PredictRows(columns, input.Rows, leafNumbers, models);
        return Task.FromResult(new Vector<T>(result.Select(NumOps.FromDouble)));
    }

    [AiDotNet.Attributes.ScalarKernel("A tree walk compares one feature per level per row, then evaluates one small linear model; there is no array operation to vectorize.")]
    private double[] PredictRows(double[][] columns, int rows, Dictionary<DecisionTreeNode<T>, int> leafNumbers, double[][] models)
    {
        var result = new double[rows];
        if (UseSoftTree)
        {
            GateTemperatures gates = SoftOptions.Gates();
            for (int r = 0; r < rows; r++)
            {
                result[r] = SoftPredictRow(Root, columns, r, leafNumbers, models, gates);
            }

            return result;
        }

        for (int r = 0; r < rows; r++)
        {
            var node = Root;
            while (node != null && !node.IsLeaf)
            {
                node = columns[node.FeatureIndex][r] <= NumOps.ToDouble(node.SplitValue) ? node.Left : node.Right;
            }

            if (node is null || !leafNumbers.TryGetValue(node, out int leaf) || leaf >= models.Length)
            {
                throw new InvalidOperationException("The model tree has not been trained.");
            }

            var model = models[leaf];
            double value = model[0];
            for (int j = 0; j < columns.Length; j++) value += model[j + 1] * columns[j][r];
            result[r] = value;
        }

        return result;
    }

    /// <summary>
    /// The soft-tree prediction of row <paramref name="r"/>: each child of a split weighted by its sigmoid gate, each
    /// leaf contributing its linear model.
    /// </summary>
    private double SoftPredictRow(
        DecisionTreeNode<T>? node, double[][] columns, int r, Dictionary<DecisionTreeNode<T>, int> leafNumbers,
        double[][] models, GateTemperatures gates)
    {
        if (node is null)
        {
            throw new InvalidOperationException("The model tree has not been trained.");
        }

        if (node.IsLeaf)
        {
            if (!leafNumbers.TryGetValue(node, out int leaf) || leaf >= models.Length)
            {
                throw new InvalidOperationException("The model tree has not been trained.");
            }

            var model = models[leaf];
            double value = model[0];
            for (int j = 0; j < columns.Length; j++) value += model[j + 1] * columns[j][r];
            return value;
        }

        double left = SoftSplit.LeftWeight(
            NumOps.ToDouble(node.SplitValue), columns[node.FeatureIndex][r], gates.Of(node.FeatureIndex), missingGoesLeft: false);
        double result = 0.0;
        if (left > 0) result += left * SoftPredictRow(node.Left, columns, r, leafNumbers, models, gates);
        if (left < 1) result += (1.0 - left) * SoftPredictRow(node.Right, columns, r, leafNumbers, models, gates);
        return result;
    }

    private static void NumberLeaves(DecisionTreeNode<T>? node, Dictionary<DecisionTreeNode<T>, int> numbers)
    {
        if (node is null) return;
        if (node.IsLeaf)
        {
            numbers[node] = numbers.Count;
            return;
        }

        NumberLeaves(node.Left, numbers);
        NumberLeaves(node.Right, numbers);
    }

    /// <summary>Population standard deviation of the targets of the given rows.</summary>
    private static double Deviation(double[] y, int[] rows)
    {
        if (rows.Length == 0) return 0.0;
        double mean = rows.Average(r => y[r]);
        return Math.Sqrt(rows.Sum(r => (y[r] - mean) * (y[r] - mean)) / rows.Length);
    }

    private DecisionTreeNode<T> Grow(
        double[][] columns, double[] y, int[] rows, int depth, double rootDeviation, Dictionary<DecisionTreeNode<T>, M5NodeInfo> info)
    {
        BuildCancellation.ThrowIfRequested();
        var nodeInfo = new M5NodeInfo { Rows = rows };
        int minLeaf = Math.Max(1, _options.MinInstancesPerLeaf);
        double deviation = Deviation(y, rows);
        int feature = -1;
        double threshold = 0.0, best = 0.0;
        if (depth < _options.MaxDepth && rows.Length >= 2 * minLeaf && deviation >= 0.05 * rootDeviation)
        {
            for (int f = 0; f < columns.Length; f++)
            {
                var (sdr, split) = BestSdrSplit(columns[f], y, rows, deviation, minLeaf);
                if (sdr > best)
                {
                    best = sdr;
                    feature = f;
                    threshold = split;
                }
            }
        }

        DecisionTreeNode<T> node;
        if (feature < 0)
        {
            node = new DecisionTreeNode<T>(NumOps.FromDouble(rows.Average(r => y[r]))) { IsLeaf = true };
        }
        else
        {
            var column = columns[feature];
            node = new DecisionTreeNode<T>(feature, NumOps.FromDouble(threshold))
            {
                Left = Grow(columns, y, rows.Where(r => column[r] <= threshold).ToArray(), depth + 1, rootDeviation, info),
                Right = Grow(columns, y, rows.Where(r => column[r] > threshold).ToArray(), depth + 1, rootDeviation, info)
            };
            nodeInfo.SubtreeAttributes.Add(feature);
            nodeInfo.SubtreeAttributes.UnionWith(info[node.Left].SubtreeAttributes);
            nodeInfo.SubtreeAttributes.UnionWith(info[node.Right].SubtreeAttributes);
        }

        info[node] = nodeInfo;
        return node;
    }

    /// <summary>The largest standard deviation reduction over one feature's admissible midpoint splits (first on ties).</summary>
    private static (double Sdr, double Threshold) BestSdrSplit(double[] column, double[] y, int[] rows, double deviation, int minLeaf)
    {
        int n = rows.Length;
        var order = rows.OrderBy(r => column[r]).ToArray();
        double totalSum = 0.0, totalSq = 0.0;
        foreach (int r in order) { totalSum += y[r]; totalSq += y[r] * y[r]; }
        double leftSum = 0.0, leftSq = 0.0, best = 0.0, threshold = 0.0;
        for (int k = 1; k < n; k++)
        {
            double v = y[order[k - 1]];
            leftSum += v;
            leftSq += v * v;
            double a = column[order[k - 1]], b = column[order[k]];
            if (!(a < b) || k < minLeaf || n - k < minLeaf) continue;
            double leftDev = Math.Sqrt(Math.Max(0.0, leftSq / k - (leftSum / k) * (leftSum / k)));
            double rightN = n - k, rightSum = totalSum - leftSum, rightSq = totalSq - leftSq;
            double rightDev = Math.Sqrt(Math.Max(0.0, rightSq / rightN - (rightSum / rightN) * (rightSum / rightN)));
            double sdr = deviation - (k / (double)n) * leftDev - (rightN / n) * rightDev;
            if (sdr > best)
            {
                best = sdr;
                threshold = a + (b - a) / 2.0;
            }
        }

        return (best, threshold);
    }

    /// <summary>Fits the node's linear model and simplifies it by greedy attribute elimination.</summary>
    private void FitNodeModel(double[][] columns, double[] y, M5NodeInfo node)
    {
        var attributes = _options.UseLinearRegressionAtLeaves ? node.SubtreeAttributes.ToList() : new List<int>();
        var (model, error) = FitAndScore(columns, y, node.Rows, attributes);
        while (attributes.Count > 0)
        {
            List<int>? bestSet = null;
            double[]? bestModel = null;
            double bestError = double.PositiveInfinity;
            foreach (int drop in attributes)
            {
                var reduced = attributes.Where(a => a != drop).ToList();
                var (candidate, candidateError) = FitAndScore(columns, y, node.Rows, reduced);
                if (candidateError < bestError)
                {
                    bestError = candidateError;
                    bestSet = reduced;
                    bestModel = candidate;
                }
            }

            if (bestSet is null || bestModel is null || !(bestError < error)) break;
            attributes = bestSet;
            model = bestModel;
            error = bestError;
        }

        node.Model = model;
        node.ModelError = error;
    }

    /// <summary>
    /// Least squares with an intercept on the given attributes; returns the full-width model
    /// <c>[intercept, coefficients...]</c> and its estimated error <c>(n + v) / (n - v) * mean|residual|</c>.
    /// </summary>
    private static (double[] Model, double Error) FitAndScore(double[][] columns, double[] y, int[] rows, List<int> attributes)
    {
        int n = rows.Length, v = attributes.Count + 1;
        var design = new double[n, v];
        var target = new double[n];
        for (int i = 0; i < n; i++)
        {
            design[i, 0] = 1.0;
            for (int a = 0; a < attributes.Count; a++) design[i, a + 1] = columns[attributes[a]][rows[i]];
            target[i] = y[rows[i]];
        }

        var beta = LeastSquares(design, target, n, v);
        var model = new double[columns.Length + 1];
        model[0] = beta[0];
        for (int a = 0; a < attributes.Count; a++) model[attributes[a] + 1] = beta[a + 1];

        double absolute = 0.0;
        for (int i = 0; i < n; i++)
        {
            double fitted = 0.0;
            for (int c = 0; c < v; c++) fitted += design[i, c] * beta[c];
            absolute += Math.Abs(target[i] - fitted);
        }

        double error = n > v ? (n + v) / (double)(n - v) * absolute / n : double.PositiveInfinity;
        return (model, error);
    }

    /// <summary>Least-squares solution of the n-by-v system by Householder QR.</summary>
    private static double[] LeastSquares(double[,] a, double[] b, int n, int v)
    {
        var r = (double[,])a.Clone();
        var q = (double[])b.Clone();
        int columnsUsed = Math.Min(n, v);
        for (int k = 0; k < columnsUsed; k++)
        {
            double norm = 0.0;
            for (int i = k; i < n; i++) norm += r[i, k] * r[i, k];
            norm = Math.Sqrt(norm);
            if (norm == 0.0) continue;
            double alpha = r[k, k] > 0 ? -norm : norm;
            var u = new double[n];
            for (int i = k; i < n; i++) u[i] = r[i, k];
            u[k] -= alpha;
            double uu = 0.0;
            for (int i = k; i < n; i++) uu += u[i] * u[i];
            if (uu == 0.0) continue;
            for (int c = k; c < v; c++)
            {
                double dot = 0.0;
                for (int i = k; i < n; i++) dot += u[i] * r[i, c];
                double scale = 2.0 * dot / uu;
                for (int i = k; i < n; i++) r[i, c] -= scale * u[i];
            }

            double qd = 0.0;
            for (int i = k; i < n; i++) qd += u[i] * q[i];
            double qs = 2.0 * qd / uu;
            for (int i = k; i < n; i++) q[i] -= qs * u[i];
        }

        var beta = new double[v];
        for (int k = columnsUsed - 1; k >= 0; k--)
        {
            double sum = q[k];
            for (int c = k + 1; c < v; c++) sum -= r[k, c] * beta[c];
            beta[k] = r[k, k] == 0.0 ? 0.0 : sum / r[k, k];
        }

        return beta;
    }

    /// <summary>Prunes bottom-up and returns the node's estimated error after pruning.</summary>
    private double Prune(DecisionTreeNode<T>? node, Dictionary<DecisionTreeNode<T>, M5NodeInfo> info)
    {
        BuildCancellation.ThrowIfRequested();
        if (node is null) return 0.0;
        var nodeInfo = info[node];
        if (node.IsLeaf || node.Left is null || node.Right is null)
        {
            return nodeInfo.ModelError;
        }

        double leftError = Prune(node.Left, info), rightError = Prune(node.Right, info);
        double leftN = info[node.Left].Rows.Length, rightN = info[node.Right].Rows.Length;
        double subtreeError = (leftN * leftError + rightN * rightError) / (leftN + rightN);
        if (nodeInfo.ModelError <= (1.0 + _options.PruningFactor) * subtreeError)
        {
            node.Left = null;
            node.Right = null;
            node.IsLeaf = true;
            return nodeInfo.ModelError;
        }

        return subtreeError;
    }

    /// <summary>
    /// Collects every leaf's smoothed model in depth-first order. <paramref name="ancestors"/> holds, from the root down,
    /// each ancestor's model and the case count of the child the path continues into.
    /// </summary>
    private void CompileLeaves(DecisionTreeNode<T>? node, Dictionary<DecisionTreeNode<T>, M5NodeInfo> info,
        List<(double[] Model, int ChildCount)>? ancestors, int featureCount)
    {
        if (node is null) return;
        ancestors ??= new List<(double[] Model, int ChildCount)>();
        var nodeInfo = info[node];
        if (node.IsLeaf || node.Left is null || node.Right is null)
        {
            var value = (double[])nodeInfo.Model.Clone();
            double k = _options.SmoothingConstant;
            for (int i = ancestors.Count - 1; i >= 0 && k > 0; i--)
            {
                var (parent, n) = ancestors[i];
                for (int c = 0; c < value.Length; c++) value[c] = (n * value[c] + k * parent[c]) / (n + k);
            }

            node.Prediction = NumOps.FromDouble(value[0]);
            _leafModels.Add(new Vector<T>(value.Select(NumOps.FromDouble)));
            return;
        }

        ancestors.Add((nodeInfo.Model, info[node.Left].Rows.Length));
        CompileLeaves(node.Left, info, ancestors, featureCount);
        ancestors[ancestors.Count - 1] = (nodeInfo.Model, info[node.Right].Rows.Length);
        CompileLeaves(node.Right, info, ancestors, featureCount);
        ancestors.RemoveAt(ancestors.Count - 1);
    }

    /// <summary>
    /// Asynchronously calculates the importance of each feature in the model.
    /// </summary>
    /// <param name="featureCount">The total number of features.</param>
    /// <returns>A task representing the asynchronous operation.</returns>
    /// <remarks>
    /// <para>
    /// This method calculates the importance of each feature in the decision tree by assigning weights to nodes based on
    /// their position in the tree. Features used closer to the root receive higher importance scores. The resulting
    /// feature importance values are normalized to sum to 1.
    /// </para>
    /// <para><b>For Beginners:</b> This method figures out which features are most important for predictions.
    /// 
    /// The process:
    /// - It examines the whole tree structure
    /// - Features used near the top of the tree (root) are considered more important
    /// - Features used multiple times throughout the tree gain importance
    /// - The values are adjusted so they add up to 1 (or 100%)
    /// 
    /// This helps you understand which factors have the biggest impact on predictions.
    /// For example, you might learn that for house prices, location affects the prediction
    /// more than the number of bedrooms.
    /// </para>
    /// </remarks>
    protected override async Task CalculateFeatureImportancesAsync(int featureCount)
    {
        FeatureImportances = new Vector<T>(featureCount);
        await CalculateFeatureImportancesRecursiveAsync(Root, NumOps.One).ConfigureAwait(false);
        FeatureImportances = FeatureImportances.Divide(FeatureImportances.Sum());
    }

    /// <summary>
    /// Recursively calculates feature importances throughout the tree.
    /// </summary>
    /// <param name="node">The current node being evaluated.</param>
    /// <param name="weight">The current weight for this level in the tree.</param>
    /// <returns>A task representing the asynchronous operation.</returns>
    /// <remarks>
    /// <para>
    /// This method recursively traverses the tree to calculate feature importances. It assigns a weight to the feature
    /// used at the current node and then recursively processes child nodes with a reduced weight. Features used at higher
    /// levels of the tree (closer to the root) receive greater weights.
    /// </para>
    /// <para><b>For Beginners:</b> This method walks through the tree to calculate feature importance scores.
    /// 
    /// For each node in the tree:
    /// - If it's a decision node, the feature used gets some importance points
    /// - Features used near the top get more points (they're more important)
    /// - The method then continues to the child nodes with half the weight
    /// - The process repeats until reaching the leaves of the tree
    /// 
    /// This creates a ranking of features based on how frequently and how early they appear in the tree.
    /// </para>
    /// </remarks>
    private async Task CalculateFeatureImportancesRecursiveAsync(DecisionTreeNode<T>? node, T weight)
    {
        if (node == null || node.IsLeaf)
        {
            return;
        }

        FeatureImportances[node.FeatureIndex] = NumOps.Add(FeatureImportances[node.FeatureIndex], weight);

        var leftWeight = NumOps.Multiply(weight, NumOps.FromDouble(0.5));
        var rightWeight = NumOps.Multiply(weight, NumOps.FromDouble(0.5));

        await Task.WhenAll(
            CalculateFeatureImportancesRecursiveAsync(node.Left, leftWeight),
            CalculateFeatureImportancesRecursiveAsync(node?.Right, rightWeight)
        ).ConfigureAwait(false);
    }

    /// <summary>
    /// Gets metadata about the trained model.
    /// </summary>
    /// <returns>A ModelMetadata object containing information about the model.</returns>
    /// <remarks>
    /// <para>
    /// This method creates a metadata object containing information about the trained model, including the model type,
    /// hyperparameters, and feature importances. This metadata can be useful for model inspection, comparison, and
    /// serialization.
    /// </para>
    /// <para><b>For Beginners:</b> This method provides a summary of the model and its settings.
    /// 
    /// The metadata includes:
    /// - The type of model (M5ModelTree)
    /// - All the settings used to create the model
    /// - Information about the importance of each feature
    /// - The type of regularization used (if any)
    /// 
    /// This is useful for:
    /// - Documenting how the model was built
    /// - Comparing different models
    /// - Sharing model information with others
    /// - Saving important details along with the model
    /// </para>
    /// </remarks>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "MaxDepth", _options.MaxDepth },
                { "MinInstancesPerLeaf", _options.MinInstancesPerLeaf },
                { "PruningFactor", _options.PruningFactor },
                { "UseLinearRegressionAtLeaves", _options.UseLinearRegressionAtLeaves },
                { "UsePruning", _options.UsePruning },
                { "SmoothingConstant", _options.SmoothingConstant },
                { "FeatureImportances", FeatureImportances },
                { "Regularization", _regularization.GetType().Name }
            }
        };
    }
}
