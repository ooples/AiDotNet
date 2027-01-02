using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;
using AiDotNet.TreeBoosting;

namespace AiDotNet.Regression;

/// <summary>
/// DART (Dropouts meet Multiple Additive Regression Trees) regression.
/// </summary>
/// <remarks>
/// <para>
/// DART applies dropout regularization to gradient boosting. During each iteration, a random
/// subset of existing trees is dropped, and the new tree is fitted to residuals computed
/// only from the non-dropped trees. This prevents overfitting and improves generalization.
/// </para>
/// <para>
/// <b>For Beginners:</b> DART is like gradient boosting with a twist - it randomly "forgets"
/// some of its trees when learning new ones. This prevents the model from becoming too
/// specialized and helps it work better on new data.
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
/// // Create a DART regression model with dropout regularization
/// var options = new DARTOptions();
///
/// // Prepare training data: 6 samples with 2 features each
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1, 2 }, { 3, 4 }, { 5, 6 }, { 7, 8 }, { 9, 10 }, { 11, 12 } });
/// var targets = new Vector&lt;double&gt;(new double[] { 3.0, 7.1, 11.0, 15.2, 19.0, 23.1 });
///
/// // Train with dropout applied to trees during boosting
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new DARTRegression&lt;double&gt;(options))
///     .Build(features, targets);
///
/// // Predict for a new sample (uses all trees without dropout)
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 13, 14 } });
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelCategory(ModelCategory.Regularization)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("DART: Dropouts meet Multiple Additive Regression Trees", "https://arxiv.org/abs/1505.01866", Year = 2015, Authors = "K. V. Rashmi, Ran Gilad-Bachrach")]
public partial class DARTRegression<T> : AsyncDecisionTreeRegressionBase<T>
{
    /// <inheritdoc/>
    /// <remarks>
    /// With <see cref="AsyncDecisionTreeRegressionBase{T}.UseSoftTree"/> set, every tree blends its leaves by sigmoid
    /// gates in prediction, so the ensemble's output varies smoothly across each split. Training uses hard splits.
    /// </remarks>
    private protected override bool SupportsSoftTree => true;

    /// <inheritdoc/>
    private protected override SoftTreeSettings SoftOptions
    {
        get => new(_options.UseSoftTree, _options.SoftTreeTemperature, _options.ScaleSoftTreeTemperature,
            _options.SoftTreeSpread, TrainedSpreads);
        set
        {
            _options.UseSoftTree = value.Enabled;
            _options.SoftTreeTemperature = value.Temperature;
            _options.ScaleSoftTreeTemperature = value.Scaled;
            _options.SoftTreeSpread = value.Spread;
        }
    }

    // Null for hard splits.
    private GateTemperatures? Gates()
    {
        SoftTreeSettings soft = SoftOptions;
        return soft.Enabled ? soft.Gates() : null;
    }

    /// <summary>
    /// Individual tree structures.
    /// </summary>
    private List<DARTTree> _trees;

    /// <summary>
    /// Tree weights (may differ after normalization).
    /// </summary>
    private List<T> _treeWeights;

    /// <summary>
    /// Number of features.
    /// </summary>
    private int _numFeatures;

    /// <summary>
    /// Configuration options.
    /// </summary>
    private readonly DARTOptions _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Random number generator.
    /// </summary>
    private Random _random;

    /// <inheritdoc/>
    public override int NumberOfTrees => _trees.Count;

    /// <summary>
    /// Initializes a new instance of DART regression.
    /// </summary>
    /// <param name="options">Configuration options.</param>
    public DARTRegression(DARTOptions? options = null)
        : base(null)
    {
        _options = options ?? new DARTOptions();
        _trees = [];
        _treeWeights = [];
        _numFeatures = 0;
        _random = _options.Seed.HasValue ? RandomHelper.CreateSeededRandom(_options.Seed.Value) : RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc/>
    public override async Task TrainAsync(Matrix<T> x, Vector<T> y)
    {
        // Every fit starts its own stream from the seed in the options. Drawn once in the constructor, the stream missed the
        // seed a load restores and went on where the last fit stopped, so a loaded model trained differently from the original.
        _random = AiDotNet.Helpers.FitSeed.Start(_options.Seed, out int usedSeed);
        UsedSeed = usedSeed;
        _numFeatures = x.Columns;
        int n = x.Rows;

        _trees = [];
        _treeWeights = [];

        var engine = AiDotNetEngine.Current;

        // Current predictions (starts as mean)
        T meanY = NumOps.Divide(engine.Sum(y), NumOps.FromDouble(n));

        // Add base prediction as first "tree"
        _trees.Add(new DARTTree(NumOps.Zero) { IsConstant = true, ConstantValue = meanY });
        _treeWeights.Add(NumOps.One);

        // The features by column with every column's rows in ascending order, sorted once for all trees, and what is
        // left of the targets after the weighted answers of all trees so far.
        var data = new TrainingColumns(DecisionTreeRegression<T>.ToColumns(x));
        var residuals = DecisionTreeRegression<T>.ToDoubles(engine.Subtract(y, engine.Fill(n, meanY)));

        for (int iter = 0; iter < _options.NumberOfIterations; iter++)
        {
            // Dropout: the new tree is fitted to the residuals (negative gradient for MSE) without the dropped trees.
            var droppedIndices = SelectDroppedTrees(iter);
            foreach (int t in droppedIndices)
            {
                AddTreeAnswers(residuals, x, t, 1.0);
            }

            // Sample features and data points
            var featureIndices = SampleFeatures();
            var sampleIndices = SampleData(n);

            // Fit new tree to residuals
            var newTree = FitTree(new TreeRows(data, sampleIndices, featureIndices), residuals, 0, sampleIndices.Length, 0);

            // Normalize as XGBoost does. The new tree approximates what the k dropped trees gave together, but only the
            // fraction lr of it is added, so Tree gives the new tree lr / (k + lr) and scales every dropped tree by
            // k / (k + lr): the ensemble then keeps its size. The DART paper (Rashmi and Gilad-Bachrach 2015) has no
            // learning rate; its 1 / (k + 1) and k / (k + 1) are this rule at lr = 1. Forest treats the dropped trees
            // as one: lr / (1 + lr) and 1 / (1 + lr). A round that drops nothing is plain boosting: the new tree gets lr.
            int k = droppedIndices.Length;
            double lr = _options.LearningRate;
            double newWeight = lr;
            if (k > 0)
            {
                double dropped = _options.Normalization == DARTNormalization.Forest ? 1.0 : k;
                ScaleTreeWeights(droppedIndices, dropped / (dropped + lr));
                newWeight = lr / (dropped + lr);
            }

            _trees.Add(newTree);
            AppendTreeWeight(newWeight);

            foreach (int t in droppedIndices)
            {
                AddTreeAnswers(residuals, x, t, -1.0);
            }

            AddTreeAnswers(residuals, x, _trees.Count - 1, -1.0);
        }

        RecordColumnSpreads(DecisionTreeRegression<T>.ToColumns(x));
        await CalculateFeatureImportancesAsync(x.Columns).ConfigureAwait(false);
    }

    // Adds sign times tree t's weighted answer for every training row to the values.
    private void AddTreeAnswers(double[] values, Matrix<T> x, int t, double sign)
    {
        var tree = _trees[t];
        double weight = sign * NumOps.ToDouble(_treeWeights[t]);
        var answers = DecisionTreeRegression<T>.ToDoubles(
            new Vector<T>(Enumerable.Range(0, values.Length).Select(i => PredictTree(tree, x, i, gates: null))));
        for (int i = 0; i < values.Length; i++)
        {
            values[i] += weight * answers[i];
        }
    }

    private void AppendTreeWeight(double weight)
    {
        _treeWeights.Add(NumOps.FromDouble(weight));
    }

    /// <summary>
    /// Multiplies the weights of the given trees by <paramref name="factor"/>, all at once.
    /// </summary>
    private void ScaleTreeWeights(int[] treeIndices, double factor)
    {
        if (treeIndices.Length == 0)
        {
            return;
        }

        T factorT = NumOps.FromDouble(factor);
        var engine = AiDotNetEngine.Current;
        var multipliers = engine.TensorScatter(
            Tensor<T>.FromVector(engine.Fill(_treeWeights.Count, NumOps.One)),
            new Tensor<int>(treeIndices, new[] { treeIndices.Length }),
            Tensor<T>.FromVector(engine.Fill(treeIndices.Length, factorT)),
            0).ToVector();
        _treeWeights = new List<T>(engine.Multiply(new Vector<T>(_treeWeights), multipliers));
    }

    /// <inheritdoc/>
    public override async Task<Vector<T>> PredictAsync(Matrix<T> input)
    {
        return await ParallelProcessingHelper.Run(() => Predict(input)).ConfigureAwait(false);
    }

    /// <summary>
    /// Predicts values for input samples.
    /// </summary>
    /// <param name="input">Input feature matrix.</param>
    /// <returns>Vector of predictions.</returns>
    public new Vector<T> Predict(Matrix<T> input)
    {
        EnsureCanPredict(input);

        // Use all trees at prediction time (no dropout)
        var allIndices = Enumerable.Range(0, _trees.Count).ToArray();
        return ComputePartialPredictions(input, allIndices, Gates());
    }

    /// <summary>
    /// Gets the individual tree predictions for a sample.
    /// </summary>
    /// <param name="input">Single input sample.</param>
    /// <returns>Array of weighted tree predictions.</returns>
    public Vector<T> GetTreePredictions(Vector<T> input)
    {
        GateTemperatures? gates = Gates();
        var rawPredictions = new Vector<T>(_trees.Select(tree => PredictTree(tree, input, gates)));
        return AiDotNetEngine.Current.Multiply(rawPredictions, new Vector<T>(_treeWeights));
    }

    /// <summary>
    /// Gets the tree weights.
    /// </summary>
    /// <returns>Vector of tree weights.</returns>
    public Vector<T> GetTreeWeights()
    {
        return new Vector<T>(_treeWeights);
    }

    /// <summary>
    /// Selects the trees to drop for this iteration.
    /// </summary>
    /// <remarks>
    /// The constant base prediction (tree 0) is never dropped, as XGBoost never drops its base score. Every other
    /// tree is dropped independently with its drop probability, unless the whole round skips dropout, which happens
    /// with probability <see cref="DARTOptions.SkipDropRate"/> (XGBoost and LightGBM skip_drop).
    /// </remarks>
    private int[] SelectDroppedTrees(int iteration)
    {
        if (iteration < _options.SkipDropoutIterations || _trees.Count <= 1)
        {
            return [];
        }

        if (_options.SkipDropRate > 0 && _random.NextDouble() < _options.SkipDropRate)
        {
            return [];
        }

        var dropped = new List<int>();
        for (int t = 1; t < _trees.Count; t++)
        {
            double dropProb = GetDropProbability(t);
            if (_random.NextDouble() < dropProb)
            {
                dropped.Add(t);
            }
        }

        // OneDrop: at least one boosted tree is dropped, the paper's "binomial-plus-one". A rate of 0 turns dropout off.
        if (_options.OneDrop && _options.DropoutRate > 0 && dropped.Count == 0)
        {
            dropped.Add(1 + _random.Next(_trees.Count - 1));
        }

        return [.. dropped];
    }

    /// <summary>
    /// Gets the drop probability for a tree based on dropout mode.
    /// </summary>
    private double GetDropProbability(int treeIndex)
    {
        if (_options.DropoutMode == DARTDropoutMode.Weighted)
        {
            // The base prediction is never dropped, so only the boosted trees' weights set the scale.
            T maxWeight = AiDotNetEngine.Current.TensorMaxValue(
                Tensor<T>.FromVector(new Vector<T>(_treeWeights).GetSubVector(1, _treeWeights.Count - 1)));
            double maxW = NumOps.ToDouble(maxWeight);
            return maxW > 0 ? _options.DropoutRate * NumOps.ToDouble(_treeWeights[treeIndex]) / maxW : _options.DropoutRate;
        }

        return _options.DropoutMode switch
        {
            DARTDropoutMode.Uniform => _options.DropoutRate,
            DARTDropoutMode.Age => _options.DropoutRate * (1.0 - (double)treeIndex / _trees.Count),
            _ => _options.DropoutRate
        };
    }

    /// <summary>
    /// Computes predictions using only specified trees.
    /// </summary>
    private Vector<T> ComputePartialPredictions(Matrix<T> xData, int[] treeIndices, GateTemperatures? gates)
    {
        int n = xData.Rows;
        var engine = AiDotNetEngine.Current;
        var predictions = engine.FillZero<T>(n);

        foreach (int t in treeIndices)
        {
            T weight = _treeWeights[t];
            var tree = _trees[t];
            var treePredictions = new Vector<T>(Enumerable.Range(0, n).Select(i => PredictTree(tree, xData, i, gates)));
            predictions = engine.Add(predictions, engine.Multiply(treePredictions, weight));
        }

        return predictions;
    }

    /// <summary>
    /// Samples features for this tree.
    /// </summary>
    private int[] SampleFeatures()
    {
        if (_options.FeatureFraction >= 1.0)
        {
            return Enumerable.Range(0, _numFeatures).ToArray();
        }

        int numSample = Math.Max(1, (int)(_numFeatures * _options.FeatureFraction));
        return Enumerable.Range(0, _numFeatures)
            .OrderBy(_ => _random.Next())
            .Take(numSample)
            .ToArray();
    }

    /// <summary>
    /// Samples data points for this tree.
    /// </summary>
    private int[] SampleData(int n)
    {
        if (_options.SubsampleFraction >= 1.0)
        {
            return Enumerable.Range(0, n).ToArray();
        }

        int numSample = Math.Max(1, (int)(n * _options.SubsampleFraction));
        return Enumerable.Range(0, n)
            .OrderBy(_ => _random.Next())
            .Take(numSample)
            .ToArray();
    }

    /// <summary>
    /// Fits a decision tree to the rows at positions start to start + count - 1.
    /// </summary>
    private DARTTree FitTree(TreeRows rows, double[] y, int start, int count, int depth)
    {
        double sum = 0.0;
        for (int i = start; i < start + count; i++)
        {
            sum += y[rows.Rows[i]];
        }

        // Check stopping conditions
        if (depth >= _options.MaxDepth || count < _options.MinSamplesLeaf * 2)
        {
            return CreateLeaf(sum, count);
        }

        // Find best split
        var (feature, midpoint, gain) = FindBestSplit(rows, y, start, count, sum);
        if (feature < 0 || gain < _options.MinSplitGain)
        {
            return CreateLeaf(sum, count);
        }

        // Split with the threshold as the tree stores it, so training and prediction send a row the same way.
        T threshold = NumOps.FromDouble(midpoint);
        int leftCount = rows.CountLeft(feature, NumOps.ToDouble(threshold), start, count);
        if (leftCount < Math.Max(1, _options.MinSamplesLeaf) || count - leftCount < Math.Max(1, _options.MinSamplesLeaf))
        {
            return CreateLeaf(sum, count);
        }

        rows.Partition(start, count, leftCount);
        var leftChild = FitTree(rows, y, start, leftCount, depth + 1);
        var rightChild = FitTree(rows, y, start + leftCount, count - leftCount, depth + 1);

        return new DARTTree(NumOps.Zero)
        {
            IsLeaf = false,
            SplitFeature = feature,
            SplitThreshold = threshold,
            Left = leftChild,
            Right = rightChild
        };
    }

    /// <summary>
    /// Creates a leaf node: the mean of its rows, shrunk by the L2 regularization.
    /// </summary>
    private DARTTree CreateLeaf(double sum, int count)
    {
        double l2 = _options.L2Regularization > 0 ? _options.L2Regularization : 0.0;
        return new DARTTree(NumOps.Zero)
        {
            IsLeaf = true,
            LeafValue = NumOps.FromDouble(sum / (count + l2))
        };
    }

    /// <summary>
    /// Finds the split with the largest drop in squared error; the first one wins a tie. The threshold is the midpoint
    /// of the two values around the split. Feature -1 when no split is allowed.
    /// </summary>
    private (int Feature, double Threshold, double Gain) FindBestSplit(TreeRows rows, double[] y, int start, int count, double sum)
    {
        int bestFeature = -1;
        double bestThreshold = 0.0;
        double bestGain = double.NegativeInfinity;
        int minLeaf = Math.Max(1, _options.MinSamplesLeaf);
        double parent = sum * sum / count;
        for (int f = 0; f < rows.Features.Length; f++)
        {
            var values = rows.Columns[rows.Features[f]];
            var order = rows.Orders[f];
            double leftSum = 0.0;
            for (int left = 1; left <= count - minLeaf; left++)
            {
                int row = order[start + left - 1];
                leftSum += y[row];
                if (left < minLeaf)
                {
                    continue;
                }

                // No split between two equal values, nor next to a missing one.
                double value = values[row];
                double next = values[order[start + left]];
                if (!(Math.Abs(next - value) >= 1e-10))
                {
                    continue;
                }

                double rightSum = sum - leftSum;
                double gain = leftSum * leftSum / left + rightSum * rightSum / (count - left) - parent;
                if (gain > bestGain)
                {
                    bestGain = gain;
                    bestFeature = rows.Features[f];
                    bestThreshold = (value + next) / 2.0;
                }
            }
        }

        return (bestFeature, bestThreshold, bestGain);
    }

    /// <summary>
    /// The training features by column, with the rows of every column in ascending order of its values (missing first).
    /// </summary>
    private sealed class TrainingColumns
    {
        public TrainingColumns(double[][] columns)
        {
            Columns = columns;
            Orders = new int[columns.Length][];
            for (int f = 0; f < columns.Length; f++)
            {
                var values = columns[f];
                Orders[f] = Enumerable.Range(0, values.Length).OrderBy(i => values[i]).ToArray();
            }
        }

        public double[][] Columns { get; }

        public int[][] Orders { get; }
    }

    /// <summary>
    /// The rows of one tree while it grows. A node owns the same range of positions in the row list and in every
    /// feature's sorted list, so a split moves rows but never sorts again.
    /// </summary>
    private sealed class TreeRows
    {
        private readonly bool[] _goesRight;
        private readonly int[] _scratch;

        public TreeRows(TrainingColumns data, int[] sample, int[] features)
        {
            Columns = data.Columns;
            Features = features;
            Rows = (int[])sample.Clone();
            _scratch = new int[sample.Length];

            int total = data.Orders.Length == 0 ? 0 : data.Orders[0].Length;
            _goesRight = new bool[total];
            var sampled = new bool[total];
            foreach (int row in sample)
            {
                sampled[row] = true;
            }

            Orders = new int[features.Length][];
            for (int f = 0; f < features.Length; f++)
            {
                var all = data.Orders[features[f]];
                Orders[f] = sample.Length == total ? (int[])all.Clone() : Array.FindAll(all, row => sampled[row]);
            }
        }

        public double[][] Columns { get; }

        public int[] Features { get; }

        public int[] Rows { get; }

        public int[][] Orders { get; }

        /// <summary>Marks the side of every row of a node and counts the left ones: everything not above the threshold.</summary>
        public int CountLeft(int feature, double threshold, int start, int count)
        {
            var values = Columns[feature];
            int left = 0;
            for (int i = start; i < start + count; i++)
            {
                int row = Rows[i];
                bool right = values[row] > threshold;
                _goesRight[row] = right;
                if (!right) left++;
            }

            return left;
        }

        /// <summary>Moves a node's left rows before its right rows in every list, both in their old order.</summary>
        public void Partition(int start, int count, int leftCount)
        {
            Partition(Rows, start, count, leftCount);
            foreach (var order in Orders)
            {
                Partition(order, start, count, leftCount);
            }
        }

        private void Partition(int[] list, int start, int count, int leftCount)
        {
            int left = start;
            int right = 0;
            for (int i = start; i < start + count; i++)
            {
                int row = list[i];
                if (_goesRight[row]) _scratch[right++] = row;
                else list[left++] = row;
            }

            Array.Copy(_scratch, 0, list, start + leftCount, right);
        }
    }

    /// <summary>
    /// Makes a prediction using a single tree for a row of a matrix.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Follows one row from the root to a leaf: each comparison depends on the one before it.")]
    private T PredictTree(DARTTree tree, Matrix<T> x, int row, GateTemperatures? gates)
    {
        if (tree.IsConstant)
        {
            return tree.ConstantValue;
        }

        if (gates is { } temperatures)
        {
            return NumOps.FromDouble(SoftPredictTree(tree, feature => NumOps.ToDouble(x[row, feature]), temperatures));
        }

        while (!tree.IsLeaf)
        {
            if (!NumOps.GreaterThan(x[row, tree.SplitFeature], tree.SplitThreshold))
            {
                if (tree.Left is null) break;
                tree = tree.Left;
            }
            else
            {
                if (tree.Right is null) break;
                tree = tree.Right;
            }
        }

        return tree.LeafValue;
    }

    /// <summary>
    /// Makes a prediction using a single tree for a vector input.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Follows one row from the root to a leaf: each comparison depends on the one before it.")]
    private T PredictTree(DARTTree tree, Vector<T> x, GateTemperatures? gates)
    {
        if (tree.IsConstant)
        {
            return tree.ConstantValue;
        }

        if (gates is { } temperatures)
        {
            return NumOps.FromDouble(SoftPredictTree(tree, feature => NumOps.ToDouble(x[feature]), temperatures));
        }

        while (!tree.IsLeaf)
        {
            if (!NumOps.GreaterThan(x[tree.SplitFeature], tree.SplitThreshold))
            {
                if (tree.Left is null) break;
                tree = tree.Left;
            }
            else
            {
                if (tree.Right is null) break;
                tree = tree.Right;
            }
        }

        return tree.LeafValue;
    }

    /// <inheritdoc/>
    protected override Task CalculateFeatureImportancesAsync(int featureCount)
    {
        var importances = new Vector<T>(_numFeatures);

        // Accumulate split counts for each feature
        foreach (var tree in _trees)
        {
            AccumulateFeatureImportance(tree, importances);
        }

        // Normalize
        var engine = AiDotNetEngine.Current;
        T sum = engine.Sum(importances);
        if (NumOps.GreaterThan(sum, NumOps.Zero))
        {
            importances = engine.Divide(importances, sum);
        }

        FeatureImportances = importances;
        return Task.CompletedTask;
    }

    /// <summary>
    /// Recursively accumulates feature importance from a tree.
    /// </summary>
    private void AccumulateFeatureImportance(DARTTree tree, Vector<T> importances)
    {
        if (tree.IsLeaf || tree.IsConstant)
        {
            return;
        }

        if (tree.SplitFeature >= 0 && tree.SplitFeature < importances.Length)
        {
            importances[tree.SplitFeature] = NumOps.Add(importances[tree.SplitFeature], NumOps.One);
        }

        if (tree.Left != null)
        {
            AccumulateFeatureImportance(tree.Left, importances);
        }
        if (tree.Right != null)
        {
            AccumulateFeatureImportance(tree.Right, importances);
        }
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            AdditionalInfo = new Dictionary<string, object>
            {
                { "NumberOfTrees", _trees.Count },
                { "MaxDepth", _options.MaxDepth },
                { "DropoutRate", _options.DropoutRate },
                { "LearningRate", _options.LearningRate },
                { "NumberOfFeatures", _numFeatures }
            }
        };
    }

    private void SerializeTree(BinaryWriter writer, DARTTree tree)
    {
        writer.Write(tree.IsConstant);
        writer.Write(NumOps.ToDouble(tree.ConstantValue));
        writer.Write(tree.IsLeaf);

        if (!tree.IsLeaf && !tree.IsConstant)
        {
            writer.Write(tree.SplitFeature);
            writer.Write(NumOps.ToDouble(tree.SplitThreshold));
            writer.Write(NumOps.ToDouble(tree.LeafValue));

            writer.Write(tree.Left != null);
            if (tree.Left != null)
            {
                SerializeTree(writer, tree.Left);
            }

            writer.Write(tree.Right != null);
            if (tree.Right != null)
            {
                SerializeTree(writer, tree.Right);
            }
        }
        else
        {
            writer.Write(NumOps.ToDouble(tree.LeafValue));
        }
    }

    private DARTTree DeserializeTree(BinaryReader reader)
    {
        var tree = new DARTTree(NumOps.Zero)
        {
            IsConstant = reader.ReadBoolean(),
            ConstantValue = NumOps.FromDouble(reader.ReadDouble()),
            IsLeaf = reader.ReadBoolean()
        };

        if (!tree.IsLeaf && !tree.IsConstant)
        {
            tree.SplitFeature = reader.ReadInt32();
            tree.SplitThreshold = NumOps.FromDouble(reader.ReadDouble());
            tree.LeafValue = NumOps.FromDouble(reader.ReadDouble());

            if (reader.ReadBoolean())
            {
                tree.Left = DeserializeTree(reader);
            }

            if (reader.ReadBoolean())
            {
                tree.Right = DeserializeTree(reader);
            }
        }
        else
        {
            tree.LeafValue = NumOps.FromDouble(reader.ReadDouble());
        }

        return tree;
    }

    /// <summary>
    /// Internal tree structure for DART.
    /// </summary>
    /// <summary>
    /// The soft-tree prediction of one tree: at every split the row goes left with weight
    /// <c>sigma((threshold - x) / temperature)</c> and right with the rest, so the output is the leaf values weighted
    /// by the products of the gates on their paths. A missing value goes left, as the hard walk sends it.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A soft tree walk visits every node once per row and blends the two children by a scalar gate.")]
    private double SoftPredictTree(DARTTree tree, Func<int, double> feature, GateTemperatures gates)
    {
        if (tree.IsConstant)
        {
            return NumOps.ToDouble(tree.ConstantValue);
        }

        if (tree.IsLeaf)
        {
            return NumOps.ToDouble(tree.LeafValue);
        }

        double x = feature(tree.SplitFeature);
        double left = SoftSplit.LeftWeight(NumOps.ToDouble(tree.SplitThreshold), x, gates.Of(tree.SplitFeature), missingGoesLeft: true);
        double value = 0.0;
        double leftShare = tree.Left is null ? 0.0 : left;
        double rightShare = tree.Right is null ? 0.0 : 1.0 - left;
        if (leftShare > 0 && tree.Left is not null) value += leftShare * SoftPredictTree(tree.Left, feature, gates);
        if (rightShare > 0 && tree.Right is not null) value += rightShare * SoftPredictTree(tree.Right, feature, gates);

        // A split missing a child stops the hard walk at the split; it keeps the missing share at the split's value.
        double stopped = 1.0 - leftShare - rightShare;
        if (stopped > 0) value += stopped * NumOps.ToDouble(tree.LeafValue);
        return value;
    }

    private class DARTTree
    {
        public bool IsConstant { get; set; }
        public T ConstantValue { get; set; }
        public bool IsLeaf { get; set; }
        public int SplitFeature { get; set; }
        public T SplitThreshold { get; set; }
        public T LeafValue { get; set; }
        public DARTTree? Left { get; set; }
        public DARTTree? Right { get; set; }

        public DARTTree(T zero)
        {
            ConstantValue = zero;
            SplitThreshold = zero;
            LeafValue = zero;
        }
    }
}
