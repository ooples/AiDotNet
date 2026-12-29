using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TreeBased;

/// <summary>
/// Detects anomalies using Extended Isolation Forest (EIF).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Extended Isolation Forest improves on the original Isolation Forest by
/// using hyperplane cuts instead of axis-parallel cuts. This eliminates biases that occur when
/// anomalies align with the axes, making detection more robust.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Build trees using random hyperplane cuts (instead of axis-parallel)
/// 2. Each cut is defined by a random normal vector and intercept
/// 3. Anomalies still have shorter path lengths on average
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Same use cases as Isolation Forest
/// - When anomalies may align with coordinate axes
/// - When you need more robust splits
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Extension level: Full (use all dimensions)
/// - Number of trees: 100
/// - Max samples: 256
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Hariri, S., Kind, M.C., Brunner, R.J. (2019). "Extended Isolation Forest." IEEE TKDE.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Extended Isolation Forest", "https://doi.org/10.1109/TKDE.2019.2947676", Year = 2019, Authors = "Sahand Hariri, Matias Carrasco Kind, Robert J. Brunner")]
public partial class ExtendedIsolationForest<T> : AnomalyDetectorBase<T>
{
    private readonly int _numTrees;
    private readonly int _maxSamples;
    private readonly int _extensionLevel;
    private List<ExtendedIsolationTree>? _trees;
    private int _nFeatures;
    private int _trainingSampleSize;

    /// <summary>
    /// Gets the number of trees in the forest.
    /// </summary>
    public int NumTrees => _numTrees;

    /// <summary>
    /// Gets the maximum samples per tree.
    /// </summary>
    public int MaxSamples => _maxSamples;

    /// <summary>
    /// Gets the extension level (number of dimensions for hyperplane cuts).
    /// </summary>
    public int ExtensionLevel => _extensionLevel;

    /// <summary>
    /// Creates a new Extended Isolation Forest anomaly detector.
    /// </summary>
    /// <param name="numTrees">Number of trees in the forest. Default is 100.</param>
    /// <param name="maxSamples">Maximum samples per tree. Default is 256.</param>
    /// <param name="extensionLevel">
    /// Number of dimensions for hyperplane cuts. 0 means axis-parallel (standard IF),
    /// -1 means full extension (all dimensions). Default is -1.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public ExtendedIsolationForest(int numTrees = 100, int maxSamples = 256, int extensionLevel = -1,
        double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (numTrees < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(numTrees),
                "NumTrees must be at least 1. Recommended is 100.");
        }

        if (maxSamples < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxSamples),
                "MaxSamples must be at least 1. Recommended is 256.");
        }

        if (extensionLevel < -1)
        {
            throw new ArgumentOutOfRangeException(nameof(extensionLevel),
                "ExtensionLevel must be -1 (full extension) or >= 0. Use 0 for standard Isolation Forest behavior.");
        }

        _numTrees = numTrees;
        _maxSamples = maxSamples;
        _extensionLevel = extensionLevel;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);
        if (X.Rows < 2)
            throw new ArgumentException("At least 2 samples are required for isolation forest.", nameof(X));

        BuildCancellation.ThrowIfRequested();
        _isFitted = false;
        _nFeatures = X.Columns;
        int effectiveExtension = _extensionLevel == -1 ? _nFeatures - 1 : Math.Min(_extensionLevel, _nFeatures - 1);

        int nSamples = Math.Min(_maxSamples, X.Rows);
        _trainingSampleSize = nSamples;
        int maxDepth = (int)Math.Ceiling(Math.Log(nSamples, 2));

        _trees = new List<ExtendedIsolationTree>();

        // Build trees using Matrix<T> directly (the training data is converted to a tensor once)
        var dataTensor = AnomalyTensorOps.ToTensor(X);
        for (int t = 0; t < _numTrees; t++)
        {
            BuildCancellation.ThrowIfRequested();
            var random = RandomHelper.CreateSeededRandom(_randomSeed + t);

            // Sample data
            var sampleIndices = SampleIndices(X.Rows, nSamples, random);
            var sampleData = AnomalyTensorOps.SelectRows(dataTensor, sampleIndices).ToMatrix();

            // Build tree
            var tree = new ExtendedIsolationTree(effectiveExtension, random, NumOps);
            tree.Build(sampleData, 0, maxDepth);
            _trees.Add(tree);
        }

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesInternal(X);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X)
    {
        ValidateInput(X);

        if (X.Columns != _nFeatures)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {_nFeatures} features.",
                nameof(X));
        }

        var trees = _trees;
        if (trees == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        int nSamples = _trainingSampleSize;

        // Expected path length for BST (must use training subsample size, not test size)
        T c = NumOps.FromDouble(nSamples > 2
            ? 2 * (Math.Log(nSamples - 1) + 0.5772156649) - (2.0 * (nSamples - 1) / nSamples)
            : nSamples == 2 ? 1 : 0);

        T half = NumOps.FromDouble(0.5);
        T nTreesT = NumOps.FromDouble(trees.Count);

        if (!NumOps.GreaterThan(c, NumOps.Zero))
        {
            return Engine.Fill(X.Rows, half);
        }

        // Average path length across all trees (summed in tree order for every point)
        var data = AnomalyTensorOps.ToTensor(X);
        var allRows = AnomalyTensorOps.Range(X.Rows);
        var totalPathLength = Tensor<T>.CreateZeros(new[] { X.Rows });
        foreach (var tree in trees)
        {
            BuildCancellation.ThrowIfRequested();
            totalPathLength = Engine.TensorAdd(totalPathLength, tree.PathLengths(data, allRows));
        }

        var avgPathLength = Engine.TensorDivideScalar(totalPathLength, nTreesT);

        // Anomaly score: s = 2^(-avgPathLength/c)
        return Engine.TensorExp2(Engine.TensorNegate(Engine.TensorDivideScalar(avgPathLength, c))).ToVector();
    }

    /// <inheritdoc />
    /// <remarks>
    /// The isolation trees are the fitted model, and nothing saved them: a detector loaded into a fresh instance
    /// had no trees and threw "Model not properly fitted". Each tree is now saved as a pre-order list of its nodes.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareObject<double[][]>(
            "ExtendedIsolationForest.Trees",
            () => _trees?.Select(tree =>
            {
                var values = new List<double>();
                tree.Save(values);
                return values.ToArray();
            }).ToArray(),
            saved =>
            {
                if (saved is null)
                {
                    _trees = null;
                    return;
                }

                var trees = new List<ExtendedIsolationTree>(saved.Length);
                foreach (var values in saved)
                {
                    int position = 0;
                    trees.Add(ExtendedIsolationTree.Load(values, ref position, NumOps));
                    if (position != values.Length)
                        throw new System.IO.InvalidDataException("A saved isolation tree has values after its last node.");
                }

                _trees = trees;
            });
    }

    private int[] SampleIndices(int total, int sampleSize, Random random)
    {
        var indices = Enumerable.Range(0, total).ToList();
        for (int i = indices.Count - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            int temp = indices[i];
            indices[i] = indices[j];
            indices[j] = temp;
        }
        return indices.Take(sampleSize).ToArray();
    }

    private partial class ExtendedIsolationTree
    {
        private readonly int _extensionLevel;
        private readonly Random _random;
        private readonly INumericOperations<T> _numOps;
        [AiDotNet.Attributes.TrainableParameter]
        private Vector<T>? _normal;

        private T _intercept;

        private ExtendedIsolationTree? _left;
        private ExtendedIsolationTree? _right;
        private int _size;
        private bool _isLeaf;

        public ExtendedIsolationTree(int extensionLevel, Random random, INumericOperations<T> numOps)
        {
            _extensionLevel = extensionLevel;
            _random = random;
            _numOps = numOps;
            _intercept = numOps.Zero;
            _isLeaf = true;
        }

        public void Build(Matrix<T> data, int currentDepth, int maxDepth)
        {
            _size = data.Rows;

            if (currentDepth >= maxDepth || data.Rows <= 1)
            {
                _isLeaf = true;
                return;
            }

            int nFeatures = data.Columns;

            // Generate random hyperplane normal
            _normal = new Vector<T>(nFeatures);

            if (_extensionLevel == 0)
            {
                // Axis-parallel (standard IF)
                int splitDim = _random.Next(nFeatures);
                _normal[splitDim] = _numOps.One;
            }
            else
            {
                // Extended: random direction
                var dims = Enumerable.Range(0, nFeatures)
                    .OrderBy(_ => _random.NextDouble())
                    .Take(Math.Min(_extensionLevel + 1, nFeatures))
                    .ToArray();

                foreach (int d in dims)
                {
                    // Random Gaussian component (Box-Muller at Random.NextDouble boundary)
                    _normal[d] = _numOps.FromDouble(SeededNoiseTensors.NextStandardNormal(_random));
                }

                // Normalize to unit length
                T norm = _numOps.Sqrt(AiDotNetEngine.Current.DotProduct(_normal, _normal));
                T eps = _numOps.FromDouble(1e-10);
                if (_numOps.GreaterThan(norm, eps))
                {
                    _normal = AiDotNetEngine.Current.Divide(_normal, norm);
                }
            }

            // Compute projections
            var engine = AiDotNetEngine.Current;
            var dataTensor = AnomalyTensorOps.ToTensor(data);
            var projections = AnomalyTensorOps.Project(dataTensor, _normal);

            // The cut goes through a point drawn uniformly from the bounding box of the node's rows (Hariri et al. 2019,
            // Algorithm 2). Versions before drew the cut from the range of the projections.
            var minimums = engine.TensorAmin(dataTensor, new[] { 0 }, false);
            var maximums = engine.ReduceMax(dataTensor, new[] { 0 }, false);
            if (!_numOps.GreaterThan(engine.TensorMaxValue(engine.TensorSubtract(maximums, minimums)), _numOps.Zero))
            {
                _isLeaf = true;
                return;
            }

            var shares = AnomalyTensorOps.FromDoubles<T>(
                Enumerable.Range(0, nFeatures).Select(_ => _random.NextDouble()).ToArray(), nFeatures);
            var point = engine.TensorAdd(engine.TensorMultiply(minimums, engine.ScalarMinusTensor(_numOps.One, shares)),
                engine.TensorMultiply(maximums, shares));
            _intercept = engine.TensorSum(engine.TensorMultiply(_normal.AsTensor(), point));

            // Split data: projections below the intercept go left (order preserved)
            var goesLeft = engine.TensorLessThan(projections, _intercept);
            var leftIndices = AnomalyTensorOps.NonzeroIndices(goesLeft);
            var rightIndices = AnomalyTensorOps.NonzeroIndices(engine.ScalarMinusTensor(_numOps.One, goesLeft));

            // A cut can miss all rows: that side is then an empty leaf, and new rows that fall there are isolated
            var leftData = leftIndices.Length == 0 ? new Matrix<T>(0, nFeatures) : AnomalyTensorOps.SelectRows(dataTensor, leftIndices).ToMatrix();
            var rightData = rightIndices.Length == 0 ? new Matrix<T>(0, nFeatures) : AnomalyTensorOps.SelectRows(dataTensor, rightIndices).ToMatrix();

            _isLeaf = false;
            _left = new ExtendedIsolationTree(_extensionLevel, _random, _numOps);
            _right = new ExtendedIsolationTree(_extensionLevel, _random, _numOps);

            _left.Build(leftData, currentDepth + 1, maxDepth);
            _right.Build(rightData, currentDepth + 1, maxDepth);
        }

        /// <summary>
        /// The path length of each of the given rows of data in this (sub)tree, as a [rows.Length] tensor in
        /// the order of <paramref name="rows"/>.
        /// </summary>
        public Tensor<T> PathLengths(Tensor<T> data, Tensor<int> rows)
        {
            var leafRows = new List<Tensor<int>>();
            var leafValues = new List<Tensor<T>>();
            var positions = AnomalyTensorOps.Range(rows.Length);
            Route(data, rows, positions, 0, leafRows, leafValues);
            return AnomalyTensorOps.AssembleByRow(leafRows, leafValues);
        }

        // Routes rows (identified by their positions in the caller's row list) down the tree; each leaf
        // contributes depth + c(size) for the rows that reach it.
        private void Route(Tensor<T> data, Tensor<int> rows, Tensor<int> positions, int currentDepth,
            List<Tensor<int>> leafRows, List<Tensor<T>> leafValues)
        {
            if (rows.Length == 0)
            {
                return;
            }

            var normal = _normal;
            var left = _left;
            var right = _right;

            if (_isLeaf || normal == null || left == null || right == null)
            {
                leafRows.Add(positions);
                leafValues.Add(AiDotNetEngine.Current.Fill(rows.Length, _numOps.FromDouble(currentDepth + EstimateC(_size))).AsTensor());
                return;
            }

            var engine = AiDotNetEngine.Current;
            var projections = AnomalyTensorOps.Project(engine.TensorIndexSelect(data, rows, 0), normal);
            var goesLeft = engine.TensorLessThan(projections, _intercept);
            left.Route(data, AnomalyTensorOps.SelectWhere(rows, goesLeft, _numOps.One),
                AnomalyTensorOps.SelectWhere(positions, goesLeft, _numOps.One), currentDepth + 1, leafRows, leafValues);
            right.Route(data, AnomalyTensorOps.SelectWhere(rows, goesLeft, _numOps.Zero),
                AnomalyTensorOps.SelectWhere(positions, goesLeft, _numOps.Zero), currentDepth + 1, leafRows, leafValues);
        }

        /// <summary>Appends this subtree in pre-order: leaf flag, size, then for a split its normal and intercept.</summary>
        public void Save(List<double> sink)
        {
            var normal = _normal;
            bool leaf = _isLeaf || normal is null || _left is null || _right is null;
            sink.Add(leaf ? 1 : 0);
            sink.Add(_size);
            if (leaf) return;
            sink.Add(normal!.Length);
            sink.AddRange(normal.AsTensor().Cast<double>().ToArray());
            sink.Add(_numOps.ToDouble(_intercept));
            _left!.Save(sink);
            _right!.Save(sink);
        }

        /// <summary>Rebuilds a subtree written by <see cref="Save"/>, advancing <paramref name="position"/>.</summary>
        public static ExtendedIsolationTree Load(double[] values, ref int position, INumericOperations<T> numOps)
        {
            // The generator only drives Build, which a loaded tree never runs.
            var tree = new ExtendedIsolationTree(0, RandomHelper.CreateSeededRandom(0), numOps);
            tree._isLeaf = Next(values, ref position) != 0;
            tree._size = (int)Next(values, ref position);
            if (tree._isLeaf) return tree;
            int length = (int)Next(values, ref position);
            if (length < 0 || position + length > values.Length)
                throw new System.IO.InvalidDataException("A saved tree node is shorter than its stored coefficient count.");
            var normal = new Tensor<double>(values.Skip(position).Take(length).ToArray(), new[] { length }).Cast<T>().ToVector();
            position += length;
            tree._normal = normal;
            tree._intercept = numOps.FromDouble(Next(values, ref position));
            tree._left = Load(values, ref position, numOps);
            tree._right = Load(values, ref position, numOps);
            return tree;
        }

        private static double Next(double[] values, ref int position)
        {
            if (position >= values.Length)
                throw new System.IO.InvalidDataException("A saved isolation tree ends before its last node.");
            return values[position++];
        }

        private static double EstimateC(int n)
        {
            if (n > 2)
                return 2 * (Math.Log(n - 1) + 0.5772156649) - (2.0 * (n - 1) / n);
            return n == 2 ? 1 : 0;
        }
    }
}
