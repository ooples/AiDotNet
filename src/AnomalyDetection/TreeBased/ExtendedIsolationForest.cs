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

        _trees = new List<ExtendedIsolationTree>(_numTrees);

        // Extract flat double[] once: eliminates per-node Tensor/Matrix allocations during tree building and scoring.
        int nRows = X.Rows;
        int nCols = _nFeatures;
        var flatData = ToFlatDoubles(X);
        var permBuf = new int[nRows];
        var dimKeys = new double[nCols];
        var dimIndices = new int[nCols];
        var minsBuf = new double[nCols];
        var maxsBuf = new double[nCols];

        for (int t = 0; t < _numTrees; t++)
        {
            BuildCancellation.ThrowIfRequested();
            var random = RandomHelper.CreateSeededRandom(_randomSeed + t);

            // Sample row indices without replacement (exact Fisher-Yates sequence)
            var sampleIndices = SampleIndices(nRows, nSamples, random, permBuf);

            // Build tree directly over flatData + row indices
            var tree = new ExtendedIsolationTree(effectiveExtension, random, NumOps);
            tree.Build(flatData, nCols, sampleIndices, 0, maxDepth, dimKeys, dimIndices, minsBuf, maxsBuf);
            _trees.Add(tree);
        }

        // Calculate scores for training data to set threshold
        var trainingScores = ScoreAnomaliesFromFlat(flatData, nRows, nCols);
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        return ScoreAnomaliesInternal(X);
    }

    private static double[] ToFlatDoubles(Matrix<T> X)
    {
        return AnomalyTensorOps.ToTensor(X).Cast<double>().ToArray();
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

        return ScoreAnomaliesFromFlat(ToFlatDoubles(X), X.Rows, _nFeatures);
    }

    private Vector<T> ScoreAnomaliesFromFlat(double[] flatData, int nRows, int nCols)
    {
        var trees = _trees;
        if (trees == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        int nSamples = _trainingSampleSize;

        // Expected path length for BST (must use training subsample size, not test size)
        double c = nSamples > 2
            ? 2.0 * (Math.Log(nSamples - 1) + 0.5772156649) - (2.0 * (nSamples - 1) / nSamples)
            : nSamples == 2 ? 1.0 : 0.0;

        if (!(c > 0.0))
        {
            return Engine.Fill(nRows, NumOps.FromDouble(0.5));
        }

        int nTrees = trees.Count;
        double invDenom = -1.0 / (nTrees * c);
        var scores = new double[nRows];

        for (int i = 0; i < nRows; i++)
        {
            if ((i & 255) == 0) BuildCancellation.ThrowIfRequested();
            int offset = i * nCols;
            double totalPath = 0.0;
            for (int t = 0; t < nTrees; t++)
            {
                totalPath += trees[t].PathLength(flatData, offset, nCols);
            }

            // Anomaly score: s = 2^(-avgPathLength/c)
            scores[i] = Math.Pow(2.0, totalPath * invDenom);
        }

        return new Vector<double>(scores).AsTensor().Cast<T>().ToVector();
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

    private static int[] SampleIndices(int total, int sampleSize, Random random, int[] permBuf)
    {
        for (int i = 0; i < total; i++) permBuf[i] = i;
        for (int i = total - 1; i > 0; i--)
        {
            int j = random.Next(i + 1);
            int temp = permBuf[i];
            permBuf[i] = permBuf[j];
            permBuf[j] = temp;
        }

        var result = new int[sampleSize];
        Array.Copy(permBuf, result, sampleSize);
        return result;
    }

    private partial class ExtendedIsolationTree
    {
        private readonly int _extensionLevel;
        private readonly Random _random;
        private readonly INumericOperations<T> _numOps;
        [AiDotNet.Attributes.TrainableParameter]
        private Vector<T>? _normal;
        private double[]? _normalDouble;

        private T _intercept;
        private double _interceptDouble;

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

        public void Build(
            double[] data,
            int nFeatures,
            int[] rows,
            int currentDepth,
            int maxDepth,
            double[] dimKeys,
            int[] dimIndices,
            double[] mins,
            double[] maxs)
        {
            _size = rows.Length;

            if (currentDepth >= maxDepth || rows.Length <= 1)
            {
                _isLeaf = true;
                return;
            }

            // Generate random hyperplane normal
            var normalD = new double[nFeatures];

            if (_extensionLevel == 0)
            {
                // Axis-parallel (standard IF)
                int splitDim = _random.Next(nFeatures);
                normalD[splitDim] = 1.0;
            }
            else
            {
                // Extended: random direction (exact same RNG sequence as Enumerable.Range.OrderBy(_ => NextDouble()))
                for (int j = 0; j < nFeatures; j++)
                {
                    dimKeys[j] = _random.NextDouble();
                    dimIndices[j] = j;
                }

                Array.Sort(dimIndices, (a, b) =>
                {
                    int c = dimKeys[a].CompareTo(dimKeys[b]);
                    return c != 0 ? c : a.CompareTo(b);
                });

                int take = Math.Min(_extensionLevel + 1, nFeatures);
                double normSq = 0.0;
                for (int k = 0; k < take; k++)
                {
                    int d = dimIndices[k];
                    double g = SeededNoiseTensors.NextStandardNormal(_random);
                    normalD[d] = g;
                    normSq += g * g;
                }

                double norm = Math.Sqrt(normSq);
                if (norm > 1e-10)
                {
                    double invNorm = 1.0 / norm;
                    for (int j = 0; j < nFeatures; j++) normalD[j] *= invNorm;
                }
            }

            // Bounding box of the node's rows
            int firstOffset = rows[0] * nFeatures;
            for (int j = 0; j < nFeatures; j++)
            {
                double v = data[firstOffset + j];
                mins[j] = v;
                maxs[j] = v;
            }

            for (int r = 1; r < rows.Length; r++)
            {
                int offset = rows[r] * nFeatures;
                for (int j = 0; j < nFeatures; j++)
                {
                    double v = data[offset + j];
                    if (v < mins[j]) mins[j] = v;
                    if (v > maxs[j]) maxs[j] = v;
                }
            }

            double maxRange = 0.0;
            for (int j = 0; j < nFeatures; j++)
            {
                double range = maxs[j] - mins[j];
                if (range > maxRange) maxRange = range;
            }

            if (!(maxRange > 0.0))
            {
                _isLeaf = true;
                return;
            }

            // The cut goes through a point drawn uniformly from the bounding box of the node's rows
            double interceptD = 0.0;
            for (int j = 0; j < nFeatures; j++)
            {
                double share = _random.NextDouble();
                double pt = mins[j] * (1.0 - share) + maxs[j] * share;
                interceptD += normalD[j] * pt;
            }

            _normalDouble = normalD;
            _normal = new Vector<double>(normalD).AsTensor().Cast<T>().ToVector();
            _interceptDouble = interceptD;
            _intercept = _numOps.FromDouble(interceptD);

            // Split rows: projections below the intercept go left (order preserved)
            var leftBuf = new int[rows.Length];
            var rightBuf = new int[rows.Length];
            int leftCount = 0;
            int rightCount = 0;
            for (int r = 0; r < rows.Length; r++)
            {
                int row = rows[r];
                int offset = row * nFeatures;
                double proj = 0.0;
                for (int j = 0; j < nFeatures; j++) proj += data[offset + j] * normalD[j];
                if (proj < interceptD) leftBuf[leftCount++] = row;
                else rightBuf[rightCount++] = row;
            }

            var leftRows = leftCount == 0 ? Array.Empty<int>() : new int[leftCount];
            if (leftCount > 0) Array.Copy(leftBuf, leftRows, leftCount);
            var rightRows = rightCount == 0 ? Array.Empty<int>() : new int[rightCount];
            if (rightCount > 0) Array.Copy(rightBuf, rightRows, rightCount);

            _isLeaf = false;
            _left = new ExtendedIsolationTree(_extensionLevel, _random, _numOps);
            _right = new ExtendedIsolationTree(_extensionLevel, _random, _numOps);

            _left.Build(data, nFeatures, leftRows, currentDepth + 1, maxDepth, dimKeys, dimIndices, mins, maxs);
            _right.Build(data, nFeatures, rightRows, currentDepth + 1, maxDepth, dimKeys, dimIndices, mins, maxs);
        }

        /// <summary>Walks a single row down the tree and returns depth + c(size).</summary>
        public double PathLength(double[] data, int rowOffset, int nFeatures)
        {
            var node = this;
            int depth = 0;
            while (true)
            {
                if (node._isLeaf || node._left == null || node._right == null)
                {
                    return depth + EstimateC(node._size);
                }

                var normalD = node._normalDouble;
                if (normalD == null)
                {
                    if (node._normal == null) return depth + EstimateC(node._size);
                    normalD = node._normal.AsTensor().Cast<double>().ToArray();
                    node._normalDouble = normalD;
                    node._interceptDouble = node._numOps.ToDouble(node._intercept);
                }

                double proj = 0.0;
                for (int j = 0; j < nFeatures; j++) proj += data[rowOffset + j] * normalD[j];
                node = proj < node._interceptDouble ? node._left : node._right;
                depth++;
            }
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
