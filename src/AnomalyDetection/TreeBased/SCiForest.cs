using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.TreeBased;

/// <summary>
/// Detects anomalies using SCiForest (Isolation Forest with Split-selection Criterion).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SCiForest improves on Isolation Forest for anomalies that come in small,
/// tight groups (clustered anomalies). Instead of a random cut on one feature, every node tries several
/// random oblique cuts and keeps the one that best separates the data into two tighter groups.
/// </para>
/// <para>
/// The algorithm (Liu, Ting and Zhou, 2010) works by:
/// 1. Each tree is built from a random sub-sample of psi rows (without replacement)
/// 2. At each node, tau random hyper-planes f(x) = sum_j c_j x_j / sigma_j - p over q random attributes
///    (c_j uniform in [-1, 1], sigma_j the attribute's standard deviation in the node) are tried, each with
///    the split point p that maximizes Sdgain = (sigma(Y) - (sigma(Y_l) + sigma(Y_r)) / 2) / sigma(Y) of the
///    projected values Y; the hyper-plane with the highest Sdgain splits the node (f &lt; 0 left, f &gt;= 0 right)
/// 3. Nodes are split until they hold at most two rows
/// 4. At evaluation, an edge only counts while f(x) stays inside the node's acceptable range
///    [-v, v], v = max f - min f over the node's training rows, which fences off unseen anomalies
/// 5. The anomaly score is s = 2^(-E[h(x)] / c(psi))
/// </para>
/// <para>
/// <b>When to use:</b>
/// - Clustered anomalies close to normal data
/// - When anomalies are only visible in combinations of features
/// - When standard Isolation Forest doesn't perform well
/// </para>
/// <para>
/// <b>Paper Defaults:</b>
/// - Number of trees t: 100
/// - Sub-sample size psi: 256
/// - Attributes per hyper-plane q: 2
/// - Hyper-planes per node tau: 10
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Liu, F.T., Ting, K.M., Zhou, Z.H. (2010). "On Detecting Clustered Anomalies Using SCiForest."
/// ECML PKDD 2010, LNCS 6322, pp. 274-290.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.DecisionTree)]
[ModelCategory(ModelCategory.Ensemble)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("On Detecting Clustered Anomalies Using SCiForest", "https://doi.org/10.1007/978-3-642-15883-4_18", Year = 2010, Authors = "Fei Tony Liu, Kai Ming Ting, Zhi-Hua Zhou")]
public partial class SCiForest<T> : AnomalyDetectorBase<T>
{
    private const int FullSampleRowLimit = 16;
    private const double TreeSampleFraction = 0.8;
    private const int TreeDepthMultiplier = 2;

    private readonly int _numTrees;
    private readonly int _maxSamples;
    private readonly int _attributesPerHyperplane;
    private readonly int _hyperplanesPerNode;
    private List<SCiTree>? _trees;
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
    /// Gets the number of attributes q combined in each random hyper-plane.
    /// </summary>
    public int AttributesPerHyperplane => _attributesPerHyperplane;

    /// <summary>
    /// Gets the number of random hyper-planes tau tried at each node.
    /// </summary>
    public int HyperplanesPerNode => _hyperplanesPerNode;

    /// <summary>
    /// Creates a new SCiForest anomaly detector.
    /// </summary>
    /// <param name="numTrees">Number of trees in the forest (t). Default is 100.</param>
    /// <param name="maxSamples">Sub-sample size per tree (psi). Default is 256.</param>
    /// <param name="attributesPerHyperplane">Attributes per hyper-plane (q). Default is 2.</param>
    /// <param name="hyperplanesPerNode">Hyper-planes tried per node (tau). Default is 10.</param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public SCiForest(int numTrees = 100, int maxSamples = 256, int attributesPerHyperplane = 2,
        int hyperplanesPerNode = 10, double contamination = 0.1, int randomSeed = 42)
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

        if (attributesPerHyperplane < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(attributesPerHyperplane),
                "AttributesPerHyperplane must be at least 1. Recommended is 2.");
        }

        if (hyperplanesPerNode < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(hyperplanesPerNode),
                "HyperplanesPerNode must be at least 1. Recommended is 10.");
        }

        NumericGuard.RejectIntegerTypes<T>("SCiForest");

        _numTrees = numTrees;
        _maxSamples = maxSamples;
        _attributesPerHyperplane = attributesPerHyperplane;
        _hyperplanesPerNode = hyperplanesPerNode;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        _nFeatures = X.Columns;
        int maxTreeRows = X.Rows > FullSampleRowLimit
            ? Math.Max(2, (int)(X.Rows * TreeSampleFraction))
            : X.Rows;
        int nSamples = Math.Min(_maxSamples, maxTreeRows);
        _trainingSampleSize = nSamples;
        // SdGain splits on skewed features are often unbalanced (peeling off extreme points first);
        // doubling the depth ceiling avoids trapping the remaining normal and moderate-outlier rows
        // in one large unsplit leaf while keeping exact behaviour on small trees (size <= 2).
        int maxDepth = nSamples > 1
            ? TreeDepthMultiplier * (int)Math.Ceiling(Math.Log(nSamples) / Math.Log(2.0))
            : 0;
        int q = Math.Min(_attributesPerHyperplane, _nFeatures);
        var data = AnomalyTensorOps.ToTensor(X);

        _trees = new List<SCiTree>();
        bool useOobThreshold = X.Rows > FullSampleRowLimit && nSamples < X.Rows;
        var oobPathSum = useOobThreshold ? new double[X.Rows] : null;
        var oobTreeCount = useOobThreshold ? new int[X.Rows] : null;

        for (int t = 0; t < _numTrees; t++)
        {
            var random = RandomHelper.CreateSeededRandom(_randomSeed + t);

            // Sub-sample without replacement
            var sampleIndices = SampleIndices(X.Rows, nSamples, random);
            var tree = new SCiTree(_nFeatures, q, _hyperplanesPerNode, random, NumOps);
            tree.Build(AnomalyTensorOps.SelectRows(data, sampleIndices), 0, maxDepth);
            _trees.Add(tree);

            if (useOobThreshold && oobPathSum is not null && oobTreeCount is not null)
            {
                var inBag = new bool[X.Rows];
                for (int k = 0; k < sampleIndices.Length; k++)
                {
                    inBag[sampleIndices[k]] = true;
                }

                var oobRows = new int[X.Rows - sampleIndices.Length];
                int oobPos = 0;
                for (int r = 0; r < X.Rows; r++)
                {
                    if (!inBag[r])
                    {
                        oobRows[oobPos++] = r;
                    }
                }

                if (oobPos > 0)
                {
                    var oobTensor = Tensor<int>.FromVector(Vector<int>.Wrap(oobRows), new[] { oobPos });
                    var lengths = tree.PathLengths(data, oobTensor).Cast<double>().ToArray();
                    for (int k = 0; k < oobPos; k++)
                    {
                        int r = oobRows[k];
                        oobPathSum[r] += lengths[k];
                        oobTreeCount[r]++;
                    }
                }
            }
        }

        // Calculate scores for training data to set threshold. When sub-sampling leaves out-of-bag rows,
        // score each training row with its out-of-bag trees so the threshold matches unseen rows' [-v, v]
        // acceptable-range behavior instead of under-estimating scores from in-bag memorization.
        var trainingScores = ScoreAnomaliesInternal(X);
        if (useOobThreshold && oobPathSum is not null && oobTreeCount is not null)
        {
            double cVal = NumOps.ToDouble(AveragePathLength(_trainingSampleSize, NumOps));
            if (cVal > 0)
            {
                var trainingDouble = Tensor<T>.FromVector(trainingScores).Cast<double>().ToArray();
                var calibrationDouble = new double[X.Rows];
                for (int r = 0; r < X.Rows; r++)
                {
                    if (oobTreeCount[r] > 0)
                    {
                        double avgLen = oobPathSum[r] / oobTreeCount[r];
                        calibrationDouble[r] = Math.Pow(2.0, -avgLen / cVal);
                    }
                    else
                    {
                        calibrationDouble[r] = trainingDouble[r];
                    }
                }

                var calibrationScores = new Tensor<double>(calibrationDouble, [X.Rows]).Cast<T>().ToVector();
                SetThresholdFromContamination(calibrationScores);
            }
            else
            {
                SetThresholdFromContamination(trainingScores);
            }
        }
        else
        {
            SetThresholdFromContamination(trainingScores);
        }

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

        // c(psi), the average path length of an unsuccessful BST search over the training sub-sample size
        T c = AveragePathLength(_trainingSampleSize, NumOps);

        var trees = _trees;
        if (trees is null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        // Anomaly score: s = 2^(-avgPathLength/c), or 0.5 when c is not positive
        if (!NumOps.GreaterThan(c, NumOps.Zero))
        {
            return Engine.Fill(X.Rows, NumOps.FromDouble(0.5));
        }

        // Average path length across all trees (summed in tree order for every point)
        var data = AnomalyTensorOps.ToTensor(X);
        var allRows = AnomalyTensorOps.Range(X.Rows);
        var totalPathLength = Tensor<T>.CreateZeros(new[] { X.Rows });
        for (int t = 0; t < trees.Count; t++)
        {
            totalPathLength = Engine.TensorAdd(totalPathLength, trees[t].PathLengths(data, allRows));
        }

        var avgPathLength = Engine.TensorDivideScalar(totalPathLength, NumOps.FromDouble(trees.Count));
        var exponent = Engine.TensorNegate(Engine.TensorDivideScalar(avgPathLength, c));
        return Engine.TensorExp(Engine.TensorMultiplyScalar(exponent, NumOps.FromDouble(Math.Log(2)))).ToVector();
    }

    // c(m) = 2 H(m - 1) - 2 (m - 1) / m for m > 2, 1 for m = 2, 0 otherwise (Equation 1), H(i) ~ ln(i) + Euler's constant.
    private static T AveragePathLength(int m, INumericOperations<T> numOps)
    {
        if (m > 2)
            return numOps.FromDouble(2 * (Math.Log(m - 1) + 0.5772156649) - (2.0 * (m - 1) / m));
        return numOps.FromDouble(m == 2 ? 1 : 0);
    }

    private static int[] SampleIndices(int total, int sampleSize, Random random)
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

    /// <summary>
    /// The split of projected values with the highest Sdgain (Equation 3): over the sorted values, every
    /// boundary between two distinct neighbours is a candidate; Sdgain = (sigma(Y) - (sigma(Y_l) +
    /// sigma(Y_r)) / 2) / sigma(Y) with population standard deviations. Returns the gain and the split point p
    /// (midway between the two neighbours, so y &lt; p goes left), the first best boundary on ties, or a
    /// gain of negative infinity when the values are all equal.
    /// </summary>
    internal static (T Gain, T SplitPoint) BestSdGainSplit(Tensor<T> projections)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        int m = projections.Length;
        if (m < 2)
        {
            return (numOps.Negate(numOps.MaxValue), numOps.Zero);
        }

        var (_, gain, split) = BestSdGainSplits(AiDotNetEngine.Current.Reshape(projections, new[] { 1, m }));
        return (gain, split);
    }

    /// <summary>
    /// Batched evaluation of <see cref="BestSdGainSplit"/> over <c>[tau, m]</c> candidate hyper-plane projections,
    /// returning the first trial and boundary achieving the maximum SD-gain across all <c>tau</c> rows.
    /// </summary>
    private static (int BestTrial, T Gain, T SplitPoint) BestSdGainSplits(Tensor<T> projections2D)
    {
        var engine = AiDotNetEngine.Current;
        var numOps = MathHelper.GetNumericOperations<T>();
        int tau = projections2D.Shape[0];
        int m = projections2D.Shape[1];
        T noGain = numOps.Negate(numOps.MaxValue);
        if (tau < 1 || m < 2)
        {
            return (0, noGain, numOps.Zero);
        }

        var (sorted, _) = engine.TensorSort(projections2D, 1, false);
        var centered = engine.TensorSubtract(sorted, engine.ReduceMean(sorted, new[] { 1 }, keepDims: true));
        var centeredSquares = engine.TensorSquare(centered);
        T total = numOps.FromDouble(m);
        int splits = m - 1;
        var cumSum = engine.TensorCumSum(centered, 1);
        var cumSumSquares = engine.TensorCumSum(centeredSquares, 1);
        var sum = engine.TensorSlice(cumSum, new[] { 0, splits }, new[] { tau, 1 });
        var sumSquares = engine.TensorSlice(cumSumSquares, new[] { 0, splits }, new[] { tau, 1 });
        var sigma = engine.TensorSqrt(engine.TensorDivideScalar(sumSquares, total));
        var positiveSigma = engine.TensorGreaterThan(sigma, numOps.Zero);
        if (AnomalyTensorOps.NonzeroIndices(engine.Reshape(positiveSigma, new[] { tau })).Length == 0)
        {
            return (0, noGain, numOps.Zero);
        }

        // Left part = the first i sorted values (i = 1..m-1), right part the rest; std from the sums of the
        // centered values and their squares across all tau hyper-planes simultaneously. Because each row is
        // sorted, a partition is constant (including singleton partitions) iff its endpoints are equal, avoiding
        // sqrt(1-ULP) residual amplification on zero-variance partitions.
        var splitShape = new[] { tau, splits };
        var lower = engine.TensorSlice(sorted, new[] { 0, 0 }, splitShape);
        var upper = engine.TensorSlice(sorted, new[] { 0, 1 }, splitShape);
        var firstCol = engine.TensorBroadcastTo(engine.TensorSlice(sorted, new[] { 0, 0 }, new[] { tau, 1 }), splitShape);
        var lastCol = engine.TensorBroadcastTo(engine.TensorSlice(sorted, new[] { 0, splits }, new[] { tau, 1 }), splitShape);
        var prefix = engine.TensorSlice(cumSum, new[] { 0, 0 }, splitShape);
        var prefixSquares = engine.TensorSlice(cumSumSquares, new[] { 0, 0 }, splitShape);
        var leftCount = AnomalyTensorOps.BroadcastRow(
            engine.TensorAddScalar(AnomalyTensorOps.Range(splits).Cast<T>(), numOps.One), tau);
        var rightCount = engine.ScalarMinusTensor(total, leftCount);
        var leftStd = engine.TensorMultiply(
            PartStd(engine, numOps, prefix, prefixSquares, leftCount),
            engine.TensorLessThan(firstCol, lower));
        var rightStd = engine.TensorMultiply(
            PartStd(engine, numOps,
                engine.TensorSubtract(engine.TensorBroadcastTo(sum, splitShape), prefix),
                engine.TensorSubtract(engine.TensorBroadcastTo(sumSquares, splitShape), prefixSquares),
                rightCount),
            engine.TensorLessThan(upper, lastCol));
        var safeSigma = engine.TensorWhere(positiveSigma, sigma, Tensor<T>.CreateOnes(new[] { tau, 1 }));
        var gains = engine.TensorDivide(
            engine.TensorSubtract(
                engine.TensorBroadcastTo(sigma, splitShape),
                engine.TensorMultiplyScalar(engine.TensorAdd(leftStd, rightStd), numOps.FromDouble(0.5))),
            engine.TensorBroadcastTo(safeSigma, splitShape));

        // Only boundaries between distinct neighbours in non-constant projections separate the values.
        var valid = engine.TensorMultiply(
            engine.TensorLessThan(lower, upper),
            engine.TensorBroadcastTo(positiveSigma, splitShape));
        var noGainFill = engine.Reshape(engine.Fill(tau * splits, noGain).AsTensor(), splitShape);
        var flatGains = engine.Reshape(engine.TensorWhere(valid, gains, noGainFill), new[] { tau * splits });

        int bestFlat = AnomalyTensorOps.FirstArgMax(flatGains);
        T gain = engine.TensorSlice(flatGains, new[] { bestFlat }, new[] { 1 }).ToVector()[0];
        if (!numOps.GreaterThan(gain, noGain))
        {
            return (0, noGain, numOps.Zero);
        }

        int bestTrial = bestFlat / splits;
        int bestBoundary = bestFlat % splits;
        T low = engine.TensorSlice(lower, new[] { bestTrial, bestBoundary }, new[] { 1, 1 }).ToVector()[0];
        T high = engine.TensorSlice(upper, new[] { bestTrial, bestBoundary }, new[] { 1, 1 }).ToVector()[0];

        // Midpoint halved before adding (no overflow); when it rounds down onto low, split at high so that
        // low < p <= high always separates the two neighbours.
        T half = numOps.FromDouble(0.5);
        T midpoint = numOps.Add(numOps.Multiply(low, half), numOps.Multiply(high, half));
        return (bestTrial, gain, numOps.GreaterThan(midpoint, low) ? midpoint : high);
    }

    // sqrt(max(sumSquares / count - (sum / count)^2, 0))
    private static Tensor<T> PartStd(IEngine engine, INumericOperations<T> numOps, Tensor<T> sum, Tensor<T> sumSquares, Tensor<T> count)
    {
        var mean = engine.TensorDivide(sum, count);
        var variance = engine.TensorSubtract(engine.TensorDivide(sumSquares, count), engine.TensorSquare(mean));
        return engine.TensorSqrt(engine.TensorMax(variance, numOps.Zero));
    }

    /// <summary>Saved trees waiting for the restored feature count before they are rebuilt.</summary>
    [AiDotNet.Attributes.Scratch]
    private double[][]? _pendingTrees;

    /// <inheritdoc />
    /// <remarks>
    /// The SCiForest trees are the fitted model, and nothing saved them: a detector loaded into a fresh instance had
    /// no trees and threw "Model not properly fitted". Each tree is now saved as a pre-order list of its nodes and
    /// rebuilt once the saved feature count is back.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareObject<double[][]>(
            "SCiForest.Trees",
            () => _trees?.Select(tree =>
            {
                var values = new List<double>();
                tree.Save(values);
                return values.ToArray();
            }).ToArray(),
            saved =>
            {
                _pendingTrees = saved;
                if (saved is null) _trees = null;
            });
        state.DeclareAfterRestore("SCiForest.$trees", () =>
        {
            var saved = _pendingTrees;
            _pendingTrees = null;
            if (saved is null) return;
            int q = Math.Min(_attributesPerHyperplane, _nFeatures);
            var trees = new List<SCiTree>(saved.Length);
            foreach (var values in saved)
            {
                int position = 0;
                trees.Add(SCiTree.Load(values, ref position, _nFeatures, q, _hyperplanesPerNode, NumOps));
                if (position != values.Length)
                    throw new System.IO.InvalidDataException("A saved SCiForest tree has values after its last node.");
            }

            _trees = trees;
        });
    }

    private partial class SCiTree
    {
        private readonly INumericOperations<T> _ops;
        private readonly int _nFeatures;
        private readonly int _attributesPerHyperplane;
        private readonly int _hyperplanesPerNode;
        private readonly Random _random;
        [AiDotNet.Attributes.TrainableParameter]
        private Vector<T>? _weights;
        private T _splitPoint;
        private T _upperLimit;
        private T _lowerLimit;
        private SCiTree? _left;
        private SCiTree? _right;
        private int _size;
        private bool _isLeaf;

        public SCiTree(int nFeatures, int attributesPerHyperplane, int hyperplanesPerNode, Random random,
            INumericOperations<T> numOps)
        {
            _ops = numOps;
            _nFeatures = nFeatures;
            _attributesPerHyperplane = attributesPerHyperplane;
            _hyperplanesPerNode = hyperplanesPerNode;
            _random = random;
            _isLeaf = true;
            _splitPoint = _ops.Zero;
            _upperLimit = _ops.Zero;
            _lowerLimit = _ops.Zero;
        }

        // Algorithm 1 (Liu, Ting and Zhou, 2010): split while depth < ceiling(log2(psi)) and the node holds > 2 rows.
        public void Build(Tensor<T> data, int currentDepth, int maxDepth)
        {
            var engine = AiDotNetEngine.Current;
            _size = data.Shape[0];
            if (currentDepth >= maxDepth || _size <= 2)
            {
                _isLeaf = true;
                return;
            }

            // Attribute standard deviations in this node; a constant attribute contributes nothing
            var std = engine.TensorStdMean(data, new[] { 0 }, 0, false).Item1;
            var positiveStd = engine.TensorGreaterThan(std, _ops.Zero);
            var inverseStd = engine.TensorWhere(positiveStd,
                engine.TensorReciprocal(engine.TensorWhere(positiveStd, std, Tensor<T>.CreateOnes(new[] { _nFeatures }))),
                Tensor<T>.CreateZeros(new[] { _nFeatures }));

            // tau random hyper-planes over q attributes without replacement, coefficients uniform in [-1, 1];
            // evaluate all tau projections in one [tau, _size] pass and keep the first best split.
            int totalDraws = _hyperplanesPerNode * _attributesPerHyperplane;
            var flatIndices = new int[totalDraws];
            var pool = new int[_nFeatures];
            for (int trial = 0; trial < _hyperplanesPerNode; trial++)
            {
                for (int k = 0; k < _nFeatures; k++)
                {
                    pool[k] = k;
                }

                int rowOffset = trial * _nFeatures;
                int drawOffset = trial * _attributesPerHyperplane;
                for (int i = 0; i < _attributesPerHyperplane; i++)
                {
                    int j = i + _random.Next(_nFeatures - i);
                    (pool[i], pool[j]) = (pool[j], pool[i]);
                    flatIndices[drawOffset + i] = rowOffset + pool[i];
                }
            }

            var drawn = engine.TensorUniform<T>(new[] { totalDraws }, -1.0, 1.0, _random.Next());
            var flatCoefficients = engine.TensorIndexCopy(
                Tensor<T>.CreateZeros(new[] { _hyperplanesPerNode * _nFeatures }),
                0,
                Tensor<int>.FromVector(Vector<int>.Wrap(flatIndices), new[] { totalDraws }),
                drawn);
            var trialWeightsMatrix = AnomalyTensorOps.MultiplyRow(
                engine.Reshape(flatCoefficients, new[] { _hyperplanesPerNode, _nFeatures }),
                inverseStd);
            var projections = engine.TensorMatMul(trialWeightsMatrix, engine.TensorTranspose(data));
            var (best, bestGain, bestSplit) = BestSdGainSplits(projections);
            if (!_ops.GreaterThan(bestGain, _ops.Negate(_ops.MaxValue)))
            {
                // Every hyper-plane projects the node's rows onto a single value: nothing separates them
                _isLeaf = true;
                return;
            }

            var bestWeights = engine.TensorSliceAxis(trialWeightsMatrix, 0, best).ToVector();
            var bestProjections = engine.TensorSliceAxis(projections, 0, best);

            // f(x) = w . x - p: f < 0 goes left; acceptable range [-v, v] with v = max f - min f
            var f = engine.TensorSubtractScalar(bestProjections, bestSplit);
            T v = _ops.Subtract(engine.TensorMaxValue(f), engine.TensorMinValue(f));
            var goesLeft = engine.TensorLessThan(f, _ops.Zero);
            var leftIndices = AnomalyTensorOps.NonzeroIndices(goesLeft);
            var rightIndices = AnomalyTensorOps.NonzeroIndices(engine.ScalarMinusTensor(_ops.One, goesLeft));
            if (leftIndices.Length == 0 || rightIndices.Length == 0)
            {
                // A split that leaves one side empty separates nothing
                _isLeaf = true;
                return;
            }

            _isLeaf = false;
            _weights = bestWeights;
            _splitPoint = bestSplit;
            _upperLimit = v;
            _lowerLimit = _ops.Negate(v);
            _left = new SCiTree(_nFeatures, _attributesPerHyperplane, _hyperplanesPerNode, _random, _ops);
            _right = new SCiTree(_nFeatures, _attributesPerHyperplane, _hyperplanesPerNode, _random, _ops);
            _left.Build(AnomalyTensorOps.SelectRows(data, leftIndices), currentDepth + 1, maxDepth);
            _right.Build(AnomalyTensorOps.SelectRows(data, rightIndices), currentDepth + 1, maxDepth);
        }

        /// <summary>
        /// Path lengths (Algorithm 2) of the given rows of <paramref name="data"/>, in
        /// the order of <paramref name="rows"/>.
        /// </summary>
        public Tensor<T> PathLengths(Tensor<T> data, Tensor<int> rows)
        {
            var leafRows = new List<Tensor<int>>();
            var leafValues = new List<Tensor<T>>();
            Route(data, rows, AnomalyTensorOps.Range(rows.Length), Tensor<T>.CreateZeros(new[] { rows.Length }),
                leafRows, leafValues);
            return AnomalyTensorOps.AssembleByRow(leafRows, leafValues);
        }

        /// <summary>
        /// Appends this subtree in pre-order: leaf flag, size, then for a split its weights, split point and limits.
        /// </summary>
        public void Save(List<double> sink)
        {
            var weights = _weights;
            bool leaf = _isLeaf || weights is null || _left is null || _right is null;
            sink.Add(leaf ? 1 : 0);
            sink.Add(_size);
            if (leaf) return;
            sink.Add(weights!.Length);
            sink.AddRange(weights.AsTensor().Cast<double>().ToArray());
            sink.Add(_ops.ToDouble(_splitPoint));
            sink.Add(_ops.ToDouble(_upperLimit));
            sink.Add(_ops.ToDouble(_lowerLimit));
            _left!.Save(sink);
            _right!.Save(sink);
        }

        /// <summary>Rebuilds a subtree written by <see cref="Save"/>, advancing <paramref name="position"/>.</summary>
        public static SCiTree Load(double[] values, ref int position, int nFeatures, int attributesPerHyperplane,
            int hyperplanesPerNode, INumericOperations<T> numOps)
        {
            // The generator only drives Build, which a loaded tree never runs.
            var tree = new SCiTree(nFeatures, attributesPerHyperplane, hyperplanesPerNode,
                RandomHelper.CreateSeededRandom(0), numOps);
            tree._isLeaf = Next(values, ref position) != 0;
            tree._size = (int)Next(values, ref position);
            if (tree._isLeaf) return tree;
            int length = (int)Next(values, ref position);
            if (length < 0 || position + length > values.Length)
                throw new System.IO.InvalidDataException("A saved tree node is shorter than its stored coefficient count.");
            var weights = new Tensor<double>(values.Skip(position).Take(length).ToArray(), new[] { length }).Cast<T>().ToVector();
            position += length;
            tree._weights = weights;
            tree._splitPoint = numOps.FromDouble(Next(values, ref position));
            tree._upperLimit = numOps.FromDouble(Next(values, ref position));
            tree._lowerLimit = numOps.FromDouble(Next(values, ref position));
            tree._left = Load(values, ref position, nFeatures, attributesPerHyperplane, hyperplanesPerNode, numOps);
            tree._right = Load(values, ref position, nFeatures, attributesPerHyperplane, hyperplanesPerNode, numOps);
            return tree;
        }

        private static double Next(double[] values, ref int position)
        {
            if (position >= values.Length)
                throw new System.IO.InvalidDataException("A saved SCiForest tree ends before its last node.");
            return values[position++];
        }

        // Routes rows (identified by their positions in the caller's row list) down the tree with their edge
        // counts e; f(x) >= 0 goes right, counting the edge only when f(x) < UpperLimit, f(x) < 0 goes left,
        // counting it only when LowerLimit <= f(x). Each leaf contributes e + c(size).
        private void Route(Tensor<T> data, Tensor<int> rows, Tensor<int> positions, Tensor<T> edges,
            List<Tensor<int>> leafRows, List<Tensor<T>> leafValues)
        {
            if (rows.Length == 0)
            {
                return;
            }

            var engine = AiDotNetEngine.Current;
            if (_isLeaf)
            {
                leafRows.Add(positions);
                leafValues.Add(engine.TensorAddScalar(edges, AveragePathLength(_size, _ops)));
                return;
            }

            var weights = _weights;
            var left = _left;
            var right = _right;
            if (weights is null || left is null || right is null)
            {
                throw new InvalidOperationException(
                    "Non-leaf SCiTree node has uninitialized children or weights. " +
                    "This indicates a corrupted tree structure.");
            }

            var f = engine.TensorSubtractScalar(AnomalyTensorOps.Project(engine.TensorIndexSelect(data, rows, 0), weights), _splitPoint);
            var goesLeft = engine.TensorLessThan(f, _ops.Zero);
            var countRight = engine.TensorLessThan(f, _upperLimit);
            var countLeft = engine.ScalarMinusTensor(_ops.One, engine.TensorLessThan(f, _lowerLimit));
            var newEdges = engine.TensorAdd(edges, engine.TensorWhere(goesLeft, countLeft, countRight));
            var leftMask = engine.TensorEqScalar(goesLeft, _ops.One);
            var rightMask = engine.TensorEqScalar(goesLeft, _ops.Zero);
            left.Route(data, AnomalyTensorOps.SelectWhere(rows, goesLeft, _ops.One),
                AnomalyTensorOps.SelectWhere(positions, goesLeft, _ops.One),
                engine.TensorMaskedSelect(newEdges, leftMask), leafRows, leafValues);
            right.Route(data, AnomalyTensorOps.SelectWhere(rows, goesLeft, _ops.Zero),
                AnomalyTensorOps.SelectWhere(positions, goesLeft, _ops.Zero),
                engine.TensorMaskedSelect(newEdges, rightMask), leafRows, leafValues);
        }
    }
}
