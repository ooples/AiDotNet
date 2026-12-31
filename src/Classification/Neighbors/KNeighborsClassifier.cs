using AiDotNet.Attributes;
using AiDotNet.Classification;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Models.Options;

namespace AiDotNet.Classification.Neighbors;

/// <summary>
/// K-Nearest Neighbors classifier that predicts based on the majority class of nearest neighbors.
/// </summary>
/// <typeparam name="T">The numeric data type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// K-Nearest Neighbors (KNN) is a non-parametric, instance-based learning algorithm.
/// It stores all training data and classifies new samples by finding the k closest
/// training samples and voting on their class labels.
/// </para>
/// <para>
/// <b>For Beginners:</b>
/// KNN is one of the simplest machine learning algorithms. Think of it as "you are the
/// company you keep." To classify something new:
///
/// 1. Find the k most similar training examples
/// 2. Look at their classes
/// 3. Return the most common class
///
/// Example: Classifying a fruit by its weight and color:
/// - New fruit: 150g, red
/// - 3 nearest neighbors: Apple (160g, red), Apple (145g, red), Cherry (10g, red)
/// - Wait! Cherry is much smaller, so it's not really "near"
/// - Actual 3 nearest: Apple, Apple, Orange -> Predicted: Apple
///
/// This is why feature scaling is important for KNN!
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var newSample = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var features = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Create a KNN classifier with k=5 neighbors
/// // Use AiModelBuilder facade for K-nearest-neighbors classification
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new KNeighborsClassifier&lt;double&gt;(new KNeighborsOptions&lt;double&gt; { NNeighbors = 5 }));
///
/// var result = builder.Build(features, labels);
/// var prediction = result.Predict(newSample);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.InstanceBased)]
[ModelTask(ModelTask.Classification)]
[ModelComplexity(ModelComplexity.Low)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Nearest Neighbor Pattern Classification", "https://doi.org/10.1109/TIT.1967.1053964")]
public partial class KNeighborsClassifier<T> : ProbabilisticClassifierBase<T>
{

    // A lazy learner: it stores training data, not parameters, as its own comment says.
    /// <summary>
    /// Gets the KNN specific options.
    /// </summary>
    protected new KNeighborsOptions<T> Options => (KNeighborsOptions<T>)base.Options;

    /// <summary>
    /// Stored training features.
    /// </summary>
    [Buffer]
    private Matrix<T>? _xTrain;

    /// <summary>
    /// Stored training labels.
    /// </summary>
    [Buffer]
    private Vector<T>? _yTrain;

    /// <summary>
    /// Initializes a new instance of the KNeighborsClassifier class.
    /// </summary>
    /// <param name="options">Configuration options for the KNN classifier.</param>
    /// <param name="regularization">Optional regularization strategy.</param>
    public KNeighborsClassifier(KNeighborsOptions<T>? options = null,
        IRegularization<T, Matrix<T>, Vector<T>>? regularization = null)
        : base(options ?? new KNeighborsOptions<T>(), regularization, new CrossEntropyWithLogitsLoss<T>())
    {
    }

    /// <summary>
    /// Returns the model type identifier for this classifier.
    /// </summary>

    /// <summary>
    /// Trains the KNN classifier by storing the training data.
    /// </summary>
    /// <remarks>
    /// KNN is a lazy learner - it doesn't actually build a model during training.
    /// It simply stores the training data for use during prediction.
    /// </remarks>
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        if (x.Rows != y.Length)
        {
            throw new ArgumentException("Number of samples in X must match length of y.");
        }

        if (Options.NNeighbors <= 0)
        {
            throw new ArgumentException($"n_neighbors ({Options.NNeighbors}) must be greater than 0.");
        }

        if (Options.NNeighbors > x.Rows)
        {
            throw new ArgumentException($"n_neighbors ({Options.NNeighbors}) cannot be greater than number of training samples ({x.Rows}).");
        }

        NumFeatures = x.Columns;
        ClassLabels = ExtractClassLabels(y);
        NumClasses = ClassLabels.Length;
        TaskType = InferTaskType(y);

        // Store training data
        _xTrain = x.Clone();
        _yTrain = y.Clone();
    }

    /// <inheritdoc/>
    public override Matrix<T> PredictProbabilities(Matrix<T> input)
    {
        if (_xTrain == null || _yTrain == null)
        {
            throw new InvalidOperationException("Model must be trained before prediction.");
        }

        if (input.Rows == 0 || NumClasses == 0)
        {
            return new Matrix<T>(input.Rows, NumClasses);
        }

        if (NeighborSearch.Supports<T>(Options.Metric))
        {
            return PredictProbabilitiesDirect(input, _xTrain);
        }

        // Process query rows in blocks so the [rows, train, features] distance tensor stays bounded
        int perRow = Math.Max(1, _xTrain.Rows * Math.Max(1, _xTrain.Columns));
        int batch = Math.Max(1, (1 << 22) / perRow);
        var queries = Tensor<T>.FromMatrix(input);
        var blocks = new List<Tensor<T>>();
        for (int start = 0; start < input.Rows; start += batch)
        {
            int rows = Math.Min(batch, input.Rows - start);
            blocks.Add(PredictBlockProbabilities(queries.Slice(0, start, start + rows)));
        }

        var probabilities = blocks.Count == 1 ? blocks[0] : Engine.TensorConcatenate(blocks.ToArray(), 0);
        return probabilities.ToMatrix();
    }

    /// <summary>
    /// Class probabilities for <c>double</c> and <c>float</c> features under every metric but cosine: an exact k-d or
    /// ball tree search when <see cref="KNeighborsOptions{T}.Algorithm"/> asks for one (Auto: at most 15 features and
    /// k below half the training set, scikit-learn's rule), otherwise an exact brute-force search that keeps only a
    /// block's <c>[queries, train]</c> distances; then the same weighted vote as the general path. Every route picks
    /// the same neighbors in the same order.
    /// </summary>
    /// <remarks>
    /// The general path subtracted every training row from every query in one <c>[queries, train, features]</c>
    /// tensor and then ran k full passes over the distances to pick the neighbors: 100x to 370x scikit-learn's
    /// predict time (#2952). Here each distance is accumulated without being stored per feature, and the neighbors
    /// are chosen with a size-k heap; the chosen neighbors, their order and therefore the votes are the ones the
    /// general path picks.
    /// </remarks>
    private Matrix<T> PredictProbabilitiesDirect(Matrix<T> input, Matrix<T> xTrain)
    {
        int n = xTrain.Rows;
        int features = xTrain.Columns;
        if (input.Columns != features)
        {
            throw new ArgumentException(
                $"The input has {input.Columns} features but the model was trained on {features}.", nameof(input));
        }

        int k = Math.Min(Options.NNeighbors, n);
        double[] train = GetTrainRowMajor(xTrain);
        double[] queries = NeighborSearch.RowMajor(input);
        bool single = typeof(T) == typeof(float);

        if (NeighborSearch.UseTree(Options.Algorithm, Options.Metric, n, features, k)
            && SearchTree(xTrain, train) is { Usable: true } tree)
        {
            var treeIndices = new int[input.Rows * k];
            var treeDistances = new double[input.Rows * k];
            tree.Nearest(queries, 0, input.Rows, k, single, treeIndices, treeDistances);
#if NET7_0_OR_GREATER
            if (typeof(T) == typeof(double))
            {
                return VoteDoubleDirect(input.Rows, k, treeIndices, treeDistances);
            }
#endif
            return Vote(
                input.Rows, k, new Tensor<int>(treeIndices, new[] { input.Rows, k }),
                new Tensor<double>(treeDistances, new[] { input.Rows, k }).Cast<T>()).ToMatrix();
        }

        // Blocks of queries whose [rows, train] distances stay within 2^21 doubles (16 MB).
        int batch = Math.Max(1, Math.Min(input.Rows, (1 << 21) / Math.Max(1, n)));
        var buffer = new double[batch * n];
#if NET7_0_OR_GREATER
        if (typeof(T) == typeof(double))
        {
            var result = new Matrix<T>(input.Rows, NumClasses);
            var indices = new int[batch * k];
            var distances = new double[batch * k];
            var yClassIndices = GetTrainClassIndices();
            for (int start = 0; start < input.Rows; start += batch)
            {
                int rows = Math.Min(batch, input.Rows - start);
                NeighborSearch.Nearest(
                    queries, start, rows, train, n, features, k, Options.Metric, Options.P, single, buffer, indices, distances);
                VoteDoubleDirectInto(result, start, rows, k, indices, distances, yClassIndices);
            }
            return result;
        }
#endif
        var blocks = new List<Tensor<T>>();
        for (int start = 0; start < input.Rows; start += batch)
        {
            int rows = Math.Min(batch, input.Rows - start);
            var indices = new int[rows * k];
            var distances = new double[rows * k];
            NeighborSearch.Nearest(
                queries, start, rows, train, n, features, k, Options.Metric, Options.P, single, buffer, indices, distances);
            blocks.Add(Vote(
                rows, k, new Tensor<int>(indices, new[] { rows, k }),
                new Tensor<double>(distances, new[] { rows, k }).Cast<T>()));
        }

        var probabilities = blocks.Count == 1 ? blocks[0] : Engine.TensorConcatenate(blocks.ToArray(), 0);
        return probabilities.ToMatrix();
    }

    [Scratch]
    private double[]? _trainRowMajor;
    [Scratch]
    private Matrix<T>? _trainRowMajorSource;
    [Scratch]
    private int[]? _yTrainClassIndices;
    [Scratch]
    private Vector<T>? _yTrainClassIndicesSource;

    private double[] GetTrainRowMajor(Matrix<T> xTrain)
    {
        if (_trainRowMajor is not null && ReferenceEquals(_trainRowMajorSource, xTrain))
        {
            return _trainRowMajor;
        }

        var rowMajor = NeighborSearch.RowMajor(xTrain);
        _trainRowMajor = rowMajor;
        _trainRowMajorSource = xTrain;
        return rowMajor;
    }

    private int[] GetTrainClassIndices()
    {
        var yTrain = _yTrain ?? throw new InvalidOperationException("_yTrain has not been initialized.");
        if (_yTrainClassIndices is not null && ReferenceEquals(_yTrainClassIndicesSource, yTrain))
        {
            return _yTrainClassIndices;
        }

        var indices = GetClassIndexTensor(yTrain).ToArray();
        _yTrainClassIndices = indices;
        _yTrainClassIndicesSource = yTrain;
        return indices;
    }

#if NET7_0_OR_GREATER
    private Matrix<T> VoteDoubleDirect(int rows, int k, int[] indices, double[] distances)
    {
        var result = new Matrix<T>(rows, NumClasses);
        VoteDoubleDirectInto(result, 0, rows, k, indices, distances, GetTrainClassIndices());
        return result;
    }

    private void VoteDoubleDirectInto(
        Matrix<T> result, int rowOffset, int rows, int k, int[] indices, double[] distances, int[] yClassIndices)
    {
        int numClasses = NumClasses;
        bool distanceWeighted = Options.Weights == WeightingScheme.Distance;
        double uniformProb = 1.0 / numClasses;
        const double closeTol = 1e-10;

        for (int r = 0; r < rows; r++)
        {
            var dstSpan = result.GetRowSpan(rowOffset + r);
            var dst = System.Runtime.InteropServices.MemoryMarshal.CreateSpan(
                ref System.Runtime.CompilerServices.Unsafe.As<T, double>(ref System.Runtime.InteropServices.MemoryMarshal.GetReference(dstSpan)),
                numClasses);
            dst.Clear();

            int baseIdx = r * k;
            double totalWeight = 0.0;

            if (!distanceWeighted)
            {
                for (int j = 0; j < k; j++)
                {
                    int cls = yClassIndices[indices[baseIdx + j]];
                    if ((uint)cls < (uint)numClasses)
                    {
                        dst[cls] += 1.0;
                        totalWeight += 1.0;
                    }
                }
            }
            else
            {
                double minDist = double.PositiveInfinity;
                bool hasClose = false;
                for (int j = 0; j < k; j++)
                {
                    double d = distances[baseIdx + j];
                    if (d < closeTol) hasClose = true;
                    if (d < minDist) minDist = d;
                }

                if (hasClose)
                {
                    for (int j = 0; j < k; j++)
                    {
                        if (distances[baseIdx + j] < closeTol)
                        {
                            int cls = yClassIndices[indices[baseIdx + j]];
                            if ((uint)cls < (uint)numClasses)
                            {
                                dst[cls] += 1.0;
                                totalWeight += 1.0;
                            }
                        }
                    }
                }
                else
                {
                    for (int j = 0; j < k; j++)
                    {
                        double w = minDist / distances[baseIdx + j];
                        int cls = yClassIndices[indices[baseIdx + j]];
                        if ((uint)cls < (uint)numClasses)
                        {
                            dst[cls] += w;
                            totalWeight += w;
                        }
                    }
                }
            }

            if (totalWeight > 0.0)
            {
                double invTotal = 1.0 / totalWeight;
                for (int c = 0; c < numClasses; c++) dst[c] *= invTotal;
            }
            else
            {
                for (int c = 0; c < numClasses; c++) dst[c] = uniformProb;
            }
        }
    }
#endif

    /// <summary>
    /// The k-d or ball tree over the training rows (<see cref="KNeighborsOptions{T}.Algorithm"/>,
    /// <see cref="KNeighborsOptions{T}.LeafSize"/>), built on first use and kept while the training data, the metric
    /// and the tree settings are unchanged.
    /// </summary>
    [Scratch]
    private TreeCache? _tree;

    /// <summary>A tree and what it was built from.</summary>
    private sealed class TreeCache
    {
        internal TreeCache(Matrix<T> train, KNNAlgorithm algorithm, int leafSize, DistanceMetric metric, double p, NeighborSearch.Tree tree)
        {
            Train = train;
            Algorithm = algorithm;
            LeafSize = leafSize;
            Metric = metric;
            P = p;
            Tree = tree;
        }

        internal Matrix<T> Train { get; }

        internal KNNAlgorithm Algorithm { get; }

        internal int LeafSize { get; }

        internal DistanceMetric Metric { get; }

        internal double P { get; }

        internal NeighborSearch.Tree Tree { get; }
    }

    private NeighborSearch.Tree SearchTree(Matrix<T> xTrain, double[] train)
    {
        if (Options.LeafSize < 1)
        {
            throw new ArgumentOutOfRangeException(
                nameof(KNeighborsOptions<T>.LeafSize), Options.LeafSize, "LeafSize must be at least 1.");
        }

        var cache = _tree;
        if (cache is not null && ReferenceEquals(cache.Train, xTrain) && cache.Algorithm == Options.Algorithm
            && cache.LeafSize == Options.LeafSize && cache.Metric == Options.Metric && cache.P.Equals(Options.P))
        {
            return cache.Tree;
        }

        // Auto picks the k-d tree, as scikit-learn does for these metrics.
        var tree = new NeighborSearch.Tree(
            train, xTrain.Rows, xTrain.Columns, Options.LeafSize, Options.Algorithm == KNNAlgorithm.BallTree,
            Options.Metric, Options.P);
        _tree = new TreeCache(xTrain, Options.Algorithm, Options.LeafSize, Options.Metric, Options.P, tree);
        return tree;
    }

    /// <summary>
    /// Predicts class probabilities for a block of query rows.
    /// </summary>
    private Tensor<T> PredictBlockProbabilities(Tensor<T> queries)
    {
        var xTrain = _xTrain ?? throw new InvalidOperationException("_xTrain has not been initialized.");
        var engine = Engine;

        int rows = queries.Shape[0];
        int n = xTrain.Rows;

        // Distances to all training samples, then the k nearest
        var distances = ComputeDistances(queries, Tensor<T>.FromMatrix(xTrain));
        int k = Math.Min(Options.NNeighbors, n);
        var nearestIndices = SelectNearest(distances, k);
        var nearestDistances = engine.TensorTakeAlongDim(distances, nearestIndices, 1);
        return Vote(rows, k, nearestIndices, nearestDistances);
    }

    /// <summary>
    /// The class probabilities of <paramref name="rows"/> queries from their k nearest training samples
    /// (<c>[rows, k]</c> indices and distances): each neighbor votes for its class with its weight.
    /// </summary>
    private Tensor<T> Vote(int rows, int k, Tensor<int> nearestIndices, Tensor<T> nearestDistances)
    {
        var yTrain = _yTrain ?? throw new InvalidOperationException("_yTrain has not been initialized.");
        var engine = Engine;
        var nearest = nearestIndices.Reshape(rows * k);

        // Compute weighted votes: sum of weights of the neighbors of each class
        var neighborClasses = engine.TensorGather(GetClassIndexTensor(yTrain), nearest, 0);
        var oneHot = engine.TensorOneHot<T>(neighborClasses, NumClasses).Reshape(rows, k, NumClasses);
        var weights = GetWeights(nearestDistances).Reshape(rows, k, 1);
        var classVotes = engine.ReduceSum(engine.TensorMultiply(oneHot, weights), new[] { 1 }, false);

        // Normalize to probabilities (uniform when the total weight is not positive)
        var totalWeight = engine.ReduceSum(classVotes, new[] { 1 }, true);
        var hasWeight = engine.TensorGreaterThan(totalWeight, NumOps.Zero);
        var uniform = new Tensor<T>(new[] { rows, NumClasses });
        engine.TensorFill(uniform, NumOps.FromDouble(1.0 / NumClasses));
        var normalized = engine.TensorDivide(classVotes, totalWeight);
        var condition = engine.TensorAdd(new Tensor<T>(new[] { rows, NumClasses }), hasWeight);
        return engine.TensorWhere(condition, normalized, uniform);
    }

    /// <summary>
    /// The [rows, k] indices of the k nearest training samples per row, in the order of a partial selection
    /// sort: at step i the first strictly smallest remaining distance (in the current arrangement) is swapped
    /// into position i. Ties are therefore resolved exactly as the per-sample selection loop resolved them.
    /// </summary>
    private Tensor<int> SelectNearest(Tensor<T> distances, int k)
    {
        var engine = Engine;
        int rows = distances.Shape[0];
        int n = distances.Shape[1];
        var arrangement = new int[rows * n];
        for (int r = 0; r < rows; r++)
        {
            for (int j = 0; j < n; j++)
            {
                arrangement[r * n + j] = j;
            }
        }

        for (int i = 0; i < k; i++)
        {
            // Distances in the current arrangement from position i on; argmin returns the first minimum
            var order = new Tensor<int>(arrangement, new[] { rows, n }).Slice(1, i, n);
            var remaining = engine.TensorTakeAlongDim(distances, order, 1);
            var minPositions = engine.TensorArgMin(remaining, 1).ToArray();
            for (int r = 0; r < rows; r++)
            {
                int minIdx = i + minPositions[r];
                if (minIdx != i)
                {
                    (arrangement[r * n + i], arrangement[r * n + minIdx]) = (arrangement[r * n + minIdx], arrangement[r * n + i]);
                }
            }
        }

        return new Tensor<int>(arrangement, new[] { rows, n }).Slice(1, 0, k);
    }

    /// <summary>
    /// Computes the [queries, train] distances between every query and training sample for the configured metric.
    /// </summary>
    private Tensor<T> ComputeDistances(Tensor<T> queries, Tensor<T> train)
    {
        var engine = Engine;
        int rows = queries.Shape[0];
        int n = train.Shape[0];
        int d = train.Shape[1];

        if (Options.Metric == DistanceMetric.Cosine)
        {
            return ComputeCosineDistances(queries, train);
        }

        var diff = engine.TensorSubtract(queries.Reshape(rows, 1, d), train.Reshape(1, n, d));
        int[] featureAxis = { 2 };

        // Minkowski and Euclidean norms are scaled by the largest |difference| so that the powers
        // cannot overflow (a Half square overflows once a difference exceeds 255)
        return Options.Metric switch
        {
            DistanceMetric.Manhattan => engine.ReduceSum(engine.TensorAbs(diff), featureAxis, false),
            DistanceMetric.Minkowski => ScaledNorms(diff, 2, Options.P),
            DistanceMetric.Chebyshev => engine.TensorClampMin(engine.ReduceMax(engine.TensorAbs(diff), featureAxis, false), NumOps.Zero),
            _ => ScaledNorms(diff, 2, 2.0)
        };
    }

    /// <summary>
    /// 1 - cosine similarity; the similarity is clamped to [-1, 1] and is 0 when either norm is ~0.
    /// </summary>
    private Tensor<T> ComputeCosineDistances(Tensor<T> queries, Tensor<T> train)
    {
        var engine = Engine;
        int rows = queries.Shape[0];
        int n = train.Shape[0];

        // Similarity as the dot product of unit rows: a.b and |a|^2 |b|^2 overflow in Half. The norm
        // product may still overflow to infinity, which only matters for the near-zero test below.
        var queryNorms = ScaledNorms(queries, 1, 2.0).Reshape(rows, 1);
        var trainNorms = ScaledNorms(train, 1, 2.0).Reshape(1, n);
        var unitQueries = engine.TensorDivide(queries, engine.TensorBroadcastTo(NonZero(queryNorms), queries.Shape.ToArray()));
        var unitTrain = engine.TensorDivide(train, engine.TensorBroadcastTo(NonZero(trainNorms.Reshape(n, 1)), train.Shape.ToArray()));
        var dot = engine.TensorMatMul(unitQueries, engine.TensorTranspose(unitTrain));
        var denominator = engine.TensorMultiply(
            engine.TensorBroadcastTo(queryNorms, new[] { rows, n }), engine.TensorBroadcastTo(trainNorms, new[] { rows, n }));
        var similarity = engine.TensorClamp(dot, NumOps.FromDouble(-1.0), NumOps.One);
        var valid = engine.TensorGreaterThan(denominator, Tolerance(1e-10));
        var zeros = new Tensor<T>(new[] { rows, n });
        return engine.ScalarMinusTensor(NumOps.One, engine.TensorWhere(valid, similarity, zeros));
    }

    /// <summary>
    /// Gets the weight of every neighbor based on the weighting scheme.
    /// </summary>
    private Tensor<T> GetWeights(Tensor<T> distances)
    {
        var engine = Engine;
        var ones = new Tensor<T>(distances.Shape.ToArray());
        engine.TensorFill(ones, NumOps.One);
        if (Options.Weights != WeightingScheme.Distance)
        {
            return ones;
        }

        // As scikit-learn's weights='distance': in a row with neighbors at (near) zero distance those
        // neighbors get weight 1 and the others 0. Other rows get 1 / distance, multiplied by the row's
        // smallest distance (the probabilities are ratios, so this cancels): the weights stay in (0, 1]
        // instead of overflowing Half (a fixed 1e10 weight was infinity there).
        var shape = distances.Shape.ToArray();
        var close = engine.TensorLessThan(distances, Tolerance(1e-10));
        var rowHasClose = engine.TensorGreaterThan(engine.ReduceMax(close, new[] { 1 }, true), NumOps.Zero);
        var nearest = engine.TensorBroadcastTo(engine.TensorAmin(distances, new[] { 1 }, keepDims: true), shape);
        // Divide by 1 where the distance is (near) zero: those entries are replaced below, and a zero divisor
        // throws DivideByZeroException for decimal (the scalar loop never divided by a near-zero distance)
        var inverse = engine.TensorDivide(nearest, engine.TensorWhere(close, ones, distances));
        return engine.TensorWhere(engine.TensorBroadcastTo(rowHasClose, shape), close, inverse);
    }

    /// <summary>
    /// <paramref name="values"/> with every entry that is not positive replaced by 1.
    /// </summary>
    private Tensor<T> NonZero(Tensor<T> values)
    {
        var ones = new Tensor<T>(values.Shape.ToArray());
        Engine.TensorFill(ones, NumOps.One);
        return Engine.TensorWhere(Engine.TensorGreaterThan(values, NumOps.Zero), values, ones);
    }

    /// <inheritdoc/>
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newModel = (KNeighborsClassifier<T>)Clone();
        newModel.SetParameters(parameters);
        return newModel;
    }

    /// <inheritdoc/>
    public Vector<T> ComputeGradients(Matrix<T> input, Vector<T> target, ILossFunction<T>? lossFunction = null)
    {
        // KNN doesn't use gradient-based optimization
        // Return zero gradients for compatibility
        return new Vector<T>(NumFeatures);
    }

    /// <inheritdoc/>
    public void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        // KNN doesn't use gradient-based optimization
        // This is a no-op for compatibility
    }

    /// <inheritdoc/>
    public override ModelMetadata<T> GetModelMetadata()
    {
        var metadata = base.GetModelMetadata();
        metadata.AdditionalInfo["NNeighbors"] = Options.NNeighbors;
        metadata.AdditionalInfo["Metric"] = Options.Metric.ToString();
        metadata.AdditionalInfo["Weights"] = Options.Weights.ToString();
        metadata.AdditionalInfo["TrainingSamples"] = _xTrain?.Rows ?? 0;
        return metadata;
    }
}
