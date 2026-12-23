using AiDotNet.Clustering.Partitioning;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Neural;

/// <summary>
/// Self-Organizing Map (SOM) / Kohonen Network implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// A Self-Organizing Map is an unsupervised neural network that learns a
/// low-dimensional representation of high-dimensional input data. The map
/// preserves topological relationships: similar inputs activate nearby neurons.
/// </para>
/// <para>
/// Algorithm:
/// 1. Initialize neuron weights randomly
/// 2. For each training sample:
///    a. Find the Best Matching Unit (BMU) - closest neuron
///    b. Update BMU and neighbors to be more like the input
///    c. Decay learning rate and neighborhood radius over time
/// 3. Repeat for many iterations
/// </para>
/// <para><b>For Beginners:</b> SOM creates a "neural map" of your data.
///
/// Think of it like training a room full of students:
/// - Each student (neuron) specializes in a topic
/// - Students sitting near each other learn similar topics
/// - Over time, each student becomes expert in their area
///
/// The result is a 2D map where:
/// - Each neuron represents a prototype pattern
/// - Nearby neurons represent similar patterns
/// - You can visualize high-dimensional data on a 2D grid
///
/// Great for:
/// - Data visualization
/// - Finding cluster structure
/// - Understanding data topology
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new SelfOrganizingMap&lt;double&gt;(new SOMOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// Vector&lt;double&gt;? labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.NeuralNetwork)]
[ModelTask(ModelTask.Clustering)]
[ModelTask(ModelTask.DimensionalityReduction)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Self-Organized Formation of Topologically Correct Feature Maps", "https://doi.org/10.1007/BF00337288", Year = 1982, Authors = "Teuvo Kohonen")]
[TaskVariantOf(typeof(AiDotNet.NeuralNetworks.SelfOrganizingMap<>), "clustering")]
public partial class SelfOrganizingMap<T> : ClusteringBase<T>
{
    private readonly SOMOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>The fitted codebook [GridHeight * GridWidth, NumFeatures]; neuron r * GridWidth + c.</summary>
    private Matrix<T>? _weights;
    private Matrix<T> FittedWeights => _weights ?? throw new InvalidOperationException("SOM not fitted. Call Fit() or FitPredict() first.");
    private int[]? _neuronLabels;

    /// <summary>
    /// Initializes a new SOM instance.
    /// </summary>
    /// <param name="options">The SOM options.</param>
    public SelfOrganizingMap(SOMOptions<T>? options = null)
        : base(options ?? new SOMOptions<T>())
    {
        _options = (SOMOptions<T>)Options;
        OptionsGiven = options is not null;
    }

    /// <inheritdoc/>
    private protected override string OptionsNeededAfterLoading => "GridWidth, GridHeight and Topology";

    /// <summary>
    /// Gets the neuron weight vectors (GridHeight x GridWidth x NumFeatures).
    /// </summary>
    public Tensor<T>? Weights => _weights is null
        ? null
        : Engine.Reshape(Tensor<T>.FromMatrix(_weights), new[] { _options.GridHeight, _options.GridWidth, _weights.Columns });

    /// <summary>
    /// Gets the cluster label assigned to each neuron (GridHeight x GridWidth).
    /// </summary>
    public int[]? NeuronLabels => _neuronLabels;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (SelfOrganizingMap<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        x = TrainingColumns(x);
        int n = x.Rows;
        int d = x.Columns;
        ValidateFit(x);
        NumFeatures = d;

        int width = _options.GridWidth;
        int height = _options.GridHeight;
        int numNeurons = width * height;

        var rand = FitSeed.Start(_options.Seed, out int seed);
        UsedSeed = seed;

        // SOM_PAK's random initialization: every codebook component uniform within that component's data range
        // (a range below 1e-10 spans one unit). Matrix.CreateRandom draws rand.NextDouble() row by row (neuron
        // r * width + c, then feature): the stream order of SelfOrganizingMapCore.InitializeWithinRange.
        var data = Tensor<T>.FromMatrix(x);
        var minVals = Engine.TensorAmin(data, new[] { 0 }, true);
        var range = Engine.TensorSubtract(Engine.ReduceMax(data, new[] { 0 }, true), minVals);
        range = Engine.TensorWhere(
            Engine.TensorLessThan(range, NumericTolerance.Of<T>(1e-10)), Engine.TensorOnesLike(range), range);
        var shape = new[] { numNeurons, d };
        var uniform = Tensor<T>.FromMatrix(Matrix<T>.CreateRandom(rand, numNeurons, d));
        var initialCodebook = Engine.TensorAdd(
            Engine.TensorBroadcastTo(minVals, shape),
            Engine.TensorMultiply(uniform, Engine.TensorBroadcastTo(range, shape)));

        // SOM_PAK's schedules on the shared map.
        var map = new NeuralNetworks.SelfOrganizingMapCore<T>(new NeuralNetworks.SelfOrganizingMapConfiguration(
            width, height, d, _options.MaxIterations, _options.InitialLearningRate, _options.InitialNeighborhoodRadius,
            _options.Topology, _options.NeighborhoodType), initialCodebook);
        for (int iter = 0; iter < _options.MaxIterations; iter++)
        {
            // A random training sample each step (SOM_PAK's -rand order).
            int sampleIdx = rand.Next(n);
            map.Step(x.GetRowReadOnlySpan(sampleIdx), iter, Distance);
        }
        _weights = map.Codebook.ToMatrix();

        var neuronCenters = ClusterNeurons(FittedWeights, rand.Next());

        // Set labels for each training sample
        var bmus = FindBMUs(x);
        var trainedNeuronLabels = _neuronLabels;
        Labels = trainedNeuronLabels is not null && n > 0
            ? ClusteringTensorOps.FromIntArray<T>(bmus.Select(b => trainedNeuronLabels[b]).ToArray())
            : new Vector<T>(n);

        // Cluster centers are the means of the training rows each cluster holds. A cluster of neurons that no row is nearest to
        // has the mean of its neurons.
        var means = ClusteringTensorOps.ClusterMeans(x, Labels, NumClusters, out var counts);
        ClusterCenters = ClusteringTensorOps.RowsWherePositive(counts, means, neuronCenters);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).

        IsTrained = true;
    }

    /// <summary>The configured distance, or null for SOM_PAK's Euclidean distance.</summary>
    private Func<Vector<T>, Vector<T>, T>? Distance => _options.DistanceMetric is { } metric ? metric.Compute : null;

    /// <summary>
    /// Best-matching neuron (r * width + c) of every row: the codebook vector nearest under the configured metric,
    /// else the smallest squared Euclidean distance (SOM_PAK); the first one on ties.
    /// </summary>
    private int[] FindBMUs(Matrix<T> x)
    {
        if (x.Rows == 0)
        {
            return Array.Empty<int>();
        }

        return _options.DistanceMetric is { } metric
            ? ClusteringTensorOps.NearestCenters(metric, x, FittedWeights)
            : ClusteringTensorOps.ArgMinRows(ClusteringTensorOps.SquaredDistances(x, FittedWeights));
    }

    private void ValidateFit(Matrix<T> x)
    {
        if (x.Rows == 0 || x.Columns == 0) throw new ArgumentException("Input data cannot be empty.");
        HostDoubles.RequireFinite(HostDoubles.Of(x), "Input data contains NaN or Infinity values.");
        if (_options.GridWidth < 1 || _options.GridHeight < 1)
        {
            throw new ArgumentException($"The grid must have at least one neuron, not {_options.GridHeight}x{_options.GridWidth}.");
        }

        if (_options.MaxIterations < 1) throw new ArgumentException($"MaxIterations must be at least 1, not {_options.MaxIterations}.");
        if (!(_options.InitialLearningRate > 0)) throw new ArgumentException($"InitialLearningRate must be above 0, not {_options.InitialLearningRate}.");
        int neurons = _options.GridWidth * _options.GridHeight;
        if (_options.NumClusters is { } clusters && (clusters < 1 || clusters > neurons))
        {
            throw new ArgumentException($"NumClusters must be between 1 and the number of neurons ({neurons}), not {clusters}.");
        }
    }

    // k-means of the codebook, the usual second stage of SOM clustering (Vesanto and Alhoniemi 2000).
    private Matrix<T> ClusterNeurons(Matrix<T> weights, int seed)
    {
        var model = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = _options.NumClusters ?? Math.Min((int)Math.Sqrt(weights.Rows), 10),
            NumInitializations = _options.NumInitializations ?? 10, Tolerance = _options.Tolerance, Seed = seed
        });
        model.Train(weights);
        NumClusters = model.NumClusters;
        _neuronLabels = ClusteringTensorOps.ToIntArray(model.Labels ?? throw new InvalidOperationException("k-means returned no labels."));
        return model.ClusterCenters ?? throw new InvalidOperationException("k-means returned no centers.");
    }

    /// <summary>
    /// Gets the 2D grid position for a data point.
    /// </summary>
    /// <param name="point">The data point.</param>
    /// <returns>Grid position (row, column).</returns>
    public (int row, int col) GetGridPosition(Vector<T> point)
    {
        point = SelectedColumns(point);
        ValidateIsTrained();

        int d = NumFeatures;
        var sample = point.Length == d ? point : point.GetSubVector(0, d);
        int bmu = FindBMUs(Tensor<T>.FromVector(sample, new[] { 1, d }).ToMatrix())[0];
        return (bmu / _options.GridWidth, bmu % _options.GridWidth);
    }

    /// <summary>
    /// Gets the U-Matrix (unified distance matrix) for visualization.
    /// </summary>
    /// <returns>Matrix (GridHeight x GridWidth) of average Euclidean distances to the up to 8 grid neighbors (6 on a hexagonal grid).</returns>
    public Matrix<T> GetUMatrix()
    {
        ValidateIsTrained();

        int width = _options.GridWidth;
        int height = _options.GridHeight;
        int numNeurons = width * height;
        var weights = FittedWeights;
        var weightTensor = Tensor<T>.FromMatrix(weights);

        var sum = Tensor<T>.CreateZeros(new[] { numNeurons });
        var count = new int[numNeurons];

        // Average distance to the (up to 8) grid neighbors
        for (int dr = -1; dr <= 1; dr++)
        {
            for (int dc = -1; dc <= 1; dc++)
            {
                if (dr == 0 && dc == 0) continue;

                var neighbor = new int[numNeurons];
                var valid = new int[numNeurons];
                for (int i = 0; i < numNeurons; i++)
                {
                    int nr = i / width + dr;
                    int nc = i % width + dc;

                    // Odd rows of a hexagonal grid are half a cell to the right, so each neuron has two neighbors in the
                    // rows above and below.
                    if (_options.Topology == SOMTopology.Hexagonal && dr != 0 && dc == (i / width % 2 == 1 ? -1 : 1)) continue;

                    if (_options.Topology == SOMTopology.Toroidal)
                    {
                        nr = (nr + height) % height;
                        nc = (nc + width) % width;
                    }
                    else if (nr < 0 || nr >= height || nc < 0 || nc >= width)
                    {
                        continue;
                    }

                    neighbor[i] = nr * width + nc;
                    valid[i] = 1;
                    count[i]++;
                }

                var distances = ClusteringTensorOps.RowEuclidean(
                    weightTensor, Tensor<T>.FromMatrix(ClusteringTensorOps.SelectRows(weights, neighbor)));
                sum = Engine.TensorAdd(sum, Engine.TensorMultiply(distances, ClusteringTensorOps.FromIntArray<T>(valid).AsTensor()));
            }
        }

        var counts = ClusteringTensorOps.FromIntArray<T>(count).AsTensor();
        var hasNeighbors = Engine.TensorGreaterThan(counts, NumOps.Zero);
        var average = Engine.TensorDivide(sum, Engine.TensorWhere(hasNeighbors, counts, Engine.TensorOnesLike(counts)));
        var uMatrix = Engine.TensorWhere(hasNeighbors, average, Engine.TensorZerosLike(average));
        return Engine.Reshape(uMatrix, new[] { height, width }).ToMatrix();
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        x = SelectedColumns(x);
        ValidateIsTrained();

        if (_neuronLabels is null || x.Rows == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var neuronLabels = _neuronLabels;
        return ClusteringTensorOps.FromIntArray<T>(FindBMUs(x).Select(b => neuronLabels[b]).ToArray());
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
