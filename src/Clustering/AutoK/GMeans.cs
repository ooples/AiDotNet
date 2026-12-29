using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.AutoK;

/// <summary>
/// G-Means clustering with automatic K determination using Gaussian tests.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// G-Means tests whether data in each cluster comes from a Gaussian distribution.
/// If not, the cluster is split. It uses the Anderson-Darling test projected
/// onto the principal direction connecting cluster centers.
/// </para>
/// <para>
/// Algorithm:
/// 1. Start with K=1 (all data in one cluster)
/// 2. Run k-means over all rows from the present centers
/// 3. For each cluster, find two child centers and project its rows onto the line between them
/// 4. If the projection is not Gaussian (Anderson-Darling), replace the center by its children
/// 5. Repeat from step 2 until no cluster is split or max K is reached
/// </para>
/// <para><b>For Beginners:</b> G-Means assumes good clusters are Gaussian.
///
/// A Gaussian distribution is the famous "bell curve":
/// - Most points near the center
/// - Fewer points as you go farther out
/// - Symmetric left and right
///
/// If a cluster doesn't look like a bell curve:
/// - It might contain multiple groups
/// - Split it into two and check again
///
/// This works well when true clusters are roughly Gaussian.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GMeans&lt;double&gt;(new GMeansOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // the cluster each training row was assigned to (Predict places rows the model has not seen)
/// var labels = result.GetClusterLabels();
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Learning the k in k-means", "https://proceedings.neurips.cc/paper/2003/hash/234833147b97bb6aed53a8f4f1c7a7d8-Abstract.html", Year = 2004, Authors = "Greg Hamerly, Charles Elkan")]
public partial class GMeans<T> : ClusteringBase<T>
{
    private readonly GMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;

    /// <summary>
    /// Initializes a new GMeans instance.
    /// </summary>
    /// <param name="options">The GMeans options.</param>
    public GMeans(GMeansOptions<T>? options = null)
        : base(options ??= new GMeansOptions<T>())
    {
        _options = options;
    }

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (GMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        BuildCancellation.ThrowIfRequested();
        int n = x.Rows;
        int d = x.Columns;

        // Algorithm 1 of Hamerly and Elkan: k-means from the present centers over all rows, then a test of each cluster;
        // repeated until no cluster is split.
        int currentK = Math.Max(1, _options.MinClusters);
        var (current, currentLabels) = FitKMeans(x, currentK, null);
        while (currentK < _options.MaxClusters)
        {
            BuildCancellation.ThrowIfRequested();
            var next = new List<Vector<T>>(currentK + 1);
            for (int c = 0; c < currentK; c++)
            {
                var children = next.Count + currentK - c < _options.MaxClusters
                    ? SplitUnlessGaussian(x, currentLabels, c, current.GetRow(c))
                    : null;
                if (children is null)
                {
                    next.Add(current.GetRow(c));
                }
                else
                {
                    next.Add(children.GetRow(0));
                    next.Add(children.GetRow(1));
                }
            }

            if (next.Count == currentK) break;
            currentK = next.Count;
            (current, currentLabels) = FitKMeans(x, currentK, Matrix<T>.FromRows(next.Cast<IEnumerable<T>>().ToArray()));
        }

        var currentCenters = CenterRows(current, currentK, d);

        // Set final results
        BuildCancellation.ThrowIfRequested();
        NumFeatures = d;
        NumClusters = currentCenters.Count;
        ClusterCenters = NumClusters > 0
            ? Matrix<T>.FromRows(currentCenters.Cast<IEnumerable<T>>().ToArray())
            : new Matrix<T>(0, d);
        Labels = ClusteringTensorOps.FromIntArray<T>(currentLabels);

        IsTrained = true;
    }

    /// <summary>The first <paramref name="count"/> center rows (zero rows when the model has no centers).</summary>
    private static List<Vector<T>> CenterRows(Matrix<T>? centers, int count, int d)
    {
        var rows = new List<Vector<T>>(count);
        for (int c = 0; c < count; c++)
        {
            rows.Add(centers is not null && c < centers.Rows ? centers.GetRow(c) : new Vector<T>(d));
        }

        return rows;
    }

    /// <summary>K-means from the given centers, or from its own random start without them.</summary>
    private (Matrix<T> Centers, int[] Labels) FitKMeans(Matrix<T> rows, int k, Matrix<T>? start)
    {
        var kmeans = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = k,
            MaxIterations = Options.MaxIterations,
            Tolerance = Options.Tolerance,
            Seed = Options.Seed,
            InitMethod = start is null ? KMeansInitMethod.KMeansPlusPlus : KMeansInitMethod.Custom,
            InitialCenters = start
        });
        kmeans.Train(rows);
        return (kmeans.ClusterCenters ?? throw new InvalidOperationException("K-means has not been trained."),
            ClusteringTensorOps.ToIntArray(kmeans.Labels ?? throw new InvalidOperationException("K-means has not been trained.")));
    }

    /// <summary>
    /// The two children of a cluster, or null when its rows pass the test (Hamerly and Elkan 2003, Sec. 2.1): two-center k-means from
    /// c +- s sqrt(2 lambda / pi), with s the principal component of variance lambda, and the Anderson-Darling test of the rows
    /// projected on the line between the children.
    /// </summary>
    private Matrix<T>? SplitUnlessGaussian(Matrix<T> x, int[] labels, int cluster, Vector<T> center)
    {
        var members = Enumerable.Range(0, labels.Length).Where(i => labels[i] == cluster).ToArray();
        int n = members.Length;
        if (n < 4) return null;

        var rows = ClusteringTensorOps.SelectRows(x, members);
        if (PrincipalOffset(rows, n) is not { } offset) return null;
        var start = Matrix<T>.FromRows(Engine.Subtract(center, offset), Engine.Add(center, offset));
        var children = FitKMeans(rows, 2, start).Centers;

        var direction = Engine.Subtract(children.GetRow(0), children.GetRow(1)).AsTensor();
        var projections = Engine.Reshape(
            Engine.TensorMatMul(Tensor<T>.FromMatrix(rows), Engine.Reshape(direction, new[] { rows.Columns, 1 })), new[] { n });
        var centered = Engine.TensorSubtractScalar(projections, Engine.TensorMean(projections));
        T std = NumOps.Sqrt(NumOps.Divide(Engine.TensorSum(Engine.TensorSquare(centered)), NumOps.FromDouble(n - 1)));
        if (IsTiny(std)) return null;

        T statistic = ComputeAndersonDarling(Engine.TensorMsort(Engine.TensorDivideScalar(centered, std)), n);
        return NumOps.ToDouble(statistic) > GetADCriticalValue(_options.SignificanceLevel) ? children : null;
    }

    /// <summary>s sqrt(2 lambda / pi) for the principal component s and its variance lambda, by the power method; null without spread.</summary>
    private Vector<T>? PrincipalOffset(Matrix<T> rows, int n)
    {
        int d = rows.Columns;
        var centered = ClusteringTensorOps.SubtractRow(rows, ClusteringTensorOps.ColumnMeans(rows));
        var transposed = Engine.TensorTranspose(centered);
        var rand = RandomHelper.CreateSeededRandom(42);
        var component = Engine.TensorSubtractScalar(
            Tensor<T>.FromVector(Vector<T>.CreateRandom(rand, d), new[] { d, 1 }), NumOps.FromDouble(0.5));
        component = Engine.TensorDivideScalar(component, NumOps.Sqrt(Engine.TensorSum(Engine.TensorSquare(component))));
        double variance = 0;
        for (int iteration = 0; iteration < 1000; iteration++)
        {
            BuildCancellation.ThrowIfRequested();
            var image = Engine.TensorDivideScalar(
                Engine.TensorMatMul(transposed, Engine.TensorMatMul(centered, component)), NumOps.FromDouble(n));
            T norm = NumOps.Sqrt(Engine.TensorSum(Engine.TensorSquare(image)));
            if (IsTiny(norm)) return null;
            double previous = variance;
            variance = NumOps.ToDouble(norm);
            component = Engine.TensorDivideScalar(image, norm);
            if (Math.Abs(variance - previous) <= 1e-12 * variance) break;
        }

        return Engine.TensorMultiplyScalar(component, NumOps.FromDouble(Math.Sqrt(2 * variance / Math.PI))).ToVector();
    }

    private bool IsTiny(T norm) => NumOps.LessThan(norm, NumericTolerance.Of<T>(1e-10));

    internal T ComputeAndersonDarling(Tensor<T> sortedStandardized, int n)
    {
        // Anderson-Darling test statistic: -n - (1/n) sum (2i - 1)(ln F(z_i) + ln(1 - F(z_{n+1-i})))
        if (n == 0) return NumOps.Zero;

        // Both probabilities are floored at 1e-10 (or the smallest value T resolves). 1 - F(z) is evaluated as
        // F(-z): 1 - (1 - 1e-10) is exactly 0 in single and half precision, so subtracting from one would leave
        // ln(0) = -inf for a well separated split.
        T low = NumericTolerance.Of<T>(1e-10);
        var phi = Engine.TensorMax(NormalCdf(sortedStandardized), low);
        var upperTail = Engine.TensorMax(
            NormalCdf(Engine.TensorNegate(Engine.TensorFlip(sortedStandardized, new[] { 0 }))), low);
        var terms = Engine.TensorAdd(Engine.TensorLog(phi), Engine.TensorLog(upperTail));

        // The weighted sum is reduced in double: the weights 2i - 1 reach 2n and the sum about 4n^2 (past 65504 in
        // half precision for a few dozen points), and -n - sum / n then cancels down to the statistic.
        var weights = Engine.TensorArange<double>(1, 2.0 * n, 2);
        double sum = Engine.TensorSum(Engine.TensorMultiply(weights, terms.Contiguous().Cast<double>()));
        double nd = n;
        double ad = -nd - sum / nd;

        // Apply correction for small samples
        return NumOps.FromDouble(ad * (1 + 4.0 / nd - 25.0 / (nd * nd)));
    }

    /// <summary>Standard normal CDF, 0.5 (1 + erf(z / sqrt 2)).</summary>
    private Tensor<T> NormalCdf(Tensor<T> z)
    {
        var erf = Engine.TensorErf(Engine.TensorMultiplyScalar(z, NumOps.FromDouble(1.0 / Math.Sqrt(2))));
        return Engine.TensorMultiplyScalar(Engine.TensorAddScalar(erf, NumOps.One), NumOps.FromDouble(0.5));
    }

    private double GetADCriticalValue(double alpha)
    {
        // Critical values of Stephens 1974 for a normal distribution with estimated mean and variance
        if (alpha >= 0.15) return 0.576;
        if (alpha >= 0.10) return 0.656;
        if (alpha >= 0.05) return 0.787;
        if (alpha >= 0.025) return 0.918;
        if (alpha >= 0.01) return 1.092;
        if (alpha <= 0.0001) return 1.8692; // Hamerly and Elkan 2003, Sec. 2.2
        // D'Agostino and Stephens 1986, as in statsmodels' normal_ad: p = exp(1.2937 - 5.709 A + 0.0186 A^2), solved for A
        double root = Math.Sqrt(5.709 * 5.709 - 4 * 0.0186 * (1.2937 - Math.Log(alpha)));
        return Math.Max(1.092, (5.709 - root) / (2 * 0.0186));
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();

        if (ClusterCenters is not null && x.Columns != ClusterCenters.Columns)
            throw new ArgumentException(
                $"Input has {x.Columns} features but model was trained with {ClusterCenters.Columns} features.");

        if (ClusterCenters is null || NumClusters == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(metric, x, centers));
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }
}
