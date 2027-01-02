using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.DistanceMetrics;
using AiDotNet.Clustering.Interfaces;
using AiDotNet.Clustering.Options;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Clustering.Partitioning;

/// <summary>
/// Fuzzy C-Means (FCM) soft clustering implementation.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Fuzzy C-Means assigns each point a membership degree to each cluster,
/// rather than a hard assignment. The memberships sum to 1 for each point.
/// </para>
/// <para>
/// Algorithm:
/// 1. Initialize membership matrix randomly
/// 2. Compute cluster centers from weighted memberships
/// 3. Update memberships based on distances to centers
/// 4. Repeat until convergence
/// </para>
/// <para><b>For Beginners:</b> FCM creates "soft" or "fuzzy" clusters.
///
/// Instead of saying "Point X belongs to Cluster 1", FCM says:
/// "Point X is 60% Cluster 1, 30% Cluster 2, 10% Cluster 3"
///
/// This captures uncertainty and allows for overlapping clusters.
/// The fuzziness parameter controls how much overlap is allowed.
///
/// Use FCM when:
/// - Clusters have unclear boundaries
/// - Points naturally fit multiple categories
/// - You need confidence/probability information
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var labels = new Vector&lt;double&gt;(new double[] { 0.0, 1.0, 0.0, 1.0 });
/// var newData = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 3.0, 4.0 }, { 5.0, 6.0 }, { 7.0, 8.0 } });
/// // Use AiModelBuilder facade for fuzzy clustering
/// var builder = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new FuzzyCMeans&lt;double&gt;(new FuzzyCMeansOptions&lt;double&gt;()));
///
/// var result = builder.Build(dataMatrix, labels);
/// var predictions = result.Predict(newData);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("FCM: The Fuzzy c-Means Clustering Algorithm", "https://doi.org/10.1016/0098-3004(84)90020-7", Year = 1984, Authors = "James C. Bezdek, Robert Ehrlich, William Full")]
public partial class FuzzyCMeans<T> : ClusteringBase<T>
{
    private readonly FuzzyCMeansOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.FittedParameter]
    [AiDotNet.Attributes.TrainingRows]
    private Matrix<T> _membershipMatrix = new Matrix<T>(0, 0);

    /// <summary>
    /// Initializes a new FuzzyCMeans instance.
    /// </summary>
    /// <param name="options">The FCM options.</param>
    public FuzzyCMeans(FuzzyCMeansOptions<T>? options = null)
        : base(options ??= new FuzzyCMeansOptions<T>())
    {
        _options = options;
    }

    /// <summary>
    /// Gets the membership matrix (n_samples x n_clusters).
    /// </summary>
    /// <remarks>
    /// Each row sums to 1. membershipMatrix[i, k] is the degree to which
    /// point i belongs to cluster k. Reading it after loading from a file throws unless
    /// <see cref="ClusteringOptions{T}.SaveTrainingRows"/> was set, because rows can be worked out from their memberships and
    /// the centers; <see cref="PredictMembership"/> computes it again from the rows.
    /// </remarks>
    /// <exception cref="InvalidOperationException">The model was loaded from a file that leaves the memberships out.</exception>
    public Matrix<T> MembershipMatrix => IsTrained && _membershipMatrix.Rows == 0
        ? throw new InvalidOperationException(
            "The model has no memberships. Saved files leave them out unless SaveTrainingRows in the model's options, or " +
            "ModelSaveOptions.IncludeTrainingData for a saved result, was set. PredictMembership computes them for given rows.")
        : _membershipMatrix.Clone();

    /// <inheritdoc />

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (FuzzyCMeans<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        int n = x.Rows;
        int d = x.Columns;
        int k = _options.NumClusters;
        double m = _options.Fuzziness;
        BuildCancellation.ThrowIfRequested();
        if (m <= 1)
        {
            throw new ArgumentException("Fuzziness must be greater than 1.");
        }

        IsTrained = false;
        NumFeatures = d;
        NumClusters = k;

        var rand = Options.Seed.HasValue
            ? RandomHelper.CreateSeededRandom(Options.Seed.Value)
            : RandomHelper.CreateSecureRandom();

        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();

        if (CanUseDirectEuclideanHostPath(metric))
        {
            TrainDirectEuclidean(x, n, d, k, m, rand);
            return;
        }

        // Fuzzy c-means converges to a local minimum of J_m = sum_i sum_c u_ic^m d(x_i, c_c)^2 that depends on the
        // random initial memberships. As k-means does with n_init, NumInitializations starts are run and the one with
        // the lowest objective is kept (issue #2884: a single start could settle with two centers on one group).
        Matrix<T>? bestMemberships = null;
        var centers = new Matrix<T>(k, d);
        double bestObjective = double.PositiveInfinity;
        int starts = Math.Max(1, Options.NumInitializations);
        for (int start = 0; start < starts; start++)
        {
            _membershipMatrix = new Matrix<T>(n, k);
            InitializeMembership(n, k, rand);
            var startCenters = new Matrix<T>(k, d);
            for (int iter = 0; iter < Options.MaxIterations; iter++)
            {
                BuildCancellation.ThrowIfRequested();
                startCenters = UpdateCenters(x, m);
                T maxChange = UpdateMemberships(x, startCenters, m, metric);
                if (IsBelowTolerance(maxChange))
                {
                    break;
                }
            }

            double objective = Objective(x, startCenters, m, metric);
            if (bestMemberships is null || objective < bestObjective)
            {
                bestObjective = objective;
                bestMemberships = _membershipMatrix;
                centers = startCenters;
            }
        }

        BuildCancellation.ThrowIfRequested();
        _membershipMatrix = bestMemberships ?? new Matrix<T>(n, k);
        ClusterCenters = centers;

        // Assign hard labels based on maximum membership (first one on ties)
        Labels = ClusteringTensorOps.FromIntArray<T>(
            Engine.TensorArgMax(Tensor<T>.FromMatrix(_membershipMatrix), 1).ToArray());

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        IsTrained = true;
    }

    /// <summary>The fuzzy c-means objective J_m = sum_i sum_c u_ic^m d(x_i, c_c)^2 of the current memberships.</summary>
    private double Objective(Matrix<T> x, Matrix<T> centers, double m, IDistanceMetric<T> metric)
    {
        var weights = Engine.TensorPower(Tensor<T>.FromMatrix(_membershipMatrix), NumOps.FromDouble(m));
        var squared = Engine.TensorSquare(Tensor<T>.FromMatrix(metric.ComputePairwise(x, centers)));
        double objective = NumOps.ToDouble(Engine.TensorSum(Engine.TensorMultiply(weights, squared)));
        return double.IsNaN(objective) ? double.PositiveInfinity : objective;
    }

    /// <summary>True when the largest membership change is below the tolerance.</summary>
    private bool IsBelowTolerance(T maxChange) => NumOps.LessThan(maxChange, NumOps.FromDouble(Options.Tolerance));

    private void InitializeMembership(int n, int k, Random rand)
    {
        if (n == 0 || k == 0)
        {
            return;
        }

        var raw = new double[n * k];
        for (int idx = 0; idx < raw.Length; idx++)
        {
            raw[idx] = rand.NextDouble();
        }

        var memberships = new Tensor<T>(ConversionsHelper.FromDoubles<T>(raw), new[] { n, k });
        var rowSums = Engine.ReduceSum(memberships, new[] { 1 }, keepDims: true);
        _membershipMatrix = Engine.TensorDivide(memberships, Engine.TensorBroadcastTo(rowSums, new[] { n, k })).ToMatrix();
    }

    private Matrix<T> UpdateCenters(Matrix<T> x, double m)
    {
        // c_k = sum_i u_ik^m x_i / sum_i u_ik^m (zero when the weights vanish)
        var weights = Engine.TensorPower(Tensor<T>.FromMatrix(_membershipMatrix), NumOps.FromDouble(m));
        var numerator = Engine.TensorMatMul(Engine.TensorTranspose(weights), Tensor<T>.FromMatrix(x)).ToMatrix();
        var denominator = Engine.ReduceSum(weights, new[] { 0 }, false).ToVector();
        var positive = Engine.TensorGreaterThan(denominator.AsTensor(), NumOps.Zero);
        var safe = Engine.TensorWhere(positive, denominator.AsTensor(), Engine.TensorOnesLike(denominator.AsTensor()));
        var divisor = Engine.TensorBroadcastTo(
            Engine.Reshape(safe, new[] { numerator.Rows, 1 }), new[] { numerator.Rows, numerator.Columns });
        var centers = Engine.TensorDivide(Tensor<T>.FromMatrix(numerator), divisor).ToMatrix();
        return ClusteringTensorOps.RowsWherePositive(denominator, centers, new Matrix<T>(centers.Rows, centers.Columns));
    }

    private T UpdateMemberships(Matrix<T> x, Matrix<T> centers, double m, IDistanceMetric<T> metric)
    {
        var oldMemberships = Tensor<T>.FromMatrix(_membershipMatrix);
        var newMemberships = Tensor<T>.FromMatrix(MembershipsFromDistances(metric.ComputePairwise(x, centers), m));
        _membershipMatrix = newMemberships.ToMatrix();

        // Largest absolute membership change (zero when there are no memberships)
        if (newMemberships.Length == 0)
        {
            return NumOps.Zero;
        }

        return Engine.TensorMaxValue(Engine.TensorAbs(Engine.TensorSubtract(newMemberships, oldMemberships)));
    }

    /// <summary>
    /// u_ic = 1 / sum_j (d_ic / d_ij)^(2 / (m - 1)); a point closer than 1e-10 to a center belongs fully to the
    /// last such center.
    /// </summary>
    private Matrix<T> MembershipsFromDistances(Matrix<T> distances, double m)
    {
        int n = distances.Rows;
        int k = distances.Columns;
        if (n == 0 || k == 0)
        {
            return new Matrix<T>(n, k);
        }

        var dist = Tensor<T>.FromMatrix(distances);
        var nearZero = Engine.TensorLessThan(dist, NumericTolerance.Of<T>(1e-10));

        // Rows with a (near) zero distance: one-hot at the last such center
        var position = Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.TensorArange<T>(1, k + 1, 1), new[] { 1, k }), new[] { n, k });
        var lastZero = Engine.TensorArgMax(Engine.TensorMultiply(nearZero, position), 1);
        var oneHot = Engine.TensorOneHot<T>(lastZero, k);
        var hasZero = Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.ReduceMax(nearZero, new[] { 1 }, false), new[] { n, 1 }), new[] { n, k });

        // Standard update on the other rows (near-zero entries only occur in rows that take the one-hot)
        var safe = Engine.TensorWhere(nearZero, Engine.TensorOnesLike(dist), dist);
        var numerators = Engine.TensorBroadcastTo(Engine.Reshape(safe, new[] { n, k, 1 }), new[] { n, k, k });
        var denominators = Engine.TensorBroadcastTo(Engine.Reshape(safe, new[] { n, 1, k }), new[] { n, k, k });
        var ratios = Engine.TensorPower(Engine.TensorDivide(numerators, denominators), NumOps.FromDouble(2.0 / (m - 1)));
        var standard = Engine.TensorReciprocal(Engine.ReduceSum(ratios, new[] { 2 }, false));

        return Engine.TensorWhere(hasZero, oneHot, standard).ToMatrix();
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidateFeatureCount(x);

        if (ClusterCenters is null || NumClusters == 0)
        {
            return new Vector<T>(x.Rows);
        }

        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();
        if (CanUseDirectEuclideanHostPath(metric) && ClusterCenters.Columns == x.Columns)
        {
            return PredictDirectEuclidean(x, ClusterCenters, NumClusters);
        }

        var centers = ClusterCenters.Rows == NumClusters
            ? ClusterCenters
            : ClusterCenters.GetSubMatrix(0, 0, NumClusters, ClusterCenters.Columns);
        return ClusteringTensorOps.FromIntArray<T>(ClusteringTensorOps.NearestCenters(metric, x, centers));
    }

    /// <summary>
    /// Predicts soft cluster memberships for new data.
    /// </summary>
    /// <param name="x">The data matrix.</param>
    /// <returns>Membership matrix (n_samples x n_clusters).</returns>
    public Matrix<T> PredictMembership(Matrix<T> x)
    {
        ValidateIsTrained();

        int n = x.Rows;
        int k = NumClusters;
        double m = _options.Fuzziness;
        var metric = _options.DistanceMetric ?? new EuclideanDistance<T>();

        if (ClusterCenters is null)
        {
            // No centers: every ratio is 0 / 0
            var undefined = new Matrix<T>(n, k);
            return n * k == 0
                ? undefined
                : Engine.TensorFullLike(Tensor<T>.FromMatrix(undefined), NumOps.FromDouble(double.NaN)).ToMatrix();
        }

        var centers = ClusterCenters.Rows == k ? ClusterCenters : ClusterCenters.GetSubMatrix(0, 0, k, ClusterCenters.Columns);
        if (x.Columns != centers.Columns)
        {
            throw new ArgumentException("Input feature count must match cluster centers.", nameof(x));
        }
        if (CanUseDirectEuclideanHostPath(metric) && n > 0 && k > 0)
        {
            return PredictMembershipDirectEuclidean(x, centers, m);
        }

        return MembershipsFromDistances(metric.ComputePairwise(x, centers), m);
    }

    private static bool CanUseDirectEuclideanHostPath(IDistanceMetric<T> metric)
        => (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && metric.GetType() == typeof(EuclideanDistance<T>)
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private static void CopyMatrixToDouble(Matrix<T> src, double[] dst)
    {
        if (dst.Length == 0) return;
        ReadOnlySpan<T> span = src.AsSpan();
        if (typeof(T) == typeof(double))
        {
            ref double s = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref dst[0]),
                ref Unsafe.As<double, byte>(ref s),
                (uint)(dst.Length * sizeof(double)));
        }
        else
        {
            ref float s = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < dst.Length; i++) dst[i] = Unsafe.Add(ref s, i);
        }
    }

    private static Matrix<T> MatrixFromDouble(double[] src, int rows, int cols)
    {
        var m = new Matrix<T>(rows, cols);
        int len = rows * cols;
        if (len == 0) return m;
        Span<T> span = m.AsWritableSpan();
        if (typeof(T) == typeof(double))
        {
            ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(span));
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref dst),
                ref Unsafe.As<double, byte>(ref src[0]),
                (uint)(len * sizeof(double)));
        }
        else
        {
            ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(span));
            for (int i = 0; i < len; i++) Unsafe.Add(ref dst, i) = (float)src[i];
        }
        return m;
    }

    private void TrainDirectEuclidean(Matrix<T> x, int n, int d, int k, double m, Random rand)
    {
        var xData = new double[n * d];
        CopyMatrixToDouble(x, xData);

        double nearZeroTol = NumOps.ToDouble(NumericTolerance.Of<T>(1e-10));
        double invPower = -2.0 / (m - 1.0);
        double tol = Options.Tolerance;
        int starts = Math.Max(1, Options.NumInitializations);

        var u = new double[n * k];
        var bestU = new double[n * k];
        var centers = new double[k * d];
        var bestCenters = new double[k * d];
        var denom = new double[k];
        var invDistPow = new double[k];
        bool hasBest = false;
        double bestObjective = double.PositiveInfinity;

        for (int start = 0; start < starts; start++)
        {
            for (int i = 0; i < n; i++)
            {
                int rowOff = i * k;
                double sum = 0.0;
                for (int c = 0; c < k; c++)
                {
                    double v = rand.NextDouble();
                    u[rowOff + c] = v;
                    sum += v;
                }
                double invSum = 1.0 / sum;
                for (int c = 0; c < k; c++) u[rowOff + c] *= invSum;
            }

            Array.Clear(centers, 0, centers.Length);
            for (int iter = 0; iter < Options.MaxIterations; iter++)
            {
                BuildCancellation.ThrowIfRequested();

                // UpdateCenters
                Array.Clear(centers, 0, centers.Length);
                Array.Clear(denom, 0, k);
                for (int i = 0; i < n; i++)
                {
                    int uOff = i * k;
                    int xOff = i * d;
                    for (int c = 0; c < k; c++)
                    {
                        double w = Math.Pow(u[uOff + c], m);
                        denom[c] += w;
                        int cOff = c * d;
                        for (int j = 0; j < d; j++)
                        {
                            centers[cOff + j] += w * xData[xOff + j];
                        }
                    }
                }
                for (int c = 0; c < k; c++)
                {
                    int cOff = c * d;
                    double dc = denom[c];
                    if (dc > 0.0)
                    {
                        double invDc = 1.0 / dc;
                        for (int j = 0; j < d; j++) centers[cOff + j] *= invDc;
                    }
                    else
                    {
                        Array.Clear(centers, cOff, d);
                    }
                }

                // UpdateMemberships
                double maxChange = 0.0;
                for (int i = 0; i < n; i++)
                {
                    int xOff = i * d;
                    int uOff = i * k;
                    int lastZero = -1;
                    double minDistance = double.PositiveInfinity;
                    for (int c = 0; c < k; c++)
                    {
                        int cOff = c * d;
                        double distSq = 0.0;
                        for (int j = 0; j < d; j++)
                        {
                            double diff = xData[xOff + j] - centers[cOff + j];
                            distSq += diff * diff;
                        }
                        double dist = Math.Sqrt(distSq);
                        if (dist < nearZeroTol)
                        {
                            lastZero = c;
                        }
                        else if (lastZero == -1)
                        {
                            invDistPow[c] = dist;
                            if (dist < minDistance) minDistance = dist;
                        }
                    }

                    if (lastZero >= 0)
                    {
                        for (int c = 0; c < k; c++)
                        {
                            double next = c == lastZero ? 1.0 : 0.0;
                            double diff = Math.Abs(next - u[uOff + c]);
                            if (diff > maxChange) maxChange = diff;
                            u[uOff + c] = next;
                        }
                    }
                    else
                    {
                        double sumInv = 0.0;
                        for (int c = 0; c < k; c++)
                        {
                            double term = Math.Pow(invDistPow[c] / minDistance, invPower);
                            invDistPow[c] = term;
                            sumInv += term;
                        }
                        double invSum = 1.0 / sumInv;
                        for (int c = 0; c < k; c++)
                        {
                            double next = invDistPow[c] * invSum;
                            double diff = Math.Abs(next - u[uOff + c]);
                            if (diff > maxChange) maxChange = diff;
                            u[uOff + c] = next;
                        }
                    }
                }

                if (maxChange < tol)
                {
                    break;
                }
            }

            // Objective: sum_i sum_c u_ic^m * d(x_i, c_c)^2
            double objective = 0.0;
            for (int i = 0; i < n; i++)
            {
                int xOff = i * d;
                int uOff = i * k;
                for (int c = 0; c < k; c++)
                {
                    int cOff = c * d;
                    double distSq = 0.0;
                    for (int j = 0; j < d; j++)
                    {
                        double diff = xData[xOff + j] - centers[cOff + j];
                        distSq += diff * diff;
                    }
                    objective += Math.Pow(u[uOff + c], m) * distSq;
                }
            }
            if (double.IsNaN(objective)) objective = double.PositiveInfinity;

            if (!hasBest || objective < bestObjective)
            {
                hasBest = true;
                bestObjective = objective;
                Array.Copy(u, bestU, u.Length);
                Array.Copy(centers, bestCenters, centers.Length);
            }
        }

        BuildCancellation.ThrowIfRequested();
        _membershipMatrix = MatrixFromDouble(bestU, n, k);
        ClusterCenters = MatrixFromDouble(bestCenters, k, d);

        var labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            int uOff = i * k;
            int bestC = 0;
            double bestVal = k > 0 ? bestU[uOff] : 0.0;
            for (int c = 1; c < k; c++)
            {
                if (bestU[uOff + c] > bestVal)
                {
                    bestVal = bestU[uOff + c];
                    bestC = c;
                }
            }
            labels[i] = bestC;
        }

        Labels = ClusteringTensorOps.FromIntArray<T>(labels);
        IsTrained = true;
    }

    private Vector<T> PredictDirectEuclidean(Matrix<T> x, Matrix<T> centersMatrix, int k)
    {
        int n = x.Rows;
        int d = x.Columns;
        var xData = new double[n * d];
        var cData = new double[k * d];
        CopyMatrixToDouble(x, xData);
        if (centersMatrix.Rows == k)
        {
            CopyMatrixToDouble(centersMatrix, cData);
        }
        else
        {
            CopyMatrixToDouble(centersMatrix.GetSubMatrix(0, 0, k, d), cData);
        }

        var labels = new int[n];
        for (int i = 0; i < n; i++)
        {
            int xOff = i * d;
            int bestC = 0;
            double bestDistSq = double.PositiveInfinity;
            for (int c = 0; c < k; c++)
            {
                int cOff = c * d;
                double distSq = 0.0;
                for (int j = 0; j < d; j++)
                {
                    double diff = xData[xOff + j] - cData[cOff + j];
                    distSq += diff * diff;
                }
                if (distSq < bestDistSq)
                {
                    bestDistSq = distSq;
                    bestC = c;
                }
            }
            labels[i] = bestC;
        }

        return ClusteringTensorOps.FromIntArray<T>(labels);
    }

    private Matrix<T> PredictMembershipDirectEuclidean(Matrix<T> x, Matrix<T> centersMatrix, double m)
    {
        int n = x.Rows;
        int d = x.Columns;
        int k = centersMatrix.Rows;
        var xData = new double[n * d];
        var cData = new double[k * d];
        CopyMatrixToDouble(x, xData);
        CopyMatrixToDouble(centersMatrix, cData);

        double nearZeroTol = NumOps.ToDouble(NumericTolerance.Of<T>(1e-10));
        double invPower = -2.0 / (m - 1.0);
        var u = new double[n * k];
        var invDistPow = new double[k];

        for (int i = 0; i < n; i++)
        {
            int xOff = i * d;
            int uOff = i * k;
            int lastZero = -1;
            double minDistance = double.PositiveInfinity;
            for (int c = 0; c < k; c++)
            {
                int cOff = c * d;
                double distSq = 0.0;
                for (int j = 0; j < d; j++)
                {
                    double diff = xData[xOff + j] - cData[cOff + j];
                    distSq += diff * diff;
                }
                double dist = Math.Sqrt(distSq);
                if (dist < nearZeroTol)
                {
                    lastZero = c;
                }
                else if (lastZero == -1)
                {
                    invDistPow[c] = dist;
                    if (dist < minDistance) minDistance = dist;
                }
            }

            if (lastZero >= 0)
            {
                u[uOff + lastZero] = 1.0;
            }
            else
            {
                double sumInv = 0.0;
                for (int c = 0; c < k; c++)
                {
                    double term = Math.Pow(invDistPow[c] / minDistance, invPower);
                    invDistPow[c] = term;
                    sumInv += term;
                }
                double invSum = 1.0 / sumInv;
                for (int c = 0; c < k; c++)
                {
                    u[uOff + c] = invDistPow[c] * invSum;
                }
            }
        }

        return MatrixFromDouble(u, n, k);
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        if (Labels is null)
        {
            throw new InvalidOperationException("Train did not produce labels. This indicates a bug in the training implementation.");
        }
        return Labels;
    }
}
