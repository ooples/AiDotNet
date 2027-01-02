using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Clustering.Base;
using AiDotNet.Clustering.Options;
using AiDotNet.Clustering.Partitioning;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;

namespace AiDotNet.Clustering.Probabilistic;

/// <summary>
/// Gaussian Mixture Model clustering using Expectation-Maximization.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// GMM represents data as a mixture of Gaussian distributions. Each cluster is
/// characterized by its mean, covariance, and mixing weight. The EM algorithm
/// iteratively refines these parameters.
/// </para>
/// <para>
/// Algorithm steps (EM):
/// 1. Initialize means, covariances, and weights
/// 2. E-step: Compute responsibility of each component for each point
/// 3. M-step: Update parameters to maximize expected log-likelihood
/// 4. Repeat until convergence
/// </para>
/// <para><b>For Beginners:</b> GMM is like soft K-Means.
///
/// Instead of saying "this point belongs to cluster 2", GMM says
/// "this point has 70% chance of cluster 2, 25% chance of cluster 1, 5% chance of cluster 3".
///
/// This is useful when:
/// - Clusters overlap (points could belong to multiple groups)
/// - Clusters have different shapes (some wide, some narrow)
/// - You need uncertainty estimates for cluster assignments
///
/// The EM algorithm works by:
/// - E-step: For each point, estimate probability of belonging to each cluster
/// - M-step: Update cluster parameters based on these probabilities
/// - Repeat until stable
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var dataMatrix = new Matrix&lt;double&gt;(new double[,] { { 1.0, 2.0 }, { 1.5, 1.8 }, { 5.0, 8.0 }, { 8.0, 8.0 }, { 1.0, 0.6 }, { 9.0, 11.0 } });
/// var result = new AiModelBuilder&lt;double, Matrix&lt;double&gt;, Vector&lt;double&gt;&gt;()
///     .ConfigureModel(new GaussianMixtureModel&lt;double&gt;(new GMMOptions&lt;double&gt;()))
///     .Build(dataMatrix);
///
/// // one cluster index per row
/// var assignments = result.Predict(dataMatrix);
/// </code>
/// </example>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.Clustering)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Maximum Likelihood from Incomplete Data via the EM Algorithm", "https://doi.org/10.1111/j.2517-6161.1977.tb01600.x")]
public partial class GaussianMixtureModel<T> : ClusteringBase<T>
{
    private readonly GMMOptions<T> _options;

    /// <inheritdoc/>
    public override ModelOptions GetOptions() => _options;
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T>? _weights;
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T>? _means;
    [AiDotNet.Attributes.FittedParameter]
    private Tensor<T>? _covariances;
    [AiDotNet.Attributes.FittedParameter]
    [AiDotNet.Attributes.TrainingRows]
    private Matrix<T>? _responsibilities;
    private T _lowerBound = MathHelper.GetNumericOperations<T>().Zero;

    /// <summary>
    /// Initializes a new GaussianMixtureModel instance.
    /// </summary>
    /// <param name="options">The GMM options.</param>
    public GaussianMixtureModel(GMMOptions<T>? options = null)
        : base(options ??= new GMMOptions<T>())
    {
        _options = options;
        NumClusters = _options.NumComponents;
    }

    private Vector<T> FittedWeights => _weights ?? throw new InvalidOperationException("Model not fitted. Call Fit() or FitPredict() first.");
    private Matrix<T> FittedMeans => _means ?? throw new InvalidOperationException("Model not fitted. Call Fit() or FitPredict() first.");
    private Tensor<T> FittedCovariances => _covariances ?? throw new InvalidOperationException("Model not fitted. Call Fit() or FitPredict() first.");
    private Matrix<T> FittedResponsibilities => _responsibilities ?? throw new InvalidOperationException("Model not fitted. Call Fit() or FitPredict() first.");

    /// <summary>
    /// Gets the mixture weights.
    /// </summary>
    public Vector<T>? Weights => _weights;

    /// <summary>
    /// Gets the component means.
    /// </summary>
    public Matrix<T>? Means => _means;

    /// <summary>
    /// Gets the component covariances.
    /// </summary>
    public Tensor<T>? Covariances => _covariances;

    /// <summary>
    /// Gets the lower bound (ELBO) from the last training.
    /// </summary>
    public T LowerBound => _lowerBound;

    /// <inheritdoc />
    public override IFullModel<T, Matrix<T>, Vector<T>> WithParameters(Vector<T> parameters)
    {
        var newInstance = (GaussianMixtureModel<T>)CreateNewInstance();
        newInstance.SetParameters(parameters);
        return newInstance;
    }

    /// <inheritdoc />
    public override void Train(Matrix<T> x, Vector<T> y)
    {
        ApplyChangedSeed();
        int n = x.Rows;
        int d = x.Columns;
        int k = _options.NumComponents;

        BuildCancellation.ThrowIfRequested();
        if (n < k)
        {
            throw new ArgumentException($"Number of samples ({n}) must be >= number of components ({k}).");
        }

        IsTrained = false;
        NumFeatures = d;

        T bestLowerBound = NumOps.MinValue;
        Vector<T>? bestWeights = null;
        Matrix<T>? bestMeans = null;
        Tensor<T>? bestCovariances = null;
        Matrix<T>? bestResponsibilities = null;

        bool useDirectHost = CanUseDirectHostPath();
        double[]? hostData = null;
        double[]? hostWeights = null;
        double[]? hostMeans = null;
        double[]? hostCovs = null;
        double[]? hostResp = null;
        double[]? hostLogProbs = null;
        double[]? hostChol = null;
        double[]? hostInvL = null;
        double[]? hostDiff = null;
        double[]? hostNk = null;
        double[]? hostSharedCov = null;
        double hostEpsilon = 0.0;

        if (useDirectHost)
        {
            hostData = new double[n * d];
            CopyMatrixToDouble(x, hostData);
            hostWeights = new double[k];
            hostMeans = new double[k * d];
            hostCovs = new double[k * d * d];
            hostResp = new double[n * k];
            hostLogProbs = new double[n * k];
            hostChol = new double[d * d];
            hostInvL = new double[d * d];
            hostDiff = new double[d];
            hostNk = new double[k];
            hostSharedCov = _options.CovarianceType == CovarianceType.Tied ? new double[d * d] : null;
            hostEpsilon = NumOps.ToDouble(NumericTolerance.Of<T>(1e-10));
        }

        // Run multiple initializations
        for (int init = 0; init < _options.NumInitializations; init++)
        {
            // Initialize parameters
            InitializeParameters(x, n, d, k);

            if (useDirectHost)
            {
                CopyVectorToDouble(FittedWeights, hostWeights!);
                CopyMatrixToDouble(FittedMeans, hostMeans!);
                CopyTensorToDouble(FittedCovariances, hostCovs!);

                double prevLb = double.MinValue;
                double curLb = NumOps.ToDouble(_lowerBound);
                for (int iter = 0; iter < _options.MaxIterations; iter++)
                {
                    BuildCancellation.ThrowIfRequested();

                    ComputeLogProbabilitiesDirect(
                        hostData!, n, d, k, hostWeights!, hostMeans!, hostCovs!,
                        _options.CovarianceType, hostLogProbs!, hostChol!, hostInvL!, hostDiff!);
                    NormalizeDirect(hostLogProbs!, hostResp!, n, k);

                    MStepDirect(
                        hostData!, n, d, k, hostResp!, hostWeights!, hostMeans!, hostCovs!,
                        hostNk!, hostSharedCov, _options.CovarianceType,
                        _options.RegularizationCovariance, _options.MinWeight, _options.AllowLowWeights, hostEpsilon);

                    if (_options.ComputeLowerBound)
                    {
                        ComputeLogProbabilitiesDirect(
                            hostData!, n, d, k, hostWeights!, hostMeans!, hostCovs!,
                            _options.CovarianceType, hostLogProbs!, hostChol!, hostInvL!, hostDiff!);
                        curLb = ComputeLowerBoundDirect(hostLogProbs!, hostResp!, n * k, hostEpsilon);
                        if (Math.Abs(curLb - prevLb) < _options.Tolerance)
                        {
                            break;
                        }
                        prevLb = curLb;
                    }
                }

                CopyDoubleToVector(hostWeights!, FittedWeights);
                CopyDoubleToMatrix(hostMeans!, FittedMeans);
                CopyDoubleToTensor(hostCovs!, FittedCovariances);
                CopyDoubleToMatrix(hostResp!, FittedResponsibilities);
                _lowerBound = NumOps.FromDouble(curLb);
            }
            else
            {
                T prevLowerBound = NumOps.MinValue;

                // EM iterations
                for (int iter = 0; iter < _options.MaxIterations; iter++)
                {
                    BuildCancellation.ThrowIfRequested();

                    // E-step: Compute responsibilities
                    EStep(x, n, d, k);

                    // M-step: Update parameters
                    MStep(x, n, d, k);

                    // Compute lower bound
                    if (_options.ComputeLowerBound)
                    {
                        _lowerBound = ComputeLowerBound(x, n, d, k);

                        // Check convergence
                        if (HasConverged(_lowerBound, prevLowerBound))
                        {
                            break;
                        }
                        prevLowerBound = _lowerBound;
                    }
                }
            }

            // Keep best result
            if (IsHigher(_lowerBound, bestLowerBound))
            {
                bestLowerBound = _lowerBound;
                bestWeights = AiDotNet.Training.HostStateCheckpoint<T>.Capture(FittedWeights, bestWeights);
                bestMeans = AiDotNet.Training.HostStateCheckpoint<T>.Capture(FittedMeans, bestMeans);
                if (bestCovariances is null)
                    bestCovariances = AiDotNet.Training.TensorCheckpoint<T>.Capture(new[] { FittedCovariances })[0];
                else
                    AiDotNet.Training.TensorCheckpoint<T>.CopyValues(FittedCovariances, bestCovariances);
                bestResponsibilities = AiDotNet.Training.HostStateCheckpoint<T>.Capture(FittedResponsibilities, bestResponsibilities);
            }
        }

        // Use best result
        BuildCancellation.ThrowIfRequested();
        _weights = bestWeights;
        _means = bestMeans;
        _covariances = bestCovariances;
        _responsibilities = bestResponsibilities;
        _lowerBound = bestLowerBound;

        // Assign labels based on maximum responsibility (first component on ties)
        Labels = ClusteringTensorOps.FromIntArray<T>(
            Engine.TensorArgMax(Tensor<T>.FromMatrix(FittedResponsibilities), 1).ToArray());

        // Set cluster centers
        ClusterCenters = FittedMeans.GetSubMatrix(0, 0, k, d);

        // The algorithm's own clusters are kept: no distance rule merges them afterwards (issue #2884).
        IsTrained = true;
    }

    /// <summary>True when the lower bound moved by less than the configured tolerance.</summary>
    private bool HasConverged(T current, T previous)
        => NumOps.LessThan(NumOps.Abs(NumOps.Subtract(current, previous)), NumOps.FromDouble(_options.Tolerance));

    /// <summary>True when <paramref name="value"/> is strictly greater than <paramref name="best"/>.</summary>
    private bool IsHigher(T value, T best) => NumOps.GreaterThan(value, best);

    private void InitializeParameters(Matrix<T> data, int n, int d, int k)
    {
        // Uniform weights and zero responsibilities
        _weights = Engine.Fill(k, NumOps.Divide(NumOps.One, NumOps.FromDouble(k)));
        _means = new Matrix<T>(k, d);
        _covariances = new Tensor<T>([k, d, d]);
        _responsibilities = new Matrix<T>(n, k);

        // Initialize means based on method
        switch (_options.InitMethod)
        {
            case GMMInitMethod.KMeans:
                InitializeWithKMeans(data, n, d, k);
                break;
            case GMMInitMethod.KMeansPlusPlus:
                InitializeWithKMeansPlusPlus(data, n, d, k);
                break;
            case GMMInitMethod.Random:
            default:
                InitializeRandom(data, n, d, k);
                break;
        }

        // Initialize covariances
        InitializeCovariances(data, n, d, k);
    }

    private void InitializeWithKMeans(Matrix<T> data, int n, int d, int k)
    {
        var kmeans = new KMeans<T>(new KMeansOptions<T>
        {
            NumClusters = k,
            MaxIterations = 10,
            Seed = _options.Seed
        });
        kmeans.Train(data);

        // Copy means from KMeans (may have fewer clusters after degenerate merge)
        if (kmeans.ClusterCenters is not null && _means is not null)
        {
            int actualK = Math.Min(k, kmeans.ClusterCenters.Rows);
            var centers = actualK > 0 ? kmeans.ClusterCenters.GetSubMatrix(0, 0, actualK, d) : new Matrix<T>(0, d);
            if (actualK >= k)
            {
                _means = centers;
                return;
            }

            // If KMeans returned fewer clusters, fill remaining rows c with mean_0 + c * 0.01
            int missing = k - actualK;
            var first = actualK > 0 ? centers.GetRow(0) : new Vector<T>(d);
            var offsets = Engine.TensorMultiplyScalar(Engine.TensorArange<T>(actualK, k, 1), NumOps.FromDouble(0.01));
            var padding = Engine.TensorAdd(
                ClusteringTensorOps.TileRow(first, missing),
                Engine.TensorBroadcastTo(Engine.Reshape(offsets, new[] { missing, 1 }), new[] { missing, d }));
            _means = actualK > 0
                ? Engine.TensorConcatenate(new[] { Tensor<T>.FromMatrix(centers), padding }, 0).ToMatrix()
                : padding.ToMatrix();
        }
    }

    private void InitializeWithKMeansPlusPlus(Matrix<T> data, int n, int d, int k)
    {
        var rand = Random ?? RandomHelper.CreateSecureRandom();

        // First center: random
        var chosen = new int[k];
        chosen[0] = rand.Next(n);
        var minDistances = ClusteringTensorOps.SquaredDistancesToPoint(data.GetRow(chosen[0]), data);

        // Subsequent centers: probability proportional to the squared distance to the nearest chosen center
        for (int c = 1; c < k; c++)
        {
            int next = ClusteringTensorOps.SampleProportionalOrNone(minDistances, rand);
            chosen[c] = next >= 0 ? next : n - 1;
            minDistances = Engine.Min(minDistances, ClusteringTensorOps.SquaredDistancesToPoint(data.GetRow(chosen[c]), data));
        }

        _means = ClusteringTensorOps.SelectRows(data, chosen);
    }

    private void InitializeRandom(Matrix<T> data, int n, int d, int k)
    {
        var rand = Random ?? RandomHelper.CreateSecureRandom();
        var selectedIndices = new HashSet<int>();
        var chosen = new int[k];

        for (int c = 0; c < k; c++)
        {
            int idx;
            do
            {
                idx = rand.Next(n);
            } while (selectedIndices.Contains(idx) && selectedIndices.Count < n);
            selectedIndices.Add(idx);
            chosen[c] = idx;
        }

        _means = ClusteringTensorOps.SelectRows(data, chosen);
    }

    private void InitializeCovariances(Matrix<T> data, int n, int d, int k)
    {
        T reg = NumOps.FromDouble(_options.RegularizationCovariance);
        T nMinus1 = NumOps.FromDouble(n - 1);
        var centered = ClusteringTensorOps.SubtractRow(data, ClusteringTensorOps.ColumnMeans(data));
        var identity = Engine.TensorEye<T>(d);

        // Sample variances of each feature (n - 1 denominator)
        Tensor<T> Variances() => Engine.TensorDivideScalar(
            Engine.ReduceSum(Engine.TensorSquare(centered), new[] { 0 }, false), nMinus1);

        Tensor<T> shared;
        switch (_options.CovarianceType)
        {
            case CovarianceType.Full:
            case CovarianceType.Tied:
                // Empirical covariance + regularization
                shared = Engine.TensorAdd(
                    Engine.TensorDivideScalar(Engine.TensorMatMul(Engine.TensorTranspose(centered), centered), nMinus1),
                    Engine.TensorMultiplyScalar(identity, reg));
                break;

            case CovarianceType.Diagonal:
                // Variances + regularization
                shared = DiagonalBlocks(Engine.Reshape(Engine.TensorAddScalar(Variances(), reg), new[] { 1, d }));
                break;

            case CovarianceType.Spherical:
                // Average variance + regularization
                shared = Engine.TensorMultiplyScalar(identity, NumOps.Add(Engine.TensorMean(Variances()), reg));
                break;

            default:
                return;
        }

        _covariances = Engine.TensorTile(Engine.Reshape(shared, new[] { 1, d, d }), new[] { k, 1, 1 });
    }

    /// <summary>[m, d, d] diagonal matrices whose diagonals are the rows of <paramref name="diagonals"/> [m, d].</summary>
    private Tensor<T> DiagonalBlocks(Tensor<T> diagonals)
    {
        int m = diagonals.Shape[0];
        int d = diagonals.Shape[1];
        var shape = new[] { m, d, d };
        var onDiagonal = Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorEye<T>(d), new[] { 1, d, d }), shape);
        var values = Engine.TensorBroadcastTo(Engine.Reshape(diagonals, new[] { m, 1, d }), shape);
        return Engine.TensorWhere(onDiagonal, values, Tensor<T>.CreateZeros(shape));
    }

    /// <summary>The d x d covariance matrix of one component.</summary>
    private Matrix<T> ComponentCovariance(int component)
    {
        int d = FittedCovariances.Shape[1];
        return Engine.Reshape(
            Engine.TensorSlice(FittedCovariances, new[] { component, 0, 0 }, new[] { 1, d, d }), new[] { d, d }).ToMatrix();
    }

    private void EStep(Matrix<T> data, int n, int d, int k)
    {
        // Responsibilities from the per-component log probabilities (log-sum-exp for stability)
        _responsibilities = Normalize(LogProbabilities(data, k), out _).ToMatrix();
    }

    /// <summary>
    /// [n, k] log(w_c) + log N(x_i | mu_c, Sigma_c) for the first <paramref name="k"/> components, with the
    /// Mahalanobis term evaluated through the Cholesky factor: (x - mu)^T Sigma^-1 (x - mu) = ||L^-1 (x - mu)||^2.
    /// </summary>
    private Tensor<T> LogProbabilities(Matrix<T> x, int k)
    {
        int n = x.Rows;
        int d = x.Columns;
        T half = NumOps.FromDouble(0.5);
        T dLog2Pi = NumOps.Multiply(NumOps.FromDouble(d), NumOps.Log(NumOps.FromDouble(2 * Math.PI)));
        T choleskyFloor = NumOps.FromDouble(1e-6);
        T zero = NumOps.Zero;

        var mahalanobis = new Tensor<T>[k];
        var halfLogDets = new Tensor<T>[k];
        for (int c = 0; c < k; c++)
        {
            var factor = Cholesky(ComponentCovariance(c), zero, choleskyFloor);

            // log det Sigma = 2 * sum(log diag(L))
            halfLogDets[c] = Engine.ReduceSum(Engine.TensorLog(Engine.TensorDiagonal(Tensor<T>.FromMatrix(factor))), new[] { 0 }, true);

            var centered = ClusteringTensorOps.SubtractRow(x, FittedMeans.GetRow(c));
            var whitened = Engine.TensorMatMul(centered, Engine.TensorTranspose(Tensor<T>.FromMatrix(InverseLower(factor))));
            mahalanobis[c] = Engine.ReduceSum(Engine.TensorSquare(whitened), new[] { 1 }, true);
        }

        // log w_c - (d log(2 pi) + log det Sigma_c) / 2
        var logDets = Engine.TensorMultiplyScalar(Engine.TensorConcatenate(halfLogDets, 0), NumOps.FromDouble(2.0));
        var logWeights = Engine.TensorLog(Engine.TensorSlice(FittedWeights.AsTensor(), new[] { 0 }, new[] { k }));
        var offsets = Engine.TensorSubtract(logWeights, Engine.TensorMultiplyScalar(Engine.TensorAddScalar(logDets, dLog2Pi), half));

        var shape = new[] { n, k };
        return Engine.TensorSubtract(
            Engine.TensorBroadcastTo(Engine.Reshape(offsets, new[] { 1, k }), shape),
            Engine.TensorMultiplyScalar(Engine.TensorConcatenate(mahalanobis, 1), half));
    }

    /// <summary>Row-wise softmax of [n, k] log probabilities; <paramref name="logSumExp"/> is the [n, 1] normaliser.</summary>
    private Tensor<T> Normalize(Tensor<T> logProbs, out Tensor<T> logSumExp)
    {
        var shape = new[] { logProbs.Shape[0], logProbs.Shape[1] };
        var maxLog = Engine.ReduceMax(logProbs, new[] { 1 }, true);
        var sumExp = Engine.ReduceSum(
            Engine.TensorExp(Engine.TensorSubtract(logProbs, Engine.TensorBroadcastTo(maxLog, shape))), new[] { 1 }, true);
        logSumExp = Engine.TensorAdd(maxLog, Engine.TensorLog(sumExp));
        return Engine.TensorExp(Engine.TensorSubtract(logProbs, Engine.TensorBroadcastTo(logSumExp, shape)));
    }

    /// <summary>
    /// Lower Cholesky factor (matrix = L L^T), built column by column. A pivot that is not above
    /// <paramref name="threshold"/> is replaced by <paramref name="floor"/>, keeping near-singular covariances usable.
    /// </summary>
    internal Matrix<T> Cholesky(Matrix<T> matrix, T threshold, T floor)
    {
        int d = matrix.Rows;
        var factor = new Matrix<T>(d, d);
        var identity = Engine.TensorEye<T>(d).ToMatrix();
        var strictlyBelow = Engine.TensorTranspose(Engine.TensorTriu(Engine.TensorOnesLike(Tensor<T>.FromMatrix(matrix)), 1)).ToMatrix();

        for (int j = 0; j < d; j++)
        {
            // s_i = A_ij - sum_{m<j} L_im L_jm (columns >= j of L are still zero)
            var s = Engine.TensorSubtract(
                matrix.GetColumn(j).AsTensor(),
                Engine.Reshape(
                    Engine.TensorMatMul(Tensor<T>.FromMatrix(factor), Engine.Reshape(factor.GetRow(j).AsTensor(), new[] { d, 1 })),
                    new[] { d }));

            var roots = Engine.TensorSqrt(Engine.TensorWhere(Engine.TensorGreaterThan(s, threshold), s, Engine.TensorFullLike(s, floor)));
            T pivot = Engine.TensorSum(Engine.TensorWhere(identity.GetColumn(j).AsTensor(), roots, Engine.TensorZerosLike(roots)));

            // L_jj = pivot, L_ij = s_i / pivot below the diagonal, zero above. The entries above are selected
            // away rather than multiplied by zero: 0 * inf (a zero or overflowing pivot) would be NaN.
            var below = Engine.TensorWhere(
                strictlyBelow.GetColumn(j).AsTensor(), Engine.TensorDivideScalar(s, pivot), Engine.TensorZerosLike(s));
            var column = Engine.TensorAdd(below, Engine.TensorMultiplyScalar(identity.GetColumn(j).AsTensor(), pivot));
            Engine.SetColumn(factor, j, column.ToVector());
        }

        return factor;
    }

    /// <summary>Inverse of a lower-triangular matrix with a non-zero diagonal, by forward substitution.</summary>
    private Matrix<T> InverseLower(Matrix<T> lower)
    {
        int d = lower.Rows;
        var shape = new[] { d, d };
        var lowerTensor = Tensor<T>.FromMatrix(lower);
        var inverseDiagonal = Engine.TensorReciprocal(Engine.TensorDiagonal(lowerTensor));

        // L = D U with U unit lower-triangular, so L^-1 = U^-1 D^-1
        var unit = Engine.TensorMultiply(lowerTensor, Engine.TensorBroadcastTo(Engine.Reshape(inverseDiagonal, new[] { d, 1 }), shape)).ToMatrix();
        var identity = Engine.TensorEye<T>(d).ToMatrix();
        var unitInverse = new Matrix<T>(d, d);
        for (int i = 0; i < d; i++)
        {
            // Row i of U^-1 = e_i - U[i, :] U^-1 (rows >= i of U^-1 are still zero)
            var row = Engine.TensorSubtract(
                identity.GetRow(i).AsTensor(),
                Engine.Reshape(
                    Engine.TensorMatMul(Engine.Reshape(unit.GetRow(i).AsTensor(), new[] { 1, d }), Tensor<T>.FromMatrix(unitInverse)),
                    new[] { d }));
            Engine.SetRow(unitInverse, i, row.ToVector());
        }

        return Engine.TensorMultiply(
            Tensor<T>.FromMatrix(unitInverse),
            Engine.TensorBroadcastTo(Engine.Reshape(inverseDiagonal, new[] { 1, d }), shape)).ToMatrix();
    }

    private void MStep(Matrix<T> data, int n, int d, int k)
    {
        T reg = NumOps.FromDouble(_options.RegularizationCovariance);
        T nT = NumOps.FromDouble(n);
        T epsilon = NumericTolerance.Of<T>(1e-10);
        T minWeight = NumOps.FromDouble(_options.MinWeight);
        var resp = Tensor<T>.FromMatrix(FittedResponsibilities);

        // Effective number of points per component (floored at epsilon)
        var nk = Engine.TensorMax(Engine.ReduceSum(resp, new[] { 0 }, false), epsilon);

        // Update weights, then normalize
        var weights = Engine.TensorDivideScalar(nk, nT);
        if (!_options.AllowLowWeights)
        {
            weights = Engine.TensorMax(weights, minWeight);
        }
        _weights = Engine.TensorDivideScalar(weights, Engine.TensorSum(weights)).ToVector();

        // Update means: responsibility-weighted averages
        var nkColumn = Engine.Reshape(nk, new[] { k, 1 });
        _means = Engine.TensorDivide(
            Engine.TensorMatMul(Engine.TensorTranspose(resp), Tensor<T>.FromMatrix(data)),
            Engine.TensorBroadcastTo(nkColumn, new[] { k, d })).ToMatrix();

        // Update covariances based on type
        var blockShape = new[] { k, d, d };
        var regIdentity = Engine.TensorBroadcastTo(
            Engine.Reshape(Engine.TensorMultiplyScalar(Engine.TensorEye<T>(d), reg), new[] { 1, d, d }), blockShape);
        switch (_options.CovarianceType)
        {
            case CovarianceType.Full:
                _covariances = Engine.TensorAdd(
                    Engine.TensorDivide(WeightedScatter(data, resp), Engine.TensorBroadcastTo(Engine.Reshape(nk, new[] { k, 1, 1 }), blockShape)),
                    regIdentity);
                break;

            case CovarianceType.Tied:
            {
                // Weighted average covariance shared by all components
                var shared = Engine.TensorDivideScalar(
                    Engine.ReduceSum(WeightedScatter(data, resp), new[] { 0 }, false), Engine.TensorSum(nk));
                _covariances = Engine.TensorAdd(
                    Engine.TensorBroadcastTo(Engine.Reshape(shared, new[] { 1, d, d }), blockShape), regIdentity);
                break;
            }

            case CovarianceType.Diagonal:
                _covariances = DiagonalBlocks(Engine.TensorAddScalar(
                    Engine.TensorDivide(WeightedSquares(data, resp), Engine.TensorBroadcastTo(nkColumn, new[] { k, d })), reg));
                break;

            case CovarianceType.Spherical:
            {
                // Average weighted variance over the features
                var total = Engine.ReduceSum(WeightedSquares(data, resp), new[] { 1 }, true);
                var average = Engine.TensorAddScalar(
                    Engine.TensorDivide(total, Engine.TensorMultiplyScalar(nkColumn, NumOps.FromDouble(d))), reg);
                _covariances = DiagonalBlocks(Engine.TensorBroadcastTo(average, new[] { k, d }));
                break;
            }
        }
    }

    /// <summary>[k, d, d] responsibility-weighted scatter sum_i r_ic (x_i - mu_c)(x_i - mu_c)^T per component.</summary>
    private Tensor<T> WeightedScatter(Matrix<T> data, Tensor<T> resp)
    {
        int k = resp.Shape[1];
        var respMatrix = resp.ToMatrix();
        var blocks = new Tensor<T>[k];
        for (int c = 0; c < k; c++)
        {
            var centered = ClusteringTensorOps.SubtractRow(data, FittedMeans.GetRow(c));
            blocks[c] = Engine.TensorMatMul(Engine.TensorTranspose(WeightRows(centered, respMatrix.GetColumn(c))), centered);
        }

        return Engine.TensorStack(blocks, 0);
    }

    /// <summary>[k, d] responsibility-weighted squared deviations sum_i r_ic (x_ip - mu_cp)^2 per component.</summary>
    private Tensor<T> WeightedSquares(Matrix<T> data, Tensor<T> resp)
    {
        int k = resp.Shape[1];
        var respMatrix = resp.ToMatrix();
        var rows = new Tensor<T>[k];
        for (int c = 0; c < k; c++)
        {
            var centered = ClusteringTensorOps.SubtractRow(data, FittedMeans.GetRow(c));
            rows[c] = Engine.ReduceSum(WeightRows(Engine.TensorSquare(centered), respMatrix.GetColumn(c)), new[] { 0 }, false);
        }

        return Engine.TensorStack(rows, 0);
    }

    /// <summary>Scales row i of an [n, d] tensor by weights[i].</summary>
    private Tensor<T> WeightRows(Tensor<T> rows, Vector<T> weights)
        => Engine.TensorMultiply(
            Engine.TensorBroadcastTo(Tensor<T>.FromVector(weights, new[] { weights.Length, 1 }), new[] { rows.Shape[0], rows.Shape[1] }),
            rows);

    private T ComputeLowerBound(Matrix<T> data, int n, int d, int k)
    {
        // sum over (i, c) with r_ic > epsilon of r_ic * (log p(x_i, c) - log r_ic)
        T epsilon = NumericTolerance.Of<T>(1e-10);
        var resp = Tensor<T>.FromMatrix(FittedResponsibilities);
        var terms = Engine.TensorMultiply(
            resp, Engine.TensorSubtract(LogProbabilities(data, k), Engine.TensorLog(Engine.TensorMax(resp, epsilon))));
        var counted = Engine.TensorGreaterThan(resp, epsilon);
        return Engine.TensorSum(Engine.TensorWhere(counted, terms, Engine.TensorFullLike(terms, NumOps.Zero)));
    }

    /// <inheritdoc />
    public override Vector<T> Predict(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidateFeatureCount(x);

        if (CanUseDirectHostPath())
        {
            int n = x.Rows;
            int d = x.Columns;
            int k = NumClusters;
            var result = new Vector<T>(n);
            if (n == 0 || k == 0) return result;

            var logProbs = EvaluateLogProbabilitiesDirect(x, k);
            if (typeof(T) == typeof(double))
            {
                ref double rRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * k;
                    int best = 0;
                    double bestVal = logProbs[off];
                    for (int c = 1; c < k; c++)
                    {
                        double v = logProbs[off + c];
                        if (v > bestVal)
                        {
                            bestVal = v;
                            best = c;
                        }
                    }
                    Unsafe.Add(ref rRef, i) = best;
                }
            }
            else
            {
                ref float rRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                for (int i = 0; i < n; i++)
                {
                    int off = i * k;
                    int best = 0;
                    double bestVal = logProbs[off];
                    for (int c = 1; c < k; c++)
                    {
                        double v = logProbs[off + c];
                        if (v > bestVal)
                        {
                            bestVal = v;
                            best = c;
                        }
                    }
                    Unsafe.Add(ref rRef, i) = best;
                }
            }
            return result;
        }

        // Assign to component with highest probability (first on ties)
        return ClusteringTensorOps.FromIntArray<T>(
            Engine.TensorArgMax(Tensor<T>.FromMatrix(PredictProba(x)), 1).ToArray());
    }

    /// <summary>
    /// Predicts probability of each component for each sample.
    /// </summary>
    /// <param name="x">Input data.</param>
    /// <returns>Matrix of probabilities [samples x components].</returns>
    public Matrix<T> PredictProba(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidateFeatureCount(x);

        if (CanUseDirectHostPath())
        {
            int n = x.Rows;
            int k = NumClusters;
            var result = new Matrix<T>(n, k);
            if (n == 0 || k == 0) return result;

            var logProbs = EvaluateLogProbabilitiesDirect(x, k);
            var probs = new double[n * k];
            NormalizeDirect(logProbs, probs, n, k);
            CopyDoubleToMatrix(probs, result);
            return result;
        }

        return Normalize(LogProbabilities(x, NumClusters), out _).ToMatrix();
    }

    /// <summary>
    /// Computes log-likelihood of data under the model.
    /// </summary>
    /// <param name="x">Input data.</param>
    /// <returns>Log-likelihood score.</returns>
    public T Score(Matrix<T> x)
    {
        ValidateIsTrained();
        ValidateFeatureCount(x);

        if (CanUseDirectHostPath())
        {
            int n = x.Rows;
            int k = NumClusters;
            if (n == 0 || k == 0) return NumOps.Zero;

            var logProbs = EvaluateLogProbabilitiesDirect(x, k);
            double total = 0.0;
            for (int i = 0; i < n; i++)
            {
                int off = i * k;
                double maxLog = logProbs[off];
                for (int c = 1; c < k; c++)
                {
                    double v = logProbs[off + c];
                    if (v > maxLog) maxLog = v;
                }
                double sumExp = 0.0;
                for (int c = 0; c < k; c++)
                {
                    sumExp += Math.Exp(logProbs[off + c] - maxLog);
                }
                total += maxLog + Math.Log(sumExp);
            }
            return NumOps.FromDouble(total);
        }

        // Sum over samples of log sum_c w_c N(x_i | mu_c, Sigma_c)
        Normalize(LogProbabilities(x, NumClusters), out var logSumExp);
        return Engine.TensorSum(logSumExp);
    }

    private static bool CanUseDirectHostPath()
        => (typeof(T) == typeof(double) || typeof(T) == typeof(float))
            && AiDotNetEngine.Current.GetType() == typeof(CpuEngine)
            && !GraphMode.IsActive
            && GradientTape<T>.Current is null;

    private double[] EvaluateLogProbabilitiesDirect(Matrix<T> x, int k)
    {
        int n = x.Rows;
        int d = x.Columns;
        var data = new double[n * d];
        CopyMatrixToDouble(x, data);
        var weights = new double[k];
        CopyVectorToDouble(FittedWeights, weights);
        var means = new double[k * d];
        CopyMatrixToDouble(FittedMeans, means);
        var covs = new double[k * d * d];
        CopyTensorToDouble(FittedCovariances, covs);
        var logProbs = new double[n * k];
        var chol = new double[d * d];
        var invL = new double[d * d];
        var diff = new double[d];
        ComputeLogProbabilitiesDirect(data, n, d, k, weights, means, covs, _options.CovarianceType, logProbs, chol, invL, diff);
        return logProbs;
    }

    private static void CopyMatrixToDouble(Matrix<T> src, double[] dst) => CopySpanToDouble(src.AsSpan(), dst);
    private static void CopyDoubleToMatrix(double[] src, Matrix<T> dst) => CopyDoubleToSpan(src, dst.AsWritableSpan());
    private static void CopyVectorToDouble(Vector<T> src, double[] dst) => CopySpanToDouble(src.AsSpan().Slice(0, dst.Length), dst);
    private static void CopyDoubleToVector(double[] src, Vector<T> dst) => CopyDoubleToSpan(src, dst.AsWritableSpan());
    private static void CopyTensorToDouble(Tensor<T> src, double[] dst)
    {
        var span = src.IsContiguous ? src.AsSpan() : src.Contiguous().AsSpan();
        CopySpanToDouble(span.Slice(0, dst.Length), dst);
    }
    private static void CopyDoubleToTensor(double[] src, Tensor<T> dst) => CopyDoubleToSpan(src, dst.AsWritableSpan());

    private static void CopySpanToDouble(ReadOnlySpan<T> src, double[] dst)
    {
        int len = dst.Length;
        if (len == 0) return;
        if (typeof(T) == typeof(double))
        {
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<double, byte>(ref MemoryMarshal.GetReference(dst.AsSpan())),
                ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(src)),
                (uint)(len * sizeof(double)));
        }
        else
        {
            ref float sRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(src));
            ref double dRef = ref MemoryMarshal.GetReference(dst.AsSpan());
            for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) = Unsafe.Add(ref sRef, i);
        }
    }

    private static void CopyDoubleToSpan(double[] src, Span<T> dst)
    {
        int len = src.Length;
        if (len == 0) return;
        if (typeof(T) == typeof(double))
        {
            Unsafe.CopyBlockUnaligned(
                ref Unsafe.As<T, byte>(ref MemoryMarshal.GetReference(dst)),
                ref Unsafe.As<double, byte>(ref MemoryMarshal.GetReference(src.AsSpan())),
                (uint)(len * sizeof(double)));
        }
        else
        {
            ref double sRef = ref MemoryMarshal.GetReference(src.AsSpan());
            ref float dRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(dst));
            for (int i = 0; i < len; i++) Unsafe.Add(ref dRef, i) = (float)Unsafe.Add(ref sRef, i);
        }
    }

    private static void ComputeLogProbabilitiesDirect(
        double[] data,
        int n,
        int d,
        int k,
        double[] weights,
        double[] means,
        double[] covs,
        CovarianceType covType,
        double[] logProbs,
        double[] chol,
        double[] invL,
        double[] diff)
    {
        double dLog2Pi = d * Math.Log(2.0 * Math.PI);
        const double choleskyFloor = 1e-6;
        ref double dataRef = ref MemoryMarshal.GetReference(data.AsSpan());
        ref double meansRef = ref MemoryMarshal.GetReference(means.AsSpan());
        ref double diffRef = ref MemoryMarshal.GetReference(diff.AsSpan());

        if (covType == CovarianceType.Diagonal || covType == CovarianceType.Spherical)
        {
            // Reuse invL[0..d-1] to store inverse diagonal standard deviations
            ref double invStdRef = ref MemoryMarshal.GetReference(invL.AsSpan());
            for (int c = 0; c < k; c++)
            {
                int covBase = c * d * d;
                double halfLogDet = 0.0;
                for (int j = 0; j < d; j++)
                {
                    double v = covs[covBase + j * d + j];
                    if (!(v > 0.0)) v = choleskyFloor;
                    halfLogDet += 0.5 * Math.Log(v);
                    invL[j] = 1.0 / Math.Sqrt(v);
                }

                double offset = Math.Log(weights[c]) - 0.5 * (dLog2Pi + 2.0 * halfLogDet);
                ref double muC = ref Unsafe.Add(ref meansRef, c * d);
                for (int i = 0; i < n; i++)
                {
                    ref double xi = ref Unsafe.Add(ref dataRef, i * d);
                    double maha = WeightedSquaredDistanceDoubleRef(ref xi, ref muC, ref invStdRef, d);
                    logProbs[i * k + c] = offset - 0.5 * maha;
                }
            }
            return;
        }

        // Full or Tied covariance
        bool tied = covType == CovarianceType.Tied;
        double sharedHalfLogDet = 0.0;
        if (tied)
        {
            sharedHalfLogDet = CholeskyAndInvertDirect(covs, 0, d, choleskyFloor, chol, invL);
        }

        ref double invLRef = ref MemoryMarshal.GetReference(invL.AsSpan());
        for (int c = 0; c < k; c++)
        {
            double halfLogDet = tied
                ? sharedHalfLogDet
                : CholeskyAndInvertDirect(covs, c * d * d, d, choleskyFloor, chol, invL);
            double offset = Math.Log(weights[c]) - 0.5 * (dLog2Pi + 2.0 * halfLogDet);
            ref double muC = ref Unsafe.Add(ref meansRef, c * d);

            for (int i = 0; i < n; i++)
            {
                ref double xi = ref Unsafe.Add(ref dataRef, i * d);
                SubtractRowDoubleRef(ref diffRef, ref xi, ref muC, d);

                double maha = 0.0;
                for (int r = 0; r < d; r++)
                {
                    double w = DotProductDoubleRef(ref Unsafe.Add(ref invLRef, r * d), ref diffRef, r + 1);
                    maha += w * w;
                }
                logProbs[i * k + c] = offset - 0.5 * maha;
            }
        }
    }

    private static double CholeskyAndInvertDirect(double[] covs, int covOffset, int d, double floor, double[] chol, double[] invL)
    {
        Array.Clear(chol, 0, d * d);
        double halfLogDet = 0.0;
        for (int j = 0; j < d; j++)
        {
            int jRow = j * d;
            double sumDiag = 0.0;
            for (int m = 0; m < j; m++)
            {
                double lm = chol[jRow + m];
                sumDiag += lm * lm;
            }

            double sDiag = covs[covOffset + jRow + j] - sumDiag;
            double pivot = Math.Sqrt(sDiag > 0.0 ? sDiag : floor);
            chol[jRow + j] = pivot;
            halfLogDet += Math.Log(pivot);
            double invPivot = 1.0 / pivot;

            for (int i = j + 1; i < d; i++)
            {
                int iRow = i * d;
                double sum = 0.0;
                for (int m = 0; m < j; m++)
                {
                    sum += chol[iRow + m] * chol[jRow + m];
                }
                chol[iRow + j] = (covs[covOffset + iRow + j] - sum) * invPivot;
            }
        }

        // Invert lower-triangular chol into invL
        Array.Clear(invL, 0, d * d);
        for (int i = 0; i < d; i++)
        {
            int iRow = i * d;
            double invDiag = 1.0 / chol[iRow + i];
            invL[iRow + i] = invDiag;
            for (int j = 0; j < i; j++)
            {
                double sum = 0.0;
                for (int m = j; m < i; m++)
                {
                    sum += chol[iRow + m] * invL[m * d + j];
                }
                invL[iRow + j] = -sum * invDiag;
            }
        }

        return halfLogDet;
    }

    private static void NormalizeDirect(double[] logProbs, double[] resp, int n, int k)
    {
        for (int i = 0; i < n; i++)
        {
            int off = i * k;
            double maxLog = logProbs[off];
            for (int c = 1; c < k; c++)
            {
                double v = logProbs[off + c];
                if (v > maxLog) maxLog = v;
            }

            double sumExp = 0.0;
            for (int c = 0; c < k; c++)
            {
                double e = Math.Exp(logProbs[off + c] - maxLog);
                resp[off + c] = e;
                sumExp += e;
            }

            double invSum = 1.0 / sumExp;
            for (int c = 0; c < k; c++)
            {
                resp[off + c] *= invSum;
            }
        }
    }

    private static double ComputeLowerBoundDirect(double[] logProbs, double[] resp, int len, double epsilon)
    {
        double sum = 0.0;
        for (int i = 0; i < len; i++)
        {
            double r = resp[i];
            if (r > epsilon)
            {
                sum += r * (logProbs[i] - Math.Log(r));
            }
        }
        return sum;
    }

    private static void MStepDirect(
        double[] data,
        int n,
        int d,
        int k,
        double[] resp,
        double[] weights,
        double[] means,
        double[] covs,
        double[] nk,
        double[]? sharedCov,
        CovarianceType covType,
        double reg,
        double minWeight,
        bool allowLowWeights,
        double epsilon)
    {
        Array.Clear(nk, 0, k);
        Array.Clear(means, 0, k * d);

        ref double dataRef = ref MemoryMarshal.GetReference(data.AsSpan());
        ref double meansRef = ref MemoryMarshal.GetReference(means.AsSpan());

        for (int i = 0; i < n; i++)
        {
            int rOff = i * k;
            ref double xi = ref Unsafe.Add(ref dataRef, i * d);
            for (int c = 0; c < k; c++)
            {
                double r = resp[rOff + c];
                nk[c] += r;
                if (r != 0.0)
                {
                    AddScaledRowDoubleRef(ref Unsafe.Add(ref meansRef, c * d), ref xi, r, d);
                }
            }
        }

        double weightSum = 0.0;
        double invN = 1.0 / n;
        for (int c = 0; c < k; c++)
        {
            double nkc = nk[c] > epsilon ? nk[c] : epsilon;
            nk[c] = nkc;
            double w = nkc * invN;
            if (!allowLowWeights && w < minWeight) w = minWeight;
            weights[c] = w;
            weightSum += w;

            double invNk = 1.0 / nkc;
            ref double muC = ref Unsafe.Add(ref meansRef, c * d);
            ScaleRowDoubleRef(ref muC, invNk, d);
        }

        double invWeightSum = 1.0 / weightSum;
        for (int c = 0; c < k; c++) weights[c] *= invWeightSum;

        Array.Clear(covs, 0, k * d * d);

        switch (covType)
        {
            case CovarianceType.Full:
            {
                for (int c = 0; c < k; c++)
                {
                    int covBase = c * d * d;
                    int muBase = c * d;
                    for (int i = 0; i < n; i++)
                    {
                        double r = resp[i * k + c];
                        if (r == 0.0) continue;
                        int xBase = i * d;
                        for (int p = 0; p < d; p++)
                        {
                            double rdp = r * (data[xBase + p] - means[muBase + p]);
                            int rowOff = covBase + p * d;
                            for (int q = p; q < d; q++)
                            {
                                covs[rowOff + q] += rdp * (data[xBase + q] - means[muBase + q]);
                            }
                        }
                    }

                    double invNk = 1.0 / nk[c];
                    for (int p = 0; p < d; p++)
                    {
                        int pRow = covBase + p * d;
                        covs[pRow + p] = covs[pRow + p] * invNk + reg;
                        for (int q = p + 1; q < d; q++)
                        {
                            double v = covs[pRow + q] * invNk;
                            covs[pRow + q] = v;
                            covs[covBase + q * d + p] = v;
                        }
                    }
                }
                break;
            }

            case CovarianceType.Tied:
            {
                Array.Clear(sharedCov!, 0, d * d);
                double totalNk = 0.0;
                for (int c = 0; c < k; c++)
                {
                    totalNk += nk[c];
                    int muBase = c * d;
                    for (int i = 0; i < n; i++)
                    {
                        double r = resp[i * k + c];
                        if (r == 0.0) continue;
                        int xBase = i * d;
                        for (int p = 0; p < d; p++)
                        {
                            double rdp = r * (data[xBase + p] - means[muBase + p]);
                            int rowOff = p * d;
                            for (int q = p; q < d; q++)
                            {
                                sharedCov![rowOff + q] += rdp * (data[xBase + q] - means[muBase + q]);
                            }
                        }
                    }
                }

                double invTotalNk = 1.0 / totalNk;
                for (int p = 0; p < d; p++)
                {
                    int pRow = p * d;
                    sharedCov![pRow + p] = sharedCov[pRow + p] * invTotalNk + reg;
                    for (int q = p + 1; q < d; q++)
                    {
                        double v = sharedCov[pRow + q] * invTotalNk;
                        sharedCov[pRow + q] = v;
                        sharedCov[q * d + p] = v;
                    }
                }

                for (int c = 0; c < k; c++)
                {
                    Array.Copy(sharedCov!, 0, covs, c * d * d, d * d);
                }
                break;
            }

            case CovarianceType.Diagonal:
            {
                for (int c = 0; c < k; c++)
                {
                    int covBase = c * d * d;
                    int muBase = c * d;
                    for (int i = 0; i < n; i++)
                    {
                        double r = resp[i * k + c];
                        if (r == 0.0) continue;
                        int xBase = i * d;
                        for (int j = 0; j < d; j++)
                        {
                            double dj = data[xBase + j] - means[muBase + j];
                            covs[covBase + j * d + j] += r * dj * dj;
                        }
                    }

                    double invNk = 1.0 / nk[c];
                    for (int j = 0; j < d; j++)
                    {
                        int diagIdx = covBase + j * d + j;
                        covs[diagIdx] = covs[diagIdx] * invNk + reg;
                    }
                }
                break;
            }

            case CovarianceType.Spherical:
            {
                for (int c = 0; c < k; c++)
                {
                    int covBase = c * d * d;
                    ref double muC = ref Unsafe.Add(ref meansRef, c * d);
                    double totalSq = 0.0;
                    for (int i = 0; i < n; i++)
                    {
                        double r = resp[i * k + c];
                        if (r == 0.0) continue;
                        ref double xi = ref Unsafe.Add(ref dataRef, i * d);
                        totalSq += r * SquaredDistanceDoubleRef(ref xi, ref muC, d);
                    }

                    double avgVar = totalSq / (nk[c] * d) + reg;
                    for (int j = 0; j < d; j++)
                    {
                        covs[covBase + j * d + j] = avgVar;
                    }
                }
                break;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double WeightedSquaredDistanceDoubleRef(ref double aRef, ref double bRef, ref double wRef, int len)
    {
        int j = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, j)));
                var vw = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref wRef, j)));
                var diff = va - vb;
                var whitened = diff * vw;
                acc += whitened * whitened;
            }
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        }
        for (; j < len; j++)
        {
            double diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            double whitened = diff * Unsafe.Add(ref wRef, j);
            sum += whitened * whitened;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double SquaredDistanceDoubleRef(ref double aRef, ref double bRef, int len)
    {
        int j = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, j)));
                var diff = va - vb;
                acc += diff * diff;
            }
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        }
        for (; j < len; j++)
        {
            double diff = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
            sum += diff * diff;
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SubtractRowDoubleRef(ref double dstRef, ref double aRef, ref double bRef, int len)
    {
        int j = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)), va - vb);
            }
        }
        for (; j < len; j++)
        {
            Unsafe.Add(ref dstRef, j) = Unsafe.Add(ref aRef, j) - Unsafe.Add(ref bRef, j);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static double DotProductDoubleRef(ref double aRef, ref double bRef, int len)
    {
        int j = 0;
        double sum = 0.0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var acc = System.Numerics.Vector<double>.Zero;
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var va = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref aRef, j)));
                var vb = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref bRef, j)));
                acc += va * vb;
            }
            sum = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
        }
        for (; j < len; j++)
        {
            sum += Unsafe.Add(ref aRef, j) * Unsafe.Add(ref bRef, j);
        }
        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddScaledRowDoubleRef(ref double dstRef, ref double srcRef, double scale, int len)
    {
        int j = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)));
                var vs = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref srcRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)), vd + vs * vScale);
            }
        }
        for (; j < len; j++)
        {
            Unsafe.Add(ref dstRef, j) += Unsafe.Add(ref srcRef, j) * scale;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ScaleRowDoubleRef(ref double dstRef, double scale, int len)
    {
        int j = 0;
        int vecLen = System.Numerics.Vector<double>.Count;
        if (System.Numerics.Vector.IsHardwareAccelerated && len >= vecLen)
        {
            var vScale = new System.Numerics.Vector<double>(scale);
            int limit = len - vecLen;
            for (; j <= limit; j += vecLen)
            {
                var vd = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)));
                Unsafe.WriteUnaligned(ref Unsafe.As<double, byte>(ref Unsafe.Add(ref dstRef, j)), vd * vScale);
            }
        }
        for (; j < len; j++)
        {
            Unsafe.Add(ref dstRef, j) *= scale;
        }
    }

    /// <inheritdoc />
    public override Vector<T> FitPredict(Matrix<T> x)
    {
        Train(x);
        return Labels ?? new Vector<T>(0);
    }

    /// <summary>
    /// Samples from the fitted mixture model.
    /// </summary>
    /// <param name="numSamples">Number of samples to generate.</param>
    /// <returns>Generated samples.</returns>
    public Matrix<T> Sample(int numSamples)
    {
        ValidateIsTrained();
        ApplyChangedSeed();

        var rand = Random ?? RandomHelper.CreateSecureRandom();
        int k = NumClusters;
        int d = NumFeatures;

        // Per sample, one uniform draw (component choice) followed by d standard normal draws, consumed
        // from the caller's Random in that order so seeded sampling stays reproducible.
        var rawNoise = new double[numSamples * (d + 1)];
        int idx = 0;
        for (int i = 0; i < numSamples; i++)
        {
            for (int j = 0; j <= d; j++)
            {
                rawNoise[idx++] = j == 0 ? rand.NextDouble() : rand.NextGaussian();
            }
        }

        if (numSamples == 0 || k == 0)
        {
            return new Matrix<T>(numSamples, d);
        }

        // Component: first c with u < cumulative weight c (k - 1 when none), i.e. k - #{c : u < cumulative_c}
        var noiseDraws = new Tensor<T>(ConversionsHelper.FromDoubles<T>(rawNoise), new[] { numSamples, d + 1 });
        var cumulative = Engine.TensorCumSum(Engine.TensorSlice(FittedWeights.AsTensor(), new[] { 0 }, new[] { k }), 0);
        var shape = new[] { numSamples, k };
        var above = Engine.TensorGreaterThan(
            Engine.TensorBroadcastTo(Engine.Reshape(cumulative, new[] { 1, k }), shape),
            Engine.TensorBroadcastTo(Engine.TensorSlice(noiseDraws, new[] { 0, 0 }, new[] { numSamples, 1 }), shape));
        var components = Engine.TensorMin(
            Engine.ScalarMinusTensor(NumOps.FromDouble(k), Engine.ReduceSum(above, new[] { 1 }, true)), NumOps.FromDouble(k - 1));
        var chosen = Engine.TensorEquals(
            Engine.TensorBroadcastTo(components, shape),
            Engine.TensorBroadcastTo(Engine.Reshape(Engine.TensorArange<T>(0, k, 1), new[] { 1, k }), shape)).ToMatrix();

        // sample = mean + L z for the chosen component's Cholesky factor L
        T floor = NumericTolerance.Of<T>(1e-10);
        var z = Engine.TensorSlice(noiseDraws, new[] { 0, 1 }, new[] { numSamples, d });
        var samples = Tensor<T>.CreateZeros(new[] { numSamples, d });
        for (int c = 0; c < k; c++)
        {
            var factor = Cholesky(ComponentCovariance(c), floor, floor);
            var drawn = Engine.TensorAdd(
                Engine.TensorMatMul(z, Engine.TensorTranspose(Tensor<T>.FromMatrix(factor))),
                ClusteringTensorOps.TileRow(FittedMeans.GetRow(c), numSamples));
            var mask = Engine.TensorBroadcastTo(Tensor<T>.FromVector(chosen.GetColumn(c), new[] { numSamples, 1 }), new[] { numSamples, d });
            samples = Engine.TensorWhere(mask, drawn, samples);
        }

        return samples.ToMatrix();
    }
}
