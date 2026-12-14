using AiDotNet.AnomalyDetection;
using AiDotNet.Attributes;
using AiDotNet.DecompositionMethods.MatrixDecomposition;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;

namespace AiDotNet.TransferLearning.DomainAdaptation;

/// <summary>
/// Implements domain adaptation by Maximum Mean Discrepancy (MMD) minimization with Transfer Component Analysis
/// (TCA).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// Implements unsupervised TCA from Pan, Tsang, Kwok and Yang (2011), "Domain Adaptation via Transfer Component
/// Analysis", IEEE Transactions on Neural Networks 22(2). TCA learns a projection of the Gaussian-kernel feature space
/// in which the MMD between the source and target domains is minimized while the data variance is preserved. With the
/// kernel matrix K over the stacked source and target samples, the MMD matrix L (L_ij = 1/n_s^2 within the source,
/// 1/n_t^2 within the target and -1/(n_s n_t) across), and the centering matrix H = I - 1/n 11^T, the transformation W
/// is formed by the m leading eigenvectors of (K L K + mu I)^-1 K H K (Section IV-B). A sample x is embedded as
/// [k(x, x_1), ..., k(x, x_n)] W, so both domains, including samples not seen in training, map into the same
/// m-dimensional space.
/// </para>
/// <para>
/// <see cref="ComputeDomainDiscrepancy"/> is the (biased) empirical MMD of Gretton et al. (2012) under the same
/// Gaussian kernel.
/// </para>
/// <para>
/// <b>For Beginners:</b> MMD measures how different two groups of data are by comparing their averages after a rich
/// nonlinear transformation. TCA searches for new features (the "transfer components") in which the two groups'
/// averages match while the data keeps as much of its spread as possible, and re-expresses both domains in those
/// features so a model trained on one works on the other.
/// </para>
/// <para>
/// Training solves two dense n x n symmetric eigenproblems over the n = n_s + n_t training samples, which costs
/// O(n^3) time and O(n^2) memory, so it is intended for training sets of up to a few thousand samples.
/// </para>
/// </remarks>
[ComponentType(ComponentType.DomainAdapter)]
[PipelineStage(PipelineStage.Training)]
public class MMDDomainAdapter<T> : IDomainAdapter<T>
{
    private readonly INumericOperations<T> _numOps;
    private readonly double _configuredSigma;
    private readonly int _configuredComponents;
    private readonly double _mu;

    [FittedParameter]
    private Matrix<T>? _trainingData;

    [FittedParameter]
    private Matrix<T>? _projection;

    private double _sigma;

    /// <summary>
    /// Gets the name of the adaptation method.
    /// </summary>
    public string AdaptationMethod => "Maximum Mean Discrepancy (MMD)";

    /// <inheritdoc/>
    /// <remarks>TCA returns transfer-component coordinates, not the original features.</remarks>
    public bool PreservesFeatureSpace => false;

    /// <summary>
    /// Gets whether this adapter requires training: the transfer components are learned from source and target data.
    /// </summary>
    public bool RequiresTraining => true;

    /// <summary>
    /// Initializes a new instance of the MMDDomainAdapter class.
    /// </summary>
    /// <param name="sigma">
    /// Bandwidth of the Gaussian kernel k(a, b) = exp(-||a - b||^2 / (2 sigma^2)). A value of zero or less selects the
    /// median heuristic (the median pairwise distance of the training samples) when the adapter is trained.
    /// </param>
    /// <param name="numComponents">
    /// The number m of transfer components. Zero (the default) uses the number of input features, so adapted data
    /// keeps its column count. It is capped at n - 1 for n training samples.
    /// </param>
    /// <param name="mu">The trade-off parameter mu weighting the regularizer tr(W^T W) against the MMD term.</param>
    public MMDDomainAdapter(double sigma = 0.0, int numComponents = 0, double mu = 1.0)
    {
        if (double.IsNaN(sigma) || double.IsInfinity(sigma))
            throw new ArgumentOutOfRangeException(nameof(sigma), "Sigma must be finite.");
        if (numComponents < 0)
            throw new ArgumentOutOfRangeException(nameof(numComponents), "The number of components cannot be negative.");
        if (!(mu > 0) || double.IsInfinity(mu))
            throw new ArgumentOutOfRangeException(nameof(mu), "Mu must be a finite positive value.");
        _numOps = MathHelper.GetNumericOperations<T>();
        _configuredSigma = sigma;
        _configuredComponents = numComponents;
        _mu = mu;
        _sigma = sigma;
    }

    /// <summary>
    /// Gets whether the transfer components have been learned.
    /// </summary>
    public bool IsTrained => _projection is not null;

    /// <summary>
    /// Learns the transfer components from source and target samples.
    /// </summary>
    /// <param name="sourceData">Samples from the source domain, one per row.</param>
    /// <param name="targetData">Samples from the target domain, one per row, with the source's columns.</param>
    public void Train(Matrix<T> sourceData, Matrix<T> targetData)
    {
        ValidatePair(sourceData, targetData);
        var engine = AiDotNetEngine.Current;
        int ns = sourceData.Rows;
        int nt = targetData.Rows;
        int n = ns + nt;
        if (n < 2) throw new ArgumentException("TCA needs at least two training samples in total.");

        var stacked = engine.TensorConcatenate(new[] { Tensor<T>.FromMatrix(sourceData), Tensor<T>.FromMatrix(targetData) }, 0);
        _sigma = _configuredSigma > 0 ? _configuredSigma : MedianDistance(stacked);
        var k = KernelMatrix(stacked, stacked);

        // L = e e^T with e_i = 1/n_s on source rows and -1/n_t on target rows, so K L K = (K e)(K e)^T.
        var e = engine.TensorConcatenate(new[]
        {
            engine.TensorAddScalar(new Tensor<T>(new[] { ns, 1 }), _numOps.FromDouble(1.0 / ns)),
            engine.TensorAddScalar(new Tensor<T>(new[] { nt, 1 }), _numOps.FromDouble(-1.0 / nt))
        }, 0);
        var ke = engine.TensorMatMul(k, e);
        var regularized = engine.TensorAdd(engine.TensorMatMul(ke, engine.TensorTranspose(ke)),
            engine.TensorMultiplyScalar(engine.TensorEye<T>(n), _numOps.FromDouble(_mu)));

        // H = I - 1/n 1 1^T, so K H K = K K - (K 1)(K 1)^T / n.
        var k1 = engine.ReduceSum(k, new[] { 1 }, true);
        var khk = engine.TensorSubtract(engine.TensorMatMul(k, k),
            engine.TensorDivideScalar(engine.TensorMatMul(k1, engine.TensorTranspose(k1)), _numOps.FromDouble(n)));

        // The leading eigenvectors of (K L K + mu I)^-1 K H K solve the symmetric problem
        // B^-1/2 K H K B^-1/2 v = lambda v with W = B^-1/2 v, B = K L K + mu I.
        var inverseRoot = SymmetricPower(regularized, -0.5);
        var symmetric = engine.TensorMatMul(engine.TensorMatMul(inverseRoot, khk), inverseRoot);
        var components = _configuredComponents > 0 ? _configuredComponents : sourceData.Columns;
        components = Math.Max(1, Math.Min(components, n - 1));
        var leading = LeadingEigenvectors(Symmetrize(symmetric), components);

        _projection = engine.TensorMatMul(inverseRoot, leading).ToMatrix();
        _trainingData = stacked.ToMatrix();
    }

    /// <summary>
    /// Embeds source samples into the learned transfer-component space, training first if needed.
    /// </summary>
    /// <param name="sourceData">Source samples to embed.</param>
    /// <param name="targetData">Target samples, used for training when the adapter is not trained yet.</param>
    /// <returns>The embedded samples, one row each, with one column per transfer component.</returns>
    public Matrix<T> AdaptSource(Matrix<T> sourceData, Matrix<T> targetData)
    {
        if (!IsTrained) Train(sourceData, targetData);
        return Embed(sourceData);
    }

    /// <summary>
    /// Embeds target samples into the learned transfer-component space, training first if needed.
    /// </summary>
    /// <param name="targetData">Target samples to embed.</param>
    /// <param name="sourceData">Source samples, used for training when the adapter is not trained yet.</param>
    /// <returns>The embedded samples, one row each, with one column per transfer component.</returns>
    public Matrix<T> AdaptTarget(Matrix<T> targetData, Matrix<T> sourceData)
    {
        if (!IsTrained) Train(sourceData, targetData);
        return Embed(targetData);
    }

    /// <summary>
    /// Computes the empirical MMD between the source and target samples under the adapter's Gaussian kernel.
    /// </summary>
    /// <param name="sourceData">Samples from the source domain.</param>
    /// <param name="targetData">Samples from the target domain.</param>
    /// <returns>sqrt(max(0, MMD^2)) with MMD^2 = mean k(s, s') + mean k(t, t') - 2 mean k(s, t).</returns>
    public T ComputeDomainDiscrepancy(Matrix<T> sourceData, Matrix<T> targetData)
    {
        ValidatePair(sourceData, targetData);
        var engine = AiDotNetEngine.Current;
        var source = Tensor<T>.FromMatrix(sourceData);
        var target = Tensor<T>.FromMatrix(targetData);
        double sigma = _sigma > 0 ? _sigma : MedianDistance(engine.TensorConcatenate(new[] { source, target }, 0));
        T sourceTerm = MeanKernel(source, source, sigma);
        T targetTerm = MeanKernel(target, target, sigma);
        T crossTerm = MeanKernel(source, target, sigma);
        T mmd2 = _numOps.Subtract(_numOps.Add(sourceTerm, targetTerm), _numOps.Multiply(_numOps.FromDouble(2.0), crossTerm));
        return _numOps.Sqrt(MathHelper.Max(mmd2, _numOps.Zero));
    }

    private Matrix<T> Embed(Matrix<T> data)
    {
        var projection = _projection ?? throw new InvalidOperationException("The adapter has not been trained.");
        var training = _trainingData ?? throw new InvalidOperationException("The adapter has not been trained.");
        if (data.Columns != training.Columns)
            throw new ArgumentException($"Expected {training.Columns} features, got {data.Columns}.", nameof(data));
        var engine = AiDotNetEngine.Current;
        var kernel = KernelMatrix(Tensor<T>.FromMatrix(data), Tensor<T>.FromMatrix(training));
        return engine.TensorMatMul(kernel, Tensor<T>.FromMatrix(projection)).ToMatrix();
    }

    private Tensor<T> KernelMatrix(Tensor<T> a, Tensor<T> b) => KernelMatrix(a, b, _sigma);

    // k(a, b) = exp(-||a - b||^2 / (2 sigma^2)), matching GaussianKernel.
    private Tensor<T> KernelMatrix(Tensor<T> a, Tensor<T> b, double sigma)
    {
        var engine = AiDotNetEngine.Current;
        var distances = AnomalyTensorOps.PairwiseSquaredDistances(a, b);
        return engine.TensorExp(engine.TensorMultiplyScalar(distances, _numOps.FromDouble(-1.0 / (2.0 * sigma * sigma))));
    }

    private T MeanKernel(Tensor<T> a, Tensor<T> b, double sigma)
    {
        var engine = AiDotNetEngine.Current;
        var kernel = KernelMatrix(a, b, sigma);
        return _numOps.Divide(engine.TensorSum(kernel), _numOps.FromDouble((double)a.Shape[0] * b.Shape[0]));
    }

    // The median heuristic: the median of the nonzero pairwise distances.
    private static double MedianDistance(Tensor<T> data)
    {
        var squared = AnomalyTensorOps.PairwiseSquaredDistances(data, data).Cast<double>().ToArray()
            .Where(v => v > 0).OrderBy(v => v).ToArray();
        return squared.Length == 0 ? 1.0 : Math.Sqrt(squared[squared.Length / 2]);
    }

    private Tensor<T> SymmetricPower(Tensor<T> matrix, double power)
    {
        var engine = AiDotNetEngine.Current;
        var decomposition = new EigenDecomposition<T>(matrix.ToMatrix());
        var vectors = Tensor<T>.FromMatrix(decomposition.EigenVectors);
        var values = engine.TensorPower(
            engine.TensorMax(decomposition.EigenValues.AsTensor(), _numOps.FromDouble(1e-12)), _numOps.FromDouble(power));
        return engine.TensorMatMul(AnomalyTensorOps.MultiplyRow(vectors, values), engine.TensorTranspose(vectors));
    }

    private static Tensor<T> Symmetrize(Tensor<T> matrix)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorMultiplyScalar(engine.TensorAdd(matrix, engine.TensorTranspose(matrix)),
            MathHelper.GetNumericOperations<T>().FromDouble(0.5));
    }

    // The eigenvectors of the m largest eigenvalues, as the columns of an [n, m] tensor.
    private static Tensor<T> LeadingEigenvectors(Tensor<T> matrix, int count)
    {
        var engine = AiDotNetEngine.Current;
        var decomposition = new EigenDecomposition<T>(matrix.ToMatrix());
        var eigenvalues = decomposition.EigenValues.AsTensor().Cast<double>().ToArray();
        var order = Enumerable.Range(0, eigenvalues.Length).OrderByDescending(i => eigenvalues[i]).Take(count).ToArray();
        var rows = AnomalyTensorOps.SelectRows(engine.TensorTranspose(Tensor<T>.FromMatrix(decomposition.EigenVectors)), order);
        return engine.TensorTranspose(rows);
    }

    private static void ValidatePair(Matrix<T> sourceData, Matrix<T> targetData)
    {
        if (sourceData is null) throw new ArgumentNullException(nameof(sourceData));
        if (targetData is null) throw new ArgumentNullException(nameof(targetData));
        if (sourceData.Rows == 0) throw new ArgumentException("Source data must contain at least one sample.", nameof(sourceData));
        if (targetData.Rows == 0) throw new ArgumentException("Target data must contain at least one sample.", nameof(targetData));
        if (sourceData.Columns != targetData.Columns)
            throw new ArgumentException(
                $"Source data has {sourceData.Columns} features but target data has {targetData.Columns}.", nameof(targetData));
    }
}
