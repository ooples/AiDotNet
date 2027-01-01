using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.Linear;

/// <summary>
/// Implements One-Class SVM for novelty/outlier detection using the RBF kernel.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> One-Class SVM learns a "boundary" around your normal data points.
/// New points that fall outside this boundary are considered outliers. It's like drawing
/// a flexible shape around your data - anything outside the shape is unusual.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Mapping data to a high-dimensional space using the RBF (Radial Basis Function) kernel
/// 2. Finding a hyperplane that separates most data points from the origin
/// 3. Points far from this hyperplane (on the wrong side) are outliers
/// </para>
/// <para>
/// <b>When to use:</b> One-Class SVM is particularly effective for:
/// - Novelty detection (training only on "normal" data)
/// - When you have a clear notion of what "normal" looks like
/// - Data with complex, non-linear boundaries
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Nu: 0.1 (upper bound on outlier fraction)
/// - Gamma: Auto-detect (1/n_features)
/// - Max iterations: 1000
/// - Tolerance: 1e-3
/// </para>
/// <para>
/// A saved file contains the support vectors, which are training rows, because predictions compare new rows with them.
/// </para>
/// <para>
/// Reference: Schölkopf, B., Platt, J. C., Shawe-Taylor, J., Smola, A. J., and Williamson, R. C. (2001).
/// "Estimating the Support of a High-Dimensional Distribution." Neural Computation.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.SVM)]
[ModelCategory(ModelCategory.Kernel)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Estimating the Support of a High-Dimensional Distribution", "https://doi.org/10.1162/089976601750264965", Year = 2001, Authors = "Bernhard Scholkopf, John C. Platt, John Shawe-Taylor, Alex J. Smola, Robert C. Williamson")]
public partial class OneClassSVM<T> : AnomalyDetectorBase<T>
{
    // Not readonly: a saved detector keeps its settings
    private double _nu;
    private double _gamma;
    private int _maxIterations;
    private double _tolerance;

    [Buffer]
    private Matrix<T>? _supportVectors;
    private Vector<T>? _alphas;
    private T _rho;

    /// <summary>
    /// Gets the nu parameter (upper bound on outlier fraction).
    /// </summary>
    public double Nu => _nu;

    /// <summary>
    /// Gets the gamma parameter for the RBF kernel.
    /// </summary>
    public double Gamma => _gamma;

    // The fitted support vectors, their dual coefficients (summing to 1) and rho, for tests against LIBSVM.
    internal Matrix<T>? SupportVectorsInternal => _supportVectors;

    internal Vector<T>? DualCoefficientsInternal => _alphas;

    internal T RhoInternal => _rho;

    /// <summary>
    /// Gets the number of support vectors after fitting.
    /// </summary>
    public int NumSupportVectors => _supportVectors?.Rows ?? 0;

    /// <summary>
    /// Creates a new One-Class SVM anomaly detector.
    /// </summary>
    /// <param name="nu">
    /// An upper bound on the fraction of training errors and a lower bound on the fraction
    /// of support vectors. Should be in (0, 1]. Default is 0.1.
    /// Roughly corresponds to the expected proportion of outliers.
    /// </param>
    /// <param name="gamma">
    /// Kernel coefficient for RBF. Default is 0 which uses 1/(n_features) auto-detection.
    /// Larger values mean each point has a smaller "influence radius".
    /// </param>
    /// <param name="maxIterations">
    /// Bound on the solver's work: at most <c>maxIterations × n</c> pair updates for n training rows. Default is 1000.
    /// </param>
    /// <param name="tolerance">
    /// Stopping tolerance on the maximal KKT violation of the dual, in LIBSVM's scale (scikit-learn's <c>tol</c>). Default is 1e-3.
    /// </param>
    /// <param name="contamination">
    /// The expected proportion of anomalies in the data. Default is 0.1 (10%).
    /// </param>
    /// <param name="randomSeed">
    /// Random seed for reproducibility. Default is 42.
    /// </param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The most important parameter is nu:
    /// - nu controls how "tight" the boundary is around your data
    /// - Lower nu = tighter boundary, fewer outliers
    /// - Higher nu = looser boundary, more outliers
    ///
    /// Start with nu equal to your expected outlier proportion (e.g., 0.1 for 10%).
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">
    /// Thrown when nu is not in (0, 1] or maxIterations is less than 1.
    /// </exception>
    public OneClassSVM(
        double nu = 0.1,
        double gamma = 0,
        int maxIterations = 1000,
        double tolerance = 1e-3,
        double contamination = 0.1,
        int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (nu <= 0 || nu > 1)
        {
            throw new ArgumentOutOfRangeException(nameof(nu),
                "Nu must be in the range (0, 1]. " +
                "It roughly represents the expected proportion of outliers.");
        }

        if (gamma < 0 || double.IsNaN(gamma) || double.IsInfinity(gamma))
        {
            throw new ArgumentOutOfRangeException(nameof(gamma),
                "Gamma must be a non-negative, finite number. Use 0 for auto-detection.");
        }

        if (maxIterations < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxIterations),
                "Max iterations must be at least 1.");
        }

        if (tolerance <= 0 || double.IsNaN(tolerance) || double.IsInfinity(tolerance))
        {
            throw new ArgumentOutOfRangeException(nameof(tolerance),
                "Tolerance must be a positive, finite value.");
        }

        _nu = nu;
        _gamma = gamma;
        _maxIterations = maxIterations;
        _tolerance = tolerance;
        _rho = NumOps.Zero;
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        int numFeatures = X.Columns;

        // One-class SVM requires at least 2 samples for meaningful optimization
        if (n < 2)
        {
            throw new ArgumentException(
                $"One-class SVM requires at least 2 samples, but got {n}.",
                nameof(X));
        }

        // Auto-detect gamma if not specified
        double effectiveGamma = _gamma > 0 ? _gamma : 1.0 / numFeatures;

        // Solve the one-class dual exactly as LIBSVM (and so scikit-learn's OneClassSVM) does. The solver works
        // in LIBSVM's scale (0 <= alpha_i <= 1, sum(alpha) = nu*n); dividing alpha and rho by nu*n gives the
        // dual of Scholkopf et al. (0 <= alpha_i <= 1/(nu*n), sum(alpha) = 1).
        double[] kernel = ComputeSymmetricRbfKernelArray(X, effectiveGamma);
        var (alphaScaled, rhoScaled) = OneClassSvmDualSolver.Solve(
            kernel, n, _nu, _tolerance, (long)_maxIterations * n);
        double scale = _nu * n;

        // Support vectors are the points with a nonzero multiplier
        var svIndexList = new List<int>();
        var svAlphaList = new List<double>();
        for (int i = 0; i < n; i++)
        {
            if (alphaScaled[i] > 0)
            {
                svIndexList.Add(i);
                svAlphaList.Add(alphaScaled[i] / scale);
            }
        }

        var svIndices = svIndexList.ToArray();
        var svAlphas = svAlphaList.ToArray();
        _supportVectors = AnomalyTensorOps.SelectRows(AnomalyTensorOps.ToTensor(X), svIndices).ToMatrix();
        _alphas = new Tensor<double>(svAlphas, new[] { svIndices.Length }).Cast<T>().ToVector();
        double rhoDouble = rhoScaled / scale;
        _rho = NumOps.FromDouble(rhoDouble);

        // Reuse the already-computed training kernel matrix to compute training scores without
        // recomputing exp(-gamma * ||x_i - x_j||^2) or allocating intermediate tensors.
        var scoreArr = new double[n];
        int svCount = svIndices.Length;
        for (int i = 0; i < n; i++)
        {
            int rowOff = i * n;
            double sum = 0.0;
            for (int s = 0; s < svCount; s++)
            {
                sum += svAlphas[s] * kernel[rowOff + svIndices[s]];
            }
            scoreArr[i] = rhoDouble - sum;
        }
        var trainingScores = typeof(T) == typeof(double)
            ? new Vector<T>(Unsafe.As<double[], T[]>(ref scoreArr))
            : new Tensor<double>(scoreArr, new[] { n }).Cast<T>().ToVector();
        SetThresholdFromContamination(trainingScores);

        _isFitted = true;
    }

    /// <inheritdoc/>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();

        var supportVectors = _supportVectors;
        if (supportVectors == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        double effectiveGamma = _gamma > 0 ? _gamma : 1.0 / supportVectors.Columns;
        return ScoreAnomaliesInternal(X, effectiveGamma);
    }

    private Vector<T> ScoreAnomaliesInternal(Matrix<T> X, double gamma)
    {
        ValidateInput(X);

        var supportVectors = _supportVectors;
        var alphas = _alphas;
        if (supportVectors == null || alphas == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (X.Columns != supportVectors.Columns)
        {
            throw new ArgumentException(
                $"Input has {X.Columns} features, but model was fitted with {supportVectors.Columns} features.",
                nameof(X));
        }

        // Decision function: sign(sum(alpha_i * K(x, x_i)) - rho)
        // We return the signed distance, not just the sign
        // Negate so higher values = more anomalous (consistent with other detectors)
        // Query rows are scored in bounded blocks: only a [block, nSupport] kernel is held at a time
        var engine = Engine;
        var support = AnomalyTensorOps.ToTensor(supportVectors);
        var alphaColumn = engine.Reshape(alphas.AsTensor(), new[] { alphas.Length, 1 });
        T negGamma = NumOps.FromDouble(-gamma);
        var decision = AnomalyTensorOps.MapRowBlocks(AnomalyTensorOps.ToTensor(X), supportVectors.Rows,
            block => engine.Reshape(engine.TensorMatMul(engine.TensorExp(engine.TensorMultiplyScalar(
                AnomalyTensorOps.PairwiseSquaredDistances(block, support), negGamma)), alphaColumn),
                new[] { block.Shape[0] }));
        return engine.TensorNegate(engine.TensorSubtractScalar(decision, _rho)).ToVector();
    }

    // Computes the symmetric n x n RBF kernel matrix directly into a double[] on CPU,
    // exploiting symmetry (K[i,j] == K[j,i]) and unit diagonal (K[i,i] == 1.0).
    private double[] ComputeSymmetricRbfKernelArray(Matrix<T> X, double gamma)
    {
        if (Engine.GetType() == typeof(CpuEngine) && !GraphMode.IsActive && GradientTape<T>.Current is null
            && (typeof(T) == typeof(double) || typeof(T) == typeof(float)))
        {
            int n = X.Rows;
            int d = X.Columns;
            var kernel = new double[n * n];
            double negGamma = -gamma;

            if (typeof(T) == typeof(double))
            {
                ref double px = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(X.AsSpan()));
                int vecWidth = System.Numerics.Vector.IsHardwareAccelerated ? System.Numerics.Vector<double>.Count : 0;
                for (int i = 0; i < n; i++)
                {
                    int rowI = i * n;
                    int xOffI = i * d;
                    kernel[rowI + i] = 1.0;
                    for (int j = 0; j < i; j++)
                    {
                        int xOffJ = j * d;
                        double sumSq = 0.0;
                        int f = 0;
                        if (vecWidth > 0 && d >= vecWidth)
                        {
                            var acc = System.Numerics.Vector<double>.Zero;
                            for (; f <= d - vecWidth; f += vecWidth)
                            {
                                var vi = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref px, xOffI + f)));
                                var vj = Unsafe.ReadUnaligned<System.Numerics.Vector<double>>(
                                    ref Unsafe.As<double, byte>(ref Unsafe.Add(ref px, xOffJ + f)));
                                var diff = vi - vj;
                                acc += diff * diff;
                            }
                            sumSq = System.Numerics.Vector.Dot(acc, System.Numerics.Vector<double>.One);
                        }
                        for (; f < d; f++)
                        {
                            double diff = Unsafe.Add(ref px, xOffI + f) - Unsafe.Add(ref px, xOffJ + f);
                            sumSq += diff * diff;
                        }
                        double kVal = Math.Exp(negGamma * sumSq);
                        kernel[rowI + j] = kVal;
                        kernel[j * n + i] = kVal;
                    }
                }
            }
            else
            {
                ref float px = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(X.AsSpan()));
                for (int i = 0; i < n; i++)
                {
                    int rowI = i * n;
                    int xOffI = i * d;
                    kernel[rowI + i] = 1.0;
                    for (int j = 0; j < i; j++)
                    {
                        int xOffJ = j * d;
                        double sumSq = 0.0;
                        for (int f = 0; f < d; f++)
                        {
                            double diff = Unsafe.Add(ref px, xOffI + f) - Unsafe.Add(ref px, xOffJ + f);
                            sumSq += diff * diff;
                        }
                        double kVal = Math.Exp(negGamma * sumSq);
                        kernel[rowI + j] = kVal;
                        kernel[j * n + i] = kVal;
                    }
                }
            }

            return kernel;
        }

        return ComputeKernelMatrix(X, X, gamma).Contiguous().Cast<double>().ToArray();
    }

    // RBF kernel exp(-gamma * ||x1_i - x2_j||^2) between the rows of X1 and X2.
    private Tensor<T> ComputeKernelMatrix(Matrix<T> X1, Matrix<T> X2, double gamma)
    {
        var engine = Engine;
        var squared = AnomalyTensorOps.PairwiseSquaredDistances(AnomalyTensorOps.ToTensor(X1), AnomalyTensorOps.ToTensor(X2));
        return engine.TensorExp(engine.TensorNegate(engine.TensorMultiplyScalar(squared, NumOps.FromDouble(gamma))));
    }
}
