using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// Implements a standard Gaussian Process regression model for making probabilistic predictions.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> A Gaussian Process is a flexible machine learning method that can make predictions
/// with uncertainty estimates.
/// 
/// Think of it like drawing a line through data points, but instead of just one line, it gives you
/// a range of possible lines with a confidence level for each. This helps you understand not just
/// what the prediction is, but how certain the model is about that prediction.
/// 
/// Gaussian Processes are particularly useful when:
/// - You have a small to medium amount of data
/// - You need to know how confident the model is in its predictions
/// - Your data might have complex patterns that simpler models can't capture
/// 
/// Unlike many other machine learning methods, Gaussian Processes don't just learn a fixed set of
/// parameters - they use all training data when making predictions, which allows them to capture
/// complex patterns in your data.
/// </para>
/// <para><b>Privacy:</b> a saved file contains all training rows and their targets,
/// because predictions compare new rows with every training row. Do not share the file if the data is private.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.GaussianProcess)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Gaussian Processes for Machine Learning", "https://doi.org/10.7551/mitpress/3206.001.0001", Year = 2006, Authors = "Carl Edward Rasmussen, Christopher K. I. Williams")]
public partial class StandardGaussianProcess<T> : GaussianProcessBase<T>
{
    /// <summary>
    /// The kernel function that determines how similarity between data points is calculated.
    /// </summary>
    private IKernelFunction<T> _kernel;

    /// <summary>
    /// The matrix of input features from the training data.
    /// </summary>
    [Buffer]
    private Matrix<T> _X;

    /// <summary>
    /// The vector of target values from the training data.
    /// </summary>
    [Buffer]
    private Vector<T> _y;

    /// <summary>
    /// The kernel matrix calculated from the training data.
    /// </summary>
    [Buffer]
    private Matrix<T> _K;

    /// <summary>
    /// Operations for performing numeric calculations with the generic type T.
    /// </summary>
    private INumericOperations<T> _numOps;

    /// <summary>
    /// The method used to decompose matrices for solving linear systems.
    /// </summary>
    private readonly MatrixDecompositionType _decompositionType;

    /// <summary>
    /// Observation noise variance σ²_n. Added to the diagonal of the kernel matrix
    /// to model noisy observations: K_noisy = K(X,X) + σ²_n I.
    /// </summary>
    private readonly double _noiseVariance;

    /// <summary>
    /// Cached lower Cholesky factor of _K for O(N^2) predictions instead of O(N^3) per-point re-factorization.
    /// </summary>
    [NonSerialized]
    private Matrix<T>? _cachedCholeskyL;

    /// <summary>
    /// Cached solution alpha = K^{-1} y computed once during FitCore (or lazily after deserialization).
    /// </summary>
    [NonSerialized]
    private Vector<T>? _cachedAlpha;

    /// <summary>
    /// Initializes a new instance of the StandardGaussianProcess class.
    /// </summary>
    /// <param name="kernel">The kernel function to use for measuring similarity between data points.</param>
    /// <param name="noiseVariance">Observation noise variance σ²_n. Default 0.01. Set to 0 for noise-free interpolation.</param>
    /// <param name="decompositionType">The matrix decomposition method to use for calculations.</param>
    public StandardGaussianProcess(IKernelFunction<T> kernel, MatrixDecompositionType decompositionType = MatrixDecompositionType.Cholesky, double noiseVariance = 0.01)
    {
        _kernel = kernel;
        _noiseVariance = noiseVariance;
        _X = Matrix<T>.Empty();
        _y = Vector<T>.Empty();
        _K = Matrix<T>.Empty();
        _numOps = MathHelper.GetNumericOperations<T>();
        _decompositionType = decompositionType;
    }

    /// <inheritdoc/>
    private protected override void ValidateKernelSelection(int[] active, int width)
    {
        Kernels.KernelColumnSelection.SelectColumns(_kernel, active, width);
    }

    /// <summary>
    /// Trains the Gaussian Process model on the provided data.
    /// </summary>
    /// <param name="X">The input features matrix where each row is a data point and each column is a feature.</param>
    /// <param name="y">The target values corresponding to each row in X.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method "teaches" your model using your training data.
    /// 
    /// Unlike many machine learning models that learn specific parameters during training,
    /// Gaussian Processes actually store the entire training dataset. This is because they
    /// use all training points when making predictions.
    /// 
    /// During fitting, the model calculates how similar each training point is to every other
    /// training point (using the kernel function). This information is stored in the kernel
    /// matrix (_K) and will be used later when making predictions.
    /// 
    /// This approach allows Gaussian Processes to capture complex patterns in your data,
    /// but it also means they can become slow with very large datasets.
    /// </para>
    /// </remarks>
    protected override void FitCore(Matrix<T> X, Vector<T> y)
    {
        _X = X;
        _y = y;
        _cachedCholeskyL = null;
        _cachedAlpha = null;
        _K = CalculateKernelMatrix(X, X);

        // Add observation noise variance σ²_n to diagonal: K_noisy = K(X,X) + σ²_n I
        // This is the standard GP noise model. Without noise, the GP exactly interpolates
        // training points (zero variance). With noise, the GP smooths through data and
        // the predictive variance at training points ≈ σ²_n.
        if (_noiseVariance > 0)
        {
            T noiseT = _numOps.FromDouble(_noiseVariance);
            GaussianProcessEngineOps.AddToDiagonalInPlace(_K, noiseT);
        }

        // Add jitter term for numerical stability (much smaller than noise) and reuse the resulting Cholesky factor.
        var jitterL = GaussianProcessEngineOps.AddAdaptiveJitterAndGetCholesky(_K);

        // Precompute Cholesky factor and alpha = K^{-1} y once so PredictCore runs in O(N^2) instead of O(N^3).
        if (_decompositionType == MatrixDecompositionType.Cholesky && jitterL is not null)
        {
            var alphaCandidate = GaussianProcessEngineOps.SolveCholesky(jitterL, _y);
            if (GaussianProcessEngineOps.AllFinite(alphaCandidate))
            {
                _cachedCholeskyL = jitterL;
                _cachedAlpha = alphaCandidate;
                return;
            }
        }

        EnsureCachedFactorAndAlpha();
    }

    private void EnsureCachedFactorAndAlpha()
    {
        if (_cachedAlpha is not null)
            return;

        if (_decompositionType == MatrixDecompositionType.Cholesky
            && GaussianProcessEngineOps.TryCholeskyLower(_K, out var lower))
        {
            var alphaCandidate = GaussianProcessEngineOps.SolveCholesky(lower, _y);
            if (GaussianProcessEngineOps.AllFinite(alphaCandidate))
            {
                _cachedCholeskyL = lower;
                _cachedAlpha = alphaCandidate;
                return;
            }
        }

        _cachedCholeskyL = null;
        _cachedAlpha = SolveWithFallback(_K, _y);
    }

    /// <summary>
    /// Makes a prediction for a new data point, returning both the predicted value and its uncertainty.
    /// </summary>
    /// <param name="x">The input features vector for which to make a prediction.</param>
    /// <returns>A tuple containing the predicted mean value and variance (uncertainty).</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method makes predictions for new data points and tells you how confident it is.
    /// 
    /// The prediction process works by:
    /// 1. Calculating how similar the new point is to each training point
    /// 2. Using these similarities to create a weighted average of the training outputs
    /// 3. Calculating how uncertain the prediction is based on the data
    /// 
    /// The result gives you two important pieces of information:
    /// - mean: The actual prediction (best guess) for your input
    /// - variance: How uncertain the model is about this prediction
    /// 
    /// A low variance means the model is confident in its prediction, while a high variance
    /// means there's more uncertainty - perhaps because the new point is unlike any in the
    /// training data, or because that region of the data was noisy.
    /// 
    /// This uncertainty information is one of the biggest advantages of Gaussian Processes
    /// compared to many other machine learning methods.
    /// </para>
    /// </remarks>
    protected override (T mean, T variance) PredictCore(Vector<T> x)
    {
        EnsureCachedFactorAndAlpha();
        var k = CalculateKernelVector(_X, x);

        var mean = k.DotProduct(_cachedAlpha!);

        // Compute k^T K^{-1} k = ||L^{-1} k||_2^2 using forward substitution only (half the FLOPs, zero allocations)
        T quadForm;
        if (_cachedCholeskyL is not null
            && GaussianProcessEngineOps.TrySolveCholeskyQuadForm(_cachedCholeskyL, k, out var qf))
        {
            quadForm = qf;
        }
        else
        {
            var v = SolveWithFallback(_K, k);
            quadForm = k.DotProduct(v);
        }

        var variance = _numOps.Subtract(OnSelection(_kernel).Calculate(x, x), quadForm);

        // Add observation noise variance to predictive variance
        // The full predictive variance is: σ²(x) = k(x,x) - k'K⁻¹k + σ²_n
        if (_noiseVariance > 0)
            variance = _numOps.Add(variance, _numOps.FromDouble(_noiseVariance));

        return (mean, variance);
    }

    /// <summary>
    /// Solves a linear system using the configured decomposition type, falling back to SVD if the result contains NaN.
    /// </summary>
    private Vector<T> SolveWithFallback(Matrix<T> A, Vector<T> b)
    {
        BuildCancellation.ThrowIfRequested();
        var result = MatrixSolutionHelper.SolveLinearSystem(A, b, _decompositionType);

        // Check if the result contains NaN (indicates ill-conditioned matrix for the chosen solver)
        bool hasNaN = !GaussianProcessEngineOps.AllFinite(result);

        if (hasNaN && _decompositionType != MatrixDecompositionType.Svd)
        {
            BuildCancellation.ThrowIfRequested();
            // SVD is the most numerically stable solver
            result = MatrixSolutionHelper.SolveLinearSystem(A, b, MatrixDecompositionType.Svd);
        }

        return result;
    }

    /// <summary>
    /// Updates the kernel function used by the model and recalculates the kernel matrix if training data exists.
    /// </summary>
    /// <param name="kernel">The new kernel function to use.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method lets you change how the model measures similarity between data points.
    /// 
    /// The kernel function is like the "lens" through which your model views the data. Different
    /// kernels can help the model see different types of patterns:
    /// 
    /// - An RBF kernel sees smooth, continuous patterns
    /// - A linear kernel sees straight-line relationships
    /// - A periodic kernel sees repeating patterns
    /// 
    /// By changing the kernel, you can help your model better capture the specific patterns in your data.
    /// 
    /// If you've already trained the model (using Fit), this method will automatically recalculate
    /// everything needed with the new kernel so your model stays up-to-date.
    /// </para>
    /// </remarks>
    public override void UpdateKernel(IKernelFunction<T> kernel)
    {
        ResetSelectedKernels();
        _kernel = kernel;
        // Fresh models hold empty training buffers; only refit an existing set of observations.
        if (TrainingDataIsCurrent && _X != null && _y != null && _X.Rows > 0)
        {
            FitCore(_X, _y);
        }
    }

    /// <summary>
    /// Calculates the kernel matrix between two sets of data points.
    /// </summary>
    /// <param name="X1">The first set of data points.</param>
    /// <param name="X2">The second set of data points.</param>
    /// <returns>A matrix where each element [i,j] represents the kernel value between the i-th point in X1 and the j-th point in X2.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method creates a "similarity table" between data points.
    /// 
    /// The kernel matrix is a table where each cell shows how similar two data points are to each other,
    /// according to the kernel function. For example, with an RBF kernel:
    /// - Points that are close together will have values close to 1
    /// - Points that are far apart will have values close to 0
    /// 
    /// This similarity information is crucial for the Gaussian Process to understand patterns in your data
    /// and make predictions based on those patterns.
    /// 
    /// This method computes this similarity for every possible pair of points between the two sets X1 and X2,
    /// resulting in a matrix of size (X1.Rows × X2.Rows).
    /// </para>
    /// </remarks>
    private Matrix<T> CalculateKernelMatrix(Matrix<T> X1, Matrix<T> X2)
        => GaussianProcessEngineOps.CalculateKernelMatrix(OnSelection(_kernel), X1, X2, symmetric: ReferenceEquals(X1, X2));

    /// <summary>
    /// Calculates the kernel values between a set of data points and a single point.
    /// </summary>
    /// <param name="X">A matrix where each row is a data point.</param>
    /// <param name="x">A single data point as a vector.</param>
    /// <returns>A vector where each element is the kernel value between the corresponding row in X and the point x.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method calculates how similar a new data point is to each of our training data points.
    /// 
    /// When making a prediction for a new point, we need to know how it relates to our training data.
    /// This method creates a vector of similarity scores between the new point and each training point.
    /// 
    /// These similarity scores are then used to weight the influence of each training point on the final prediction.
    /// Points that are more similar to our new point will have a stronger influence on the prediction.
    /// 
    /// This is a key part of how Gaussian Processes make predictions - by understanding the relationships
    /// between data points through these similarity measures.
    /// </para>
    /// </remarks>
    /// <summary>
    /// Adds adaptive jitter to the diagonal of a kernel matrix for numerical stability.
    /// Tries Cholesky decomposition with increasing jitter until it succeeds with
    /// a well-conditioned factor (checking L diagonal ratio, not just decomposition success).
    /// </summary>
    private void AddJitter(Matrix<T> K) => GaussianProcessEngineOps.AddAdaptiveJitter(K);

    private Vector<T> CalculateKernelVector(Matrix<T> X, Vector<T> x)
        => GaussianProcessEngineOps.CalculateKernelVector(OnSelection(_kernel), X, x);
}
