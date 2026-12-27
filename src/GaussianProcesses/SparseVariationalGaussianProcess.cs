using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// Implements a Sparse Variational Gaussian Process (SVGP) for scalable GP regression.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., double, float).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Standard Gaussian Processes are powerful but slow - they require O(n³)
/// computation time, making them impractical for datasets larger than a few thousand points.
///
/// SVGP solves this problem using two key ideas:
///
/// 1. **Inducing Points**: Instead of using all training points, we use a smaller set of
///    "representative" points (inducing points) that summarize the data. If we have n training
///    points but only m inducing points (where m &lt;&lt; n), computation becomes O(nm²) instead of O(n³).
///
/// 2. **Variational Inference**: We approximate the true posterior distribution with a simpler
///    distribution (variational distribution) that's easier to work with. We optimize this
///    approximation to be as close as possible to the true posterior.
///
/// The result is a GP that can handle millions of data points while still providing
/// uncertainty estimates and probabilistic predictions.
/// </para>
/// <para>
/// When to use SVGP:
/// - Large datasets (thousands to millions of points)
/// - When you need mini-batch training (can't fit all data in memory)
/// - When you want uncertainty estimates but standard GP is too slow
/// - When inducing points can reasonably summarize your data
///
/// Limitations:
/// - The approximation quality depends on the number and placement of inducing points
/// - More hyperparameters to tune compared to standard GP
/// - May require more iterations to converge
/// </para>
/// <para><b>Privacy:</b> a saved file contains the inducing points, which are up to <c>numInducingPoints</c> of the training rows, because
/// predictions compare new rows with them. It leaves out the other rows and the targets, unless a result is saved with
/// <see cref="AiDotNet.Models.Options.ModelSaveOptions.IncludeTrainingData"/>. Without them, a loaded model predicts the
/// same, but <see cref="UpdateKernel"/> and <see cref="ComputeELBO"/> need a new fit.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.GaussianProcess)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Scalable Variational Gaussian Process Classification", "https://doi.org/10.48550/arXiv.1411.2005", Year = 2015, Authors = "James Hensman, Alexander G. de G. Matthews, Zoubin Ghahramani")]
public partial class SparseVariationalGaussianProcess<T> : GaussianProcessBase<T>
{
    /// <summary>
    /// The kernel function that determines similarity between data points.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The kernel function measures how similar two points are.
    /// In SVGP, it's used to compute correlations between:
    /// - Inducing points and training points
    /// - Inducing points with each other
    /// - Test points and inducing points
    /// </para>
    /// </remarks>
    private IKernelFunction<T> _kernel;

    /// <summary>
    /// The matrix of input features from the training data.
    /// </summary>
    [Buffer]
    [TrainingRows]
    private Matrix<T> _X;

    /// <summary>
    /// The vector of target values from the training data.
    /// </summary>
    [Buffer]
    [TrainingRows]
    private Vector<T> _y;

    /// <summary>
    /// The inducing points that summarize the training data.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Inducing points are a smaller set of "summary" points that
    /// represent the key patterns in your training data. Instead of using all n training
    /// points (which is expensive), we use m inducing points where m is much smaller.
    ///
    /// Think of them like cluster centroids or strategic sampling points that capture
    /// the essential structure of your data.
    ///
    /// The locations of inducing points can be:
    /// - Fixed (initialized randomly or via k-means and kept constant)
    /// - Optimized (learned during training to best summarize the data)
    /// </para>
    /// </remarks>
    [Buffer]
    private Matrix<T> _inducingPoints;

    /// <summary>
    /// The variational mean of the approximate posterior at inducing points.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> In variational inference, we approximate the true posterior
    /// (which is complex) with a simpler distribution called the variational distribution.
    ///
    /// The variational mean (m) represents the expected value of the latent function
    /// at each inducing point. These are the "best guesses" for the function values.
    ///
    /// During optimization, we adjust these values to make our approximation better.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Vector<T> _variationalMean;

    /// <summary>
    /// The Cholesky factor of the variational covariance matrix.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The variational covariance captures our uncertainty about
    /// the function values at inducing points. We store the Cholesky factor (L) instead
    /// of the full covariance matrix (S = L * L^T) because:
    ///
    /// 1. It's more numerically stable
    /// 2. It guarantees the covariance stays positive definite (valid)
    /// 3. It's more efficient for certain computations
    ///
    /// A larger covariance means more uncertainty; smaller means more confidence.
    /// </para>
    /// </remarks>
    [AiDotNet.Attributes.FittedParameter]
    private Matrix<T> _variationalCovCholesky;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// The method used for matrix decomposition in linear system solving.
    /// </summary>
    private readonly MatrixDecompositionType _decompositionType;

    /// <summary>
    /// The observation noise variance (likelihood parameter).
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This parameter represents how much random noise you expect
    /// in your observations. If your measurements are precise, use a small value.
    /// If your measurements are noisy, use a larger value.
    ///
    /// The noise variance affects both:
    /// - How closely the model fits the training data (larger noise = looser fit)
    /// - The uncertainty in predictions (larger noise = more uncertainty)
    /// </para>
    /// </remarks>
    private readonly double _noiseVariance;

    /// <summary>
    /// The number of inducing points to use.
    /// </summary>
    private readonly int _numInducingPoints;

    /// <summary>
    /// Learning rate for variational parameter updates.
    /// </summary>
    private readonly double _learningRate;

    /// <summary>
    /// Number of optimization iterations.
    /// </summary>
    private readonly int _maxIterations;

    /// <summary>
    /// Kernel matrix between inducing points (Kuu).
    /// </summary>
    [Buffer]
    private Matrix<T> _Kuu;

    /// <summary>
    /// Cholesky factor of Kuu for efficient computation.
    /// </summary>
    [Buffer]
    private Matrix<T> _LKuu;

    /// <summary>
    /// Initializes a new instance of the SparseVariationalGaussianProcess class.
    /// </summary>
    /// <param name="kernel">The kernel function to use for measuring similarity.</param>
    /// <param name="numInducingPoints">Number of inducing points. Default is 100.</param>
    /// <param name="noiseVariance">Observation noise variance. Default is 1e-4.</param>
    /// <param name="learningRate">Learning rate for optimization. Default is 0.01.</param>
    /// <param name="maxIterations">Maximum optimization iterations. Default is 1000.</param>
    /// <param name="decompositionType">Matrix decomposition method. Default is Cholesky.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This constructor sets up the SVGP model with your chosen settings.
    ///
    /// Key parameters to consider:
    ///
    /// - numInducingPoints: More points = better approximation but slower. Start with 100-500.
    ///   As a rule of thumb, use 5-20% of your dataset size, capped at around 1000.
    ///
    /// - noiseVariance: Reflects how noisy your data is. If your measurements are precise,
    ///   use a small value (1e-6). If noisy, use a larger value (1e-2 or higher).
    ///
    /// - learningRate: How fast to update parameters. Too large = unstable; too small = slow.
    ///   Start with 0.01 and adjust if training is unstable or slow.
    ///
    /// - maxIterations: How many optimization steps. More iterations = better fit but slower.
    ///   Monitor the ELBO to see if more iterations are needed.
    /// </para>
    /// </remarks>
    public SparseVariationalGaussianProcess(
        IKernelFunction<T> kernel,
        int numInducingPoints = 100,
        double noiseVariance = 1e-4,
        double learningRate = 0.01,
        int maxIterations = 1000,
        MatrixDecompositionType decompositionType = MatrixDecompositionType.Cholesky)
    {
        if (numInducingPoints < 1)
            throw new ArgumentException("Number of inducing points must be at least 1.", nameof(numInducingPoints));
        if (noiseVariance < 0)
            throw new ArgumentException("Noise variance must be non-negative.", nameof(noiseVariance));
        if (learningRate <= 0)
            throw new ArgumentException("Learning rate must be positive.", nameof(learningRate));

        _kernel = kernel;
        _numInducingPoints = numInducingPoints;
        _noiseVariance = noiseVariance;
        _learningRate = learningRate;
        _maxIterations = maxIterations;
        _decompositionType = decompositionType;
        _numOps = MathHelper.GetNumericOperations<T>();

        // Initialize empty matrices/vectors
        _X = Matrix<T>.Empty();
        _y = Vector<T>.Empty();
        _inducingPoints = Matrix<T>.Empty();
        _variationalMean = Vector<T>.Empty();
        _variationalCovCholesky = Matrix<T>.Empty();
        _Kuu = Matrix<T>.Empty();
        _LKuu = Matrix<T>.Empty();
    }

    /// <inheritdoc/>
    private protected override void ValidateKernelSelection(int[] active, int width)
    {
        Kernels.KernelColumnSelection.SelectColumns(_kernel, active, width);
    }

    /// <summary>
    /// Trains the SVGP model using variational inference and gradient-based optimization.
    /// </summary>
    /// <param name="X">The input features matrix where each row is a data point.</param>
    /// <param name="y">The target values corresponding to each input point.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method trains the SVGP model on your data using variational inference.
    ///
    /// The training process:
    ///
    /// 1. **Initialize inducing points**: Select m representative points from your data
    ///
    /// 2. **Initialize variational parameters**:
    ///    - Variational mean (m): starts at zero
    ///    - Variational covariance (S): starts as identity matrix
    ///
    /// 3. **Optimize the ELBO** (Evidence Lower Bound):
    ///    - The ELBO is a lower bound on the log marginal likelihood
    ///    - Maximizing ELBO makes our approximation closer to the true posterior
    ///    - We use gradient ascent to iteratively improve the parameters
    ///
    /// The ELBO has two terms:
    /// - Data fit: How well the model explains the observed data
    /// - KL divergence: Penalty for deviating from the prior (prevents overfitting)
    ///
    /// After training, the model can make predictions with uncertainty estimates.
    /// </para>
    /// </remarks>
    protected override void FitCore(Matrix<T> X, Vector<T> y)
    {
        _X = X;
        _y = y;

        // Initialize inducing points from training data
        int numInduce = Math.Min(_numInducingPoints, X.Rows);
        _inducingPoints = SelectInducingPoints(X, numInduce);

        // Compute kernel matrix between inducing points
        _Kuu = CalculateKernelMatrix(_inducingPoints, _inducingPoints);
        // Force symmetry: K = (K + K^T) / 2 to eliminate floating-point asymmetries
        // (standard practice in GP implementations — GPy, GPflow, scikit-learn all do this)
        ForceSymmetric(_Kuu);
        AddJitter(_Kuu);

        // Cholesky decomposition of Kuu for efficient computation
        if (!GaussianProcessEngineOps.TryCholeskyLower(_Kuu, out _LKuu))
        {
            var choleskyKuu = new CholeskyDecomposition<T>(_Kuu);
            _LKuu = choleskyKuu.L;
        }

        // Initialize variational parameters
        _variationalMean = new Vector<T>(numInduce);
        _variationalCovCholesky = CreateIdentityMatrix(numInduce);

        // Optimize variational parameters
        OptimizeVariationalParameters();

        // ...then the inducing point LOCATIONS, alternating with the closed form above.
        OptimizeInducingPoints();
    }
    /// <summary>
    /// Improves the inducing point locations by ascending the ELBO, re-solving the closed-form
    /// variational parameters at each accepted step.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The locations used to be chosen once by <see cref="SelectInducingPoints"/> and never
    /// revisited, which makes the model a sparse GP over a fixed subset rather than SVGP. In
    /// Titsias (2009) the locations are variational parameters, optimized jointly with the mean and
    /// covariance -- that is the approximation's whole point, because it lets a small number of
    /// inducing points sit where the data actually needs them instead of where a subset selection
    /// happened to land.
    /// </para>
    /// <para>
    /// A finite-difference step is used rather than the analytic dELBO/dZ. The analytic form needs
    /// derivatives of the kernel with respect to its INPUTS, which <c>IKernelFunction</c> does not
    /// expose; a numerical step needs only evaluation, so this works for every kernel in the
    /// library rather than the few that could supply a derivative.
    /// </para>
    /// <para>
    /// Every proposal is accepted only if the ELBO improves, so the fit cannot end worse than the
    /// fixed-subset result -- the guarantee matters more than the speed here, because the closed
    /// form for m and S is already exact and this is refining where it is evaluated.
    /// </para>
    /// </remarks>
    private void OptimizeInducingPoints()
    {
        if (_inducingPoints.Rows == 0 || _inducingPoints.Columns == 0) return;
        if (_X.Rows == 0) return;

        // When every training point is already an inducing point (m == n, Z = X), the variational
        // inducing approximation equals the exact GP posterior (Titsias 2009), so subset coordinate
        // search is unnecessary.
        if (_inducingPoints.Rows >= _X.Rows) return;
        // Bounded: the ELBO is re-evaluated per coordinate, so this is the expensive part of the
        // fit. A handful of sweeps captures nearly all of the gain; _maxIterations bounds it for a
        // caller who wants more.
        int sweeps = Math.Max(1, Math.Min(10, _maxIterations / 100));

        // Step size from the spread of the data, so it is scale-free rather than tuned to one
        // dataset's units.
        double step = ComputeInducingStepScale();
        if (step <= 0) return;

        double best = _numOps.ToDouble(ComputeELBOCore(CalculateKernelMatrix(_inducingPoints, _X)));

        for (int sweep = 0; sweep < sweeps; sweep++)
        {
            bool improvedThisSweep = false;

            for (int i = 0; i < _inducingPoints.Rows; i++)
            {
                for (int d = 0; d < _inducingPoints.Columns; d++)
                {
                    T original = _inducingPoints[i, d];

                    foreach (double direction in new[] { step, -step })
                    {
                        _inducingPoints[i, d] =
                            _numOps.Add(original, _numOps.FromDouble(direction));

                        if (!TryRefitAtCurrentInducingPoints(out double candidate))
                        {
                            _inducingPoints[i, d] = original;
                            continue;
                        }

                        if (candidate > best)
                        {
                            best = candidate;
                            original = _inducingPoints[i, d];
                            improvedThisSweep = true;
                            break;
                        }

                        _inducingPoints[i, d] = original;
                    }

                    _inducingPoints[i, d] = original;
                }
            }

            if (!improvedThisSweep)
            {
                // No coordinate helped at this step size; halve it and try once more, then stop.
                step *= 0.5;
                if (step < 1e-6) break;
            }
        }

        // Leave the model consistent with whatever locations were kept.
        TryRefitAtCurrentInducingPoints(out _);
    }

    /// <summary>
    /// Recomputes Kuu, its Cholesky and the closed-form variational parameters for the current
    /// inducing points, reporting the resulting ELBO. Returns false when the kernel matrix is not
    /// usable at these locations.
    /// </summary>
    private bool TryRefitAtCurrentInducingPoints(out double elbo)
    {
        elbo = double.NegativeInfinity;
        try
        {
            _Kuu = CalculateKernelMatrix(_inducingPoints, _inducingPoints);
            ForceSymmetric(_Kuu);
            AddJitter(_Kuu);

            if (!GaussianProcessEngineOps.TryCholeskyLower(_Kuu, out _LKuu))
                return false;

            var Kuf = OptimizeVariationalParameters();

            double value = Convert.ToDouble(_numOps.ToDouble(ComputeELBOCore(Kuf)));
            if (double.IsNaN(value) || double.IsInfinity(value)) return false;

            elbo = value;
            return true;
        }
        catch (Exception)
        {
            // Two inducing points can collide during the search and leave Kuu singular. That is a
            // rejected proposal, not a failure of the fit.
            return false;
        }
    }

    /// <summary>A step size derived from the spread of the training inputs, so it is scale-free.</summary>
    private double ComputeInducingStepScale()
    {
        int dims = _X.Columns;
        if (dims == 0 || _X.Rows == 0) return 0;

        // Sum of the per-column ranges max - min (columns with no spread contribute 0)
        var engine = Engine;
        var inputs = Tensor<T>.FromMatrix(_X);
        var columnMax = engine.ReduceMax(inputs, new[] { 0 }, keepDims: false);
        var columnMin = engine.TensorNegate(engine.ReduceMax(engine.TensorNegate(inputs), new[] { 0 }, keepDims: false));
        var ranges = engine.TensorMax(engine.TensorSubtract(columnMax, columnMin), _numOps.Zero);
        T total = engine.TensorSum(ranges);

        // The search step is a scalar hyperparameter of the coordinate search.
        return (_numOps.ToDouble(total) / dims) * 0.05;
    }

    /// <summary>
    /// Selects inducing points from the training data using random sampling.
    /// </summary>
    /// <param name="X">The input features matrix.</param>
    /// <param name="numPoints">Number of inducing points to select.</param>
    /// <returns>Matrix of inducing points.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method selects which training points will serve as inducing points.
    ///
    /// We use random sampling, which is simple and often works well. More sophisticated
    /// methods include:
    /// - K-means clustering (use cluster centers as inducing points)
    /// - Greedy selection (iteratively add points that maximize information)
    /// - Learning the locations during optimization
    ///
    /// Random sampling is a good starting point. If your model isn't performing well,
    /// try increasing the number of inducing points or using k-means initialization.
    /// </para>
    /// </remarks>
    private Matrix<T> SelectInducingPoints(Matrix<T> X, int numPoints)
    {
        if (numPoints >= X.Rows)
        {
            // Every row is an inducing point: nothing is drawn, so there is no seed to report
            UsedSeed = null;
            return X.Clone();
        }

        var indices = new List<int>();
        var random = StartFitRandom();

        while (indices.Count < numPoints)
        {
            int index = random.Next(0, X.Rows);
            if (!indices.Contains(index))
            {
                indices.Add(index);
            }
        }

        return X.GetRows(indices);
    }

    /// <summary>
    /// Optimizes the variational parameters using gradient ascent on the ELBO.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This method is the core of SVGP training. It adjusts the
    /// variational parameters (mean and covariance) to maximize the ELBO.
    ///
    /// The ELBO (Evidence Lower Bound) is:
    ///   ELBO = E[log p(y|f)] - KL(q(u)||p(u))
    ///
    /// Where:
    /// - E[log p(y|f)]: Expected log-likelihood (how well we fit the data)
    /// - KL(...): KL divergence (penalty for deviating from prior)
    ///
    /// We use gradient ascent:
    /// 1. Compute the gradient of ELBO with respect to variational parameters
    /// 2. Update parameters in the direction of the gradient
    /// 3. Repeat until convergence or max iterations
    ///
    /// The learning rate controls how big each step is. Too large = unstable;
    /// too small = slow convergence.
    /// </para>
    /// </remarks>
    private Matrix<T> OptimizeVariationalParameters()
    {
        // Compute kernel matrix between inducing points and training points
        var Kuf = CalculateKernelMatrix(_inducingPoints, _X);

        double noiseVariance = Math.Max(_noiseVariance, 1e-10);
        T noisePrecision = _numOps.FromDouble(1.0 / noiseVariance);

        // Closed-form optimal Gaussian variational posterior q*(u) = N(u | m*, S*) (Titsias 2009, eq. 10):
        //   A  = σ^{-1} L_uu^{-1} K_uf
        //   B  = I + A A^T = L_B L_B^T
        //   S* = L_uu B^{-1} L_uu^T
        //   m* = σ^{-1} L_uu B^{-1} (A y)  (equals K_uu (K_uu + σ²I)^{-1} y when Z = X)
        UpdateVariationalPosterior(Kuf, noisePrecision);
        return Kuf;
    }

    /// <summary>
    /// Updates the closed-form variational covariance Cholesky factor and variational mean from <paramref name="Kuf"/>.
    /// </summary>
    private void UpdateVariationalPosterior(Matrix<T> Kuf, T noisePrecision)
    {
        int m = _Kuu.Rows;
        var engine = Engine;
        T sqrtPrecision = _numOps.Sqrt(MathHelper.Max(noisePrecision, _numOps.Zero));

        // A = sqrt(precision) * L_uu^{-1} Kuf, one triangular solve for all columns
        var whitened = LinalgDispatch<T>.SolveTriangular(Tensor<T>.FromMatrix(_LKuu), Tensor<T>.FromMatrix(Kuf), upper: false);
        var A = engine.TensorMultiplyScalar(whitened, sqrtPrecision).ToMatrix();

        // Compute B = I + A A^T (m×m, symmetric positive-definite with eigenvalues >= 1)
        var AAT = A.Multiply(A.Transpose());
        var B = GaussianProcessEngineOps.AddToDiagonal(AAT, _numOps.One);
        ForceSymmetric(B);
        AddJitter(B);

        var scaledAy = engine.Multiply(A.Multiply(_y), sqrtPrecision);

        if (_decompositionType == MatrixDecompositionType.Cholesky
            && GaussianProcessEngineOps.TryCholeskyLower(B, out var LB))
        {
            // S = L_uu B^{-1} L_uu^T = W^T W where L_B W = L_uu^T
            var W = LinalgDispatch<T>.SolveTriangular(
                Tensor<T>.FromMatrix(LB),
                Tensor<T>.FromMatrix(_LKuu.Transpose()),
                upper: false).ToMatrix();
            var S = W.Transpose().Multiply(W);
            ForceSymmetric(S);
            AddJitter(S);

            if (!GaussianProcessEngineOps.TryCholeskyLower(S, out _variationalCovCholesky))
            {
                _variationalCovCholesky = engine.TensorMultiplyScalar(engine.TensorEye<T>(m), _numOps.FromDouble(0.01)).ToMatrix();
            }

            // m* = σ^{-1} L_uu B^{-1} (A y)
            var z = GaussianProcessEngineOps.SolveCholesky(LB, scaledAy);
            _variationalMean = _LKuu.Multiply(z);
            return;
        }

        try
        {
            var identity = CreateIdentityMatrix(m);
            var BInv = new Matrix<T>(m, m);
            for (int j = 0; j < m; j++)
            {
                var ej = identity.GetColumn(j);
                var solved = MatrixSolutionHelper.SolveLinearSystem(B, ej, _decompositionType);
                BInv.SetColumn(j, solved);
            }

            var S = _LKuu.Multiply(BInv).Multiply(_LKuu.Transpose());
            ForceSymmetric(S);
            AddJitter(S);
            var choleskyS = new CholeskyDecomposition<T>(S);
            _variationalCovCholesky = choleskyS.L;

            var z = MatrixSolutionHelper.SolveLinearSystem(B, scaledAy, _decompositionType);
            _variationalMean = _LKuu.Multiply(z);
        }
        catch (ArgumentException)
        {
            _variationalCovCholesky = engine.TensorMultiplyScalar(engine.TensorEye<T>(m), _numOps.FromDouble(0.01)).ToMatrix();
            var z = MatrixSolutionHelper.SolveLinearSystem(B, scaledAy, _decompositionType);
            _variationalMean = _LKuu.Multiply(z);
        }
    }

    /// <inheritdoc/>
    protected override (T mean, T variance) PredictCore(Vector<T> x)
    {
        if (_inducingPoints.IsEmpty || _variationalMean.IsEmpty)
        {
            throw new InvalidOperationException("Model must be trained before prediction. Call Fit() first.");
        }

        // Compute kernel vector between test point and inducing points
        var kStar = CalculateKernelVector(_inducingPoints, x);

        // Compute Kuu^(-1) * k*
        var KuuInvKStar = _decompositionType == MatrixDecompositionType.Cholesky
            ? GaussianProcessEngineOps.SolveCholesky(_LKuu, kStar)
            : MatrixSolutionHelper.SolveLinearSystem(_Kuu, kStar, _decompositionType);
        // Predictive mean: k*^T * Kuu^(-1) * m
        var engine = Engine;
        T mean = engine.DotProduct(KuuInvKStar, _variationalMean);

        // Predictive variance: k** - k*^T * Kuu^(-1) * k* + k*^T * Kuu^(-1) * S * Kuu^(-1) * k*
        T kStarStar = OnSelection(_kernel).Calculate(x, x);

        // First term: k** - k*^T * Kuu^(-1) * k*
        T variance = _numOps.Subtract(kStarStar, engine.DotProduct(kStar, KuuInvKStar));

        // Second term: k*^T * Kuu^(-1) * S * Kuu^(-1) * k*
        // S = L * L^T, so this is ||L^T * Kuu^(-1) * k*||²
        var LTKuuInvKStar = _variationalCovCholesky.Transpose().Multiply(KuuInvKStar);
        T additionalVar = engine.DotProduct(LTKuuInvKStar, LTKuuInvKStar);
        variance = _numOps.Add(variance, additionalVar);

        // Add observation noise
        variance = _numOps.Add(variance, _numOps.FromDouble(_noiseVariance));

        return (mean, variance);
    }

    /// <inheritdoc/>
    public override void UpdateKernel(IKernelFunction<T> kernel)
    {
        if (_X.IsEmpty && !_inducingPoints.IsEmpty) throw WithoutTrainingRows(nameof(UpdateKernel));
        ResetSelectedKernels();
        _kernel = kernel;
        if (TrainingDataIsCurrent && !_X.IsEmpty && !_y.IsEmpty)
        {
            FitCore(_X, _y);
        }
    }

    /// <summary>Loaded from a file that leaves the training rows out.</summary>
    private static InvalidOperationException WithoutTrainingRows(string member) => new(
        $"{member} needs the training rows, which saved files leave out. Fit the model again, or save a result with " +
        "ModelSaveOptions.IncludeTrainingData. Predictions work without them.");

    /// <summary>
    /// Computes the Evidence Lower Bound (ELBO) for the current variational approximation.
    /// </summary>
    /// <returns>The ELBO value.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> The ELBO is a score that tells us how good our approximation is.
    ///
    /// ELBO = E[log p(y|f)] - KL(q(u)||p(u))
    ///
    /// Higher ELBO = better approximation. During training, we maximize the ELBO.
    ///
    /// The two terms:
    /// - E[log p(y|f)]: Expected likelihood - how well we fit the data
    /// - KL(...): Regularization - penalty for deviating from prior
    ///
    /// You can use the ELBO for:
    /// - Monitoring training progress
    /// - Model comparison (higher ELBO = better model)
    /// - Hyperparameter selection
    /// </para>
    /// </remarks>
    public T ComputeELBO()
    {
        EnsureFitIsCurrent();
        if (_X.IsEmpty)
            return _inducingPoints.IsEmpty ? _numOps.Zero : throw WithoutTrainingRows(nameof(ComputeELBO));

        return ComputeELBOCore(CalculateKernelMatrix(_inducingPoints, _X));
    }

    private T ComputeELBOCore(Matrix<T> Kuf)
    {
        var engine = Engine;

        // Solve K_uu^{-1} m once and reuse it for predictiveMean = K_uf^T (K_uu^{-1} m) and m^T K_uu^{-1} m
        var KuuInvM = _decompositionType == MatrixDecompositionType.Cholesky
            ? GaussianProcessEngineOps.SolveCholesky(_LKuu, _variationalMean)
            : MatrixSolutionHelper.SolveLinearSystem(_Kuu, _variationalMean, _decompositionType);

        var predictiveMean = engine.MatrixVectorMultiply(engine.MatrixTranspose(Kuf), KuuInvM);

        // Expected log-likelihood (Gaussian)
        double noiseVar = Math.Max(_noiseVariance, 1e-10);
        var residuals = engine.Subtract(_y, predictiveMean);
        T logLik = _numOps.Negate(_numOps.Add(
            _numOps.Divide(_numOps.Multiply(_numOps.FromDouble(0.5), engine.DotProduct(residuals, residuals)), _numOps.FromDouble(noiseVar)),
            _numOps.FromDouble(_y.Length * 0.5 * Math.Log(2 * Math.PI * noiseVar))));

        // The expectation is over f, whose variance under q is k_ii - q_ii + p_i^T S p_i with P = Kuu^{-1} Kuf (the trace
        // terms of the bound for a Gaussian likelihood). Without -var/(2 noise) the value was no lower bound, and the search
        // for inducing points that maximizes it was free to move them where they explain the inputs badly.
        var projection = Tensor<T>.FromMatrix(GaussianProcessEngineOps.SolveCholesky(_LKuu, Kuf));
        var spread = engine.TensorMatMul(engine.TensorTranspose(Tensor<T>.FromMatrix(_variationalCovCholesky)), projection);
        T explained = engine.TensorSum(engine.TensorMultiply(Tensor<T>.FromMatrix(Kuf), projection));
        T prior = engine.TensorSum(Tensor<T>.FromVector(KernelDiagonal(_kernel, _X)));
        T latentVariance = _numOps.Add(_numOps.Subtract(prior, explained), engine.TensorSumOfSquares(spread));
        logLik = _numOps.Subtract(logLik, _numOps.Multiply(latentVariance, _numOps.FromDouble(0.5 / noiseVar)));

        // KL divergence: KL(q(u)||p(u))
        // tr(Kuu^{-1} S) = tr(L_uu^{-T} L_uu^{-1} L_S L_S^T) = || L_uu^{-1} L_S ||_F^2
        T trace;
        if (_decompositionType == MatrixDecompositionType.Cholesky)
        {
            var whitenedCholS = LinalgDispatch<T>.SolveTriangular(
                Tensor<T>.FromMatrix(_LKuu),
                Tensor<T>.FromMatrix(_variationalCovCholesky),
                upper: false);
            trace = engine.TensorSum(engine.TensorMultiply(whitenedCholS, whitenedCholS));
        }
        else
        {
            var S = _variationalCovCholesky.Multiply(_variationalCovCholesky.Transpose());
            var identity = CreateIdentityMatrix(_Kuu.Rows);
            var KuuInv = new Matrix<T>(_Kuu.Rows, _Kuu.Rows);
            for (int i = 0; i < _Kuu.Rows; i++)
            {
                KuuInv.SetColumn(i, MatrixSolutionHelper.SolveLinearSystem(_Kuu, identity.GetColumn(i), _decompositionType));
            }
            trace = engine.TensorSum(engine.TensorMultiply(Tensor<T>.FromMatrix(KuuInv), Tensor<T>.FromMatrix(S)));
        }

        T quadForm = engine.DotProduct(_variationalMean, KuuInvM);
        T logDetKuu = LogDeterminantFromCholesky(_LKuu);
        T logDetS = LogDeterminantFromCholesky(_variationalCovCholesky);

        T kl = _numOps.Multiply(
            _numOps.FromDouble(0.5),
            _numOps.Add(
                _numOps.Subtract(_numOps.Add(trace, quadForm), _numOps.FromDouble(_variationalMean.Length)),
                _numOps.Subtract(logDetKuu, logDetS)));

        return _numOps.Subtract(logLik, kl);
    }

    /// <summary>
    /// log|A| = 2 Σ log|L_ii| for A = L Lᵀ.
    /// </summary>
    private T LogDeterminantFromCholesky(Matrix<T> L)
    {
        var engine = Engine;
        var diagonal = engine.TensorAbs(Tensor<T>.FromVector(GaussianProcessEngineOps.Diagonal(L)));
        return _numOps.Multiply(_numOps.FromDouble(2.0), engine.TensorSum(engine.TensorLog(diagonal)));
    }

    /// <summary>
    /// Calculates the kernel matrix between two sets of data points.
    /// </summary>
    private Matrix<T> CalculateKernelMatrix(Matrix<T> X1, Matrix<T> X2)
    {
        var K = new Matrix<T>(X1.Rows, X2.Rows);
        var selectedKernel = OnSelection(_kernel);
        for (int i = 0; i < X1.Rows; i++)
        {
            for (int j = 0; j < X2.Rows; j++)
            {
                K[i, j] = selectedKernel.Calculate(X1.GetRow(i), X2.GetRow(j));
            }
        }
        return K;
    }

    /// <summary>
    /// Calculates kernel values between a matrix of points and a single vector.
    /// </summary>
    private Vector<T> CalculateKernelVector(Matrix<T> X, Vector<T> x)
    {
        var k = new Vector<T>(X.Rows);
        var selectedKernel = OnSelection(_kernel);
        for (int i = 0; i < X.Rows; i++)
        {
            k[i] = selectedKernel.Calculate(X.GetRow(i), x);
        }
        return k;
    }

    /// <summary>
    /// Creates an identity matrix of the specified size.
    /// </summary>
    private Matrix<T> CreateIdentityMatrix(int size)
    {
        return Engine.TensorEye<T>(size).ToMatrix();
    }

    /// <summary>
    /// Adds jitter to the diagonal for numerical stability.
    /// </summary>
    private void AddJitter(Matrix<T> K)
    {
        GaussianProcessEngineOps.AddToDiagonalInPlace(K, _numOps.FromDouble(1e-6));
    }

    /// <summary>
    /// Forces a matrix to be exactly symmetric: K = (K + K^T) / 2.
    /// Eliminates floating-point asymmetries from kernel computations that would
    /// cause Cholesky decomposition to reject the matrix as non-symmetric.
    /// Standard practice in GP implementations (GPy, GPflow, scikit-learn).
    /// </summary>
    private void ForceSymmetric(Matrix<T> K)
    {
        var engine = Engine;
        var matrix = Tensor<T>.FromMatrix(K);
        engine.TensorMultiplyScalar(engine.TensorAdd(matrix, engine.TensorTranspose(matrix)), _numOps.FromDouble(0.5))
            .AsSpan().CopyTo(K.AsWritableSpan());
    }
}
