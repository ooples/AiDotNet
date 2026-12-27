using AiDotNet.Attributes;
using AiDotNet.Enums;

namespace AiDotNet.GaussianProcesses;

/// <summary>
/// Gaussian Process with Markov Chain Monte Carlo inference for full Bayesian treatment.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> Standard GP makes point estimates of hyperparameters (kernel lengthscale,
/// output variance, noise variance). MCMC provides a fully Bayesian treatment by sampling from
/// the posterior distribution of hyperparameters, giving better uncertainty quantification.
///
/// Instead of finding a single "best" lengthscale, MCMC explores many plausible lengthscales
/// and averages predictions across all of them. This is more robust when:
/// - You have limited data
/// - The hyperparameters are uncertain
/// - You need accurate uncertainty estimates
///
/// The implementation uses Slice Sampling, which automatically adapts to the target distribution
/// without requiring careful tuning of step sizes.
/// </para>
/// <para>
/// The sampled lengthscale multiplies the one the kernel was built with: a sample <c>l</c> uses <c>k(x / l, x' / l)</c>, so 1
/// is the kernel as given.
/// </para>
/// <para><b>Privacy:</b> a saved file contains all training rows and their targets,
/// because predictions compare new rows with every training row. Do not share the file if the data is private.</para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Bayesian)]
[ModelCategory(ModelCategory.GaussianProcess)]
[ModelTask(ModelTask.Regression)]
[ModelComplexity(ModelComplexity.High)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Monte Carlo Implementation of Gaussian Process Models for Bayesian Regression and Classification", "https://arxiv.org/abs/physics/9701026", Year = 1997, Authors = "Radford M. Neal")]
public partial class GPWithMCMC<T> : GaussianProcessBase<T>
{
    /// <summary>
    /// The base kernel function.
    /// </summary>
    private readonly IKernelFunction<T> _kernel;

    /// <summary>
    /// Training input data.
    /// </summary>
    [Buffer]
    private Matrix<T>? _X;
    private Matrix<T> FittedX => _X ?? throw new InvalidOperationException("GP not fitted. Call Fit() first.");

    /// <summary>
    /// Training output data, standardized as <c>(y - mean(y)) / std(y)</c>. Both the
    /// mean (for centering) and the standard deviation (for unit-variance scaling) are
    /// removed so the zero-mean unit-variance GP prior is well-calibrated regardless of
    /// the original target scale; <see cref="Predict"/> reverses both transforms before
    /// returning predictions.
    /// </summary>
    [Buffer]
    private Vector<T>? _y;
    private Vector<T> FittedY => _y ?? throw new InvalidOperationException("GP not fitted. Call Fit() first.");

    /// <summary>
    /// Mean of the original training targets, used to de-center predictions.
    /// Standard GP practice: centering targets makes the zero-mean prior assumption
    /// valid regardless of target scale, ensuring scaling/translation equivariance.
    /// </summary>
    private double _yMean;

    /// <summary>
    /// Standard deviation of the original training targets for output variance scaling.
    /// </summary>
    private double _yStd = 1.0;

    /// <summary>
    /// MCMC samples of hyperparameters [lengthscale, outputVariance, noiseVariance].
    /// </summary>
    private List<double[]>? _samples;

    /// <summary>
    /// Precomputed Cholesky factors for each sample (for efficiency).
    /// </summary>
    [Buffer]
    private List<Matrix<T>>? _choleskyFactors;

    /// <summary>
    /// Precomputed alpha vectors for each sample.
    /// </summary>
    [Buffer]
    private List<Vector<T>>? _alphaVectors;

    /// <summary>
    /// Number of MCMC samples to use.
    /// </summary>
    private readonly int _numSamples;

    /// <summary>
    /// Number of burn-in samples to discard.
    /// </summary>
    private readonly int _burnIn;

    /// <summary>
    /// Thinning factor (keep every nth sample).
    /// </summary>
    private readonly int _thinning;

    /// <summary>
    /// The kernel between the training points at the lengthscale last evaluated, and the standardized targets, both in
    /// double for the ~10^6 evaluations of <see cref="ComputeLogPosterior"/>. The kernel is computed again only when the
    /// lengthscale moves, because the two variances only scale it and add to its diagonal. Set anew by every fit.
    /// </summary>
    private double[,]? _baseKernelDouble;
    private double[]? _centeredYDouble;

    /// <summary>
    /// Reusable per-instance work buffers for the <see cref="ComputeLogPosterior"/> Cholesky + solves,
    /// sized once in <see cref="Fit"/>. Since that method is evaluated ~10^6 times by slice sampling,
    /// reusing these avoids allocating a fresh Cholesky factor + two solve vectors on every call (they
    /// are fully overwritten each evaluation; MCMC runs single-threaded per instance inside Fit).
    /// </summary>
    private double[,]? _choleskyWork;
    private double[]? _alphaWork;
    private double[]? _betaWork;

    /// <summary>
    /// Prior mean for log-lengthscale.
    /// </summary>
    private readonly double _logLengthscalePriorMean;

    /// <summary>
    /// Prior std for log-lengthscale.
    /// </summary>
    private readonly double _logLengthscalePriorStd;

    /// <summary>
    /// Prior mean for log-variance.
    /// </summary>
    private readonly double _logVariancePriorMean;

    /// <summary>
    /// Prior std for log-variance.
    /// </summary>
    private readonly double _logVariancePriorStd;

    /// <summary>
    /// Random generator for MCMC.
    /// </summary>
    private Random _random;

    /// <summary>
    /// The seed given to the constructor, or null.
    /// </summary>
    private readonly int? _seed;

    /// <summary>
    /// The lengthscale <see cref="_baseKernelDouble"/> was computed for.
    /// </summary>
    [Scratch]
    private double _baseKernelLengthscale = double.NaN;

    /// <summary>
    /// For a Gaussian kernel, the exponents of the training pairs at lengthscale 1. Another lengthscale divides them by its
    /// square, without a kernel call.
    /// </summary>
    [Scratch]
    private double[,]? _gaussianExponents;

    /// <summary>
    /// Whether the model has been trained.
    /// </summary>
    private bool _isTrained;

    /// <summary>
    /// Operations for performing numeric calculations with type T.
    /// </summary>
    private readonly INumericOperations<T> _numOps;

    /// <summary>
    /// Initializes a GP with MCMC inference.
    /// </summary>
    /// <param name="kernel">The base kernel function.</param>
    /// <param name="numSamples">Number of MCMC samples to collect (default 500).</param>
    /// <param name="burnIn">Number of burn-in samples to discard (default 200).</param>
    /// <param name="thinning">Thinning factor - keep every nth sample (default 2).</param>
    /// <param name="logLengthscalePriorMean">Prior mean for log-lengthscale (default 0).</param>
    /// <param name="logLengthscalePriorStd">Prior std for log-lengthscale (default 1).</param>
    /// <param name="logVariancePriorMean">Prior mean for log-variance (default 0).</param>
    /// <param name="logVariancePriorStd">Prior std for log-variance (default 1).</param>
    /// <param name="seed">Random seed for reproducibility.</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Creates a GP that will use MCMC to sample hyperparameters.
    ///
    /// Parameter guidance:
    /// - numSamples: More samples = better uncertainty, but slower. 500-1000 is typical.
    /// - burnIn: Samples to discard before chain "converges". 100-500 typical.
    /// - thinning: Reduces correlation between samples. 2-5 typical.
    ///
    /// The priors are on the LOG of the parameters:
    /// - log-lengthscale prior: N(0, 1) means lengthscale ~ LogNormal, with mode around 1
    /// - log-variance prior: N(0, 1) means variance ~ LogNormal, with mode around 1
    ///
    /// Adjust priors if you have domain knowledge about typical scales.
    /// </para>
    /// </remarks>
    public GPWithMCMC(
        IKernelFunction<T> kernel,
        int numSamples = 500,
        int burnIn = 200,
        int thinning = 2,
        double logLengthscalePriorMean = 0.0,
        double logLengthscalePriorStd = 1.0,
        double logVariancePriorMean = 0.0,
        double logVariancePriorStd = 1.0,
        int? seed = null)
    {
        Guard.NotNull(kernel);
        _kernel = kernel;
        _numSamples = numSamples;
        _burnIn = burnIn;
        _thinning = thinning;
        _logLengthscalePriorMean = logLengthscalePriorMean;
        _logLengthscalePriorStd = logLengthscalePriorStd;
        _logVariancePriorMean = logVariancePriorMean;
        _logVariancePriorStd = logVariancePriorStd;

        _seed = seed;
        _random = FitSeed.Start(seed, out _);

        _numOps = MathHelper.GetNumericOperations<T>();
        _isTrained = false;
    }

    /// <summary>
    /// Gets the kernel function.
    /// </summary>
    public IKernelFunction<T> Kernel => _kernel;

    /// <summary>
    /// Gets whether the GP is trained.
    /// </summary>
    public bool IsTrained => _isTrained && TrainingDataIsCurrent;

    /// <summary>
    /// Gets the number of stored MCMC samples.
    /// </summary>
    public int NumStoredSamples => TrainingDataIsCurrent ? _samples?.Count ?? 0 : 0;

    /// <summary>
    /// Gets the MCMC samples [lengthscale, outputVariance, noiseVariance].
    /// </summary>
    /// <returns>Copy of the samples array.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns the MCMC samples for analysis.
    /// Each sample is [lengthscale, outputVariance, noiseVariance].
    ///
    /// You can use these to:
    /// - Check convergence (samples should be stable, not trending)
    /// - Compute posterior statistics (mean, std of each hyperparameter)
    /// - Diagnose mixing (autocorrelation should be low)
    /// </para>
    /// </remarks>
    public List<double[]> GetSamples()
    {
        EnsureFitIsCurrent();
        if (_samples is null)
            throw new InvalidOperationException("Model not trained.");

        // Rescale variance components from standardized-target units back to the
        // original target scale. _samples holds [lengthscale, outputVariance, noiseVariance]
        // where the variance entries were sampled against y / _yStd, so on the original
        // scale they each get multiplied by _yStd^2. Lengthscale stays unchanged because
        // it scales with the input X, not the target y. Without this rescale, callers of
        // GetSamples() would see variances under-reported by a factor of _yStd^2 — exactly
        // the discrepancy flagged in PR review.
        double scale = _yStd * _yStd;
        return _samples
            .Select(s => new[] { s[0], s[1] * scale, s[2] * scale })
            .ToList();
    }

    /// <inheritdoc/>
    private protected override void ValidateKernelSelection(int[] active, int width)
    {
        Kernels.KernelColumnSelection.SelectColumns(_kernel, active, width);
    }

    /// <summary>
    /// Fits the GP to training data using MCMC sampling.
    /// </summary>
    /// <param name="X">Training inputs (n × d).</param>
    /// <param name="y">Training outputs (n).</param>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> This runs the MCMC sampler to explore hyperparameter space.
    ///
    /// The algorithm:
    /// 1. Initialize hyperparameters
    /// 2. For each MCMC iteration:
    ///    a. Propose new hyperparameters (via slice sampling)
    ///    b. Compute log-posterior (likelihood + prior)
    ///    c. Accept/reject based on Metropolis criterion
    /// 3. Discard burn-in, thin remaining samples
    /// 4. Precompute Cholesky factors for each kept sample
    ///
    /// Slice sampling automatically adapts step sizes, making it robust.
    /// </para>
    /// </remarks>
    protected override void FitCore(Matrix<T> X, Vector<T> y)
    {
        Guard.NotNull(X);
        _X = X;
        Guard.NotNull(y);

        int n = X.Rows;
        if (n == 0)
            throw new ArgumentException("Cannot fit a Gaussian Process on an empty training set (X.Rows == 0).", nameof(X));
        if (y.Length != n)
            throw new ArgumentException("X and y must have same number of samples.");

        // Center targets: standard GP practice to make zero-mean prior valid.
        // This ensures scaling/translation equivariance regardless of MCMC convergence.
        _yMean = 0;
        for (int i = 0; i < n; i++)
            _yMean += _numOps.ToDouble(y[i]);
        _yMean /= n;

        double sumSqDev = 0;
        for (int i = 0; i < n; i++)
        {
            double d = _numOps.ToDouble(y[i]) - _yMean;
            sumSqDev += d * d;
        }
        _yStd = Math.Max(Math.Sqrt(sumSqDev / Math.Max(n - 1, 1)), 1e-10);

        // Store centered targets
        var centeredY = new Vector<T>(n);
        for (int i = 0; i < n; i++)
            centeredY[i] = _numOps.FromDouble((_numOps.ToDouble(y[i]) - _yMean) / _yStd);
        _y = centeredY;

        // The centered targets in double for the MCMC hot loop
        _centeredYDouble = new double[n];
        for (int i = 0; i < n; i++)
            _centeredYDouble[i] = _numOps.ToDouble(_y[i]);

        // k(x / l, x' / l) does not depend on the sampled variances, so it is computed again only when the lengthscale moves.
        _baseKernelDouble = new double[n, n];
        _baseKernelLengthscale = double.NaN;
        _gaussianExponents = GaussianExponents(X);
        _random = StartFitRandom(_seed);

        // Size the ComputeLogPosterior work buffers once so the ~10^6 slice-sampling evaluations reuse
        // them instead of allocating a Cholesky factor + two solve vectors on every call.
        _choleskyWork = new double[n, n];
        _alphaWork = new double[n];
        _betaWork = new double[n];

        // Initialize hyperparameters in log-space
        double[] logParams = new double[3];
        logParams[0] = _logLengthscalePriorMean; // log-lengthscale
        logParams[1] = _logVariancePriorMean;    // log-outputVariance
        logParams[2] = Math.Log(0.01);           // log-noiseVariance (start small)

        // Run MCMC
        var allSamples = new List<double[]>();
        int totalIterations = _burnIn + _numSamples * _thinning;

        double currentLogPost = ComputeLogPosterior(logParams);

        for (int iter = 0; iter < totalIterations; iter++)
        {
            // Slice sample each parameter
            for (int p = 0; p < 3; p++)
            {
                (logParams[p], currentLogPost) = SliceSample(
                    logParams, p, currentLogPost);
            }

            // After burn-in, collect samples with thinning
            if (iter >= _burnIn && (iter - _burnIn) % _thinning == 0)
            {
                // Convert from log-space to actual values
                allSamples.Add(new double[]
                {
                    Math.Exp(logParams[0]),  // lengthscale
                    Math.Exp(logParams[1]),  // outputVariance
                    Math.Exp(logParams[2])   // noiseVariance
                });
            }
        }

        _samples = allSamples;

        // Precompute Cholesky factors and alpha vectors for efficiency
        PrecomputeForSamples();

        _isTrained = true;
    }

    /// <summary>
    /// Predicts at a single test point with full posterior averaging.
    /// </summary>
    /// <param name="x">Test input vector.</param>
    /// <returns>Tuple of (mean, variance) averaging over all MCMC samples.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Makes a prediction by averaging over all sampled hyperparameters.
    ///
    /// For each MCMC sample:
    /// 1. Compute GP prediction with those hyperparameters
    /// 2. Get mean and variance
    ///
    /// Final prediction:
    /// - Mean = average of means across samples
    /// - Variance = average of variances + variance of means (law of total variance)
    ///
    /// This properly accounts for uncertainty in both the function AND hyperparameters.
    /// </para>
    /// </remarks>
    protected override (T mean, T variance) PredictCore(Vector<T> x)
    {
        if (!_isTrained || _X is null || _y is null || _samples is null ||
            _choleskyFactors is null || _alphaVectors is null)
            throw new InvalidOperationException("Model must be trained first.");

        int numSamples = _samples.Count;
        double[] means = new double[numSamples];
        double[] variances = new double[numSamples];

        for (int s = 0; s < numSamples; s++)
        {
            var sample = _samples[s];
            double lengthscale = sample[0];
            double outputVar = sample[1];
            double noiseVar = sample[2];

            // Compute k(x, X) with this sample's parameters
            var kstar = ComputeCrossCovariance(x, lengthscale, outputVar);

            // Mean: k* · alpha
            double mean = 0;
            for (int i = 0; i < _X.Rows; i++)
            {
                mean += _numOps.ToDouble(kstar[i]) * _numOps.ToDouble(_alphaVectors[s][i]);
            }
            means[s] = mean;

            // Variance: k(x,x) - k*' · L^{-1} · L^{-T} · k*
            double kxx = PriorVariance(x, lengthscale, outputVar) + noiseVar;

            // Solve L · v = k*
            var v = SolveLowerTriangular(_choleskyFactors[s], kstar);
            double dotV = 0;
            for (int i = 0; i < v.Length; i++)
            {
                double vi = _numOps.ToDouble(v[i]);
                dotV += vi * vi;
            }
            variances[s] = Math.Max(kxx - dotV, 1e-10);
        }

        // Law of total variance: E[Var] + Var[E]
        double meanOfMeans = means.Average();
        double meanOfVariances = variances.Average();
        double varianceOfMeans = means.Select(m => (m - meanOfMeans) * (m - meanOfMeans)).Average();

        double totalVariance = meanOfVariances + varianceOfMeans;

        // De-center: transform from standardized space back to original scale
        double deCenteredMean = meanOfMeans * _yStd + _yMean;
        double deCenteredVariance = totalVariance * _yStd * _yStd;

        return (
            _numOps.FromDouble(deCenteredMean),
            _numOps.FromDouble(deCenteredVariance)
        );
    }

    /// <summary>
    /// Predicts at multiple test points.
    /// </summary>
    /// <param name="Xtest">Test inputs (m × d).</param>
    /// <returns>Tuple of (means, variances) vectors.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Batch prediction for efficiency.
    /// Applies Predict() to each row of Xtest.
    /// </para>
    /// </remarks>
    public (Vector<T> Means, Vector<T> Variances) PredictBatch(Matrix<T> Xtest)
    {
        if (!_isTrained)
            throw new InvalidOperationException("Model must be trained first.");

        int m = Xtest.Rows;
        var means = new Vector<T>(m);
        var variances = new Vector<T>(m);

        for (int i = 0; i < m; i++)
        {
            var xi = GetRow(Xtest, i);
            var (mean, variance) = Predict(xi);
            means[i] = mean;
            variances[i] = variance;
        }

        return (means, variances);
    }

    /// <summary>
    /// Updates the kernel (not supported for MCMC GP).
    /// </summary>
    /// <param name="newKernel">New kernel function.</param>
    /// <exception cref="NotSupportedException">Always thrown as kernel is fixed after initialization.</exception>
    public override void UpdateKernel(IKernelFunction<T> newKernel)
    {
        throw new NotSupportedException(
            "GPWithMCMC does not support kernel updates after initialization. " +
            "Create a new instance with the desired kernel.");
    }

    /// <summary>
    /// Computes posterior statistics for hyperparameters.
    /// </summary>
    /// <returns>Dictionary with mean and std for each hyperparameter.</returns>
    /// <remarks>
    /// <para>
    /// <b>For Beginners:</b> Returns summary statistics of the posterior.
    ///
    /// Useful for:
    /// - Reporting uncertainty in hyperparameters
    /// - Comparing with point estimates (should be similar if data is informative)
    /// - Checking if priors are dominating (means close to prior means = limited data)
    /// </para>
    /// </remarks>
    public Dictionary<string, (double Mean, double Std)> GetPosteriorStatistics()
    {
        EnsureFitIsCurrent();
        if (_samples is null || _samples.Count == 0)
            throw new InvalidOperationException("Model not trained.");

        // Rescale variance components back to the original target scale (see GetSamples()
        // for the full explanation — _samples are stored in standardized units).
        double scale = _yStd * _yStd;
        var lengthscales = _samples.Select(s => s[0]).ToArray();
        var outputVars = _samples.Select(s => s[1] * scale).ToArray();
        var noiseVars = _samples.Select(s => s[2] * scale).ToArray();

        return new Dictionary<string, (double, double)>
        {
            ["lengthscale"] = (lengthscales.Average(), StdDev(lengthscales)),
            ["outputVariance"] = (outputVars.Average(), StdDev(outputVars)),
            ["noiseVariance"] = (noiseVars.Average(), StdDev(noiseVars))
        };
    }

    #region Private Methods

    /// <summary>
    /// Computes log posterior = log likelihood + log prior.
    /// </summary>
    private double ComputeLogPosterior(double[] logParams)
    {
        double[] beta = _betaWork ?? [];
        double[,] L = _choleskyWork ?? new double[0, 0];
        if (_centeredYDouble is null || !Factor(Math.Exp(logParams[0]), Math.Exp(logParams[1]), Math.Exp(logParams[2])))
            return double.NegativeInfinity;

        int n = _centeredYDouble.Length;

        // Log likelihood: -0.5 · (y' · K^-1 · y + log|K| + n·log(2π))
        double yKinvY = 0;
        for (int i = 0; i < n; i++)
            yKinvY += _centeredYDouble[i] * beta[i];

        double logDetK = 0;
        for (int i = 0; i < n; i++)
            logDetK += Math.Log(L[i, i]);
        logDetK *= 2; // log|K| = 2·sum(log(diag(L)))

        double logLik = -0.5 * (yKinvY + logDetK + n * Math.Log(2 * Math.PI));

        // Log prior (normal priors on log-parameters)
        double logPrior = 0;
        logPrior += LogNormalPdf(logParams[0], _logLengthscalePriorMean, _logLengthscalePriorStd);
        logPrior += LogNormalPdf(logParams[1], _logVariancePriorMean, _logVariancePriorStd);
        logPrior += LogNormalPdf(logParams[2], _logVariancePriorMean, _logVariancePriorStd);

        return logLik + logPrior;
    }

    /// <summary>
    /// Factors the covariance of the training points for one set of hyperparameters into <see cref="_choleskyWork"/> and
    /// solves it for the targets into <see cref="_betaWork"/>. False when it is not positive definite.
    /// </summary>
    private bool Factor(double lengthscale, double outputVar, double noiseVar)
    {
        if (_baseKernelDouble is null || _centeredYDouble is null
            || _choleskyWork is null || _alphaWork is null || _betaWork is null)
            return false;

        if (lengthscale != _baseKernelLengthscale) FillBaseKernel(_baseKernelDouble, lengthscale);
        int n = _centeredYDouble.Length;

        // Reuse the per-instance work buffers (sized in Fit). L's upper triangle is never read and
        // alpha/beta are fully overwritten below, so reusing them is bit-identical to fresh allocations.
        double[,] L = _choleskyWork;
        double[] alpha = _alphaWork;
        double[] beta = _betaWork;

        // Cholesky of K = base·outputVar + noiseVar·I, computed directly in double.
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j <= i; j++)
            {
                double aij = _baseKernelDouble[i, j] * outputVar;
                if (i == j) aij += noiseVar;

                double sum = 0;
                for (int k = 0; k < j; k++)
                    sum += L[i, k] * L[j, k];

                if (i == j)
                {
                    double diag = aij - sum;
                    if (diag <= 0)
                        return false; // not positive definite → invalid parameters
                    L[i, j] = Math.Sqrt(diag);
                }
                else
                {
                    L[i, j] = (aij - sum) / L[j, j];
                }
            }
        }

        // Solve L·alpha = y (forward) then Lᵀ·beta = alpha (backward).
        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < i; j++)
                sum += L[i, j] * alpha[j];
            alpha[i] = (_centeredYDouble[i] - sum) / L[i, i];
        }

        for (int i = n - 1; i >= 0; i--)
        {
            double sum = 0;
            for (int j = i + 1; j < n; j++)
                sum += L[j, i] * beta[j];
            beta[i] = (alpha[i] - sum) / L[i, i];
        }

        return true;
    }

    /// <summary>
    /// Computes the kernel between the training points at one lengthscale into <paramref name="values"/>.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("A kernel takes two points and returns one number, so every entry is a call of its own.")]
    private void FillBaseKernel(double[,] values, double lengthscale)
    {
        int n = values.GetLength(0);
        if (_gaussianExponents is { } exponents)
        {
            double squared = lengthscale * lengthscale;
            for (int i = 0; i < n; i++)
            {
                for (int j = 0; j <= i; j++)
                {
                    // Equal points keep the value 1 at every lengthscale
                    double value = exponents[i, j] == 0 ? 1.0 : Math.Exp(-exponents[i, j] / squared);
                    values[i, j] = value;
                    values[j, i] = value;
                }
            }
        }
        else
        {
            var scaled = AtLengthscale(FittedX, lengthscale);
            var rows = new Vector<T>[n];
            for (int i = 0; i < n; i++) rows[i] = scaled.GetRow(i);

            var selectedKernel = OnSelection(_kernel);
            for (int i = 0; i < n; i++)
            {
                for (int j = i; j < n; j++)
                {
                    double value = _numOps.ToDouble(selectedKernel.Calculate(rows[i], rows[j]));
                    values[i, j] = value;
                    values[j, i] = value;
                }
            }
        }

        _baseKernelLengthscale = lengthscale;
    }

    /// <summary>
    /// The exponents <c>|x - x'|^2 / (2 sigma^2)</c> of the training pairs when the kernel is a Gaussian one, else null.
    /// </summary>
    [AiDotNet.Attributes.ScalarKernel("Pairwise distances in double for the sampler, computed once per fit.")]
    private double[,]? GaussianExponents(Matrix<T> X)
    {
        if (OnSelection(_kernel) is not Kernels.GaussianKernel<T> gaussian || gaussian.GetType() != typeof(Kernels.GaussianKernel<T>))
            return null;

        int n = X.Rows;
        var rows = new double[n][];
        for (int i = 0; i < n; i++)
        {
            rows[i] = new double[X.Columns];
            for (int c = 0; c < X.Columns; c++) rows[i][c] = _numOps.ToDouble(X[i, c]);
        }

        double scale = 2 * gaussian.Sigma * gaussian.Sigma;
        var exponents = new double[n, n];
        for (int i = 0; i < n; i++)
        {
            for (int j = 0; j < i; j++)
            {
                double squared = 0;
                for (int c = 0; c < X.Columns; c++)
                {
                    double difference = rows[i][c] - rows[j][c];
                    squared += difference * difference;
                }

                exponents[i, j] = squared / scale;
            }
        }

        return exponents;
    }

    /// <summary>
    /// The points divided by a lengthscale: a kernel of them is the kernel with its own lengthscale multiplied by it.
    /// </summary>
    private Matrix<T> AtLengthscale(Matrix<T> points, double lengthscale)
        => lengthscale == 1.0
            ? points
            : Engine.TensorMultiplyScalar(Tensor<T>.FromMatrix(points), _numOps.FromDouble(1.0 / lengthscale)).ToMatrix();

    /// <summary>
    /// Log of normal PDF.
    /// </summary>
    private static double LogNormalPdf(double x, double mean, double std)
    {
        double z = (x - mean) / std;
        return -0.5 * z * z - Math.Log(std) - 0.5 * Math.Log(2 * Math.PI);
    }

    /// <summary>
    /// Slice sampling for one parameter.
    /// </summary>
    private (double, double) SliceSample(double[] logParams, int paramIdx, double currentLogPost)
    {
        double x0 = logParams[paramIdx];
        double w = 1.0; // Initial width
        int maxSteps = 100;

        // Draw slice level
        double logY = currentLogPost + Math.Log(_random.NextDouble());

        // Find interval [L, R] containing slice
        double L = x0 - w * _random.NextDouble();
        double R = L + w;

        // Expand left
        logParams[paramIdx] = L;
        int leftSteps = 0;
        while (ComputeLogPosterior(logParams) > logY && leftSteps < maxSteps)
        {
            L -= w;
            logParams[paramIdx] = L;
            leftSteps++;
        }

        // Expand right
        logParams[paramIdx] = R;
        int rightSteps = 0;
        while (ComputeLogPosterior(logParams) > logY && rightSteps < maxSteps)
        {
            R += w;
            logParams[paramIdx] = R;
            rightSteps++;
        }

        // Shrink to find sample
        double xNew = x0;
        double newLogPost = currentLogPost;
        for (int iter = 0; iter < maxSteps; iter++)
        {
            xNew = L + _random.NextDouble() * (R - L);
            logParams[paramIdx] = xNew;
            newLogPost = ComputeLogPosterior(logParams);

            if (newLogPost > logY)
            {
                break; // Found valid sample
            }

            // Shrink interval
            if (xNew < x0)
                L = xNew;
            else
                R = xNew;
        }

        logParams[paramIdx] = xNew;
        return (xNew, newLogPost);
    }

    /// <summary>
    /// Precomputes Cholesky factors and alpha vectors for all samples.
    /// </summary>
    private void PrecomputeForSamples()
    {
        if (_X is null || _y is null || _samples is null)
            return;

        _choleskyFactors = new List<Matrix<T>>();
        _alphaVectors = new List<Vector<T>>();

        if (_choleskyWork is null || _betaWork is null) return;

        // Factored in double, as the sampler did when it accepted them: rounded to T first, the covariance of a long
        // lengthscale with little noise need not be positive definite any more.
        int n = _betaWork.Length;
        foreach (var sample in _samples)
        {
            if (!Factor(sample[0], sample[1], sample[2]))
                throw new InvalidOperationException("Matrix is not positive definite.");

            var lower = new double[n * n];
            System.Buffer.BlockCopy(_choleskyWork, 0, lower, 0, lower.Length * sizeof(double));
            _choleskyFactors.Add(new Tensor<double>(lower, new[] { n, n }).Cast<T>().ToMatrix());
            _alphaVectors.Add(new Tensor<double>((double[])_betaWork.Clone(), new[] { n }).Cast<T>().ToVector());
        }
    }

    /// <summary>
    /// Computes the covariance of one point with every training point for one set of hyperparameters.
    /// </summary>
    private Vector<T> ComputeCrossCovariance(Vector<T> x, double lengthscale, double outputVar)
    {
        var values = KernelMatrix(_kernel, AtLengthscale(AsRow(x), lengthscale), AtLengthscale(FittedX, lengthscale));
        return Engine.TensorMultiplyScalar(Tensor<T>.FromMatrix(values), _numOps.FromDouble(outputVar))
            .Reshape(new[] { values.Columns }).ToVector();
    }

    /// <summary>
    /// The variance of the function at a point before any observation: the kernel of the point with itself, scaled.
    /// </summary>
    private double PriorVariance(Vector<T> x, double lengthscale, double outputVar)
        => _numOps.ToDouble(KernelDiagonal(_kernel, AtLengthscale(AsRow(x), lengthscale))[0]) * outputVar;

    private static Matrix<T> AsRow(Vector<T> x) => Tensor<T>.FromVector(x).Reshape(new[] { 1, x.Length }).ToMatrix();

    /// <inheritdoc/>
    /// <remarks>
    /// Files of earlier versions hold lengthscales that were sampled from the prior and never used: the kernel was always the
    /// one given. Their samples are set to a lengthscale of 1, which keeps their predicted means and reports what was used.
    /// </remarks>
    protected override void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        base.RegisterState(state);
        state.DeclareLayoutVersion("GPWithMCMC.$lengthscale", 1, saved =>
        {
            if (saved != 0 || _samples is null) return;
            _samples = _samples.Select(sample => new[] { 1.0, sample[1], sample[2] }).ToList();
        });
    }

    /// <summary>
    /// Solves Lx = b for lower triangular L.
    /// </summary>
    private Vector<T> SolveLowerTriangular(Matrix<T> L, Vector<T> b)
    {
        int n = b.Length;
        var x = new Vector<T>(n);

        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < i; j++)
            {
                sum += _numOps.ToDouble(L[i, j]) * _numOps.ToDouble(x[j]);
            }
            x[i] = _numOps.FromDouble((_numOps.ToDouble(b[i]) - sum) / _numOps.ToDouble(L[i, i]));
        }

        return x;
    }

    /// <summary>
    /// Extracts a row from a matrix.
    /// </summary>
    private Vector<T> GetRow(Matrix<T> matrix, int row)
    {
        var result = new Vector<T>(matrix.Columns);
        for (int j = 0; j < matrix.Columns; j++)
        {
            result[j] = matrix[row, j];
        }
        return result;
    }

    /// <summary>
    /// Computes standard deviation.
    /// </summary>
    private static double StdDev(double[] values)
    {
        double mean = values.Average();
        double sumSq = values.Sum(v => (v - mean) * (v - mean));
        return Math.Sqrt(sumSq / values.Length);
    }

    #endregion
}
