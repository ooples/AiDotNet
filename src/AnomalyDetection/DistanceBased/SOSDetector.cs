using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.AnomalyDetection.DistanceBased;

/// <summary>
/// Detects anomalies using SOS (Stochastic Outlier Selection).
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (e.g., float, double).</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> SOS is based on the concept of affinity - how likely a point is to be
/// selected as a neighbor by other points. If a point has low affinity (other points rarely
/// select it as a neighbor), it is likely an outlier.
/// </para>
/// <para>
/// The algorithm works by:
/// 1. Compute pairwise affinities using Gaussian kernel
/// 2. Normalize affinities (like t-SNE probabilities)
/// 3. Compute binding probability for each point
/// 4. Points with low binding probability are outliers
/// </para>
/// <para>
/// <b>When to use:</b>
/// - When you want a probabilistic interpretation of outlierness
/// - Medium-sized datasets
/// - When local density variations exist
/// </para>
/// <para>
/// <b>Industry Standard Defaults:</b>
/// - Perplexity: 30 (similar to t-SNE)
/// - Contamination: 0.1 (10%)
/// </para>
/// <para>
/// Reference: Janssens, J.H.M., et al. (2012). "Stochastic Outlier Selection." Technical Report.
/// </para>
/// </remarks>
[ModelDomain(ModelDomain.MachineLearning)]
[ModelCategory(ModelCategory.Statistical)]
[ModelTask(ModelTask.AnomalyDetection)]
[ModelComplexity(ModelComplexity.Medium)]
[ModelInput(typeof(Matrix<>), typeof(Vector<>))]
[ResearchPaper("Stochastic Outlier Selection", "https://jmlr.org/papers/v14/janssens13a.html")]
public partial class SOSDetector<T> : AnomalyDetectorBase<T>
{
    private readonly double _perplexity;
    [Buffer]
    private Matrix<T>? _trainingData;
    [Buffer]
    private Vector<T>? _trainingBindingProbs;
    [Buffer]
    private Vector<T>? _sigmas;
    [Buffer]
    private Vector<T>? _affinitySums;

    // Bisection steps of the bandwidth search
    private const int MaxSearchSteps = 200;

    /// <summary>
    /// Gets the perplexity parameter.
    /// </summary>
    public double Perplexity => _perplexity;

    /// <summary>
    /// Creates a new SOS anomaly detector.
    /// </summary>
    /// <param name="perplexity">
    /// Perplexity parameter (similar to t-SNE). Controls the effective number of neighbors.
    /// Default is 30.
    /// </param>
    /// <param name="contamination">Expected proportion of anomalies. Default is 0.1 (10%).</param>
    /// <param name="randomSeed">Random seed for reproducibility. Default is 42.</param>
    public SOSDetector(double perplexity = 30, double contamination = 0.1, int randomSeed = 42)
        : base(contamination, randomSeed)
    {
        if (perplexity < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(perplexity),
                "Perplexity must be at least 1. Recommended is 30.");
        }

        _perplexity = perplexity;
    }

    /// <inheritdoc/>
    private protected override void CheckSettingsOfOldFile()
    {
        if (_trainingData is not { } rows) return;
        int n = rows.Rows;
        if (_perplexity > n - 1) throw OtherSettings("perplexity");
        var training = AnomalyTensorOps.ToTensor(rows);
        var offDiagonal = Engine.ScalarMinusTensor(NumOps.One, Engine.TensorEye<T>(n));
        RequireSame(_sigmas, SearchSigmas(AnomalyTensorOps.PairwiseSquaredDistances(training, training), offDiagonal).ToVector(), "perplexity");
    }

    /// <inheritdoc/>
    public override void Fit(Matrix<T> X)
    {
        ValidateInput(X);

        int n = X.Rows;
        if (_perplexity > n - 1)
        {
            throw new ArgumentException(
                $"Perplexity ({_perplexity}) cannot exceed the number of other points ({n - 1}): no bandwidth reaches it, " +
                "and every point would bind every other uniformly. Use a smaller perplexity or more samples.",
                nameof(X));
        }

        _trainingData = X;
        var engine = Engine;
        var training = AnomalyTensorOps.ToTensor(X);

        // Per-row bandwidths for the target perplexity, the training affinities (zero diagonal) and their row sums
        var sqDistances = AnomalyTensorOps.PairwiseSquaredDistances(training, training);
        var offDiagonal = engine.ScalarMinusTensor(NumOps.One, engine.TensorEye<T>(n));
        var sigma = SearchSigmas(sqDistances, offDiagonal);
        var affinities = Affinities(sqDistances, offDiagonal, sigma);
        _sigmas = sigma.ToVector();
        _affinitySums = engine.ReduceSum(affinities, new[] { 1 }, false).ToVector();

        // Fit-time scores: SOS on the training set (Janssens et al. 2012)
        var trainingScores = BindingProbabilities(affinities, _affinitySums.AsTensor(), offDiagonal);
        _trainingBindingProbs = trainingScores.ToVector();
        SetThresholdFromContamination(_trainingBindingProbs);

        _isFitted = true;
    }

    // Binary search, for every row at once, for the sigma whose affinity distribution has entropy log(perplexity)
    // (to 1e-12, or until the bracket can no longer shrink).
    private Tensor<T> SearchSigmas(Tensor<T> sqDistances, Tensor<T> offDiagonal)
    {
        int n = sqDistances.Shape[0];
        var engine = Engine;
        T targetEntropy = NumOps.Log(NumOps.FromDouble(_perplexity));
        T eps10 = NumOps.FromDouble(1e-10);
        T tolerance = NumOps.FromDouble(1e-12);
        T two = NumOps.FromDouble(2);
        T sigmaMaxInit = NumOps.FromDouble(1e20);
        var zeros = Tensor<T>.CreateZeros(new[] { n });
        var ones = Tensor<T>.CreateOnes(new[] { n });
        var sigmaMin = engine.TensorAddScalar(zeros, NumOps.FromDouble(1e-20));
        var sigmaMax = engine.TensorAddScalar(zeros, sigmaMaxInit);
        var sigma = ones;
        var evaluatedSigma = ones;
        var active = ones;

        for (int iter = 0; iter < MaxSearchSteps; iter++)
        {
            // Affinities and entropy with the current sigma (rows that converged keep their last sigma)
            evaluatedSigma = engine.TensorWhere(active, sigma, evaluatedSigma);
            var affinities = Affinities(sqDistances, offDiagonal, sigma);
            var sumAff = engine.ReduceSum(affinities, new[] { 1 }, false);
            var normalizable = engine.TensorGreaterThan(sumAff, eps10);
            var p = AnomalyTensorOps.DivideColumn(affinities, engine.TensorWhere(normalizable, sumAff, ones));
            var significant = engine.TensorGreaterThan(p, eps10);
            var pLogP = engine.TensorMultiply(significant,
                engine.TensorMultiply(p, engine.TensorLog(engine.TensorWhere(significant, p, engine.TensorAddScalar(engine.TensorMultiplyScalar(p, NumOps.Zero), NumOps.One)))));
            var entropy = engine.TensorWhere(normalizable,
                engine.TensorNegate(engine.ReduceSum(pLogP, new[] { 1 }, false)), zeros);

            // Converged rows stop; the others move their bracket
            var converged = engine.TensorLessThan(engine.TensorAbs(engine.TensorSubtractScalar(entropy, targetEntropy)), tolerance);
            active = engine.TensorMultiply(active, engine.ScalarMinusTensor(NumOps.One, converged));
            var raise = engine.TensorMultiply(active, engine.TensorLessThan(entropy, targetEntropy));
            var lower = engine.TensorSubtract(active, raise);
            var unbounded = engine.TensorEquals(sigmaMax, engine.TensorAddScalar(zeros, sigmaMaxInit));
            var raised = engine.TensorWhere(unbounded,
                engine.TensorMultiplyScalar(sigma, two),
                engine.TensorDivideScalar(engine.TensorAdd(sigma, sigmaMax), two));
            var lowered = engine.TensorDivideScalar(engine.TensorAdd(sigma, sigmaMin), two);
            sigmaMin = engine.TensorWhere(raise, sigma, sigmaMin);
            sigmaMax = engine.TensorWhere(lower, sigma, sigmaMax);
            sigma = engine.TensorWhere(raise, raised, engine.TensorWhere(lower, lowered, sigma));
        }

        return evaluatedSigma;
    }

    // Binding probabilities b_ij = a_ij / sum_j a_ij (rows whose sum is at most 1e-10 left unnormalized) and the
    // SOS outlier probability of every column j: prod over i != j of (1 - b_ij), in log space.
    private Tensor<T> BindingProbabilities(Tensor<T> affinities, Tensor<T> sums, Tensor<T> offDiagonal)
    {
        var engine = Engine;
        T eps10 = NumOps.FromDouble(1e-10);
        var ones = Tensor<T>.CreateOnes(new[] { sums.Length });
        var binding = AnomalyTensorOps.DivideColumn(affinities, engine.TensorWhere(engine.TensorGreaterThan(sums, eps10), sums, ones));
        var logTerms = engine.TensorMultiply(offDiagonal,
            engine.TensorLog(engine.TensorAddScalar(engine.ScalarMinusTensor(NumOps.One, binding), eps10)));
        return engine.TensorExp(engine.ReduceSum(logTerms, new[] { 0 }, false));
    }

    // a_ij = exp(-d_ij^2 / (2 sigma_i^2)) off the diagonal, 0 on it.
    private Tensor<T> Affinities(Tensor<T> sqDistances, Tensor<T> offDiagonal, Tensor<T> sigma)
        => Engine.TensorMultiply(QueryAffinities(sqDistances, sigma), offDiagonal);

    // a_iq = exp(-d_iq^2 / (2 sigma_i^2)) for training rows i and columns q.
    private Tensor<T> QueryAffinities(Tensor<T> sqDistances, Tensor<T> sigma)
    {
        var engine = Engine;
        var twoSigmaSq = engine.TensorMultiplyScalar(engine.TensorMultiply(sigma, sigma), NumOps.FromDouble(2));
        return engine.TensorExp(engine.TensorNegate(AnomalyTensorOps.DivideColumn(sqDistances, twoSigmaSq)));
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Each row is scored on its own against the fitted training set: it joins the training points as one more
    /// point, each training point keeping its fitted bandwidth, and its score is the probability that no
    /// training point binds to it. A row equal to a training row takes that row's place (leave-one-out), so the
    /// training rows get back exactly the scores Fit thresholded. The score of a row does not depend on the
    /// other rows of X.
    /// </remarks>
    public override Vector<T> ScoreAnomalies(Matrix<T> X)
    {
        EnsureFitted();
        ValidateInput(X);

        var trainingData = _trainingData;
        var sigmas = _sigmas;
        var affinitySums = _affinitySums;
        if (trainingData == null || sigmas == null || affinitySums == null)
        {
            throw new InvalidOperationException("Model not properly fitted.");
        }

        if (trainingData.Columns != X.Columns)
        {
            throw new ArgumentException($"Training data has {trainingData.Columns} features but test data has {X.Columns}.", nameof(X));
        }

        var engine = Engine;
        int n = trainingData.Rows;
        int m = X.Rows;
        var training = AnomalyTensorOps.ToTensor(trainingData);
        var sigma = sigmas.AsTensor();

        // a_iq for every training row i and query q
        var sqDistances = AnomalyTensorOps.PairwiseSquaredDistances(training, AnomalyTensorOps.ToTensor(X));
        var queryAffinities = QueryAffinities(sqDistances, sigma);

        // The first training row equal to each query (if any) is left out: replaced[k, q] = 1
        var equal = engine.TensorEquals(sqDistances, Tensor<T>.CreateZeros(new[] { n, m }));
        var replaced = engine.TensorMultiply(equal,
            engine.TensorEquals(engine.TensorCumSum(equal, 0), Tensor<T>.CreateOnes(new[] { n, m })));

        // b_iq = a_iq / (sum_j a_ij - a_ik + a_iq), with k the left-out row, over the training rows i other than k
        var training2 = AnomalyTensorOps.PairwiseSquaredDistances(training, training);
        var offDiagonal = engine.ScalarMinusTensor(NumOps.One, engine.TensorEye<T>(n));
        var leftOut = engine.TensorMatMul(Affinities(training2, offDiagonal, sigma), replaced);
        var sums = engine.TensorAdd(engine.TensorSubtract(
            engine.TensorBroadcastTo(engine.Reshape(affinitySums.AsTensor(), new[] { n, 1 }), new[] { n, m }), leftOut), queryAffinities);
        T eps10 = NumOps.FromDouble(1e-10);
        var binding = engine.TensorDivide(queryAffinities,
            engine.TensorWhere(engine.TensorGreaterThan(sums, eps10), sums, Tensor<T>.CreateOnes(new[] { n, m })));
        var logTerms = engine.TensorMultiply(engine.ScalarMinusTensor(NumOps.One, replaced),
            engine.TensorLog(engine.TensorAddScalar(engine.ScalarMinusTensor(NumOps.One, binding), eps10)));
        return engine.TensorExp(engine.ReduceSum(logTerms, new[] { 0 }, false)).ToVector();
    }
}
