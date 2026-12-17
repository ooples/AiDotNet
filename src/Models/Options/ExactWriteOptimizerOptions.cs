namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for <see cref="AiDotNet.Optimizers.ExactWriteOptimizer{T, TInput, TOutput}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations (<see cref="float"/> or <see cref="double"/>).</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// The exact-write optimizer updates the weight <c>W</c> (shape <c>[in, out]</c>) of every linear map it can observe
/// with a Kronecker-factored, infinite-memory least-squares step
/// <c>W &lt;- W - Eta * PriorSteps * (A + lambda I)^-1 (dL/dW * s) S^-1</c>, where <c>A</c> is the running sum of the
/// layer-input second moments over all steps so far, <c>lambda = PriorSteps * mean(diag A) / t</c> is a prior worth
/// <see cref="PriorSteps"/> steps of data, <c>S</c> is the normalized output-gradient second moment and <c>s</c> rescales
/// the gradient to the pre-activation scale. Every other parameter (embeddings, normalization gains, biases) takes the
/// inherited AdamW step at <see cref="AdamWOptimizerOptions{T, TInput, TOutput}.InitialLearningRate"/>.
/// </para>
/// <para>
/// Only weights with at most 512 outputs take the exact write: the output factor <c>S</c> is formed for up to 512
/// outputs, and a wider weight (a large readout head, for example) whitened on its input side only steps worse than
/// AdamW does. Wider weights take the AdamW step from the first step on. The first step leaves the weights that will
/// take the exact write unchanged, because no layer statistics exist yet for that step's backward.
/// </para>
/// <para><b>For Beginners:</b> instead of moving each weight a little along its gradient, this optimizer solves, layer by
/// layer, for the weight that best fits everything the layer has seen so far. <see cref="Eta"/> is how far toward that
/// solution each step goes and <see cref="TrustRegion"/> caps how much a weight may change in one step.</para>
/// <para><b>Reference:</b> the Kronecker-factored curvature approximation follows Martens &amp; Grosse, "Optimizing Neural
/// Networks with Kronecker-factored Approximate Curvature" (ICML 2015, arXiv:1503.02765). The infinite-memory input
/// factor with a prior worth <c>t0</c> steps is the recursive least-squares (ridge) solution over every row seen, as in
/// Haykin, <i>Adaptive Filter Theory</i> (ch. 10). The defaults below are this library's settings for that update, not
/// values taken from those works: they are the configuration <c>ExactWriteOptimizerFacadeTests</c> trains with.</para>
/// <example>
/// <code>
/// var options = new ExactWriteOptimizerOptions&lt;float, Tensor&lt;float&gt;, Tensor&lt;float&gt;&gt;
/// {
///     Eta = 0.3,
///     PriorSteps = 300,
///     TrustRegion = 0.05
/// };
/// options.Validate();
/// </code>
/// </example>
/// </remarks>
public class ExactWriteOptimizerOptions<T, TInput, TOutput> : AdamWOptimizerOptions<T, TInput, TOutput>
{
    /// <summary>
    /// Initializes a new instance with the library defaults (AdamW side: learning rate 3e-3, no weight decay).
    /// </summary>
    public ExactWriteOptimizerOptions()
    {
        InitialLearningRate = 3e-3;
        WeightDecay = 0.0;
    }

    /// <summary>Copies every setting from <paramref name="other"/>.</summary>
    /// <param name="other">The options instance to copy.</param>
    public ExactWriteOptimizerOptions(ExactWriteOptimizerOptions<T, TInput, TOutput> other)
        : base(other)
    {
        InitialLearningRate = other.InitialLearningRate;
        PriorSteps = other.PriorSteps;
        Eta = other.Eta;
        TrustRegion = other.TrustRegion;
        StatSubsample = other.StatSubsample;
        FactorRefreshEvery = other.FactorRefreshEvery;
        TransportEvery = other.TransportEvery;
        UseNewtonSchulzRefresh = other.UseNewtonSchulzRefresh;
    }

    /// <summary>
    /// Gets or sets the strength of the prior toward the current weight, in steps of data (<c>t0</c>).
    /// </summary>
    /// <value>Finite and positive; defaults to 300.</value>
    /// <remarks>
    /// <para>The prior adds <c>lambda = PriorSteps * mean(diag A) / t</c> to the input factor, and the write moves the
    /// layer output by <see cref="Eta"/> <c>* PriorSteps</c> gradient units.</para>
    /// <para><b>For Beginners:</b> how many steps' worth of evidence the current weight counts for. Larger values make
    /// early steps cautious and later ones larger.</para>
    /// </remarks>
    public double PriorSteps { get; set; } = 300.0;

    /// <summary>
    /// Gets or sets the step size of the write, relative to the prior.
    /// </summary>
    /// <value>Finite and positive; defaults to 0.3.</value>
    /// <remarks>
    /// <para>Scaled each step by the learning-rate schedule (current rate over <c>InitialLearningRate</c>).</para>
    /// <para><b>For Beginners:</b> the fraction of the way toward the best-fit weight that one step goes.</para>
    /// </remarks>
    public double Eta { get; set; } = 0.3;

    /// <summary>
    /// Gets or sets the largest relative change <c>||dW|| / ||W||</c> a single step may make.
    /// </summary>
    /// <value>Finite and positive; defaults to 0.05.</value>
    /// <remarks>
    /// <para>A larger proposed step is scaled down to this bound.</para>
    /// <para><b>For Beginners:</b> a safety cap: no weight matrix changes by more than 5% of its size in one step by
    /// default.</para>
    /// </remarks>
    public double TrustRegion { get; set; } = 0.05;

    /// <summary>
    /// Gets or sets the fraction of each step's rows (tokens) sampled for the input second moment.
    /// </summary>
    /// <value>In (0, 1]; defaults to 0.125.</value>
    /// <remarks>
    /// <para>The weight gradient itself always uses every row; at least 16 rows are sampled.</para>
    /// <para><b>For Beginners:</b> how much of each batch is used to estimate the layer's input statistics. Smaller is
    /// cheaper and noisier.</para>
    /// </remarks>
    public double StatSubsample { get; set; } = 0.125;

    /// <summary>
    /// Gets or sets the steps between refreshes of the inverse of <c>A + lambda I</c> once past warm-up (the first
    /// 10 x FactorRefreshEvery steps, which refresh every t / 10 steps).
    /// </summary>
    /// <value>At least 1; defaults to 10.</value>
    /// <remarks>
    /// <para>Between refreshes the cached inverse is rescaled by the change in <c>mean(diag)</c>, which is accurate
    /// because <c>A</c> grows linearly in t.</para>
    /// <para><b>For Beginners:</b> how often the expensive matrix inverse is recomputed. Larger is faster.</para>
    /// </remarks>
    public int FactorRefreshEvery { get; set; } = 10;

    /// <summary>
    /// Gets or sets the steps between transports of a layer's input statistics through the change of the layer feeding
    /// it.
    /// </summary>
    /// <value>0 (off) or positive; defaults to 100.</value>
    /// <remarks>
    /// <para>Transport keeps the infinite-memory sums consistent with the current lower layer, to first order.</para>
    /// <para><b>For Beginners:</b> when a lower layer changes, what an upper layer has seen so far goes stale; this
    /// periodically corrects it.</para>
    /// </remarks>
    public int TransportEvery { get; set; } = 100;

    // Refresh the input factor's inverse by warm-started Newton-Schulz iterations from the previous inverse, with an
    // exact Cholesky inverse every 10 x FactorRefreshEvery steps, instead of a Cholesky inverse on every refresh. On by default: a refresh
    // step of a four-layer 512-wide MLP takes 3.0 ms of device time instead of 9.6 ms on an RTX 1000 Ada. Off is the
    // benchmark's all-Cholesky arm (internal until a public option is approved).
    internal bool UseNewtonSchulzRefresh { get; set; } = true;

    /// <summary>Validates every option and throws when a setting is out of range.</summary>
    public void Validate()
    {
        if (BatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(BatchSize), BatchSize, "BatchSize must be positive.");
        if (!(InitialLearningRate > 0.0) || double.IsInfinity(InitialLearningRate))
            throw new ArgumentOutOfRangeException(nameof(InitialLearningRate), InitialLearningRate, "InitialLearningRate must be finite and positive.");
        if (!(PriorSteps > 0.0) || double.IsInfinity(PriorSteps))
            throw new ArgumentOutOfRangeException(nameof(PriorSteps), PriorSteps, "PriorSteps must be finite and positive.");
        if (!(Eta > 0.0) || double.IsInfinity(Eta))
            throw new ArgumentOutOfRangeException(nameof(Eta), Eta, "Eta must be finite and positive.");
        if (!(TrustRegion > 0.0) || double.IsInfinity(TrustRegion))
            throw new ArgumentOutOfRangeException(nameof(TrustRegion), TrustRegion, "TrustRegion must be finite and positive.");
        if (!(StatSubsample > 0.0) || StatSubsample > 1.0)
            throw new ArgumentOutOfRangeException(nameof(StatSubsample), StatSubsample, "StatSubsample must be in (0, 1].");
        if (FactorRefreshEvery < 1)
            throw new ArgumentOutOfRangeException(nameof(FactorRefreshEvery), FactorRefreshEvery, "FactorRefreshEvery must be at least 1.");
        if (TransportEvery < 0)
            throw new ArgumentOutOfRangeException(nameof(TransportEvery), TransportEvery, "TransportEvery must be 0 (off) or positive.");
        // The AdamW partition (biases, gains, embeddings) divides by 1 - beta^t and by sqrt(v) + epsilon.
        if (!(Beta1 >= 0.0) || !(Beta1 < 1.0))
            throw new ArgumentOutOfRangeException(nameof(Beta1), Beta1, "Beta1 must be in [0, 1).");
        if (!(Beta2 >= 0.0) || !(Beta2 < 1.0))
            throw new ArgumentOutOfRangeException(nameof(Beta2), Beta2, "Beta2 must be in [0, 1).");
        if (!(Epsilon > 0.0) || double.IsInfinity(Epsilon))
            throw new ArgumentOutOfRangeException(nameof(Epsilon), Epsilon, "Epsilon must be finite and positive.");
        // The update runs in T: an epsilon that rounds to zero there (1e-100 as float) lets a row with zero moments
        // divide 0 by 0 and write NaN into the weight.
        var numOps = AiDotNet.Helpers.MathHelper.GetNumericOperations<T>();
        if (!(numOps.ToDouble(numOps.FromDouble(Epsilon)) > 0.0))
            throw new ArgumentOutOfRangeException(nameof(Epsilon), Epsilon,
                $"Epsilon rounds to zero in {typeof(T).Name}, the precision the update runs in; use a value it can represent.");
        if (WeightDecay < 0.0 || double.IsNaN(WeightDecay) || double.IsInfinity(WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(WeightDecay), WeightDecay, "WeightDecay must be finite and non-negative.");
        // SVRG's anchor pass is a second backward in every step, so the captured statistics would not describe the
        // corrected gradient.
        if (VarianceReduction is not null)
            throw new ArgumentException("VarianceReduction is not supported: the exact write needs the statistics of the one backward that produced the step's gradient.");
        if (WeightDecayMask is not null || LearningRateMask is not null)
            throw new ArgumentException("Parameter masks are not supported: the exact-write step partitions the parameter list itself.");
    }
}
