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
/// <para><b>For Beginners:</b> instead of moving each weight a little along its gradient, this optimizer solves, layer by
/// layer, for the weight that best fits everything the layer has seen so far. <see cref="Eta"/> is how far toward that
/// solution each step goes and <see cref="TrustRegion"/> caps how much a weight may change in one step.</para>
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
    /// Initializes a new instance with the published defaults (AdamW side: learning rate 3e-3, no weight decay).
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
    /// Strength of the prior toward the current weight, in steps of data (<c>t0</c>, default 300). Also scales the step:
    /// the write moves the layer output by <see cref="Eta"/> <c>* PriorSteps</c> gradient units.
    /// </summary>
    public double PriorSteps { get; set; } = 300.0;

    /// <summary>Step size of the write, relative to the prior (default 0.3). Scaled by the learning-rate schedule.</summary>
    public double Eta { get; set; } = 0.3;

    /// <summary>Largest relative change <c>||dW|| / ||W||</c> a single step may make (default 0.05).</summary>
    public double TrustRegion { get; set; } = 0.05;

    /// <summary>
    /// Fraction of the rows (tokens) of each step sampled for the input second moment (default 0.125). The weight
    /// gradient itself always uses every row.
    /// </summary>
    public double StatSubsample { get; set; } = 0.125;

    /// <summary>
    /// Steps between refactorizations of <c>A + lambda I</c> once past warm-up (default 10). Between refreshes the cached
    /// inverse is rescaled by the change in <c>mean(diag)</c>, which is accurate because <c>A</c> grows linearly in t.
    /// </summary>
    public int FactorRefreshEvery { get; set; } = 10;

    /// <summary>
    /// Steps between transports of a layer's input statistics through the accumulated change of the layer feeding it
    /// (default 100; 0 disables). Transport keeps the infinite-memory sums consistent with the current lower layer.
    /// </summary>
    public int TransportEvery { get; set; } = 100;

    // Benchmark arm (internal until a public option is approved): refresh the factor inverses by warm-started
    // Newton-Schulz iterations from the previous inverse instead of a Cholesky inverse.
    internal bool UseNewtonSchulzRefresh { get; set; }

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
        if (WeightDecay < 0.0 || double.IsNaN(WeightDecay) || double.IsInfinity(WeightDecay))
            throw new ArgumentOutOfRangeException(nameof(WeightDecay), WeightDecay, "WeightDecay must be finite and non-negative.");
        if (WeightDecayMask is not null || LearningRateMask is not null)
            throw new ArgumentException("Parameter masks are not supported: the exact-write step partitions the parameter list itself.");
    }
}
