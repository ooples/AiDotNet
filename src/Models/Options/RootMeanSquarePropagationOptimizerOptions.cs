namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the Root Mean Square Propagation (RMSProp) optimizer, an adaptive learning
/// rate optimization algorithm commonly used in training neural networks.
/// </summary>
/// <remarks>
/// <para>
/// RMSProp (Root Mean Square Propagation) is an adaptive learning rate optimization algorithm designed to 
/// address the diminishing learning rates problem of AdaGrad. Proposed by Geoffrey Hinton, RMSProp divides 
/// the learning rate for each parameter by a running average of the magnitudes of recent gradients for that 
/// parameter. Unlike AdaGrad, which accumulates all past squared gradients, RMSProp uses an exponentially 
/// decaying average, which prevents the learning rate from becoming infinitesimally small over time. This 
/// makes RMSProp particularly well-suited for non-stationary objectives and problems with noisy gradients. 
/// This class extends GradientBasedOptimizerOptions to provide specific configuration parameters for the 
/// RMSProp algorithm, including the decay rate for the moving average and a small epsilon value to prevent 
/// division by zero.
/// </para>
/// <para><b>For Beginners:</b> RMSProp is an optimization algorithm that helps neural networks learn more efficiently.
/// 
/// When training a neural network or other machine learning model:
/// - We need to adjust the model's parameters to minimize errors
/// - Different parameters may need different adjustment rates
/// - Some directions in the parameter space may need larger or smaller steps
/// 
/// RMSProp solves these problems by:
/// - Tracking the recent history of gradients (how parameters should change)
/// - Automatically adjusting the learning rate for each parameter
/// - Making larger updates for parameters with small or infrequent gradients
/// - Making smaller updates for parameters with large or frequent gradients
/// 
/// This adaptive behavior helps the model:
/// - Learn faster overall
/// - Avoid getting stuck in poor solutions
/// - Handle different types of features more effectively
/// 
/// RMSProp is particularly good for:
/// - Deep neural networks
/// - Recurrent neural networks
/// - Problems where different parameters need different learning rates
/// 
/// This class lets you configure the specific behavior of the RMSProp optimizer.
/// </para>
/// </remarks>
public class RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput> : GradientBasedOptimizerOptions<T, TInput, TOutput>
{
    /// <summary>
    /// Creates the options with their defaults. Unlike other optimizers, RMSProp starts without momentum
    /// (<c>InitialMomentum = 0</c>, <c>UseAdaptiveMomentum = false</c>), as Hinton describes it and as PyTorch does.
    /// </summary>
    /// <remarks>
    /// Training through a builder or <c>Optimize</c> used to add a momentum of 0.9 to the raw gradient. Set
    /// <c>InitialMomentum = 0.9</c> and <c>UseAdaptiveMomentum = true</c> to get that back. For RMSProp with momentum as
    /// papers use it, set <see cref="Momentum"/>. The centered update reads <c>InitialMomentum</c>, so it has no
    /// momentum by default either.
    /// </remarks>
    public RootMeanSquarePropagationOptimizerOptions()
    {
        InitialMomentum = 0.0;
        // The adaptive rule keeps the momentum between MinMomentum and MaxMomentum, so it would raise 0 to 0.5.
        UseAdaptiveMomentum = false;
    }

    /// <summary>
    /// Gets or sets the batch size for mini-batch gradient descent.
    /// </summary>
    /// <value>A positive integer, defaulting to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The batch size controls how many examples the optimizer looks at
    /// before making an update to the model. The default of 32 is a good balance for RMSprop.</para>
    /// </remarks>
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets the decay rate for the moving average of squared gradients.
    /// </summary>
    /// <value>A double value between 0 and 1, defaulting to 0.9.</value>
    /// <remarks>
    /// <para>
    /// This property controls how quickly the moving average of squared gradients decays over time. It determines 
    /// the weight given to past squared gradients when computing the moving average. A higher value (closer to 1) 
    /// gives more weight to past gradients, resulting in a smoother but slower adaptation to changes in the gradient. 
    /// A lower value gives more weight to recent gradients, resulting in faster adaptation but potentially more 
    /// oscillation. The default value of 0.9 is commonly used in practice and provides a good balance between 
    /// stability and adaptability for most applications. Values typically range from 0.9 to 0.999, with 0.9 being 
    /// a standard choice recommended by Geoffrey Hinton, the algorithm's creator.
    /// </para>
    /// <para><b>For Beginners:</b> This setting controls how much the optimizer remembers about past gradients.
    /// 
    /// The decay value determines:
    /// - How quickly the optimizer "forgets" older gradients
    /// - How much it focuses on recent gradient information
    /// 
    /// The default value of 0.9 means:
    /// - About 90% of the previous average is retained each update
    /// - About 10% of the new information is incorporated
    /// - This creates a weighted average that emphasizes recent history but doesn't ignore the past
    /// 
    /// Think of it like this:
    /// - Higher values (like 0.95 or 0.99): Longer memory, more stable learning, but slower to adapt to changes
    /// - Lower values (like 0.8 or 0.7): Shorter memory, quicker adaptation, but potentially more unstable
    /// 
    /// When to adjust this value:
    /// - Increase it when training is unstable or oscillating
    /// - Decrease it when the optimizer seems to learn too slowly or gets stuck
    /// 
    /// For most applications, the default value of 0.9 works well and was specifically recommended
    /// by Geoffrey Hinton, who developed the RMSProp algorithm.
    /// </para>
    /// </remarks>
    public double Decay { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets a small constant added to the denominator to improve numerical stability.
    /// </summary>
    /// <value>A small positive double value, defaulting to 1e-8 (0.00000001).</value>
    /// <remarks>
    /// <para>
    /// This property specifies a small constant value added to the denominator when scaling the learning rate 
    /// by the root mean square of recent gradients. Its primary purpose is to prevent division by zero when the 
    /// accumulated squared gradients are very small or zero. It also improves numerical stability in general by 
    /// preventing the effective learning rate from becoming excessively large when gradients are very small. 
    /// The default value of 1e-8 is small enough to have minimal impact on the optimization process while still 
    /// providing the necessary numerical stability. In most cases, this value does not need to be adjusted, but 
    /// for problems with very different gradient scales or when using very low precision arithmetic, a different 
    /// value might be appropriate.
    /// </para>
    /// <para><b>For Beginners:</b> This setting prevents mathematical problems when gradients become very small.
    /// 
    /// During optimization, RMSProp divides by the square root of the average squared gradient:
    /// - If this value becomes zero or very small, division could cause numerical problems
    /// - The epsilon value is added to prevent this division by zero
    /// - It's a safety measure to ensure mathematical stability
    /// 
    /// The default value of 1e-8 (0.00000001) is:
    /// - Small enough not to interfere with normal optimization
    /// - Large enough to prevent numerical instability
    /// 
    /// This is similar to how you might add a tiny amount of water to paint to prevent it from
    /// becoming completely dry and unusable - just enough to maintain workability without
    /// changing the paint's properties.
    /// 
    /// When to adjust this value:
    /// - Increase it (e.g., to 1e-7 or 1e-6) if you encounter "NaN" (Not a Number) errors during training
    /// - Decrease it (e.g., to 1e-10) if you're using very high precision and want to minimize its effect
    /// 
    /// For most users, this is an advanced setting that can be left at its default value.
    /// </para>
    /// </remarks>
    public double Epsilon { get; set; } = 1e-8;

    /// <summary>
    /// Gets or sets whether RMSProp normalizes by an estimate of gradient variance,
    /// <c>E[g²] - E[g]²</c>, rather than the uncentered second moment.
    /// </summary>
    /// <remarks>
    /// This is the centered RMSProp form used by Graves (2013) and referenced by
    /// the Neural Turing Machine paper. It is opt-in to preserve the historical
    /// uncentered RMSProp behavior for existing callers.
    /// </remarks>
    public bool Centered { get; set; }

    /// <summary>
    /// Gets or sets momentum on the normalized update. The default is 0 (no momentum).
    /// Centered RMSProp uses <c>InitialMomentum</c> unless <see cref="UsePyTorchFormula"/> is enabled.
    /// </summary>
    /// <remarks>This is PyTorch's <c>momentum</c> argument. TensorFlow keeps the learning rate inside the velocity, which
    /// differs once the rate changes: see <see cref="VelocityIncludesLearningRate"/>. Papers trained with it (EfficientNet,
    /// MnasNet, MobileNetV3) state "RMSProp with momentum 0.9".</remarks>
    public double Momentum { get; set; }

    /// <summary>
    /// Gets or sets whether ε is added inside the square root, <c>g/√(s + ε)</c> (TensorFlow), rather than outside it,
    /// <c>g/(√s + ε)</c> (PyTorch, the default).
    /// </summary>
    public bool EpsilonInsideRoot { get; set; }

    /// <summary>
    /// Gets or sets whether the update follows PyTorch's <c>torch.optim.RMSprop</c> exactly:
    /// <c>v ← Decay·v + (1 − Decay)·g²</c>, <c>b ← Momentum·b + g/(√v + ε)</c>, <c>θ ← θ − η·b</c>. When
    /// <see cref="Centered"/> is set, <c>√(v − avg²) + ε</c> replaces <c>√v + ε</c>. Default false.
    /// </summary>
    /// <remarks>
    /// <para>
    /// By default the learning rate is applied after accumulating momentum. Set <see cref="VelocityIncludesLearningRate"/>
    /// for the classic velocity that preserves each earlier step's learning rate. The centered update normally adds
    /// ε inside the square root and takes its momentum from <c>InitialMomentum</c>. This option changes both to PyTorch's form.
    /// </para>
    /// <para>
    /// Only the formula changes. PyTorch's own defaults are <c>Decay = 0.99</c> (its <c>alpha</c>) and a learning rate of
    /// 0.01; set both to reproduce a PyTorch run that used its defaults.
    /// </para>
    /// <para>
    /// The optimizer's constructor throws an <see cref="ArgumentException"/> when this is combined with
    /// <see cref="EpsilonInsideRoot"/>, <see cref="VelocityIncludesLearningRate"/> or a non-zero <c>InitialMomentum</c>.
    /// </para>
    /// </remarks>
    public bool UsePyTorchFormula { get; set; }

    /// <summary>
    /// The value every parameter's running mean of squared gradients starts at. 0 (the default) is PyTorch's
    /// <c>torch.optim.RMSprop</c>; TensorFlow 1's <c>tf.train.RMSPropOptimizer</c> starts it at 1, so its first steps
    /// are about <c>lr * g</c> rather than <c>lr * g / sqrt((1 - decay) * g^2)</c>. Must be zero or positive.
    /// </summary>
    /// <remarks>
    /// The compiled (fused) training plan and streaming training start this state at zero, so a non-zero start
    /// trains on the eager tape step.
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative, NaN or infinite.</exception>
    public double InitialMeanSquare
    {
        get => _initialMeanSquare;
        set
        {
            if (double.IsNaN(value) || value < 0.0 || double.IsInfinity(value))
                throw new ArgumentOutOfRangeException(nameof(InitialMeanSquare), value,
                    "The initial mean of squared gradients must be finite and zero or positive.");
            _initialMeanSquare = value;
        }
    }

    private double _initialMeanSquare;

    /// <summary>
    /// Gets or sets whether the velocity carries the learning rate. False (the default) is PyTorch's form,
    /// <c>v = μ·v + d; θ = θ − η·v</c> with <c>d = g/√s</c>; true is the classic form, <c>v = μ·v + η·d; θ = θ − v</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// The two agree while the learning rate is constant. When it changes, PyTorch's form applies the current rate to the
    /// whole accumulated velocity, so a decay takes effect at once; the classic form keeps every past gradient at the rate it
    /// arrived with, so a decay takes effect over the next 1/(1 − μ) steps. TensorFlow's RMSProp and Graves (2013) use the classic form.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this off unless you reproduce a result that was trained with one of those
    /// libraries and a changing learning rate.</para>
    /// </remarks>
    public bool VelocityIncludesLearningRate
    {
        get => _velocityIncludesLearningRate ?? false;
        set => _velocityIncludesLearningRate = value;
    }

    /// <summary>
    /// Null until something sets the property: options saved by a version without it leave it null, which tells a restore
    /// to keep the form the optimizer is configured with.
    /// </summary>
    private bool? _velocityIncludesLearningRate;

    /// <summary>Takes the velocity form of <paramref name="configured"/> when these restored options don't state one.</summary>
    internal void KeepVelocityFormOf(RootMeanSquarePropagationOptimizerOptions<T, TInput, TOutput> configured)
        => _velocityIncludesLearningRate ??= configured._velocityIncludesLearningRate;
}
