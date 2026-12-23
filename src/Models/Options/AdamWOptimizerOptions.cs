using AiDotNet.Enums;
namespace AiDotNet.Models.Options;

/// <summary>
/// Configuration options for the AdamW optimization algorithm with decoupled weight decay.
/// </summary>
/// <remarks>
/// <para>
/// AdamW (Adam with decoupled Weight decay) differs from Adam with L2 regularization.
/// In Adam with L2, weight decay is applied to the gradient before the adaptive learning rate
/// is computed. In AdamW, weight decay is applied directly to the weights after the Adam update,
/// which has been shown to improve generalization.
/// </para>
/// <para><b>For Beginners:</b> AdamW is an improved version of Adam that handles weight decay (a technique
/// to prevent overfitting) in a mathematically cleaner way. The difference might seem subtle, but AdamW
/// consistently achieves better results than Adam with L2 regularization, especially when training
/// large models like transformers. If you're not sure which to use, AdamW is generally the better choice.
/// </para>
/// <para>
/// Based on the paper "Decoupled Weight Decay Regularization" by Ilya Loshchilov and Frank Hutter.
/// </para>
/// </remarks>
public class AdamWOptimizerOptions<T, TInput, TOutput> : GradientBasedOptimizerOptions<T, TInput, TOutput>
{
    /// <summary>
    /// Default ctor — overrides the base
    /// <see cref="GradientBasedOptimizerOptions{T,TInput,TOutput}.EnableGradientClipping"/>
    /// default from <c>false</c> to <c>true</c> with
    /// <see cref="GradientBasedOptimizerOptions{T,TInput,TOutput}.MaxGradientNorm"/>
    /// at the canonical transformer-training value of <c>1.0</c>. AdamW is the
    /// canonical optimizer for transformer fine-tuning (Loshchilov &amp; Hutter
    /// 2019); the reference HuggingFace / PyTorch transformer recipes pair it
    /// with <c>torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)</c> after
    /// every backward. Without clipping, AdamW's first-step bias correction
    /// creates huge updates on randomly-initialised classifiers driven by
    /// CrossEntropyLoss + non-distribution targets — ODISE diverged from
    /// initial MSE 0.24 to 184.69 (a 770× explosion) under that exact pairing.
    /// Callers needing the unclipped behaviour can explicitly set
    /// <c>EnableGradientClipping = false</c>.
    /// </summary>
    public AdamWOptimizerOptions()
    {
        EnableGradientClipping = true;
        MaxGradientNorm = 1.0;
    }

    /// <summary>
    /// Copy constructor — required by the Options golden pattern so Clone()
    /// faithfully preserves every property. Without it, a Cloned model
    /// silently re-runs the default constructor and loses any customised
    /// hyperparameters.
    /// </summary>
    public AdamWOptimizerOptions(AdamWOptimizerOptions<T, TInput, TOutput> other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));

        CopyInheritedPropertiesFrom(other);

        // AdamW-specific options
        BatchSize = other.BatchSize;
        Beta1 = other.Beta1;
        Beta2 = other.Beta2;
        Epsilon = other.Epsilon;
        WeightDecay = other.WeightDecay;
        WeightDecayMask = other.WeightDecayMask?.Clone();
        ExcludeBiasFromWeightDecay = other.ExcludeBiasFromWeightDecay;
        IsBias = other.IsBias;
        LearningRateMask = other.LearningRateMask?.Clone();
        MaskParameters = other.MaskParameters;
        UseAMSGrad = other.UseAMSGrad;
        UseAdaptiveBetas = other.UseAdaptiveBetas;
        MinBeta1 = other.MinBeta1;
        MaxBeta1 = other.MaxBeta1;
        MinBeta2 = other.MinBeta2;
        MaxBeta2 = other.MaxBeta2;
        MomentStorage = other.MomentStorage;
        Int8MomentBlockSize = other.Int8MomentBlockSize;
        Int8MinQuantizedLength = other.Int8MinQuantizedLength;
    }

    /// <summary>
    /// Gets or sets the batch size for mini-batch gradient descent.
    /// </summary>
    /// <value>A positive integer, defaulting to 32.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The batch size controls how many examples the optimizer looks at
    /// before making an update to the model. The default of 32 is a good balance for AdamW.</para>
    /// </remarks>
    public int BatchSize { get; set; } = 32;

    /// <summary>
    /// Gets or sets the initial learning rate for the AdamW optimizer.
    /// </summary>
    /// <value>The learning rate, defaulting to 0.001.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> The learning rate controls how big each step is during training.
    /// AdamW typically uses similar learning rates to Adam (0.001 is a good starting point).
    /// For fine-tuning pre-trained models, smaller values like 2e-5 to 5e-5 are common.</para>
    /// </remarks>
    public override double InitialLearningRate { get; set; } = 0.001;

    /// <summary>
    /// Gets or sets the exponential decay rate for the first moment estimates (momentum).
    /// </summary>
    /// <value>The beta1 value, defaulting to 0.9.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Beta1 controls the momentum of the optimizer. A value of 0.9
    /// means the optimizer gives 90% weight to the previous gradient direction and 10% to the
    /// new gradient. Higher values make updates smoother but potentially slower to adapt.</para>
    /// </remarks>
    public double Beta1 { get; set; } = 0.9;

    /// <summary>
    /// Gets or sets the exponential decay rate for the second moment estimates (adaptive learning rate).
    /// </summary>
    /// <value>The beta2 value, defaulting to 0.999.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> Beta2 controls how the optimizer adapts the learning rate for each
    /// parameter based on historical gradient magnitudes. The default of 0.999 works well for most cases.</para>
    /// </remarks>
    public double Beta2 { get; set; } = 0.999;

    /// <summary>
    /// Gets or sets a small constant added to denominators to prevent division by zero.
    /// </summary>
    /// <value>The epsilon value, defaulting to 1e-8.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> This is a tiny safety value to prevent numerical issues.
    /// You rarely need to change this unless you experience NaN values during training.</para>
    /// </remarks>
    public double Epsilon { get; set; } = 1e-8;

    /// <summary>
    /// Gets or sets the weight decay coefficient (L2 penalty).
    /// </summary>
    /// <value>The weight decay coefficient, defaulting to 0.01.</value>
    /// <remarks>
    /// <para>
    /// Unlike L2 regularization in standard Adam, AdamW applies weight decay directly to the weights,
    /// not through the gradient. This decoupling leads to better generalization.
    /// </para>
    /// <para><b>For Beginners:</b> Weight decay is a regularization technique that prevents the model's
    /// weights from becoming too large, which helps prevent overfitting. A value of 0.01 is a good default.
    /// Increase it if your model overfits (training loss much lower than validation loss), decrease it
    /// if your model underfits (both losses are high).</para>
    /// </remarks>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>
    /// Gets or sets whether biases and normalization scales and shifts are left out of the weight decay.
    /// </summary>
    /// <value>False to decay every parameter (default, as PyTorch's AdamW does), true to leave them out.</value>
    /// <remarks>
    /// <para>
    /// Most published transformer recipes leave them out. In neural-network (tape) training they are the parameters of rank 1 or
    /// less. A flat parameter vector (the non-network <c>Optimize</c> path) has no tensors to tell them apart, so all of it is
    /// decayed there. True opts the optimizer out of fused compilation, for the same reason as <see cref="WeightDecayMask"/>.
    /// </para>
    /// <para><b>For Beginners:</b> Turn this on when a recipe says "no weight decay on biases and normalization layers".</para>
    /// </remarks>
    public bool ExcludeBiasFromWeightDecay { get; set; }

    /// <summary>With <see cref="ExcludeBiasFromWeightDecay"/>, biases a model stores with more than one dimension.</summary>
    internal Func<Tensor<T>, bool>? IsBias { get; set; }

    /// <summary>
    /// Gets or sets a per-parameter multiplier applied to the decay term, or <c>null</c> to decay
    /// every parameter equally.
    /// </summary>
    /// <value>A vector as long as the flat parameter vector, or <c>null</c>. Defaults to <c>null</c>.</value>
    /// <remarks>
    /// <para>
    /// <see cref="WeightDecay"/> is a single coefficient applied to the whole flat parameter vector, so
    /// there is otherwise no way to express "decay these parameters but not those". Published recipes
    /// routinely need exactly that: RecurrentGemma (Botev et al., 2024) Section 2 states "we do not
    /// apply weight decay to the parameters of the recurrent (RG-LRU) layers during training", and the
    /// usual transformer recipe exempts biases and normalization gains.
    /// </para>
    /// <para>
    /// Entries multiply the decay term elementwise: 1 decays normally, 0 exempts, and values in
    /// between scale it. The gradient update is untouched -- this is decoupled decay only.
    /// </para>
    /// <para>
    /// <b>Setting this opts the optimizer out of fused compilation.</b> The fused config carries decay
    /// as a single float, so a masked run cannot be expressed there; rather than let the compiled path
    /// silently decay parameters the eager path exempts,
    /// <c>TryGetFusedOptimizerConfig</c> declines when a mask is present.
    /// </para>
    /// <para><b>For Beginners:</b> Leave this null unless a recipe tells you some layers must not be
    /// decayed. Weight decay pulls weights toward zero, which helps most layers generalize but corrupts
    /// parameters whose value carries meaning rather than magnitude -- a recurrence's decay rate, for
    /// instance.</para>
    /// </remarks>
    public Vector<T>? WeightDecayMask
    {
        get => _weightDecayMask;
        set
        {
            if (value is not null)
            {
                var multipliers = ConversionsHelper.ToDoubles<T>(value.AsSpan());
                for (int i = 0; i < multipliers.Length; i++)
                {
                    double multiplier = multipliers[i];
                    if (double.IsNaN(multiplier) || double.IsInfinity(multiplier) || multiplier < 0.0 || multiplier > 1.0)
                    {
                        throw new ArgumentOutOfRangeException(
                            nameof(value),
                            $"Weight-decay mask entry {i} must be finite and in [0, 1]; got {multiplier}.");
                    }
                }
            }

            _weightDecayMask = value;
        }
    }

    private Vector<T>? _weightDecayMask;

    /// <summary>
    /// Gets or sets a per-parameter multiplier of the learning rate, or <c>null</c> to step every parameter at the same
    /// rate.
    /// </summary>
    /// <value>A vector as long as the flat parameter vector, or <c>null</c>. Defaults to <c>null</c>.</value>
    /// <remarks>
    /// <para>
    /// The multiplier scales the whole update of its parameter, the Adam step and the decoupled decay alike, as a
    /// PyTorch parameter group with its own learning rate does. Published recipes need it for layer-wise learning-rate
    /// decay and for components trained at their own rate: SAM 2 (Ravi et al., 2024, Table 12) trains its image encoder
    /// at 6e-5 and the rest at 3e-4, each Hiera block's rate decayed by 0.8 to 0.925 per block from the top.
    /// </para>
    /// <para>Entries must be finite and non-negative. Setting this opts the optimizer out of fused compilation, for the same
    /// reason as <see cref="WeightDecayMask"/>.</para>
    /// <para><b>For Beginners:</b> Leave this null unless a recipe trains some layers faster or slower than others.</para>
    /// </remarks>
    public Vector<T>? LearningRateMask
    {
        get => _learningRateMask;
        set
        {
            if (value is not null)
            {
                var multipliers = ConversionsHelper.ToDoubles<T>(value.AsSpan());
                for (int i = 0; i < multipliers.Length; i++)
                {
                    double multiplier = multipliers[i];
                    if (double.IsNaN(multiplier) || double.IsInfinity(multiplier) || multiplier < 0.0)
                    {
                        throw new ArgumentOutOfRangeException(
                            nameof(value),
                            $"Learning-rate mask entry {i} must be finite and non-negative; got {multiplier}.");
                    }
                }
            }

            _learningRateMask = value;
        }
    }

    private Vector<T>? _learningRateMask;

    /// <summary>
    /// Gets or sets the parameter tensors whose flattened concatenation <see cref="WeightDecayMask"/> and
    /// <see cref="LearningRateMask"/> describe, or <c>null</c> to read the masks positionally.
    /// </summary>
    /// <value>The parameters in mask order, or <c>null</c>. Defaults to <c>null</c>.</value>
    /// <remarks>
    /// <para>
    /// A tape step hands the optimizer only the parameters its loss reached: a branch the loss did not use gets no
    /// gradient and is left out. Read positionally, a mask then lines up with the wrong parameters (or not at all). With
    /// this set, each stepped parameter's entries are found by identity, so a step that reaches only some parameters still
    /// applies the right ones.
    /// </para>
    /// <para><b>For Beginners:</b> Set this whenever you set a mask for a model with optional branches; list the parameters
    /// in the order you built the mask.</para>
    /// </remarks>
    public IReadOnlyList<Tensor<T>>? MaskParameters { get; set; }

    /// <summary>
    /// Gets or sets whether to apply AMSGrad variant for improved convergence guarantees.
    /// </summary>
    /// <value>True to use AMSGrad variant, false for standard AdamW. Default: false</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> AMSGrad is a modification that maintains the maximum of past
    /// squared gradients rather than an exponential average. This can help in some cases where
    /// standard Adam/AdamW might not converge properly, though in practice the difference is often small.</para>
    /// </remarks>
    public bool UseAMSGrad { get; set; } = false;

    /// <summary>
    /// Gets or sets how the first and second moments are stored.
    /// </summary>
    /// <value><see cref="OptimizerMomentStorage.Float32"/> by default.</value>
    /// <remarks>
    /// <para><see cref="OptimizerMomentStorage.BFloat16"/> halves the moment memory and
    /// <see cref="OptimizerMomentStorage.Int8Blockwise"/> quarters it (bitsandbytes' <c>AdamW8bit</c>); the update math
    /// stays fp32. Supported for <c>float</c> models, without <see cref="UseAMSGrad"/> or a weight-decay mask. The same
    /// compressed state is kept on the GPU and on the CPU, so a run can move between them and resume from a checkpoint
    /// on either.</para>
    /// <para><b>For Beginners:</b> Use <c>Int8Blockwise</c> when a large model's optimizer state does not fit in memory.</para>
    /// </remarks>
    public OptimizerMomentStorage MomentStorage { get; set; } = OptimizerMomentStorage.Float32;

    /// <summary>
    /// Gets or sets the number of elements that share one scale in <see cref="OptimizerMomentStorage.Int8Blockwise"/>.
    /// </summary>
    /// <value>256 by default (bitsandbytes' block size).</value>
    /// <remarks>
    /// <para>Must be positive; a step throws <see cref="InvalidOperationException"/> otherwise.
    /// Used only with <see cref="OptimizerMomentStorage.Int8Blockwise"/>.</para>
    /// <para><b>For Beginners:</b> Each block shares a scale. Leave this at 256 unless measurements justify changing it.</para>
    /// </remarks>
    public int Int8MomentBlockSize { get; set; } = OptimizerMomentDefaults.BlockSize;

    /// <summary>
    /// Gets or sets the smallest tensor that gets 8-bit moments in <see cref="OptimizerMomentStorage.Int8Blockwise"/>;
    /// shorter tensors (biases, norms) keep 32-bit moments.
    /// </summary>
    /// <value>4096 by default (bitsandbytes' <c>min_8bit_size</c>).</value>
    /// <remarks>
    /// <para>Applies only with <see cref="OptimizerMomentStorage.Int8Blockwise"/>; shorter tensors retain 32-bit moments.</para>
    /// <para><b>For Beginners:</b> Small tensors save little memory when compressed. This keeps their moments at full precision.</para>
    /// </remarks>
    public int Int8MinQuantizedLength { get; set; } = OptimizerMomentDefaults.MinQuantizedLength;

    /// <summary>
    /// Gets or sets whether to automatically adjust the Beta parameters during training.
    /// </summary>
    /// <value>True to use adaptive betas (default), false otherwise.</value>
    /// <remarks>
    /// <para><b>For Beginners:</b> When enabled, the algorithm can automatically adjust how much it relies
    /// on past information based on training progress. This can help the optimizer adapt to different
    /// phases of learning.</para>
    /// </remarks>
    public bool UseAdaptiveBetas { get; set; } = false;

    /// <summary>
    /// Gets or sets the minimum allowed value for Beta1.
    /// </summary>
    /// <value>The minimum Beta1 value, defaulting to 0.8.</value>
    public double MinBeta1 { get; set; } = 0.8;

    /// <summary>
    /// Gets or sets the maximum allowed value for Beta1.
    /// </summary>
    /// <value>The maximum Beta1 value, defaulting to 0.999.</value>
    public double MaxBeta1 { get; set; } = 0.999;

    /// <summary>
    /// Gets or sets the minimum allowed value for Beta2.
    /// </summary>
    /// <value>The minimum Beta2 value, defaulting to 0.8.</value>
    public double MinBeta2 { get; set; } = 0.8;

    /// <summary>
    /// Gets or sets the maximum allowed value for Beta2.
    /// </summary>
    /// <value>The maximum Beta2 value, defaulting to 0.9999.</value>
    public double MaxBeta2 { get; set; } = 0.9999;
}
