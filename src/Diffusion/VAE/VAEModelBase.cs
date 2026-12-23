using AiDotNet.Attributes;
using AiDotNet.Engines;
using AiDotNet.Extensions;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Enums;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;

namespace AiDotNet.Diffusion.VAE;

/// <summary>
/// Base class for Variational Autoencoder (VAE) models used in latent diffusion.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class provides common functionality for all VAE implementations,
/// including encoding, decoding, sampling, and latent scaling operations.
/// </para>
/// <para>
/// <b>For Beginners:</b> This is the foundation for all VAE models in the library.
/// VAEs compress images to a small latent representation and decompress them back.
/// They are essential for efficient latent diffusion models like Stable Diffusion.
/// </para>
/// </remarks>
public abstract partial class VAEModelBase<T> : IRecordsUsedSeed, IVAEModel<T>, IOwnTrainingSetup<T>, IModelShape, ITrainingObjectiveGradientComputable<T>,
    AiDotNet.Interfaces.IStreamingModelSerializer,
    AiDotNet.Models.Parameters.IParameterManifestProvider,
    AiDotNet.Models.Parameters.IParameterSurfaceLifecycle, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>Exposes canonical registered state for device-side checkpoints.</summary>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        EnsureComponentsRegistered();
        return AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(
            this, typeof(VAEModelBase<T>), _parameterRegistry, GetParameters);
    }

    // --- declared state (ModelStateRegistry) ---
    // Identical in every model base because these bases are siblings over the same interfaces rather
    // than one hierarchy; the logic itself lives once in ModelStateRegistry/ModelStateEnvelope.

    /// <summary>State that is not a parameter vector, declared once and persisted by this base.</summary>
    private readonly AiDotNet.Models.ModelStateRegistry<T> _declaredState = new();
    private bool _declaredStateRegistered;

    /// <summary>
    /// Declare state here that the parameter vector does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children. Both halves of the payload are driven
    /// by the declaration, so they cannot drift.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    protected virtual void RegisterState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
    }
    /// <summary>Generated state declarations for fields declared across this model's hierarchy.</summary>
    /// <param name="state">The registry to declare into.</param>
    /// <remarks>
    /// Emitted by ModelStateGenerator into the partial model, so a model author declares nothing. The
    /// hand-written <c>RegisterState</c> beside it exists only for state the classifier genuinely
    /// cannot place; anything it CAN place belongs here, where it cannot be forgotten.
    /// </remarks>
    protected virtual void RegisterGeneratedState(AiDotNet.Models.ModelStateRegistry<T> state)
    {
        RegisterGeneratedStateCore(state);
    }

    /// <summary>The declared state, registered once and lazily so it runs after the constructor.</summary>
    protected AiDotNet.Models.ModelStateRegistry<T> DeclaredState
    {
        get
        {
            if (!_declaredStateRegistered)
            {
                _declaredStateRegistered = true;
                RegisterGeneratedState(_declaredState);
                RegisterState(_declaredState);
            }
            return _declaredState;
        }
    }
    /// <summary>
    /// Provides access to the hardware-accelerated tensor engine.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Random number generator for sampling operations.
    /// </summary>
    protected Random RandomGenerator;

    /// <summary>
    /// The loss function used for training.
    /// </summary>
    protected readonly ILossFunction<T> LossFunction;

    /// <summary>
    /// Gets or sets the Adam learning rate <see cref="Train"/> uses, read when its optimizer is first built.
    /// </summary>
    /// <remarks>1e-4 is the rate the previous training path hard-coded.</remarks>
    public double TrainingLearningRate { get; set; } = 1e-4;

    private double _klWeight = 1e-6;

    /// <summary>
    /// Gets or sets the weight of the KL term <c>KL(q(z|x) || N(0, I))</c> in the <see cref="Train"/> objective.
    /// </summary>
    /// <remarks>
    /// <para>
    /// <see cref="Train"/> minimizes the reconstruction loss of a decoded posterior SAMPLE plus this weight times the
    /// KL divergence of the posterior from the standard normal prior, summed over the latent and averaged over the
    /// batch: latent diffusion's autoencoder objective (Rombach et al. 2022, <c>LPIPSWithDiscriminator</c>, whose Stable
    /// Diffusion configs use <c>kl_weight</c> 1e-6, the default here).
    /// </para>
    /// <para>
    /// A deterministic autoencoder (<see cref="HasLearnedPosteriorVariance"/> false) has no posterior to sample or
    /// regularize, so it trains on the reconstruction of its encoding alone.
    /// </para>
    /// </remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is negative, NaN or infinite.</exception>
    public double KLWeight
    {
        get => _klWeight;
        set
        {
            if (double.IsNaN(value) || double.IsInfinity(value) || value < 0.0)
                throw new ArgumentOutOfRangeException(nameof(value), value, "The KL weight must be a finite non-negative number.");
            _klWeight = value;
        }
    }

    /// <summary>
    /// Whether <see cref="EncodeWithDistribution"/> returns a learned posterior log-variance. True for variational
    /// autoencoders (the default); a deterministic autoencoder that returns a constant zero log-variance overrides it to
    /// false, and <see cref="Train"/> then neither samples its latent nor adds a KL term.
    /// </summary>
    protected virtual bool HasLearnedPosteriorVariance => true;

    // The posterior of the last training forward, read by the training loss for its KL term.
    [Scratch]
    [KeepsActivation("Read by the training loss's KL term after ForwardForTraining returns, not by a manual backward; it is written only on the training path.")]
    private Tensor<T>? _trainingPosteriorMean;

    [Scratch]
    [KeepsActivation("Read by the training loss's KL term after ForwardForTraining returns, not by a manual backward; it is written only on the training path.")]
    private Tensor<T>? _trainingPosteriorLogVariance;

    /// <summary>The optimizer <see cref="Train"/> steps, built on first use; its moments are keyed by weight tensor.</summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _trainingOptimizer;

    /// <summary>
    /// Active feature indices used by the model.
    /// </summary>
    private HashSet<int> _activeFeatureIndices = new HashSet<int>();

    /// <summary>
    /// Whether tiling mode is enabled for memory-efficient processing.
    /// </summary>
    protected bool TilingEnabled;

    /// <summary>
    /// Compile host shared by Encode and Decode forward paths so VAE
    /// inference traces once and replays the compiled plan on subsequent
    /// calls. Mirrors the pattern in <see cref="AiDotNet.NeuralNetworks.NeuralNetworkBase{T}"/>
    /// and <see cref="AiDotNet.Diffusion.NoisePredictors.NoisePredictorBase{T}"/>.
    /// Each VAE instance gets one host with two compile-cache entries —
    /// one keyed on encoder input shape, one on decoder input shape — so
    /// repeated encode/decode at the same shape replays the cached plan
    /// with zero re-trace cost. Bumped on TilingEnabled / SlicingEnabled
    /// transitions because those change the layer graph the plan was
    /// captured against. (Workstream B from #1273.)
    /// </summary>
    private readonly AiDotNet.NeuralNetworks.CompiledModelHost<T> _encoderCompileHost
        = new AiDotNet.NeuralNetworks.CompiledModelHost<T>(modelIdentity: nameof(VAEModelBase<T>) + ".Encoder");
    private readonly AiDotNet.NeuralNetworks.CompiledModelHost<T> _decoderCompileHost
        = new AiDotNet.NeuralNetworks.CompiledModelHost<T>(modelIdentity: nameof(VAEModelBase<T>) + ".Decoder");
    private int _vaeStructureVersion;

    /// <summary>
    /// Routes <paramref name="eagerEncode"/> through the encoder compile
    /// host. First call at a given input shape traces and compiles; subsequent
    /// calls replay the compiled plan. Subclasses' <see cref="Encode"/>
    /// implementations should wrap their forward body with this helper.
    /// </summary>
    /// <param name="image">The caller's image. It is never written to.</param>
    /// <param name="eagerEncode">The eager encoder body. It must read its input ONLY from its argument, never from
    /// <paramref name="image"/>: while tracing, the argument is a host-owned copy, and the compiled plan's input leaf is
    /// the tensor the trace read.</param>
    /// <remarks>
    /// The plan records the tensor the trace reads as its input buffer, and every later replay copies the new input
    /// into that buffer (<c>SetInputs</c>). Tracing against the caller's own tensor therefore made each later encode at
    /// the same shape overwrite the first caller's image (issue #3011), so the trace and every replay run on a private
    /// copy.
    /// </remarks>
    protected Tensor<T> EncodeCompiled(Tensor<T> image, Func<Tensor<T>, Tensor<T>> eagerEncode)
        => RunCompiled(_encoderCompileHost, image, eagerEncode);

    // Runs the eager body on the tape, or through the compile host, whose trace reads a host-owned copy of the input.
    private Tensor<T> RunCompiled(AiDotNet.NeuralNetworks.CompiledModelHost<T> host, Tensor<T> input, Func<Tensor<T>, Tensor<T>> eager)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (eager is null) throw new ArgumentNullException(nameof(eager));
        if (IsRecordingGradients) return eager(input);
        return DetachPlanOutput(host.Predict(input, _vaeStructureVersion, eager));
    }

    private async System.Threading.Tasks.ValueTask<Tensor<T>> RunCompiledAsync(
        AiDotNet.NeuralNetworks.CompiledModelHost<T> host,
        Tensor<T> input,
        Func<Tensor<T>, Tensor<T>> eager,
        System.Threading.CancellationToken cancellationToken)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (eager is null) throw new ArgumentNullException(nameof(eager));
        // The host checks the token before running the callback; the tape branch bypasses the host, so check here.
        cancellationToken.ThrowIfCancellationRequested();
        if (IsRecordingGradients) return eager(input);
        var output = await host.PredictAsync(input, _vaeStructureVersion, eager, cancellationToken).ConfigureAwait(false);
        return DetachPlanOutput(output);
    }

    /// <summary>
    /// Whether a gradient tape is recording, in which case the eager forward must run on it.
    /// </summary>
    /// <remarks>
    /// The compiled plan replays off the tape and its output is cloned, which detaches it, so a training
    /// forward routed through it reached the loss with no path back to a single weight: every VAE gradient
    /// came out exactly zero. The noise predictors make the same test before their inference fast path.
    /// A compiled training plan's trace records no tape but differentiates what it traces, so it counts as
    /// recording too: through the inference plan, every fused VAE training step computed zero gradients and
    /// moved no weight.
    /// </remarks>
    private static bool IsRecordingGradients => AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>();

    /// <summary>
    /// Routes <paramref name="eagerDecode"/> through the decoder compile host. As with
    /// <see cref="EncodeCompiled"/>, the body must read its input only from its argument (a host-owned copy), so
    /// <paramref name="latent"/> is never written to.
    /// </summary>
    protected Tensor<T> DecodeCompiled(Tensor<T> latent, Func<Tensor<T>, Tensor<T>> eagerDecode)
        => RunCompiled(_decoderCompileHost, latent, eagerDecode);

    /// <summary>
    /// Returns a tensor the caller can safely RETAIN, copying when the compiled plan handed back its
    /// own resident output buffer.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A compiled plan is reused across calls: <c>CompiledModelHost.Predict</c> does
    /// <c>SetInputs(...)</c> then returns <c>plan.Execute()</c>, and that result IS the plan's resident
    /// output tensor, overwritten on the next call. For plumbing that consumes the result immediately —
    /// a diffusion denoiser's per-step forward — that is exactly right and a copy would be pure waste.
    /// </para>
    /// <para>
    /// Encode and Decode are different: they are public API returning a tensor the caller keeps. Without
    /// this copy, two decodes hand back THE SAME OBJECT, so a caller holding both holds one buffer twice.
    /// Measured before this fix: <c>ReferenceEquals(Decode(a), Decode(b))</c> was true and two latents
    /// differing by maxAbs 1.116 produced byte-identical images. That silently defeats any test that
    /// decodes more than once, which is why an untrained VAE round trip appeared to be
    /// information-free — it was aliasing, not the tanh saturation it was first attributed to.
    /// </para>
    /// <para>
    /// The copy is taken at THIS boundary rather than inside <c>CompiledModelHost</c> deliberately, so
    /// the per-step denoiser hot path keeps its zero-copy contract. Other
    /// <c>CompiledModelHost.Predict</c> consumers that retain their result need the same treatment.
    /// </para>
    /// </remarks>
    private static Tensor<T> DetachPlanOutput(Tensor<T> planOutput) => planOutput.Clone();

    /// <summary>
    /// Async overload of <see cref="EncodeCompiled"/>: the same host-owned input copy and detached output.
    /// </summary>
    protected System.Threading.Tasks.ValueTask<Tensor<T>> EncodeCompiledAsync(
        Tensor<T> image,
        Func<Tensor<T>, Tensor<T>> eagerEncode,
        System.Threading.CancellationToken cancellationToken = default) =>
        RunCompiledAsync(_encoderCompileHost, image, eagerEncode, cancellationToken);

    /// <summary>
    /// Async overload of <see cref="DecodeCompiled"/>: the same host-owned input copy and detached output.
    /// </summary>
    protected System.Threading.Tasks.ValueTask<Tensor<T>> DecodeCompiledAsync(
        Tensor<T> latent,
        Func<Tensor<T>, Tensor<T>> eagerDecode,
        System.Threading.CancellationToken cancellationToken = default) =>
        RunCompiledAsync(_decoderCompileHost, latent, eagerDecode, cancellationToken);

    /// <summary>
    /// Bump when the layer graph changes (tiling/slicing toggle, weight
    /// reassignment) so the compile host drops stale plans on the next
    /// EncodeCompiled / DecodeCompiled call.
    /// </summary>
    protected void InvalidateVAECompiledPlans()
    {
        _vaeStructureVersion++;
        _encoderCompileHost.Invalidate();
        _decoderCompileHost.Invalidate();
    }

    /// <summary>
    /// Whether slicing mode is enabled for sequential processing.
    /// </summary>
    protected bool SlicingEnabled;

    /// <inheritdoc />
    public abstract int InputChannels { get; }

    /// <inheritdoc />
    public abstract int LatentChannels { get; }

    /// <inheritdoc />
    public abstract int DownsampleFactor { get; }

    /// <inheritdoc />
    public abstract double LatentScaleFactor { get; }

    /// <summary>Components whose parameters belong to this VAE, in registration order.</summary>
    private readonly AiDotNet.Models.Parameters.ParameterComponentRegistry<T> _parameterRegistry = new();

    private bool _componentsRegistered;

    // Retained because a VAE may defer constructing its layer graph until the shared parameter
    // registry is first prepared. The thread-local construction scope can be changed by another
    // model between new VAE(seed) and that first use.
    private readonly int? _layerInitializationSeed;

    /// <summary>
    /// Declare this VAE's components here with <see cref="RegisterParameterComponent"/>.
    /// </summary>
    /// <remarks>
    /// Same contract as <c>DiffusionModelBase.RegisterComponents</c>: a hook rather than
    /// constructor code, so a component created late is still seen and field-initialisation order
    /// stops being something the author has to reason about.
    /// </remarks>
    protected virtual void RegisterComponents()
    {
    }

    protected virtual void RegisterGeneratedParameterComponents(
        AiDotNet.Models.Parameters.ParameterComponentRegistry<T> registry)
    {
    }

    private void EnsureComponentsRegistered()
    {
        if (_componentsRegistered) return;
        LayerInitializationSeedScope.ResetForModelConstruction(_layerInitializationSeed);
        _componentsRegistered = true;
        RegisterGeneratedParameterComponents(_parameterRegistry);
        RegisterComponents();
    }

    /// <summary>Declares a child component as part of this VAE's parameter surface.</summary>
    /// <remarks>Identity-based and idempotent; null is ignored.</remarks>
    protected void RegisterParameterComponent(
        IParameterSource<T>? component,
        [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(component))] string? componentExpression = null,
        [System.Runtime.CompilerServices.CallerMemberName] string? memberName = null)
        => _parameterRegistry.RegisterLegacy(GetType().FullName ?? GetType().Name,
            memberName, componentExpression, component);

    protected void RegisterParameterComponent(string stableId, IParameterSource<T>? component,
        AiDotNet.Models.Parameters.ParameterSlotRole role = AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
        => _parameterRegistry.Register(stableId, component, role);

    protected virtual void OnParametersRestored()
    {
    }

    /// <inheritdoc />
    public AiDotNet.Models.Parameters.ParameterLayoutSnapshot ParameterLayout
    {
        get { EnsureComponentsRegistered(); return _parameterRegistry.ParameterLayout; }
    }

    /// <inheritdoc />
    void AiDotNet.Models.Parameters.IParameterSurfaceLifecycle.PrepareParameterSurface(
        AiDotNet.Models.Parameters.ParameterSurfaceIntent intent)
    {
        EnsureComponentsRegistered();
        _parameterRegistry.PrepareParameterSurface(intent);
    }

    /// <inheritdoc />
    /// <remarks>
    /// Derived from the registered components in the order <see cref="GetParameters"/> emits them,
    /// so the count cannot disagree with the vector it describes.
    /// </remarks>
    public virtual long ParameterCount
    {
        get
        {
            EnsureComponentsRegistered();
            return _parameterRegistry.ParameterCount;
        }
    }

    /// <summary>
    /// Streams the VAE's registered parameter state in canonical stable-ID order without
    /// materialising a flat aggregate, mirroring PyTorch's
    /// <c>nn.Module.parameters()</c> generator pattern. The shared registry lifecycle prepares
    /// and materialises lazy sources before enumeration, so every VAE exposes the same complete
    /// surface through flat reads, chunk reads, cloning, and checkpointing without model-specific
    /// plumbing.
    /// </summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
    {
        EnsureComponentsRegistered();
        foreach (var chunk in GetParameterStateChunks())
            yield return chunk.Tensor;
    }

    /// <summary>
    /// Streaming counterpart to <see cref="SetParameters"/>: assigns the VAE's weights from per-tensor
    /// chunks supplied in the SAME order <see cref="GetParameterChunks"/> yields them. Default buffers
    /// the chunks into one flat <see cref="Vector{T}"/> and delegates to <see cref="SetParameters"/> —
    /// correct and back-compatible; a VAE is individually tractable (its weights fit a flat vector), so
    /// this bounded buffer is not the foundation-scale OOM path (that is the billion-parameter noise
    /// predictor, which streams per-tensor). Subclasses with separable encoder/decoder stores may
    /// override to stay fully flat-free on the write side too.
    /// </summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));
        EnsureComponentsRegistered();
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(VAEModelBase<T>), chunks, _parameterRegistry, SetParameters, OnParametersRestored);
    }

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => ParameterCount > 0;
    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;


    /// <inheritdoc />
    public virtual bool SupportsTiling => false;

    /// <inheritdoc />
    public virtual bool SupportsSlicing => false;

    /// <inheritdoc />
    public ILossFunction<T> DefaultLossFunction => LossFunction;

    /// <summary>
    /// Initializes a new instance of the VAEModelBase class.
    /// </summary>
    /// <param name="lossFunction">Optional custom loss function. Defaults to MSE.</param>
    /// <param name="seed">Optional random seed for reproducibility.</param>
    protected VAEModelBase(ILossFunction<T>? lossFunction = null, int? seed = null)
    {
        // With no seed from anywhere, the autoencoder draws one and records it.
        int usedSeed = AiDotNet.Helpers.FitSeed.Choose(seed ?? LayerInitializationSeedScope.AmbientFallbackSeed);
        UsedSeed = usedSeed;
        _layerInitializationSeed = usedSeed;
        LayerInitializationSeedScope.ResetForModelConstruction(_layerInitializationSeed);
        LossFunction = lossFunction ?? new MeanSquaredErrorLoss<T>();
        RandomGenerator = RandomHelper.CreateSeededRandom(usedSeed);
    }

    #region IVAEModel<T> Implementation

    /// <inheritdoc />
    public abstract Tensor<T> Encode(Tensor<T> image, bool sampleMode = true);

    /// <inheritdoc />
    public abstract (Tensor<T> Mean, Tensor<T> LogVariance) EncodeWithDistribution(Tensor<T> image);

    /// <inheritdoc />
    public abstract Tensor<T> Decode(Tensor<T> latent);

    /// <inheritdoc />
    public virtual Tensor<T> Sample(Tensor<T> mean, Tensor<T> logVariance, int? seed = null)
    {
        // Reparameterization trick: z = mean + std * epsilon
        // std = exp(0.5 * logVariance)

        // Inference RNG: when no explicit seed is given, use a STABLE seed (not the
        // advancing RandomGenerator) so repeated Sample(sameInput) calls reproduce —
        // the determinism contract. VAEModelBase doesn't derive from DiffusionModelBase,
        // so the stable seed is inlined here. (Training paths use RandomGenerator directly.)
        var rng = RandomHelper.CreateSeededRandom(seed ?? 0);
        var epsilon = SampleNoise(mean._shape, rng);

        // std = exp(0.5 * logVar); z = mean + std * epsilon
        var std = Engine.TensorExp(Engine.TensorMultiplyScalar(logVariance, NumOps.FromDouble(0.5)));
        return Engine.TensorAdd(mean, Engine.TensorMultiply(std, epsilon));
    }

    /// <summary>
    /// Splits an encoder's posterior moments <c>[batch, 2 * latentChannels, ...]</c> into the mean (channels
    /// <c>[0, L)</c>) and log-variance (channels <c>[L, 2L)</c>) of every item, as diffusers'
    /// <c>DiagonalGaussianDistribution</c> does with <c>torch.chunk(parameters, 2, dim=1)</c>.
    /// </summary>
    /// <param name="moments">The moments: <c>[batch, 2L, ...]</c> (rank 4 or more), or an unbatched <c>[2L, H, W]</c>.</param>
    /// <returns>The mean and the log-variance, each with <c>L</c> channels.</returns>
    /// <remarks>
    /// The split is per item along the channel axis. Splitting the flat buffer in half instead is the channel split
    /// only for a batch of one: for two items, "mean" was item 0's mean and log-variance and "log-variance" was item 1.
    /// </remarks>
    protected (Tensor<T> Mean, Tensor<T> LogVariance) SplitPosteriorMoments(Tensor<T> moments)
    {
        if (moments is null) throw new ArgumentNullException(nameof(moments));
        var shape = moments.Shape.ToArray();
        if (shape.Length < 3)
            throw new ArgumentException($"Posterior moments need a channel axis and spatial axes; got rank {shape.Length}.", nameof(moments));
        int axis = shape.Length >= 4 ? 1 : 0;
        if (shape[axis] % 2 != 0)
            throw new ArgumentException($"Posterior moments need an even channel count (mean and log-variance); got {shape[axis]}.", nameof(moments));
        int half = shape[axis] / 2;
        var start = new int[shape.Length];
        var length = (int[])shape.Clone();
        length[axis] = half;
        var mean = Engine.TensorSlice(moments, start, length);
        start[axis] = half;
        var logVariance = Engine.TensorSlice(moments, start, length);
        return (mean, logVariance);
    }

    private LatentNormalizationOptions? _latentNormalization;

    /// <summary>
    /// Gets how the latents are scaled for the diffusion network: the settings given to the constructor or read from the
    /// file this VAE was loaded from.
    /// </summary>
    /// <value>A copy; changing it does not change the VAE.</value>
    public virtual LatentNormalizationOptions LatentNormalization =>
        new(_latentNormalization ?? new LatentNormalizationOptions()) { ScaleFactor = LatentScaleFactor };

    /// <summary>The scale of the normalization, or null when only the VAE's own scale applies.</summary>
    private protected double? NormalizationScale => _latentNormalization?.ScaleFactor;

    /// <summary>
    /// The scale the model that built this VAE used up to 0.237.0, for files of its weights alone, which name none. Null for a
    /// VAE of the caller's own.
    /// </summary>
    internal double? FormerLatentScale { get; set; }

    /// <summary>Whether the current normalization was read from a file.</summary>
    internal bool NormalizationIsFromFile { get; set; }

    /// <summary>Sets the normalization; a constructor calls it once its latent channels are set.</summary>
    internal void UseLatentNormalization(LatentNormalizationOptions? normalization)
    {
        normalization?.Validate(LatentChannels);
        _latentNormalization = normalization is null ? null : new LatentNormalizationOptions(normalization);
    }

    /// <inheritdoc />
    public virtual Tensor<T> ScaleLatent(Tensor<T> latent)
    {
        if (latent is null) throw new ArgumentNullException(nameof(latent));
        if (_latentNormalization is { HasOffsetsOrDeviations: true } normalization)
        {
            if (Offset(normalization) is { } offset)
                latent = Engine.TensorSubtract(latent, PerChannel(offset, normalization.PatchSize, latent));
            if (normalization.ChannelStandardDeviations is { } deviations)
                latent = Engine.TensorMultiply(latent,
                    PerChannel(deviations.Select(deviation => 1.0 / deviation).ToArray(), normalization.PatchSize, latent));
        }

        return Engine.TensorMultiplyScalar(latent, NumOps.FromDouble(LatentScaleFactor));
    }

    /// <inheritdoc />
    public virtual Tensor<T> UnscaleLatent(Tensor<T> latent)
    {
        if (latent is null) throw new ArgumentNullException(nameof(latent));
        latent = Engine.TensorMultiplyScalar(latent, NumOps.FromDouble(1.0 / LatentScaleFactor));
        if (_latentNormalization is { HasOffsetsOrDeviations: true } normalization)
        {
            if (normalization.ChannelStandardDeviations is { } deviations)
                latent = Engine.TensorMultiply(latent, PerChannel(deviations, normalization.PatchSize, latent));
            if (Offset(normalization) is { } offset)
                latent = Engine.TensorAdd(latent, PerChannel(offset, normalization.PatchSize, latent));
        }

        return latent;
    }

    private double[]? Offset(LatentNormalizationOptions normalization)
    {
        if (normalization.ChannelMeans is { } means) return means.Select(mean => mean + normalization.ShiftFactor).ToArray();
        return normalization.ShiftFactor == 0.0
            ? null
            : Enumerable.Repeat(normalization.ShiftFactor, LatentChannels * normalization.PatchSize * normalization.PatchSize).ToArray();
    }

    // Values per channel and position in the patch, repeated over the latent's height and width. The channels are the first
    // axis of [C, H, W] and the second of [B, C, H, W] and [B, C, F, H, W].
    private Tensor<T> PerChannel(double[] values, int patch, Tensor<T> latent)
    {
        int rank = latent.Rank, axis = rank == 3 ? 0 : 1;
        if (rank < 3 || latent.Shape[axis] != LatentChannels)
            throw new ArgumentException(
                $"A latent of this VAE has {LatentChannels} channels, on axis {axis} of [{string.Join(", ", latent._shape)}].", nameof(latent));
        int height = latent.Shape[rank - 2], width = latent.Shape[rank - 1];
        if (height % patch != 0 || width % patch != 0)
            throw new ArgumentException(
                $"The latent's height and width must be multiples of {patch}; got {height} x {width}.", nameof(latent));

        var shape = Enumerable.Repeat(1, rank).ToArray();
        shape[axis] = LatentChannels;
        int rows = patch == 1 ? 1 : height, columns = patch == 1 ? 1 : width;
        shape[rank - 2] = rows;
        shape[rank - 1] = columns;
        var repeated = new double[LatentChannels * rows * columns];
        for (int i = 0; i < repeated.Length; i++)
        {
            int channel = i / (rows * columns), row = i / columns % rows, column = i % columns;
            repeated[i] = values[(channel * patch + row % patch) * patch + column % patch];
        }

        return Engine.TensorBroadcastTo(new Tensor<double>(shape, new Vector<double>(repeated)).Cast<T>(), latent._shape);
    }

    /// <inheritdoc />
    public virtual void SetTilingEnabled(bool enabled)
    {
        if (enabled && !SupportsTiling)
            throw new NotSupportedException("This VAE does not support tiling mode.");
        // Tiling changes how Encode/Decode partition the input across the
        // layer graph; an already-compiled plan was traced against the
        // pre-toggle layout and would replay against the wrong graph.
        // Drop any cached plan when the mode actually changes.
        if (TilingEnabled != enabled)
            InvalidateVAECompiledPlans();
        TilingEnabled = enabled;
    }

    /// <inheritdoc />
    public virtual void SetSlicingEnabled(bool enabled)
    {
        if (enabled && !SupportsSlicing)
            throw new NotSupportedException("This VAE does not support slicing mode.");
        // Same rationale as SetTilingEnabled: slicing changes the layer
        // graph the compile cache captured.
        if (SlicingEnabled != enabled)
            InvalidateVAECompiledPlans();
        SlicingEnabled = enabled;
    }

    #endregion

    #region IModel<Tensor<T>, Tensor<T>, ModelMetadata<T>> Implementation

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// One Adam step on the gradient tape: the loss function's reconstruction loss of
    /// <see cref="ForwardForTraining"/>, differentiated through every registered weight.
    /// </para>
    /// <para>
    /// This used to go through <see cref="ComputeGradients"/>, whose exact path needs
    /// <see cref="SupportsExactGradients"/>. No VAE sets it, so every VAE trained on a three-sample SPSA
    /// estimate over all of its weights at once, and <see cref="ComputeGradientsWithTape"/> was never called.
    /// </para>
    /// </remarks>
    public virtual void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        ThrowIfDisposed();
        if (input is null)
            throw new ArgumentNullException(nameof(input));
        if (expectedOutput is null)
            throw new ArgumentNullException(nameof(expectedOutput));

        // One step on the shared fused session: the compiled plan when it applies (CPU or GPU), the eager tape with
        // this optimizer otherwise. Lazily shaped weights are resolved first by a forward outside the tape, since a
        // plan holds only the tensors that exist when it is built.
        var parameters = LiveWeightTensors();
        if (parameters.Length == 0)
        {
            using (new NoGradScope<T>())
                ForwardForTraining(input);
            parameters = LiveWeightTensors();
        }
        if (parameters.Length == 0)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} exposes no live weight tensors to train; register its layers as parameter components.");
        }

        var lossFunction = LossFunction;
        var stepper = _tapeStepper ??= new AiDotNet.Training.TapeTrainingStepper<T>(this);
        _lastTrainingLoss = stepper.Step(new AiDotNet.Training.FusedTrainingStepRequest<T>
        {
            Layers = Array.Empty<ITrainableLayer<T>>(),
            Input = input,
            Target = expectedOutput,
            Forward = ForwardForTraining,
            ComputeLoss = TrainingLoss,
            Optimizer = GetOrCreateTrainingOptimizer(),
            ExtraParameters = parameters,
        });
    }

    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateTrainingOptimizer()
        => _trainingOptimizer ??= new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            model: null,
            options: new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                InitialLearningRate = TrainingLearningRate,
                // Latent diffusion's autoencoder.py trains with betas (0.5, 0.9), and its configs clip no gradient.
                Beta1 = 0.5,
                Beta2 = 0.9,
                Epsilon = 1e-8,
                EnableGradientClipping = false,
                UseAdaptiveBetas = false,
                UseAdaptiveLearningRate = false,
                UseAMSGrad = false,
            });

    private T _lastTrainingLoss = MathHelper.GetNumericOperations<T>().Zero;

    bool IOwnTrainingSetup<T>.DeclaresTrainingOptimizer => false;

    bool IOwnTrainingSetup<T>.HasValidationScore => true;

    IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> IOwnTrainingSetup<T>.ResolveTrainingOptimizer()
        => GetOrCreateTrainingOptimizer();

    T IOwnTrainingSetup<T>.GetLastLoss() => _lastTrainingLoss;

    void IOwnTrainingSetup<T>.EndTrainingEpoch(T epochLoss)
        => (_trainingOptimizer as GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)?.OnEpochEnd(
            MathHelper.GetNumericOperations<T>().ToDouble(epochLoss));

    private AiDotNet.Training.TapeTrainingStepper<T>? _tapeStepper;

    /// <summary>Training steps run on the fused compiled plan.</summary>
    internal int FusedTrainingStepCount => _tapeStepper?.FusedStepCount ?? 0;

    /// <summary>Training steps run on the eager tape.</summary>
    internal int EagerTrainingStepCount => _tapeStepper?.EagerStepCount ?? 0;

    // The weight tensors training updates in place: every writable chunk of the parameter registry.
    private Tensor<T>[] LiveWeightTensors()
    {
        EnsureComponentsRegistered();
        return _parameterRegistry.GetParameterStateChunks()
            .Where(chunk => chunk.IsWritableInPlace)
            .Select(chunk => chunk.Tensor)
            .ToArray();
    }

    /// <summary>
    /// Records the deterministic forward (the posterior mean decoded, as <see cref="Predict"/> computes it) and the loss on
    /// a tape and returns the gradient of every live registered weight.
    /// </summary>
    /// <remarks>
    /// The weights are collected after the forward, which is when a lazy layer allocates them. Only chunks that
    /// ARE the stored weight take part; a detached copy would receive a gradient the step could not apply.
    /// </remarks>
    private (Tensor<T>[] Parameters, Dictionary<Tensor<T>, Tensor<T>> Gradients, T Loss) TapeGradients(
        Tensor<T> input,
        Tensor<T> target,
        ILossFunction<T> lossFunction,
        bool trainingObjective = false)
    {
        using var tape = new GradientTape<T>();
        // By default the gradient of lossFunction(Predict(input), target), as IGradientComputable.ComputeGradients
        // documents: the posterior mean decoded, no KL term. Train's objective decodes a fresh posterior sample, so
        // taking it there made the result a random function of the weights (0.0101 against a central difference of
        // 0.0263 on one weight) and advanced the model's generator from a call that must leave the model unchanged.
        // The training objective (Train's: sampled posterior plus KL) is asked for explicitly, through
        // ITrainingObjectiveGradientComputable.
        var loss = trainingObjective
            ? TrainingLoss(ForwardForTraining(input), target, lossFunction)
            : lossFunction.ComputeTapeLoss(Decode(Encode(input, sampleMode: false)), target);

        EnsureComponentsRegistered();
        var parameters = _parameterRegistry.GetParameterStateChunks()
            .Where(chunk => chunk.IsWritableInPlace)
            .Select(chunk => chunk.Tensor)
            .ToArray();
        if (parameters.Length == 0)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} exposes no live weight tensors to train; register its layers as parameter components.");
        }

        var gradients = tape.ComputeGradients(loss, parameters);
        return (parameters, gradients, loss.Length > 0 ? loss[0] : NumOps.Zero);
    }

    /// <inheritdoc />
    public virtual Tensor<T> Predict(Tensor<T> input)
    {
        ThrowIfDisposed();
        // Suppress tape recording during inference
        using var _ = new NoGradScope<T>();
        var latent = Encode(input, sampleMode: false);
        return Decode(latent);
    }

    /// <inheritdoc />
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = GetType().Name,
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount,
            Description = $"VAE with {ParameterCount} parameters, {InputChannels} input channels, " +
                          $"{LatentChannels} latent channels, {DownsampleFactor}x downsampling."
        };
    }

    #endregion

    #region IParameterizable<T, Tensor<T>, Tensor<T>> Implementation

    /// <inheritdoc />
    /// <remarks>Concatenates the registered components in registration order.</remarks>
    public virtual Vector<T> GetParameters()
    {
        EnsureComponentsRegistered();
        return _parameterRegistry.GetParameters();
    }

    /// <inheritdoc />
    /// <remarks>The exact inverse of <see cref="GetParameters"/>, slicing by each component's own
    /// vector length rather than by its count.</remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        EnsureComponentsRegistered();
        if (!_parameterRegistry.HasComponents)
        {
            if (parameters.Length == 0) return;
            throw new ArgumentException(
                $"{GetType().Name} has no registered parameter components, but was given " +
                $"{parameters.Length} parameters.", nameof(parameters));
        }

        _parameterRegistry.SetParameters(parameters);
        OnParametersRestored();
    }

    /// <summary>
    /// COW clone lever (#1624): shares each trainable weight tensor's STORAGE with <paramref name="source"/>
    /// via the global <see cref="AiDotNet.Helpers.CopyOnWriteCloneHelper"/> (O(1)-until-write), instead of
    /// the flat <c>GetParameters()</c> → <c>SetParameters()</c> round-trip that materializes the entire VAE
    /// a second time — the source of large-VAE <c>Clone()</c> OOMs. Returns <c>false</c> (leaving this VAE
    /// untouched) if the trainable-layer structure doesn't line up 1:1, so the caller falls back to the
    /// eager flat copy.
    /// </summary>
    protected bool TryShareParametersFrom(VAEModelBase<T> source)
    {
        bool shared = AiDotNet.Helpers.CopyOnWriteCloneHelper.TryShareTrainableParameters<T>(
            source, this, out AiDotNet.Helpers.CopyOnWriteShareStatus status, out string mismatch);
        if (status == AiDotNet.Helpers.CopyOnWriteShareStatus.AliasedLayerGraph)
            throw new InvalidOperationException(
                $"Clone configuration for {GetType().Name} retained source-owned layers: {mismatch}.");
        return shared || status == AiDotNet.Helpers.CopyOnWriteShareStatus.BothGraphsEmpty;
    }

    /// <inheritdoc />
    public virtual IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        var clone = (VAEModelBase<T>)Clone();
        clone.SetParameters(parameters);
        return clone;
    }

    #endregion

    #region IModelSerializer Implementation

    /// <inheritdoc />
    /// <remarks>
    /// A VAE whose payload cannot fit in one byte array (more than ~2 GB) throws
    /// <see cref="NotSupportedException"/>; save it with <see cref="SaveModel"/> or
    /// <see cref="Serialize(Stream)"/>, which stream the same bytes.
    /// </remarks>
    public virtual byte[] Serialize()
    {
        ThrowIfDisposed();
        ModelPersistenceGuard.EnforceBeforeSerialize();
        // Describe-only, so measuring the size never allocates the weights being measured.
        if (ParameterLayout.ParameterCount is long scalars)
            AiDotNet.Helpers.StreamingModelPersistence.ThrowIfTooLargeForArray(
                this, scalars * AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.WriteWidth);
        return AiDotNet.Helpers.StreamingModelPersistence.ToByteArray(this, WriteSerializedPayload);
    }

    /// <inheritdoc />
    public virtual void Serialize(Stream destination)
    {
        ThrowIfDisposed();
        AiDotNet.Helpers.StreamingModelPersistence.RequireWritable(destination, nameof(destination));
        ModelPersistenceGuard.EnforceBeforeSerialize();
        WriteSerializedPayload(destination);
    }

    /// <inheritdoc />
    public virtual void Deserialize(Stream source)
    {
        ThrowIfDisposed();
        AiDotNet.Helpers.StreamingModelPersistence.RequireReadableSeekable(source, nameof(source));
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        ReadSerializedPayload(source);
    }

    private void WriteSerializedPayload(Stream destination)
    {
        SaveState(destination);
        AiDotNet.Models.ModelStateEnvelope.AppendOwned(DeclaredState, destination);
    }

    private void ReadSerializedPayload(Stream payload)
    {
        // Applies the declared-state trailer, then reads the state in front of it through a window that ends
        // where the trailer begins -- what the array form did by copying the payload without its trailer.
        long innerLength = AiDotNet.Models.ModelStateEnvelope.ReadOwned(DeclaredState, payload, restoreAfterParameters: null);
        using var window = new AiDotNet.Helpers.PayloadWindowStream(payload, 0, innerLength);
        LoadState(window);
    }

    /// <inheritdoc />
    public virtual void Deserialize(byte[] data)
    {
        ThrowIfDisposed();
        if (data is null) throw new ArgumentNullException(nameof(data));
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        using var stream = new MemoryStream(data, writable: false);
        ReadSerializedPayload(stream);
    }

    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        // VAE input is [Channels, Height, Width] where H/W are dynamic
        return new[] { InputChannels, -1, -1 };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        // Predict() returns Decode(Encode(input)), which is in input space [C, H, W]
        return new[] { InputChannels, -1, -1 };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        // Height and Width dimensions (indices 1,2) are dynamic
        return new DynamicShapeInfo
        {
            DynamicInputDimensions = new[] { 1, 2 },
            DynamicOutputDimensions = new[] { 1, 2 }
        };
    }


    /// <inheritdoc />
    public virtual void SaveModel(string filePath)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        ModelPersistenceGuard.EnforceBeforeSerialize();
        AiDotNet.Helpers.StreamingModelPersistence.SaveToFile(
            filePath, this, GetInputShape(), GetOutputShape(), GetDynamicShapeInfo(),
            AiDotNet.Helpers.StreamingModelPersistence.SelectWriter(this, WriteSerializedPayload));
    }

    /// <inheritdoc />
    public virtual void LoadModel(string filePath)
    {
        ThrowIfDisposed();
        if (string.IsNullOrWhiteSpace(filePath))
        {
            throw new ArgumentException("File path cannot be null or empty.", nameof(filePath));
        }

        // A legacy file without an AIMF header is all payload.
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        AiDotNet.Helpers.StreamingModelPersistence.LoadFromFile(filePath, allowHeaderless: true,
            AiDotNet.Helpers.StreamingModelPersistence.SelectReader(this, ReadSerializedPayload));
    }

    #endregion

    #region ICheckpointableModel Implementation

    // Format 1 had no architecture revision; format 2 records it after the version. Format 3 adds the seed after the weights.
    // Format 4 records the whole latent normalization, of which the earlier ones only have the scale.
    private const int StateFormatVersion = 4;

    /// <summary>
    /// The revision of this VAE's layer layout, recorded in every checkpoint. A VAE whose layers change in a way the
    /// sizes in the checkpoint header cannot show (a different kernel, stride or block, with the same channel counts and
    /// downsample factor) raises it, so a checkpoint of the old layout is refused by name instead of failing on a
    /// parameter-count mismatch, or loading into the wrong tensors when the counts happen to agree.
    /// </summary>
    /// <remarks>Checkpoints written before revisions were recorded are revision 1.</remarks>
    protected virtual int ArchitectureRevision => 1;

    /// <summary>What changed in the current <see cref="ArchitectureRevision"/>, quoted when an older checkpoint is refused.</summary>
    protected virtual string ArchitectureRevisionNote => string.Empty;

    /// <inheritdoc />
    public virtual void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);

        writer.Write(StateFormatVersion);
        writer.Write(ArchitectureRevision);

        // Save architecture info
        writer.Write(InputChannels);
        writer.Write(LatentChannels);
        writer.Write(DownsampleFactor);
        writer.Write(LatentScaleFactor);
        LatentNormalization.Write(writer);

        // Per-tensor, not GetParameters(): the flat vector is a second resident copy of every weight and
        // cannot exist past int.MaxValue scalars.
        AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.Write(writer, GetParameterChunks());
        writer.Write(UsedSeed.HasValue);
        if (UsedSeed is int seed) writer.Write(seed);
        writer.Flush();
        stream.Flush();
    }

    /// <inheritdoc />
    public virtual void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);

        var version = reader.ReadInt32();
        if (version is < 1 or > StateFormatVersion)
            throw new InvalidOperationException($"Unsupported model version: {version}");
        int savedRevision = version == 1 ? 1 : reader.ReadInt32();
        if (savedRevision != ArchitectureRevision)
        {
            string note = string.IsNullOrEmpty(ArchitectureRevisionNote) ? string.Empty : " " + ArchitectureRevisionNote;
            throw new InvalidOperationException(
                $"This {GetType().Name} checkpoint was written by revision {savedRevision} of its architecture; this build " +
                $"is revision {ArchitectureRevision}, whose layers differ, so its weights cannot be loaded.{note}");
        }

        // Read and validate architecture info
        var savedInputChannels = reader.ReadInt32();
        var savedLatentChannels = reader.ReadInt32();
        var savedDownsampleFactor = reader.ReadInt32();
        // A file belongs to the normalization it was trained with, whatever this VAE was built with. Before format 4 that was
        // a scale alone.
        double savedScale = reader.ReadDouble();
        var savedNormalization = version >= 4
            ? LatentNormalizationOptions.Read(reader)
            : new LatentNormalizationOptions { ScaleFactor = savedScale };

        if (savedInputChannels != InputChannels || savedLatentChannels != LatentChannels ||
            savedDownsampleFactor != DownsampleFactor)
        {
            throw new InvalidOperationException(
                $"Architecture mismatch: saved ({savedInputChannels}, {savedLatentChannels}, {savedDownsampleFactor}) " +
                $"vs current ({InputChannels}, {LatentChannels}, {DownsampleFactor}).");
        }

        // A payload written before the per-tensor block opens with the flat vector LENGTH, never negative.
        int parameterMarker = reader.ReadInt32();
        if (parameterMarker == AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.Marker)
            SetParameterChunks(AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.ReadAfterMarker(reader));
        else if (parameterMarker < 0)
            throw new InvalidOperationException($"Unsupported parameter payload marker: {parameterMarker}.");
        else
            SetParameters(AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.ReadLegacyFlatBody(reader, parameterMarker));
        UseLatentNormalization(savedNormalization);
        NormalizationIsFromFile = true;

        // Older direct checkpoints carry no seed. Never attribute loaded weights to the receiver's constructor.
        UsedSeed = version >= 3 && reader.ReadBoolean() ? reader.ReadInt32() : null;
    }

    #endregion

    #region IFeatureAware Implementation

    /// <summary>
    /// Ensures active feature indices are initialized with default values if empty.
    /// </summary>
    private void EnsureActiveFeatureIndicesInitialized()
    {
        if (_activeFeatureIndices.Count == 0 && ParameterCount > 0)
        {
            for (int i = 0; i < ParameterCount; i++)
            {
                _activeFeatureIndices.Add(i);
            }
        }
    }

    /// <inheritdoc />
    public virtual IEnumerable<int> GetActiveFeatureIndices()
    {
        EnsureActiveFeatureIndicesInitialized();
        return _activeFeatureIndices;
    }

    /// <inheritdoc />
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
    {
        _activeFeatureIndices = new HashSet<int>(featureIndices);
    }

    /// <inheritdoc />
    public virtual bool IsFeatureUsed(int featureIndex)
    {
        EnsureActiveFeatureIndicesInitialized();
        return _activeFeatureIndices.Contains(featureIndex);
    }

    #endregion

    #region IFeatureImportance<T> Implementation

    /// <inheritdoc />
    public virtual Dictionary<string, T> GetFeatureImportance()
    {
        var importance = new Dictionary<string, T>();
        var uniformImportance = NumOps.FromDouble(1.0 / Math.Max(1, ParameterCount));

        for (int i = 0; i < ParameterCount; i++)
        {
            importance[$"param_{i}"] = uniformImportance;
        }

        return importance;
    }

    #endregion

    #region ICloneable<IFullModel<T, Tensor<T>, Tensor<T>>> Implementation

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// No longer abstract. Declaring it abstract here is what produced 267 hand-written DeepCopy and
    /// Clone pairs across this family -- one per model, each re-listing the constructor arguments
    /// its type happens to take. The clone plan records that constructor at compile time, so the
    /// rebuild is the same code for every model and a new argument cannot be forgotten in 266 places.
    /// </para>
    /// <para>
    /// Configuration is rebuilt, learned state is carried through the model's own Serialize and
    /// Deserialize -- the public, overridable pair, so a model that persists something extra keeps
    /// it. The guard is told this is an internal operation because a clone is not a save.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, Tensor<T>, Tensor<T>> DeepCopy()
    {
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[] state = Serialize();
            var copy = (VAEModelBase<T>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);
            copy.Deserialize(state);
            copy.FormerLatentScale = FormerLatentScale;
            copy.NormalizationIsFromFile = NormalizationIsFromFile;
            return copy;
        }
    }

    /// <inheritdoc />
    IFullModel<T, Tensor<T>, Tensor<T>> ICloneable<IFullModel<T, Tensor<T>, Tensor<T>>>.Clone()
    {
        return Clone();
    }

    /// <summary>
    /// Creates a deep copy of the VAE model.
    /// </summary>
    /// <returns>A new instance with the same parameters.</returns>
    public virtual IVAEModel<T> Clone() => (IVAEModel<T>)DeepCopy();

    #endregion

    #region IGradientComputable<T, Tensor<T>, Tensor<T>> Implementation

    /// <inheritdoc />
    public virtual Vector<T> ComputeGradients(Tensor<T> input, Tensor<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (input == null)
            throw new ArgumentNullException(nameof(input));
        if (target == null)
            throw new ArgumentNullException(nameof(target));

        var effectiveLossFunction = lossFunction ?? LossFunction;

        // Primary path: tape-recorded forward + layer-level backprop. ForwardForTraining
        // runs encode+decode without suppressing tape recording so the per-layer caches
        // populate. We then push the loss derivative back through the layer chain via
        // BackpropagateLossGradient, and finally read accumulated gradients via the
        // concrete VAE's GetParameterGradients override.
        //
        // Capability gate: subclasses opt out of exact gradients by overriding
        // SupportsExactGradients => false. Routing the choice through a non-throwing
        // capability flag is cleaner than catching NotSupportedException and avoids
        // exception-driven control flow on the hot training path.
        if (SupportsExactGradients)
        {
            var predicted = ForwardForTraining(input);

            var lossGrad = effectiveLossFunction.ComputeGradient(
                predicted.ToVector(), target.ToVector());
            var lossGradTensor = new Tensor<T>(predicted._shape, lossGrad);

            BackpropagateLossGradient(lossGradTensor);

            var gradients = GetParameterGradients();
            // Trust the subclass's exact gradients — we already gated entry to this
            // branch on SupportsExactGradients == true. A heuristic that rejected
            // "all-zero in the first 100 entries" silently dropped valid converged
            // gradients (zero IS a valid exact gradient at convergence) and sparse
            // gradients whose only non-zero entries fall past index 100, both of
            // which would inject SPSA noise into a path the subclass marked exact.
            return gradients;
        }

        // The tape, flattened in the registry's chunk order, which is the order GetParameters and
        // ApplyGradients use. A chunk that is a detached copy gets zeros: the tape cannot reach it. This
        // replaces a three-sample SPSA estimate, the path every VAE took because none sets
        // SupportsExactGradients.
        return FlattenInParameterOrder(TapeGradients(input, target, effectiveLossFunction).Gradients);
    }

    /// <inheritdoc />
    /// <remarks>
    /// The objective <see cref="Train"/> steps on: the reparameterized posterior sample decoded, plus KLWeight times the
    /// KL divergence, so the log-variance weights receive a gradient. The sample is drawn from the model's generator.
    /// </remarks>
    Vector<T> ITrainingObjectiveGradientComputable<T>.ComputeTrainingObjectiveGradients(
        Tensor<T> input, Tensor<T> target, ILossFunction<T> lossFunction)
    {
        ThrowIfDisposed();
        if (input == null)
            throw new ArgumentNullException(nameof(input));
        if (target == null)
            throw new ArgumentNullException(nameof(target));
        if (lossFunction == null)
            throw new ArgumentNullException(nameof(lossFunction));

        return FlattenInParameterOrder(TapeGradients(input, target, lossFunction, trainingObjective: true).Gradients);
    }

    private Vector<T> FlattenInParameterOrder(Dictionary<Tensor<T>, Tensor<T>> tapeGradients)
    {
        var flat = new List<T>();
        foreach (var chunk in _parameterRegistry.GetParameterStateChunks())
        {
            if (chunk.IsWritableInPlace && tapeGradients.TryGetValue(chunk.Tensor, out var gradient))
            {
                var values = gradient.AsSpan();
                for (int i = 0; i < values.Length; i++) flat.Add(values[i]);
            }
            else
            {
                for (int i = 0; i < chunk.Tensor.Length; i++) flat.Add(NumOps.Zero);
            }
        }

        return new Vector<T>(flat.ToArray());
    }

    /// <summary>
    /// Runs the VAE forward pass (encode + decode) without suppressing tape recording.
    /// Used for tape-based training where the forward ops must be recorded.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <returns>The reconstructed output.</returns>
    /// <remarks>
    /// A variational autoencoder decodes a reparameterized posterior sample <c>z = mu + exp(logVar / 2) * eps</c>
    /// (Kingma and Welling 2014; diffusers <c>AutoencoderKL.forward(sample_posterior=True)</c>), with <c>eps</c> drawn from
    /// the model's generator through <see cref="AiDotNet.Training.CompiledStepRandom{T}"/>, so a compiled training plan
    /// redraws it on every step. The posterior is kept for the KL term of the training loss. Decoding the posterior mean
    /// instead, as this did before, left the log-variance out of the objective entirely.
    /// </remarks>
    protected virtual Tensor<T> ForwardForTraining(Tensor<T> input)
    {
        if (!HasLearnedPosteriorVariance)
        {
            _trainingPosteriorMean = null;
            _trainingPosteriorLogVariance = null;
            return Decode(Encode(input, sampleMode: false));
        }

        var (mean, logVariance) = EncodeWithDistribution(input);
        _trainingPosteriorMean = mean;
        _trainingPosteriorLogVariance = logVariance;
        var epsilon = AiDotNet.Training.CompiledStepRandom<T>.StandardNormal(mean.Shape.ToArray(), RandomGenerator);
        var std = Engine.TensorExp(Engine.TensorMultiplyScalar(logVariance, NumOps.FromDouble(0.5)));
        return Decode(Engine.TensorAdd(mean, Engine.TensorMultiply(std, epsilon)));
    }

    // The training objective: reconstruction loss plus KLWeight times the posterior's KL divergence from N(0, I),
    // summed over each item's latent and averaged over the batch (LDM's kl_loss = sum(kl) / batch).
    private Tensor<T> TrainingLoss(Tensor<T> predicted, Tensor<T> target) => TrainingLoss(predicted, target, LossFunction);

    private Tensor<T> TrainingLoss(Tensor<T> predicted, Tensor<T> target, ILossFunction<T> lossFunction)
    {
        var reconstruction = lossFunction.ComputeTapeLoss(predicted, target);
        var mean = _trainingPosteriorMean;
        var logVariance = _trainingPosteriorLogVariance;
        if (mean is null || logVariance is null) return reconstruction;

        // KL(N(mu, sigma^2) || N(0, 1)) = 0.5 * sum(mu^2 + exp(logVar) - 1 - logVar).
        var term = Engine.TensorSubtract(
            Engine.TensorAdd(Engine.TensorMultiply(mean, mean), Engine.TensorExp(logVariance)),
            Engine.TensorAddScalar(logVariance, NumOps.One));
        var allAxes = Enumerable.Range(0, term.Shape.Length).ToArray();
        int batch = mean.Shape.Length > 0 ? Math.Max(1, mean.Shape[0]) : 1;
        // The weight enters as a per-step tensor whose fill reads KLWeight, not as a traced constant: a fused plan
        // refills it before every replay, so a KLWeight change (including to or from 0) reaches the next fused step
        // without rebuilding the plan or dropping the optimizer's moments.
        var klScale = AiDotNet.Training.CompiledStepRandom<T>.Draw(
            new[] { 1 }, t => t.AsWritableSpan()[0] = NumOps.FromDouble(0.5 * _klWeight / batch));
        var klSum = Engine.Reshape(Engine.ReduceSum(term, allAxes, keepDims: false), new[] { 1 });
        var kl = Engine.TensorMultiply(klSum, klScale);
        return Engine.TensorAdd(reconstruction, Engine.Reshape(kl, reconstruction.Shape.ToArray()));
    }

    /// <summary>
    /// Computes gradients using the Tensors GradientTape for automatic differentiation.
    /// This is the preferred training path — gradients are computed by recording all
    /// engine ops during the forward pass and then running reverse-mode AD.
    /// </summary>
    /// <param name="input">The input tensor.</param>
    /// <param name="target">The target tensor for loss computation.</param>
    /// <param name="trainableParams">The trainable parameter tensors to compute gradients for.</param>
    /// <returns>Dictionary mapping each parameter tensor to its gradient.</returns>
    /// <remarks>
    /// Internal training plumbing; library users should drive training through
    /// <c>PredictionModelBuilder</c> and read results from <c>PredictionModelResult</c>
    /// instead of calling this directly.
    /// </remarks>
    protected Dictionary<Tensor<T>, Tensor<T>> ComputeGradientsWithTape(
        Tensor<T> input,
        Tensor<T> target,
        Tensor<T>[] trainableParams)
    {
        using var tape = new GradientTape<T>();

        // Forward pass (recorded by the engine)
        var predicted = ForwardForTraining(input);

        // Compute MSE loss using tape-recorded engine ops
        var diff = Engine.TensorSubtract(predicted, target);
        var squared = Engine.TensorMultiply(diff, diff);
        // ReduceMean with all axes produces a scalar tensor that the tape can differentiate
        var allAxes = Enumerable.Range(0, squared.Shape.Length).ToArray();
        var loss = Engine.ReduceMean(squared, allAxes, keepDims: false);

        // Reverse-mode AD: compute gradients for all trainable parameters
        return tape.ComputeGradients(loss, trainableParams);
    }

    /// <summary>
    /// Whether this VAE supports exact (layer-level) gradients via
    /// <see cref="BackpropagateLossGradient"/>. Default <c>false</c> — concrete VAEs
    /// that implement a real layer-level backward pass must override this to <c>true</c>
    /// AND override <see cref="BackpropagateLossGradient"/>. When this is <c>false</c>,
    /// <see cref="ComputeGradients"/> skips the exact-gradient path entirely and goes
    /// straight to SPSA without exception-driven control flow.
    /// </summary>
    protected virtual bool SupportsExactGradients => false;

    /// <summary>
    /// Pushes a loss gradient tensor (shape matching the decoder's output) back through
    /// the decoder and encoder layer chain so each layer's parameter gradient cache is
    /// populated. Default implementation is a no-op so VAEs that don't support exact
    /// gradients (the common case) don't have to override anything.
    /// </summary>
    /// <param name="lossGradient">
    /// dL/dy for the decoder's output. Shape must match what <see cref="ForwardForTraining"/>
    /// returned.
    /// </param>
    protected virtual void BackpropagateLossGradient(Tensor<T> lossGradient)
    {
        // Default no-op. Override and set SupportsExactGradients => true to enable
        // the exact-gradient path in ComputeGradients.
    }

    /// <summary>
    /// Extracts accumulated parameter gradients from all encoder/decoder/norm layers after
    /// <see cref="BackpropagateLossGradient"/> has populated them. Concrete VAEs must walk
    /// their owned layers and concatenate <see cref="LayerBase{T}.GetParameterGradients"/>
    /// in the same order they expose their flat parameter vector via <see cref="GetParameters"/>.
    /// </summary>
    protected abstract Vector<T> GetParameterGradients();

    /// <inheritdoc />
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        var parameters = GetParameters();
        parameters = Engine.Subtract(parameters, Engine.Multiply(gradients, learningRate));
        SetParameters(parameters);
    }

    #endregion

    #region Helper Methods

    /// <summary>
    /// Samples random noise from a standard normal distribution.
    /// </summary>
    /// <param name="shape">The shape of the noise tensor.</param>
    /// <param name="rng">Optional random number generator.</param>
    /// <returns>A tensor of random noise values.</returns>
    protected virtual Tensor<T> SampleNoise(int[] shape, Random? rng = null)
    {
        rng = rng ?? RandomGenerator;
        var noise = new Tensor<T>(shape);
        var noiseSpan = noise.AsWritableSpan();

        SeededNoiseTensors.WriteNextGaussian(noiseSpan, rng);

        return noise;
    }

    /// <summary>
    /// Computes the KL divergence loss for VAE training.
    /// </summary>
    /// <param name="mean">The mean of the latent distribution.</param>
    /// <param name="logVariance">The log variance of the latent distribution.</param>
    /// <returns>The KL divergence loss value.</returns>
    /// <remarks>
    /// KL(N(mu, sigma) || N(0, 1)) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    /// </remarks>
    protected virtual T ComputeKLDivergence(Tensor<T> mean, Tensor<T> logVariance)
    {
        // 1 + log(sigma^2) - mu^2 - sigma^2 = 1 + logVar - mu^2 - exp(logVar), summed, times -0.5.
        var term = Engine.TensorSubtract(
            Engine.TensorAddScalar(Engine.TensorSubtract(logVariance, Engine.TensorSquare(mean)), NumOps.One),
            Engine.TensorExp(logVariance));
        return NumOps.Multiply(NumOps.FromDouble(-0.5), Engine.TensorSum(term));
    }

    #endregion

    // --- IDisposable (issue #1136 plan part 3) ---

    private bool _vaeDisposed;

    /// <inheritdoc/>
    public void Dispose()
    {
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>Releases resources held by this VAE. Override + call base for layer/tensor cleanup.</summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_vaeDisposed) return;
        _vaeDisposed = true;
        if (disposing)
        {
            // The compile hosts own their CompiledModelCache instances which
            // hold onto compiled plan steps + captured backend buffers;
            // letting them survive past VAE Dispose leaks both managed and
            // potentially native (pinned tensor) memory.
            try { _encoderCompileHost.Dispose(); } catch { /* swallow per Dispose convention */ }
            try { _decoderCompileHost.Dispose(); } catch { /* swallow per Dispose convention */ }
        }
    }

    /// <summary>
    /// Throws <see cref="System.ObjectDisposedException"/> when this VAE has already
    /// been disposed. Subclasses must call this from public entry points that touch
    /// model state (Train, Predict, Encode, Decode, Serialize, Deserialize, SaveModel,
    /// LoadModel, GetParameters, SetParameters) so post-Dispose calls fail predictably
    /// instead of corrupting derived resources.
    /// </summary>
    protected void ThrowIfDisposed()
    {
        if (_vaeDisposed) throw new System.ObjectDisposedException(GetType().FullName);
    }
}
