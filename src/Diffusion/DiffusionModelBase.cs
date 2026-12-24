using AiDotNet.Tensors.Engines.Optimization;
using AiDotNet.Attributes;
using System.Linq;
using AiDotNet.Deployment.Optimization.Quantization;
using AiDotNet.Deployment.Optimization.Quantization.Training;
using AiDotNet.Engines;
using AiDotNet.Enums;
using AiDotNet.Extensions;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Options;
using AiDotNet.Models.Parameters;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Diffusion.Schedulers;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Diffusion;

/// <summary>
/// Base class for diffusion-based generative models providing common functionality.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// This abstract base class implements the common behavior for all diffusion models,
/// including the generation loop, noise addition, loss computation, and state management.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation that all diffusion models build upon.
/// It handles the common tasks that every diffusion model needs:
/// <list type="bullet">
/// <item><description>The generation loop (iteratively denoising from noise)</description></item>
/// <item><description>Adding noise during training</description></item>
/// <item><description>Computing the training loss</description></item>
/// <item><description>Saving and loading the model</description></item>
/// </list>
/// Specific diffusion models (like DDPM, Latent Diffusion) extend this base to implement
/// their unique noise prediction architectures.</para>
/// </remarks>
public abstract partial class DiffusionModelBase<T> : IRecordsUsedSeed, IDiffusionModel<T>, IOwnTrainingSetup<T>, IConfigurableModel<T>, IModelShape, IDisposable,
    AiDotNet.Interfaces.IStreamingModelSerializer,
    AiDotNet.Interfaces.ISelfSupervisedModel, AiDotNet.Models.Parameters.IParameterManifestProvider,
    AiDotNet.Models.Parameters.IParameterSurfaceLifecycle, AiDotNet.Models.Parameters.IParameterChunkSource<T>
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// Records the construction and training stream. Inference uses its own per-call seed, then the configured
    /// options seed, then zero. To replay an unseeded model rebuilt with this seed, pass zero to generation.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>Exposes canonical registered state for device-side checkpoints.</summary>
    public virtual IEnumerable<AiDotNet.Models.Parameters.ParameterChunk<T>> GetParameterStateChunks()
    {
        EnsureComponentsRegistered();
        return AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Read(
            this, typeof(DiffusionModelBase<T>), _parameterRegistry, GetParameters);
    }


    // Held across Train calls: the fused plan owns the optimizer state, so a session built per call would
    // restart the moments every step.
    private AiDotNet.Training.FusedTrainingSession<T>? _fusedSession;

    /// <summary>Training steps this model has run on the fused compiled plan.</summary>
    internal int FusedTrainingStepCount { get; private set; }

    private T _lastTrainingLoss = default!;
    private bool _lastTrainingLossRecorded;

    /// <summary>
    /// The noise-prediction loss of the most recent <see cref="Train"/> step, on the fused plan or the eager tape.
    /// </summary>
    /// <remarks>
    /// Returns zero before the first step. NaN and Infinity are returned as they are, so divergence stays visible.
    /// </remarks>
    public virtual T GetLastLoss() => _lastTrainingLossRecorded ? _lastTrainingLoss : NumOps.Zero;

    /// <summary>Training steps this model has run on the eager tape.</summary>
    internal int EagerTrainingStepCount { get; private set; }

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
    /// Concrete diffusion models can override this method to yield the components
    /// they own that hold disposable resources — typically the noise predictor
    /// (DiT, UNet, MMDiT) plus, for latent diffusion, the VAE and conditioner.
    /// </summary>
    /// <remarks>
    /// <para>
    /// We use a method-based opt-in rather than a <c>NoisePredictor</c> property
    /// to avoid name collision with <see cref="ILatentDiffusionModel{T}.NoisePredictor"/>
    /// (which returns the non-nullable interface type and is part of an existing
    /// contract). Subclasses of <c>LatentDiffusionModelBase</c> can override
    /// this method to surface the same predictor for Dispose cleanup without
    /// changing their interface obligations.
    /// </para>
    /// <para>
    /// <b>Default behavior</b>: when a subclass does NOT override this, the base
    /// performs a reflection walk over its own and the subclass's instance
    /// fields and yields anything that implements <see cref="IDisposable"/>.
    /// This catches the common case (a private predictor field) without forcing
    /// every existing concrete model to override — but for predictable cleanup
    /// in performance-sensitive code, an explicit override remains preferred.
    /// </para>
    /// <example>
    /// <code>
    /// public class MyDiffusionModel&lt;T&gt; : DiffusionModelBase&lt;T&gt; {
    ///     private readonly UNetNoisePredictor&lt;T&gt; _unet;
    ///
    ///     public override Tensor&lt;T&gt; PredictNoise(Tensor&lt;T&gt; noisySample, int timestep)
    ///         =&gt; _unet.PredictNoise(noisySample, timestep);
    ///
    ///     protected override IEnumerable&lt;IDisposable&gt; EnumerateDisposableComponents() {
    ///         yield return _unet;
    ///     }
    /// }
    /// </code>
    /// </example>
    /// </remarks>
    protected virtual IEnumerable<IDisposable> EnumerateDisposableComponents()
    {
        // Default: yield nothing. Concrete diffusion models that own disposable
        // components (noise predictor, VAE, conditioner, scheduler, etc.) must
        // override this and explicitly yield only the components THIS model owns.
        // We do not reflect over instance fields here because that would also
        // tear down injected/shared dependencies (e.g., a tokenizer or text
        // encoder shared across multiple pipelines), creating cross-instance
        // lifecycle breakage.
        yield break;
    }

    private bool _disposed;

    /// <summary>
    /// Provides access to the hardware-accelerated tensor engine.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Provides numeric operations for the specific type T.
    /// </summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <summary>
    /// Random number generator for noise sampling.
    /// </summary>
    protected Random RandomGenerator;

    /// <summary>
    /// The step scheduler controlling the diffusion process.
    /// </summary>
    /// <remarks>
    /// Not readonly: <see cref="LoadState"/> replaces a scheduler the model built itself with the one a checkpoint
    /// records (or, for a version 1 checkpoint, with the model's default from before that default changed).
    /// </remarks>
    private INoiseScheduler<T> _scheduler;

    /// <summary>
    /// The loss function used for training (typically MSE for noise prediction).
    /// </summary>
    protected readonly ILossFunction<T> LossFunction;

    /// <summary>
    /// The configuration options for this diffusion model.
    /// </summary>
    private readonly DiffusionModelOptions<T> _options;

    // The layer-seed sequence this model's construction armed, resumed by layers built after the constructor returned
    private readonly Random? _constructionSequence;

    /// <summary>
    /// Runs <paramref name="build"/> with this model's own layer-seed sequence, so layers built after the constructor
    /// returned (an encoder created on first use, say) draw their seeds from it instead of from whatever model was
    /// constructed last on the thread. An unseeded model resumes no sequence, so those layers stay unseeded.
    /// </summary>
    /// <param name="build">The code that constructs layers.</param>
    private protected void BuildFromConstructionSequence(Action build)
    {
        if (build is null) throw new ArgumentNullException(nameof(build));
        var enclosing = LayerInitializationSeedScope.CaptureScope();
        LayerInitializationSeedScope.ResumeSequence(_constructionSequence);
        try
        {
            build();
        }
        finally
        {
            LayerInitializationSeedScope.RestoreScope(enclosing);
        }
    }

    /// <summary>
    /// Gets the configuration options for this model.
    /// </summary>
    protected ModelOptions Options => _options;

    /// <summary>The diffusion options this model was built with, typed.</summary>
    protected DiffusionModelOptions<T> DiffusionOptions => _options;

    /// <summary>
    /// The size settings for a noise predictor this model builds itself. Each unset setting means the paper value, which
    /// the model supplies at the construction site (<c>PredictorSize.BaseChannels ?? 320</c>).
    /// </summary>
    /// <remarks>A copy taken at construction: changing the caller's options object afterwards does not change the size of
    /// a component the model builds later (lazily, or per control type), so every component agrees on its sizes.</remarks>
    protected DiffusionNoisePredictorOptions PredictorSize => _predictorSize;

    /// <summary>
    /// The size settings for a VAE this model builds itself. Each unset setting means the paper value, which the model
    /// supplies at the construction site (<c>VaeSize.BaseChannels ?? 128</c>).
    /// </summary>
    /// <remarks>A copy taken at construction, like <see cref="PredictorSize"/>.</remarks>
    protected DiffusionVaeOptions VaeSize => _vaeSize;

    /// <summary>
    /// The size settings for an image encoder this model builds itself. Each unset setting means the paper value, which
    /// the model supplies at the construction site.
    /// </summary>
    /// <remarks>A copy taken at construction, like <see cref="PredictorSize"/>.</remarks>
    protected DiffusionImageEncoderOptions ImageEncoderSize => _imageEncoderSize;

    private readonly DiffusionNoisePredictorOptions _predictorSize;
    private readonly DiffusionVaeOptions _vaeSize;
    private readonly DiffusionImageEncoderOptions _imageEncoderSize;

    /// <inheritdoc/>
    public virtual ModelOptions GetOptions() => _options;

    /// <summary>
    /// Whether this model can predict training noise from a <c>[B]</c> tensor of timesteps through
    /// <see cref="PredictTrainingNoise(Tensor{T}, Tensor{T}, Tensor{T}, Tensor{T})"/>. When it can, training runs
    /// on the shared fused compiled plan, which re-binds each batch's timesteps on every replay; an int timestep
    /// would be baked into the plan at trace time.
    /// </summary>
    protected virtual bool CanPredictFromTimestepTensor => false;

    /// <summary>
    /// The value a training timestep tensor carries for integer timestep <paramref name="timestep"/>: the model
    /// timestep the predictor's integer path embeds for it, so the tensor and int paths condition on the same
    /// coordinate. The identity unless the predictor maps integer timesteps to continuous ones.
    /// </summary>
    private protected virtual double TrainingModelTimestep(int timestep) => timestep;

    /// <summary>
    /// Predicts scheduler noise for a noisy training batch whose per-element timesteps arrive as a <c>[B]</c>
    /// tensor. Must equal <see cref="PredictTrainingNoise(Tensor{T}, int[], bool, Tensor{T}, Tensor{T})"/> for
    /// the same timesteps.
    /// </summary>
    protected virtual Tensor<T> PredictTrainingNoise(
        Tensor<T> noisySample, Tensor<T> timesteps, Tensor<T> input, Tensor<T> expectedOutput) =>
        throw new NotSupportedException($"{GetType().Name} cannot predict noise from a timestep tensor.");

    /// <summary>
    /// What the current training step's prediction reads besides the noisy sample and the timesteps, such as encoded captions:
    /// tensors with one row per sample. The fused plan takes them as inputs, so a replay reads the new step's values.
    /// </summary>
    private protected virtual IReadOnlyList<Tensor<T>> TrainingConditions => Array.Empty<Tensor<T>>();

    /// <summary>
    /// Whether <see cref="Train"/> reads <paramref name="input"/> as the condition of <paramref name="expectedOutput"/>, such as
    /// the captions of images, instead of as the sample itself.
    /// </summary>
    internal virtual bool TrainsOnConditions(Tensor<T> input, Tensor<T> expectedOutput) => false;

    /// <summary>
    /// <see cref="PredictTrainingNoise(Tensor{T}, Tensor{T}, Tensor{T}, Tensor{T})"/> reading <paramref name="conditions"/>,
    /// which have the shapes of <see cref="TrainingConditions"/>.
    /// </summary>
    private protected virtual Tensor<T> PredictTrainingNoiseWith(Tensor<T> noisySample, Tensor<T> timesteps,
        IReadOnlyList<Tensor<T>> conditions, Tensor<T> input, Tensor<T> expectedOutput) =>
        PredictTrainingNoise(noisySample, timesteps, input, expectedOutput);

    // The row width each packed layout uses. A plan is found by its input shape, and the layout is fixed inside it, so two
    // layouts must not share a width.
    [Scratch]
    private readonly Dictionary<int, string> _packedLayouts = new();

    private int PackedWidth(int needed, IEnumerable<int[]> shapes)
    {
        string layout = string.Join(";", shapes.Select(shape => string.Join(",", shape)));
        int width = needed;
        while (_packedLayouts.TryGetValue(width, out var used) && used != layout) width++;
        _packedLayouts[width] = layout;
        return width;
    }

    /// <summary>
    /// The optimizer a fused step trains with, built before the first step. A model with lazy layers resolves
    /// them first with one forward outside the tape, since an empty parameter set cannot be planned.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? PrepareFusedDenoising(
        Tensor<T> noisySample, int[] timesteps, bool isBatched, Tensor<T> input, Tensor<T> expectedOutput)
    {
        if (_trainingOptimizer is null && CollectTrainableParameters().Length == 0)
        {
            using var noGrad = new NoGradScope<T>();
            PredictTrainingNoise(noisySample, timesteps, isBatched, input, expectedOutput);
        }

        return CollectTrainableParameters().Length == 0 ? null : GetOrCreateTrainingOptimizer();
    }
    /// <summary>
    /// One fused denoising step. Each row of the input packs one element's flattened noisy sample, its timestep and its
    /// <see cref="TrainingConditions"/>, and the forward splits them with engine ops, so every replay trains on that
    /// batch's own values.
    /// </summary>
    private bool TryFusedDenoisingStep(
        Tensor<T> noisySample, Vector<T> noise, int[] timesteps, int batch,
        Tensor<T> input, Tensor<T> expectedOutput,
        IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        var parameters = CollectTrainableParameters();
        if (parameters.Length == 0)
            return false;

        int perElement = noisySample.Length / batch;
        var conditions = TrainingConditions;
        int needed = perElement + 1 + conditions.Sum(condition => condition.Length / batch);
        int rowWidth = PackedWidth(needed, new[] { noisySample._shape }.Concat(conditions.Select(condition => condition._shape)));
        var packedData = new T[batch * rowWidth];
        var sampleSpan = noisySample.AsSpan();
        var stepValues = ConversionsHelper.FromDoubles<T>(Array.ConvertAll(timesteps, TrainingModelTimestep));
        for (int b = 0; b < batch; b++)
        {
            sampleSpan.Slice(b * perElement, perElement).CopyTo(packedData.AsSpan(b * rowWidth, perElement));
            packedData[b * rowWidth + perElement] = stepValues[b];
        }
        int conditionStart = perElement + 1;
        foreach (var condition in conditions)
        {
            int width = condition.Length / batch;
            var contiguous = condition.Contiguous();
            var values = contiguous.AsSpan();
            for (int b = 0; b < batch; b++)
                values.Slice(b * width, width).CopyTo(packedData.AsSpan(b * rowWidth + conditionStart, width));
            conditionStart += width;
        }

        var sampleShape = noisySample._shape;
        Tensor<T> Forward(Tensor<T> packed)
        {
            var sample = Engine.Reshape(Engine.TensorNarrow(packed, 1, 0, perElement), sampleShape);
            var stepTimesteps = Engine.Reshape(Engine.TensorNarrow(packed, 1, perElement, 1), new[] { batch });
            var stepConditions = new Tensor<T>[conditions.Count];
            int start = perElement + 1;
            for (int c = 0; c < stepConditions.Length; c++)
            {
                int width = conditions[c].Length / batch;
                stepConditions[c] = Engine.Reshape(Engine.TensorNarrow(packed, 1, start, width), conditions[c]._shape);
                start += width;
            }
            return PredictTrainingNoiseWith(sample, stepTimesteps, stepConditions, input, expectedOutput);
        }

        // L_simple = mean ||eps - eps_theta||^2, as on the eager path.
        Tensor<T> Loss(Tensor<T> predicted, Tensor<T> target)
        {
            var diff = Engine.TensorSubtract(predicted, target);
            var sq = Engine.TensorMultiply(diff, diff);
            return Engine.ReduceMean(sq, Enumerable.Range(0, sq.Shape.Length).ToArray(), keepDims: false);
        }

        var session = _fusedSession ??= new AiDotNet.Training.FusedTrainingSession<T>(this);
        var outcome = session.TryStep(new AiDotNet.Training.FusedTrainingStepRequest<T>
        {
            Layers = Array.Empty<ITrainableLayer<T>>(),
            Input = new Tensor<T>(new[] { batch, rowWidth }, new Vector<T>(packedData)),
            Target = new Tensor<T>(sampleShape, noise),
            Forward = Forward,
            ComputeLoss = Loss,
            Optimizer = optimizer,
            ExtraParameters = parameters,
        }, out var loss);

        if (outcome == AiDotNet.Training.FusedStepOutcome.CommittedFailure)
            session.DropAfterCommittedFailure();
        if (outcome != AiDotNet.Training.FusedStepOutcome.Stepped)
            return false;
        RecordTrainingLoss(loss);
        return true;
    }

    private static void RestoreShadow(Tensor<T> param, Vector<T> shadow)
    {
        var span = param.Data.Span;
        shadow.AsSpan().Slice(0, Math.Min(span.Length, shadow.Length)).CopyTo(span);
    }

    /// <summary>
    /// The optional neural network architecture blueprint for custom layer configuration.
    /// </summary>
    private readonly NeuralNetworkArchitecture<T>? _architecture;

    /// <summary>
    /// Active feature indices used by the model.
    /// </summary>
    private HashSet<int> _activeFeatureIndices = new HashSet<int>();

    /// <summary>
    /// G5 (#1624) quantization-aware-training hook, created lazily on the first <see cref="Train"/> step
    /// once <see cref="IsQuantizationAwareTrainingEnabled"/> is true.
    /// </summary>
    private QATTrainingHook<T>? _qatHook;

    /// <summary>QAT config (explicit or default). Captured by <see cref="EnableQuantizationAwareTraining"/>.</summary>
    private QuantizationConfiguration? _qatConfig;

    /// <summary>
    /// Explicit QAT selection: <c>null</c> = off (opt-in default), <c>true</c>/<c>false</c> = forced on/off
    /// via <see cref="EnableQuantizationAwareTraining"/> / <see cref="DisableQuantizationAwareTraining"/>.
    /// </summary>
    private bool? _qatExplicit;

    /// <summary>
    /// The learning rate converted to type T for training computations.
    /// </summary>
    protected T LearningRate;

    // Gradient-based optimizer driving the shared diffusion Train step. DDPM (Ho et al. 2020,
    // Algorithm 1) trains with Adam — NOT plain SGD: adaptive per-parameter steps are far more robust
    // than a single global LR. Plain SGD's tiny, undirected steps let the fixed (x0, ε, t)
    // noise-prediction probe drift the WRONG way over a few steps on an unlucky init / FP reduction
    // order (exactly the intermittent Training_ShouldReducePredictionError failure); Adam's normalized
    // step reliably descends. Fully user-configurable via DiffusionModelOptions.OptimizerFactory; when none is
    // supplied this is lazily set on the first Train step to the paper-faithful default — a plain Adam
    // (β1=0.9, β2=0.999, ε=1e-8, NO weight decay, and the non-paper adaptive-betas / adaptive-LR /
    // AMSGrad extras left OFF). The optimizer owns its state (moments, step counter, bias correction)
    // internally and checkpoints serialize that optimizer payload separately from model parameters,
    // mirroring PyTorch's optimizer.state separation. A clone starts from a fresh optimizer because
    // this field is not copied.
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>>? _trainingOptimizer;

    // Retain a bounded snapshot for wrappers that expose INeuralNetworkModel's gradient
    // accessor. Diffusion training updates per-tensor weights directly, so without this
    // bridge a wrapper can train correctly while GetParameterGradients silently returns
    // an empty vector. Never flatten foundation-scale gradients merely for observability.
    private Vector<T>? _lastTrainingParameterGradients;
    private bool _trainingGradientSurfaceUnavailable;
    protected virtual bool RetainTrainingGradientSurface => false;
    protected virtual long MaxRetainedTrainingGradientScalars => 10_000_000;

    internal Vector<T> GetLastTrainingParameterGradients()
    {
        if (_trainingGradientSurfaceUnavailable)
            throw new NotSupportedException(
                "The most recent diffusion step exceeded the bounded gradient-retention surface.");
        return _lastTrainingParameterGradients ?? throw new NotSupportedException(
            "No diffusion training gradients have been computed yet.");
    }
    /// <summary>
    /// Cached result of the reflection walk that discovers trainable parameter tensors.
    /// The walk was called per Train step, consuming a non-trivial amount of time on
    /// large models. Tensor references are stable (DenseLayer.SetParameters modifies in
    /// place) so caching is safe. Subclasses that swap layer references at runtime can
    /// invalidate via InvalidateTrainableParametersCache.
    /// </summary>
    private Tensor<T>[]? _cachedTrainableParameters;

    // #1706: set once the noise predictor's lazy weights have been materialized OUTSIDE the
    // transient per-Generate denoise arena (see the warmup in Generate). Stops the first Generate
    // from allocating model-lifetime weights into that arena, which frees them on dispose.
    private bool _lazyWeightsWarmed;
    // A conditional forward can materialize cross-attention weights which an unconditional
    // forward does not visit. Its first warmup therefore has a separate lifetime boundary.
    private bool _conditionedWeightsWarmed;

    // ── Copy-on-write weight sharing (cheap Clone of large models) ───────────────────────────────
    //
    // Clone() shares the parent's weight TENSORS by reference instead of deep-copying every
    // parameter (a 600M-param model would otherwise copy ~2.4 GB on every clone). The clone gets its
    // OWN layer objects — and therefore its own forward activation caches — but each layer's weight
    // tensors point at the parent's, so Predict on either model reads identical weights at O(1) clone
    // cost. The first time EITHER model WRITES a weight (training), it transparently copies its own
    // weights first (copy-on-write) so neither can corrupt the other. A shared set is reference-
    // counted: when a member detaches, the remaining members keep sharing, and once only one member
    // is left it owns the tensors outright and never needs to copy.

    /// <summary>Reference-counted membership token for a set of models sharing weight tensors.</summary>
    private sealed class WeightShareGroup
    {
        private int _count;
        public WeightShareGroup(int initialCount) => _count = initialCount;
        /// <summary>A new model joins the shared set.</summary>
        public void Join() { lock (this) _count++; }
        /// <summary>Decrements the sharer count; returns true if a copy is required (others remain).</summary>
        public bool LeaveAndNeedsCopy()
        {
            lock (this)
            {
                bool othersRemain = _count > 1;
                if (_count > 0) _count--;
                return othersRemain;
            }
        }
    }

    private WeightShareGroup? _shareGroup;

    /// <summary>
    /// Reflection-walks the model graph (same traversal as <see cref="CollectTrainableParameters"/>)
    /// and returns every <see cref="Interfaces.ITrainableLayer{T}"/> in a stable order, so a clone's
    /// layers can be paired positionally with its parent's.
    /// </summary>
    private List<Interfaces.ITrainableLayer<T>> CollectTrainableLayers()
    {
        var layers = new List<Interfaces.ITrainableLayer<T>>();
        CollectLayersInto(this, layers, new HashSet<object>(AiDotNet.Helpers.TensorReferenceComparer<object>.Instance));
        return layers;
    }

    private void CollectLayersInto(object? obj, List<Interfaces.ITrainableLayer<T>> layers, HashSet<object> visited)
    {
        if (obj is null || !visited.Add(obj)) return;
        if (obj is Interfaces.ITrainableLayer<T> trainable) layers.Add(trainable);
        foreach (var field in obj.GetType().GetFields(
                     System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic))
        {
            Type ft = field.FieldType;
            if (ft.IsValueType || ft == typeof(string)) continue;
            object? value;
            try { value = field.GetValue(obj); } catch { continue; }
            if (value is null) continue;
            if (value is System.Collections.IEnumerable en && value is not Interfaces.ITrainableLayer<T>)
                foreach (var item in en) CollectLayersInto(item, layers, visited);
            else
                CollectLayersInto(value, layers, visited);
        }
    }

    /// <summary>
    /// Makes this (freshly-constructed) model SHARE <paramref name="parent"/>'s weight tensors by
    /// reference — the copy-on-write fast path for <see cref="Clone"/>. Both models join a shared
    /// reference-counted set; the first weight write on either triggers a private copy. The two layer
    /// lists must have identical structure (same model class + config), which Clone guarantees.
    /// </summary>
    protected void ShareWeightsFrom(DiffusionModelBase<T> parent)
    {
        var parentLayers = parent.CollectTrainableLayers();
        var myLayers = CollectTrainableLayers();
        if (parentLayers.Count != myLayers.Count)
            throw new InvalidOperationException(
                $"ShareWeightsFrom: layer count mismatch (parent {parentLayers.Count} vs clone {myLayers.Count}). " +
                "Copy-on-write clone requires identical structure.");

        for (int i = 0; i < myLayers.Count; i++)
            myLayers[i].SetTrainableParameters(parentLayers[i].GetTrainableParameters());

        if (parent._shareGroup is null)
        {
            // Parent was a sole owner; it and this clone now form a shared set of two. The parent must
            // also copy-on-write before its next weight write, so it joins the group too.
            parent._shareGroup = new WeightShareGroup(2);
        }
        else
        {
            // Parent already shares with one or more clones; this one joins the existing set.
            parent._shareGroup.Join();
        }
        _shareGroup = parent._shareGroup;
        InvalidateTrainableParametersCache();
    }

    /// <summary>
    /// Copy-on-write guard: if this model is sharing its weight tensors with another model, give it a
    /// private deep copy of every weight tensor BEFORE the caller mutates any of them. Called at the
    /// top of every weight-mutating entry point (<see cref="Train"/>, <see cref="SetParameters"/>).
    /// No-op once the model owns its weights outright.
    /// </summary>
    protected void EnsureOwnWeights()
    {
        var group = _shareGroup;
        if (group is null) return;
        _shareGroup = null;
        if (group.LeaveAndNeedsCopy())
        {
            _trainingOptimizer?.Reset();
            _trainingOptimizer = null;

            foreach (var layer in CollectTrainableLayers())
            {
                var shared = layer.GetTrainableParameters();
                if (shared is null) continue;
                var owned = new Tensor<T>[shared.Count];
                for (int i = 0; i < shared.Count; i++) owned[i] = shared[i].Clone();
                layer.SetTrainableParameters(owned);
            }
        }
        InvalidateTrainableParametersCache();
    }

    /// <inheritdoc />
    public INoiseScheduler<T> Scheduler => _scheduler;

    /// <summary>
    /// Child components whose parameters belong to this model — the noise predictor, the VAE, a
    /// conditioner — in the order they were registered.
    /// </summary>
    /// <remarks>
    /// Registration order IS serialization order, because <see cref="GetParameters"/> concatenates
    /// in this order and <see cref="SetParameters"/> slices back in it.
    /// </remarks>
    private readonly AiDotNet.Models.Parameters.ParameterComponentRegistry<T> _parameterRegistry = new();

    /// <summary>
    /// Declares a child component as part of this model's parameter surface. Call once per
    /// component, in the constructor.
    /// </summary>
    /// <param name="component">The child. Null is ignored, so a component built only on a branch the constructor did not take is simply absent.</param>
    /// <remarks>
    /// <para>
    /// This is the model-level counterpart of <c>LayerBase.RegisterSubLayer</c>, and it exists for
    /// the same reason. These three surfaces used to be <c>abstract</c>, so all 221 diffusion models
    /// hand-wrote them, and 44 of those wrote expressions like
    /// <c>_predictor.ParameterCount + _vae.GetParameters().Length</c> — mixing a COUNT from one
    /// child with a VECTOR LENGTH from another. Those agree only while both children agree with
    /// themselves. <c>VideoUNetPredictor</c>'s count was a hand-written estimate that was nine times
    /// out (32,385,924 against a real 295,840,220), and every model delegating to it inherited the
    /// error; <c>SetParameters</c> pairs by length, so a checkpoint restored into the wrong tensors
    /// with nothing reported.
    /// </para>
    /// <para>
    /// Registration is identity-based and idempotent, matching <c>RegisterSubLayer</c>: registering
    /// the same instance twice is a no-op rather than double-counting it.
    /// </para>
    /// <para><b>For Beginners:</b> tell the base what your model is made of and you never write
    /// parameter counting, saving or loading code — it is derived from that one declaration.</para>
    /// </remarks>
    protected void RegisterParameterComponent(
        IParameterSource<T>? component,
        [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(component))] string? componentExpression = null,
        [System.Runtime.CompilerServices.CallerMemberName] string? memberName = null)
    {
        _parameterRegistry.RegisterLegacy(GetType().FullName ?? GetType().Name,
            memberName, componentExpression, component);
        InvalidateTrainableParametersCache();
    }

    protected void RegisterParameterComponent(string stableId, IParameterSource<T>? component,
        AiDotNet.Models.Parameters.ParameterSlotRole role = AiDotNet.Models.Parameters.ParameterSlotRole.Trainable)
    {
        _parameterRegistry.Register(stableId, component, role);
        InvalidateTrainableParametersCache();
    }

    /// <summary>The currently present registered components, in stable manifest order.</summary>
    protected IReadOnlyList<IParameterSource<T>> ParameterComponents
    {
        get { EnsureComponentsRegistered(); return _parameterRegistry.CurrentComponents; }
    }

    private bool _componentsRegistered;

    /// <summary>
    /// Declare this model's components here with <see cref="RegisterParameterComponent"/>.
    /// </summary>
    /// <remarks>
    /// A hook rather than constructor code, for the same reason layers use a generated
    /// <c>EnsureSubLayersRegistered</c>: it runs after every field is assigned, so a component
    /// created late — or replaced by a subclass — is still seen, and field-initialisation order
    /// stops being something the author has to reason about.
    /// </remarks>
    protected virtual void RegisterComponents()
    {
    }

    protected virtual void RegisterGeneratedParameterComponents(
        AiDotNet.Models.Parameters.ParameterComponentRegistry<T> registry)
    {
    }

    /// <summary>Runs <see cref="RegisterComponents"/> once, before the parameter surface is read.</summary>
    private void EnsureComponentsRegistered()
    {
        if (_componentsRegistered) return;
        // Set BEFORE invoking: RegisterParameterComponent invalidates caches, which can re-enter
        // through a parameter query, and this must not recurse.
        _componentsRegistered = true;
        RegisterGeneratedParameterComponents(_parameterRegistry);
        RegisterComponents();
    }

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
    /// Derived from the registered components, in the same order <see cref="GetParameters"/> emits
    /// them, so the two cannot disagree. A model that has registered nothing and overrides nothing
    /// reports zero, which is the honest answer for a model that has declared no components.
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
    /// Streams the diffusion stack's trainable weight tensors per-tensor.
    /// Concrete subclasses (latent diffusion, cascade, dual-encoder) override
    /// to yield from their noise predictor / VAE / conditioner sub-models,
    /// staying flat-free at foundation scale. The default here yields the flat
    /// <see cref="GetParameters"/> as a SINGLE chunk (not empty) so a
    /// <c>SetParameterChunks(GetParameterChunks())</c> round-trip on a
    /// non-overriding stack is correct rather than a silent no-op; it is not
    /// flat-free, so a foundation-scale stack SHOULD override. Callers walking
    /// these chunks accumulate length into a <see cref="long"/> (the aggregate
    /// <see cref="ParameterCount"/> can overflow <see cref="int.MaxValue"/>).
    /// </summary>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
    {
        return GetParameterStateChunks().Select(chunk => chunk.Tensor);
    }

    /// <summary>
    /// Streaming counterpart to <see cref="SetParameters"/>: assigns weights from per-tensor
    /// chunks in <see cref="GetParameterChunks"/> order without materializing a flat aggregate.
    /// Default buffers the chunks into one flat <see cref="Vector{T}"/> and delegates to
    /// <see cref="SetParameters"/> (back-compatible for tractable stacks); foundation-scale
    /// subclasses override to consume one chunk at a time and stay flat-free.
    /// </summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        if (chunks is null) throw new ArgumentNullException(nameof(chunks));
        EnsureOwnWeights();
        EnsureComponentsRegistered();
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(DiffusionModelBase<T>), chunks, _parameterRegistry, SetParameters, OnParametersRestored);
    }

    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization => ParameterCount > 0;

    /// <inheritdoc />
    public ILossFunction<T> DefaultLossFunction => LossFunction;

    /// <summary>
    /// Gets the optional neural network architecture used for custom layer configuration.
    /// </summary>
    /// <remarks>
    /// When provided, derived models should check <c>Architecture.Layers</c> first before
    /// creating default layers. This allows users to supply custom layer configurations
    /// via <see cref="NeuralNetworkArchitecture{T}"/>.
    /// </remarks>
    public NeuralNetworkArchitecture<T>? Architecture => _architecture;

    /// <summary>
    /// Initializes a new instance of the DiffusionModelBase class.
    /// </summary>
    /// <param name="options">Configuration options for the diffusion model. If null, uses default options.</param>
    /// <param name="scheduler">Optional custom scheduler. If null, creates one from options.</param>
    /// <param name="architecture">
    /// Optional neural network architecture for custom layer configuration.
    /// When provided, derived models should check <c>Architecture.Layers</c> first before
    /// creating default layers. If null, models use their own research-paper defaults.
    /// </param>
    protected DiffusionModelBase(
        DiffusionModelOptions<T>? options = null,
        INoiseScheduler<T>? scheduler = null,
        NeuralNetworkArchitecture<T>? architecture = null)
        : this(options, scheduler, architecture, constructionSeed: null)
    {
    }

    /// <summary>
    /// Initializes a diffusion model whose layer-seed scope falls back to <paramref name="constructionSeed"/> (a derived
    /// model's own <c>seed</c> parameter) when neither the architecture nor the options name a seed, so the layers it
    /// builds after construction resume a seeded sequence.
    /// </summary>
    private protected DiffusionModelBase(
        DiffusionModelOptions<T>? options,
        INoiseScheduler<T>? scheduler,
        NeuralNetworkArchitecture<T>? architecture,
        int? constructionSeed)
    {
        _architecture = architecture;
        _options = options ?? new DiffusionModelOptions<T>();
        _predictorSize = new DiffusionNoisePredictorOptions(_options.NoisePredictor);
        _vaeSize = new DiffusionVaeOptions(_options.Vae);
        _imageEncoderSize = new DiffusionImageEncoderOptions(_options.ImageEncoder);

        // Diffusion models are model roots but do not derive from NeuralNetworkBase. Establish the
        // same deterministic per-layer initialization scope before the derived constructor creates
        // any model-owned layers; an architecture seed is the most specific initialization choice.
        // With no seed from anywhere, the model draws one and records it.
        int layerSeed = AiDotNet.Helpers.FitSeed.Choose(architecture?.RandomSeed ?? _options.Seed ?? constructionSeed
            ?? LayerInitializationSeedScope.AmbientFallbackSeed);
        UsedSeed = _options.Seed ?? layerSeed;
        LayerInitializationSeedScope.ResetForModelConstruction(layerSeed);
        _constructionSequence = LayerInitializationSeedScope.CurrentSequence;

        // Create scheduler from options if not provided
        if (scheduler != null)
        {
            _scheduler = scheduler;
        }
        else
        {
            _scheduler = new DDIMScheduler<T>(_options.CreateSchedulerConfig()) { CreatedByDiffusionModel = true };
        }

        // Set loss function from options or default
        LossFunction = _options.LossFunction ?? new MeanSquaredErrorLoss<T>();

        // Convert learning rate from double to T
        LearningRate = NumOps.FromDouble(_options.LearningRate);

        // Set up random generator
        RandomGenerator = RandomHelper.CreateSeededRandom(_options.Seed ?? layerSeed);
    }

    /// <summary>
    /// Creates a reproducible RNG for the INFERENCE / generation path. When the
    /// caller passes no explicit <paramref name="seed"/>, a STABLE seed (the
    /// model's construction seed, else a fixed constant) is used — deliberately
    /// NOT the advancing <see cref="RandomGenerator"/> — so that two
    /// <c>Predict(sameInput)</c> calls draw the identical noise and produce the
    /// identical output (the <c>Predict_ShouldBeDeterministic</c> contract every
    /// diffusion model must honor), while callers wanting sample variety still
    /// pass an explicit seed. Training intentionally keeps using
    /// <see cref="RandomGenerator"/>, which MUST advance across steps to draw
    /// fresh timesteps/noise each iteration.
    /// </summary>
    /// <param name="seed">Optional explicit seed; when null a stable seed is used.</param>
    protected Random CreateInferenceRng(int? seed)
        => RandomHelper.CreateSeededRandom(seed ?? _options.Seed ?? InferenceDefaultSeed);

    /// <summary>
    /// Fixed fallback seed for <see cref="CreateInferenceRng"/> when the model
    /// was constructed without a seed — any constant works; it only needs to be
    /// stable across calls so unseeded generation is reproducible.
    /// </summary>
    private const int InferenceDefaultSeed = 0;

    #region IDiffusionModel<T> Implementation

    /// <summary>The number of denoising steps the published model samples with.</summary>
    /// <remarks>Generation uses it when neither the call nor
    /// <see cref="DiffusionModelOptions{T}.DefaultInferenceSteps"/> sets a number.</remarks>
    protected virtual int PublishedInferenceSteps => 50;

    /// <summary>Use the caller's count, then the options, then the operation or model default.</summary>
    internal int InferenceSteps(int? requested, int? fallback = null) =>
        requested ?? (DiffusionOptions.DefaultInferenceSteps != 0
            ? DiffusionOptions.DefaultInferenceSteps
            : fallback ?? PublishedInferenceSteps);

    /// <inheritdoc />
    public virtual Tensor<T> Generate(int[] shape, int? numInferenceSteps = null, int? seed = null)
        => GenerateCore(shape, InferenceSteps(numInferenceSteps), seed, initialSample: null);

    /// <summary>
    /// Async overload of <see cref="Generate(int[], int?, int?)"/>. Returns a
    /// <see cref="ValueTask{T}"/> so callers on the .NET threadpool can await
    /// completion without blocking a worker thread for the full denoising loop.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Runs the denoising loop through <see cref="GenerateAsyncCore"/>, which
    /// awaits <see cref="PredictNoiseAsync"/> at each timestep so the compiled
    /// async execution path can overlap backend work with host-side scheduler
    /// state updates (timestep embedding, scheduler.Step, RNG advance,
    /// NaN/Inf sanitization). On a CPU engine each step's await completes
    /// inline; on a GPU engine the await polls the stream completion event
    /// without blocking a threadpool worker.
    /// </para>
    /// </remarks>
    public virtual System.Threading.Tasks.ValueTask<Tensor<T>> GenerateAsync(
        int[] shape,
        int? numInferenceSteps = null,
        int? seed = null,
        System.Threading.CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return GenerateAsyncCore(shape, InferenceSteps(numInferenceSteps), seed, initialSample: null, cancellationToken);
    }

    /// <summary>
    /// True-async denoising loop. Each per-step noise prediction goes through
    /// <see cref="PredictNoiseAsync"/> which routes to the compile host's
    /// <c>ExecuteAsync</c>; awaits between steps let the runtime overlap host
    /// scheduler work with backend tail kernels. Concrete subclasses that
    /// don't yet expose a true-async sampler-update can stay on the inherited
    /// behavior — only the noise-predictor stage gains async semantics today,
    /// which is already the dominant cost on CPU (75% of wall time per the
    /// profile in #1273) and the highest-priority overlap point.
    /// </summary>
    protected virtual async System.Threading.Tasks.ValueTask<Tensor<T>> GenerateAsyncCore(
        int[] shape,
        int numInferenceSteps,
        int? seed,
        Vector<T>? initialSample,
        System.Threading.CancellationToken cancellationToken)
    {
        ValidateGenerateInputs(shape, numInferenceSteps, out long totalElements);

        using var _ = new NoGradScope<T>();
        // Also enter an InferenceMode scope so layers skip their backward-activation caches
        // on the async path too (no backward runs here). Unlike TensorArena (ThreadStatic,
        // not wrapped here because await can resume on another thread), InferenceMode is
        // AsyncLocal and flows across await/continuations, so this is safe for async (#1668).
        using var _inferenceScope = InferenceMode.Enter();

        var rng = CreateInferenceRng(seed);
        Vector<T> sample = ResolveInitialSample(shape, rng, initialSample, totalElements);

        SetSchedulerTimesteps(numInferenceSteps, shape);
        var inputScaling = SchedulerInputScaling;
        if (inputScaling is not null)
            sample = Engine.Multiply(sample, inputScaling.InitialNoiseSigma);
        // Own storage: the model input is scaled in place, so it must not alias the carried sample.
        var sampleTensor = new Tensor<T>(shape);
        var noisePredVec = new Vector<T>(sample.Length);

        foreach (var timestep in _scheduler.Timesteps)
        {
            cancellationToken.ThrowIfCancellationRequested();

            LoadModelInput(sample, sampleTensor, inputScaling, timestep);

            // True-async noise prediction: GPU stream completion polled
            // without blocking; CPU completes inline.
            var noisePrediction = await PredictNoiseAsync(sampleTensor, timestep, conditioning: null, cancellationToken)
                .ConfigureAwait(false);

            var predSpan = noisePrediction.AsSpan();
            if (predSpan.Length != noisePredVec.Length)
                throw new InvalidOperationException(
                    $"PredictNoise output length ({predSpan.Length}) does not match the " +
                    $"latent/sample length ({noisePredVec.Length}). Check that the noise " +
                    $"predictor's output shape matches the input tensor shape.");
            predSpan.CopyTo(noisePredVec.AsWritableSpan());

            sample = TakeSchedulerStep(noisePredVec, timestep, sample, () => SampleNoise(noisePredVec.Length, rng));

            // NaN/Inf guard via shared helper — same contract the sync
            // Generate path uses, centralised so the two surfaces can't drift.
            int sanitizedCount = SanitizeNonFiniteElements(sample);
            if (sanitizedCount > 0)
                System.Diagnostics.Trace.TraceWarning(
                    $"DiffusionModelBase.GenerateAsync: sanitized {sanitizedCount} non-finite element(s) at timestep {timestep}.");
        }

        return new Tensor<T>(shape, sample);
    }

    /// <summary>
    /// Concrete async noise prediction overload for the base path. Routes
    /// through whatever <see cref="PredictNoise(Tensor{T}, int)"/> implementation
    /// the subclass provides; subclasses extending <see cref="NoisePredictorBase{T}"/>
    /// inherit the compile-host-aware async path automatically.
    /// </summary>
    /// <param name="noisySample">The current noisy latent / pixel tensor.</param>
    /// <param name="timestep">The current diffusion timestep.</param>
    /// <param name="conditioning">
    /// Optional cross-attention conditioning tensor (text embedding, image
    /// embedding, etc.). <b>Ignored by this default implementation</b> — the
    /// base unconditional path delegates to <see cref="PredictNoise(Tensor{T}, int)"/>
    /// which has no conditioning slot. The parameter exists for the multi-stage
    /// chain pipeline (latent diffusion's text-conditioner → cross-attention
    /// noise predictor pattern in #1272 / #1273); concrete subclasses that
    /// accept conditioning override this method to thread it through to their
    /// noise predictor (see <see cref="LatentDiffusionModelBase{T}"/>).
    /// <see cref="GenerateAsyncCore"/> currently passes <see langword="null"/>
    /// for the unconditional path; subclasses with conditioning supply it via
    /// their own <c>GenerateAsync</c> override.
    /// </param>
    /// <param name="cancellationToken">Honored before the underlying forward runs.</param>
    protected virtual System.Threading.Tasks.ValueTask<Tensor<T>> PredictNoiseAsync(
        Tensor<T> noisySample,
        int timestep,
        Tensor<T>? conditioning,
        System.Threading.CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return new System.Threading.Tasks.ValueTask<Tensor<T>>(PredictNoise(noisySample, timestep));
    }

    /// <summary>
    /// Internal Generate that optionally accepts an explicit starting sample.
    /// When <paramref name="initialSample"/> is null, fresh Gaussian noise is
    /// drawn (the standard text-to-image / unconditional-generation path).
    /// When non-null, the supplied vector is used as the initial noisy sample
    /// and the denoising loop runs starting from it — this is what
    /// <see cref="Predict(Tensor{T})"/> uses to honour its
    /// "input is the noisy starting point" contract (cf. PyTorch diffusers'
    /// <c>pipeline(latents=...)</c> override). Using a hash of the input for
    /// the RNG seed and then discarding the input would defeat the contract,
    /// since the model's output would no longer depend on the input values
    /// themselves — failing tests like NoiseSchedule_ShouldBeMonotonic that
    /// scale the input and expect the output magnitude to track the scale.
    /// </summary>
    /// <summary>
    /// Shared input validation for the sync and async Generate paths. Throws
    /// the same exceptions both surfaces produce, computes the total element
    /// count with overflow checking. Centralised so a fix only has to land
    /// in one place.
    /// </summary>
    private static void ValidateGenerateInputs(int[] shape, int numInferenceSteps, out long totalElements)
    {
        if (shape == null || shape.Length == 0)
            throw new ArgumentException("Shape must be a non-empty array.", nameof(shape));
        if (numInferenceSteps <= 0)
            throw new ArgumentOutOfRangeException(nameof(numInferenceSteps), "Must be positive.");

        var invalidDims = shape.Where(d => d <= 0).ToArray();
        if (invalidDims.Length > 0)
            throw new ArgumentOutOfRangeException(nameof(shape), $"All dimensions must be positive, but found {invalidDims[0]}.");

        totalElements = 1;
        foreach (var dim in shape)
            totalElements = checked(totalElements * dim);
        if (totalElements > int.MaxValue)
            throw new ArgumentException("Total tensor size exceeds maximum supported size.", nameof(shape));
    }

    /// <summary>
    /// Resolves the initial denoising sample: if the caller passed an explicit
    /// <paramref name="initialSample"/>, validates its length and returns it
    /// directly; otherwise draws fresh Gaussian noise via the seeded RNG.
    /// Shared between the sync and async Generate paths.
    /// </summary>
    private Vector<T> ResolveInitialSample(int[] shape, Random rng, Vector<T>? initialSample, long totalElements)
    {
        if (initialSample is not null)
        {
            if (initialSample.Length != (int)totalElements)
                throw new ArgumentException(
                    $"initialSample.Length ({initialSample.Length}) must equal the product of shape ({(int)totalElements}).",
                    nameof(initialSample));
            return initialSample;
        }
        return SampleNoise((int)totalElements, rng);
    }

    /// <summary>
    /// One denoising step. The latent consistency sampler gets fresh noise for every step but the last, as published; the
    /// other schedulers step without noise (eta 0).
    /// </summary>
    private protected Vector<T> TakeSchedulerStep(Vector<T> prediction, int timestep, Vector<T> sample, Func<Vector<T>> drawNoise)
    {
        var timesteps = _scheduler.Timesteps;
        return _scheduler is LCMScheduler<T> && timestep != timesteps[timesteps.Length - 1]
            ? _scheduler.Step(prediction, timestep, sample, NumOps.One, drawNoise())
            : _scheduler.Step(prediction, timestep, sample, NumOps.Zero);
    }

    /// <summary>The denoising steps of <see cref="Predict(Tensor{T})"/>.</summary>
    private protected virtual int PredictionSteps => _options.DefaultInferenceSteps != 0 ? _options.DefaultInferenceSteps : 10;

    /// <summary>
    /// The scheduler's input-scaling capability, or null when its sample already is the denoiser input
    /// (variance-preserving schedulers such as DDIM and DPM-Solver++).
    /// </summary>
    private protected INoiseSchedulerInputScaling<T>? SchedulerInputScaling => _scheduler as INoiseSchedulerInputScaling<T>;

    /// <summary>
    /// Scales unit Gaussian initial noise to the scheduler's initial noise level (diffusers'
    /// <c>latents * scheduler.init_noise_sigma</c>). Call after <c>SetTimesteps</c>.
    /// </summary>
    private protected Tensor<T> ScaleInitialNoise(Tensor<T> noise)
        => DiffusionSamplingSteps.ScaleInitialNoise(_scheduler, noise);

    /// <summary>
    /// The denoiser input for <paramref name="sample"/> at <paramref name="timestep"/> (diffusers'
    /// <c>scheduler.scale_model_input</c>); the sample itself is not modified.
    /// </summary>
    private protected Tensor<T> ScaleModelInputForStep(Tensor<T> sample, int timestep)
        => DiffusionSamplingSteps.ScaleModelInput(_scheduler, sample, timestep);

    /// <summary>
    /// Converts a variance-preserving noisy sample sqrt(a_t) x0 + sqrt(1 - a_t) eps (what <c>AddNoise</c> returns)
    /// into the scheduler's sampling coordinates: unchanged for variance-preserving schedulers, and
    /// x0 + sigma_t eps = x / sqrt(a_t) for sigma-space ones (diffusers' Euler/LMS/Heun <c>add_noise</c>).
    /// </summary>
    private protected Vector<T> ToSchedulerSampleSpace(Vector<T> varPreservingSample, int timestep)
        => DiffusionSamplingSteps.ToSchedulerSampleSpace(_scheduler, varPreservingSample, timestep);

    /// <summary>
    /// One step of a sampling loop in the scheduler's coordinates: <paramref name="predictNoise"/> sees
    /// <paramref name="sample"/> scaled to the denoiser's input coordinates (diffusers' <c>scale_model_input</c>), and
    /// the scheduler steps the unscaled sample.
    /// </summary>
    /// <param name="sample">The evolving sample, in the scheduler's sampling coordinates.</param>
    /// <param name="timestep">The current timestep.</param>
    /// <param name="predictNoise">
    /// The denoiser call for the step (both classifier-free guidance branches included); it receives the scaled input.
    /// </param>
    /// <returns>The sample at the next timestep, with the shape of <paramref name="sample"/>.</returns>
    /// <remarks>
    /// Every generation loop goes through this and starts from <see cref="ScaleInitialNoise"/> of its unit noise
    /// (after <c>SetTimesteps</c>) or from <see cref="NoiseToTimestep"/> of a clean latent, so sigma-space schedulers
    /// (Euler, Euler ancestral, Heun, LMS, DPM++ SDE) sample in every loop as in diffusers. For variance-preserving
    /// schedulers (DDIM, DDPM, DPM-Solver++, UniPC) the scaling is the identity.
    /// </remarks>
    private protected Tensor<T> DenoiseStep(Tensor<T> sample, int timestep, Func<Tensor<T>, Tensor<T>> predictNoise)
        => DiffusionSamplingSteps.DenoiseStep(_scheduler, sample, timestep, predictNoise);

    /// <summary>
    /// The start of an image-to-X loop: <paramref name="clean"/> noised with <paramref name="noise"/> to
    /// <paramref name="timestep"/> by the scheduler's forward process, in the scheduler's sampling coordinates
    /// (<see cref="ToSchedulerSampleSpace"/> of <c>AddNoise</c>).
    /// </summary>
    /// <param name="clean">The clean latent.</param>
    /// <param name="noise">Unit Gaussian noise of the same length.</param>
    /// <param name="timestep">The timestep denoising starts from.</param>
    /// <returns>The noisy start, with the shape of <paramref name="clean"/>.</returns>
    private protected Tensor<T> NoiseToTimestep(Tensor<T> clean, Tensor<T> noise, int timestep)
        => DiffusionSamplingSteps.NoiseToTimestep(_scheduler, clean, noise, timestep);

    /// <summary>
    /// Copies the evolving sample into the reusable model-input tensor, scaled to the denoiser's input
    /// coordinates when the scheduler needs it. Keeping one input tensor keeps its identity stable across steps.
    /// </summary>
    private static void LoadModelInput(Vector<T> sample, Tensor<T> modelInput,
        INoiseSchedulerInputScaling<T>? inputScaling, int timestep)
    {
        sample.AsSpan().CopyTo(modelInput.AsWritableSpan());
        if (inputScaling is null)
            return;
        var scaled = inputScaling.ScaleModelInput(modelInput, timestep);
        scaled.AsSpan().CopyTo(modelInput.AsWritableSpan());
    }

    /// <summary>
    /// Replaces every NaN / Infinity element of <paramref name="sample"/> with
    /// zero (Ho et al. 2020 §3.2 paper-minimum "Predict returns finite tensor"
    /// contract). Returns the sanitised count for diagnostic logging.
    /// </summary>
    private int SanitizeNonFiniteElements(Vector<T> sample)
    {
        int sanitizedCount = 0;
        var values = ConversionsHelper.ToDoubles<T>(sample.AsSpan());
        var span = sample.AsWritableSpan();
        var zero = NumOps.Zero;
        for (int si = 0; si < values.Length; si++)
        {
            double v = values[si];
            if (double.IsNaN(v) || double.IsInfinity(v))
            {
                span[si] = zero;
                sanitizedCount++;
            }
        }
        return sanitizedCount;
    }

    /// <summary>
    /// Sets the scheduler's inference timesteps for a sample of <paramref name="sampleShape"/>. A scheduler with
    /// resolution-dependent timestep shifting (diffusers' <c>use_dynamic_shifting</c>) first reads the sample's token
    /// count (<see cref="LatentTokenCount"/>), as diffusers' pipelines compute <c>image_seq_len</c> for <c>mu</c>.
    /// </summary>
    private protected void SetSchedulerTimesteps(int numInferenceSteps, int[] sampleShape)
    {
        if (_scheduler is IImageSequenceLengthAware sequenceAware && sampleShape.Length >= 2)
            sequenceAware.SetImageSequenceLength(LatentTokenCount(sampleShape));
        _scheduler.SetTimesteps(numInferenceSteps);
        OnSchedulerTimestepsSet();
    }

    /// <summary>
    /// Runs after <see cref="SetSchedulerTimesteps"/> installs a schedule; a latent model hands the denoiser the
    /// scheduler's continuous model timesteps (EDM's c_noise) here.
    /// </summary>
    private protected virtual void OnSchedulerTimestepsSet()
    {
    }

    /// <summary>
    /// The number of tokens the denoiser reads from a latent of <paramref name="sampleShape"/>:
    /// (height / <see cref="LatentPatchSize"/>) x (width / <see cref="LatentPatchSize"/>), times the frame count of a
    /// rank-5 video latent [batch, frames, channels, height, width] (LTX-Video's <c>video_sequence_length</c>).
    /// </summary>
    private protected virtual int LatentTokenCount(int[] sampleShape)
    {
        int patch = Math.Max(1, LatentPatchSize);
        int rank = sampleShape.Length;
        int tokens = Math.Max(1, sampleShape[rank - 2] / patch) * Math.Max(1, sampleShape[rank - 1] / patch);
        return rank == 5 ? tokens * Math.Max(1, sampleShape[1]) : tokens;
    }

    /// <summary>
    /// The side of the square latent patch the denoiser reads as one token (2 for FLUX's and CogView4's packed
    /// latents); the token count of a sample is what resolution-dependent timestep shifting reads.
    /// </summary>
    private protected virtual int LatentPatchSize => 1;

    /// <summary>Runs synchronous diffusion with an already resolved step count.</summary>
    /// <param name="shape">The dimensions of the sample to denoise.</param>
    /// <param name="numInferenceSteps">The number of denoising steps.</param>
    /// <param name="seed">The optional seed for inference noise.</param>
    /// <param name="initialSample">The noisy input supplied by prediction, or null to sample fresh noise.</param>
    /// <returns>The denoised sample.</returns>
    /// <remarks>Subclasses overriding the former four-argument Generate method must rename their
    /// override and base calls to GenerateCore and recompile. The asynchronous counterpart is
    /// <see cref="GenerateAsyncCore"/>.</remarks>
    protected virtual Tensor<T> GenerateCore(int[] shape, int numInferenceSteps, int? seed, Vector<T>? initialSample)
        => RunDenoisingLoop(shape, numInferenceSteps, seed, initialSample, conditionalPrediction: null);

    /// <summary>
    /// Samples with an explicit conditional predictor while retaining the shared scheduler,
    /// inference scopes and per-step arena lifecycle. The supplied noise is unit Gaussian;
    /// a scheduler's optional input-scaling capability is applied to the evolving latent only.
    /// </summary>
    /// <remarks>
    /// Construct conditioning tensors outside this call and keep the predictor's component graph
    /// stable for this model instance. The callback receives a normalized noisy latent; it must
    /// attach any unscaled source channels and return a prediction with the original latent shape.
    /// The ordinary generation route remains unchanged and still uses its compiled predictor.
    /// </remarks>
    protected Tensor<T> GenerateConditioned(int[] shape, int numInferenceSteps, int? seed,
        Vector<T>? standardNoise, Func<Tensor<T>, int, Tensor<T>> conditionalPrediction)
    {
        if (conditionalPrediction is null) throw new ArgumentNullException(nameof(conditionalPrediction));
        return RunDenoisingLoop(shape, numInferenceSteps, seed, standardNoise, conditionalPrediction);
    }

    private Tensor<T> RunDenoisingLoop(int[] shape, int numInferenceSteps, int? seed,
        Vector<T>? initialSample, Func<Tensor<T>, int, Tensor<T>>? conditionalPrediction)
    {
        ValidateGenerateInputs(shape, numInferenceSteps, out long totalElements);

        // Suppress tape recording during inference (like PyTorch torch.no_grad())
        using var _ = new NoGradScope<T>();

        var rng = CreateInferenceRng(seed);
        Vector<T> sample = ResolveInitialSample(shape, rng, initialSample, totalElements);

        // Set up the scheduler for inference
        SetSchedulerTimesteps(numInferenceSteps, shape);

        // Sigma-space schedulers start from noise of standard deviation sigma_max and take the denoiser input
        // scaled back to unit variance (diffusers' init_noise_sigma and scale_model_input), on every path.
        var inputScaling = SchedulerInputScaling;
        if (inputScaling is not null)
            sample = Engine.Multiply(sample, inputScaling.InitialNoiseSigma);
        else if (conditionalPrediction is not null && initialSample is not null)
            // A caller-supplied standard-noise vector is an input, not the loop's writable buffer.
            // Scaling already creates owned storage; schedulers without that capability need it too.
            sample = new Vector<T>(initialSample.ToArray());

        // Pre-allocate reusable tensor for the denoising loop to avoid
        // creating a new Tensor per step (50 allocations → 1). It owns its storage: the model input is
        // scaled in place, so it must not alias the carried sample.
        var sampleTensor = new Tensor<T>(shape);

        // Pre-allocate reusable noise prediction vector to avoid per-step allocation
        var noisePredVec = new Vector<T>(sample.Length);

        // #1706 (HiDream/MMDiTX; #1710 follow-up): a freshly-constructed noise predictor
        // materializes its lazy weights (LazyDense / conv / embedding) on its FIRST forward, via
        // the forward path. If that first forward runs inside the transient per-Generate arena
        // created below, those model-lifetime weights are RentPinned into it and freed when the
        // arena disposes at the end of THIS call — so the NEXT Generate reads recycled memory and
        // Predict becomes non-deterministic (confirmed: arena-on differs by ~5e5, arena-off is
        // exact, and a single warmup outside the arena restores determinism). Materialize them
        // once here with a single warmup forward OUTSIDE the arena so they land on the GC heap
        // (or an outer, longer-lived arena) and survive. One forward, one time per model; the
        // denoise loop's per-step arena recycling below is unchanged.
        if (conditionalPrediction is null ? !_lazyWeightsWarmed : !_conditionedWeightsWarmed)
        {
            int warmupTimestep = 0;
            foreach (var t in _scheduler.Timesteps) { warmupTimestep = t; break; }
            LoadModelInput(sample, sampleTensor, inputScaling, warmupTimestep);
            using (InferenceMode.Enter())
            {
                if (conditionalPrediction is null)
                    PredictNoiseStep(sampleTensor, warmupTimestep);
                else
                    conditionalPrediction(sampleTensor, warmupTimestep);
            }
            if (conditionalPrediction is null) _lazyWeightsWarmed = true;
            else _conditionedWeightsWarmed = true;
        }

        // Forward caching allocator (Tensors #661 consumer wiring, second boundary
        // after NeuralNetworkBase.Predict): a NoisePredictorBase forward is NOT a
        // NeuralNetworkBase.Predict call, so its per-step intermediate tensors are
        // never recycled by the Predict funnel. Run the whole denoise loop inside one
        // TensorArena and Reset() per step so every step's predictor + scheduler
        // intermediates are recycled rather than GC-churned — ~50 forwards per
        // generation is the dominant inference-time allocation source. The carried
        // latent (`sample`) is the one value that must survive each Reset, so it is
        // detached to a GC-owned buffer below. The pre-allocated `sampleTensor` /
        // `noisePredVec` are created above (outside the arena) and are therefore GC.
        // (The async GenerateAsyncCore path is intentionally NOT wrapped: TensorArena.Current
        // is [ThreadStatic] and `await ...ConfigureAwait(false)` can resume on another thread,
        // which would desynchronise the arena scope — an async-aware arena is a separate change.)
        //
        // Arena safety (issue #1668): the multi-step denoise loop was previously NOT
        // arena-safe because diffusion forward layers retained per-forward backward-
        // activation caches (`_lastInput`, pre-SiLU buffers, attention reshape scratch).
        // Those fields held references into arena scratch; the per-step arena.Reset()
        // recycled that scratch, so a later step's allocation aliased a still-referenced
        // cached buffer and corrupted its shape/data (a downsample conv output emerging
        // with a stale [B, H*W, C] attention layout → "Input has N channels but layer
        // expects M", and a native crash when it corrupted the shared pool).
        //
        // The fix is the InferenceMode scope below: it is the torch.inference_mode()
        // analog, and every layer's ShouldCacheForBackward guard is false inside it, so
        // no backward-activation cache is populated during the denoise loop. With nothing
        // referencing scratch across a Reset, the per-step recycle is safe. The carried
        // latent (`sample`) is separately detached to a GC buffer each step (below).
        using var _inferenceScope = InferenceMode.Enter();
        using var arena = (InferenceArenaSettings.Enabled && InferenceArenaSettings.DiffusionDenoiseEnabled)
            ? TensorArena.Create()
            : null;

        // Iterative denoising loop
        foreach (var timestep in _scheduler.Timesteps)
        {
            // Update tensor data in-place from sample vector using Span copy (scaled to the model input)
            LoadModelInput(sample, sampleTensor, inputScaling, timestep);

            // Predict the noise
            var noisePrediction = conditionalPrediction is null
                ? PredictNoiseStep(sampleTensor, timestep)
                : conditionalPrediction(sampleTensor, timestep);

            // Copy prediction to pre-allocated vector (avoids ToVector() allocation).
            // Fail fast on length mismatch — silently truncating or leaving stale
            // values in noisePredVec would produce corrupted denoising steps.
            var predSpan = noisePrediction.AsSpan();
            if (predSpan.Length != noisePredVec.Length)
            {
                throw new InvalidOperationException(
                    $"PredictNoise output length ({predSpan.Length}) does not match the " +
                    $"latent/sample length ({noisePredVec.Length}). Check that the noise " +
                    $"predictor's output shape matches the input tensor shape.");
            }
            predSpan.CopyTo(noisePredVec.AsWritableSpan());

            // Perform one denoising step
            sample = TakeSchedulerStep(noisePredVec, timestep, sample, () => SampleNoise(noisePredVec.Length, rng));

            // Detach the carried latent to a GC-owned buffer so it survives the
            // arena Reset() below: Vector arithmetic in _scheduler.Step routes its
            // output through TensorAllocator.Rent (arena Tier-0), so without this copy
            // `sample` would point into recycled scratch on the next step. new Vector<T>(len)
            // allocates a plain GC array; arena?.Reset() then recycles every other per-step
            // tensor (predictor intermediates, scheduler temporaries).
            if (arena != null)
            {
                var detached = new Vector<T>(sample.Length);
                sample.AsSpan().CopyTo(detached.AsWritableSpan());
                sample = detached;
            }

            // NaN/Inf guard per Ho et al. 2020 §3.2: a trained DDPM produces
            // bounded predictions ε ≈ N(0, I), but an untrained / randomly-
            // initialized noise predictor can emit values orders of magnitude
            // past that, and the scheduler's α_t / β_t math then accumulates
            // the blow-up into Inf/NaN within a handful of steps. Clip
            // non-finite elements to zero so Predict on an untrained model
            // returns a finite tensor (the documented paper-minimum
            // contract), matching the Song et al. 2020 DDIM paper's
            // "noise-only sampling = finite noise output" invariant.
            int sanitizedCount = SanitizeNonFiniteElements(sample);
            if (sanitizedCount > 0)
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"DiffusionModelBase.Generate: sanitized {sanitizedCount} non-finite element(s) at timestep {timestep}.");
            }

            // Recycle this step's intermediates (predictor activations + scheduler
            // temporaries) for the next step. The only value carried forward —
            // `sample` — was detached to GC above, and sampleTensor/noisePredVec
            // live outside the arena, so the reset is safe. Without this the arena
            // would accumulate all ~50 steps and only free on loop exit.
            arena?.Reset();
        }

        return new Tensor<T>(shape, sample);
    }

    /// <inheritdoc />
    public abstract Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep);

    /// <summary>
    /// Batched per-element noise prediction (industry-standard DDPM training pattern).
    /// Default implementation slices the batch and calls scalar <see cref="PredictNoise"/>
    /// per element — subclasses should override with a fused batched forward to keep
    /// training on-device. <paramref name="noisyBatch"/> is shape <c>[B, ...]</c>;
    /// <paramref name="timesteps"/> is a <c>[B]</c> int vector.
    /// </summary>
    public virtual Tensor<T> PredictNoiseBatched(Tensor<T> noisyBatch, int[] timesteps)
    {
        int batchSize = noisyBatch.Shape[0];
        if (timesteps.Length != batchSize)
            throw new ArgumentException(
                $"timesteps length {timesteps.Length} does not match batch size {batchSize}.",
                nameof(timesteps));

        // Batch of 1 (the overwhelmingly common training/eval case): the "per element" slice IS
        // the whole tensor, so call PredictNoise directly on the full batched tensor. This is the
        // exact pre-#1843 contract (Train fed the full [1, C, H, W] tensor straight to PredictNoise)
        // and it keeps the forward on the gradient tape. The per-element loop below instead rebuilds
        // each element via host-side AsSpan copies, which (a) dropped the leading batch dim so the
        // scalar PredictNoise saw a rank-3 [C, H, W] — breaking the UNet noise predictors (DreamFusion
        // "Tensor shapes must match. Got [1, 64, 32, 32] and [64, 32, 32]" in the ResBlock residual
        // add; DDPM's Rank==4 gate falling back to a zero prediction so its lazy layers never
        // initialized -> "no trainable parameters") — and (b) detached the prediction from the tape.
        // #1843 regression fix.
        if (batchSize == 1)
            return PredictNoise(noisyBatch, timesteps[0]);

        // batch > 1: each element is narrowed out at the SAME rank as noisyBatch ([B, C, H, W] -> [1, C, H, W]),
        // predicted at its own timestep, and the predictions concatenated back, all through engine ops. The loop
        // this replaced copied elements in and out through host spans into fresh tensors, which cut the tape: the
        // loss of a batched Train no longer depended on any weight, so every gradient was empty and Adam never
        // moved a parameter (measured on StableDiffusion15: 0 of 93 tensors with gradient moved per step).
        var predictions = new Tensor<T>[batchSize];
        for (int b = 0; b < batchSize; b++)
            predictions[b] = PredictNoise(Engine.TensorNarrow(noisyBatch, 0, b, 1), timesteps[b]);
        return Engine.TensorConcatenate(predictions, 0);
    }

    /// <summary>
    /// Runs one denoising-step noise prediction, optionally inside a GPU deferred execution graph
    /// (AiDotNet.Tensors #642) when <see cref="DiffusionModelOptions{T}.UseGpuExecutionGraph"/> is
    /// enabled and the active engine is a CUDA <c>DirectGpuTensorEngine</c>. Recording the whole
    /// forward into one graph keeps intermediates on-device, fuses kernels, overlaps streams, reuses
    /// buffers, and drops per-op host round-trips — the substrate a CUDA-graph capture replays.
    /// A recoverable failure (or a non-CUDA / unavailable engine) transparently falls back to the
    /// eager <see cref="PredictNoise"/> — but only failures that surface as exceptions are caught;
    /// an op that is not yet deferred-correct can still silently produce wrong-but-finite output, so
    /// this is NOT an unconditional "never worse than eager" guarantee (see
    /// <see cref="DiffusionModelOptions{T}.UseGpuExecutionGraph"/>).
    /// </summary>
    // #1650/#638: the predictor's own CUDA-graph STREAM capture (AIDOTNET_DIFFUSION_CUDA_GRAPH=1, handled inside
    // PredictNoise) and the #642 deferred-recording scope are MUTUALLY EXCLUSIVE graph mechanisms on the same
    // engine stream — running the deferred scope around a PredictNoise that itself stream-captures conflicts.
    // When stream capture is on it SUPERSEDES the deferred scope, so skip the scope and let PredictNoise capture.
    // Read the env LIVE each call (not a cached static): it's the mutual-exclusion switch between the predictor's
    // stream capture and the #642 deferred scope, so a value cached before the env is set could wrap a
    // stream-capturing PredictNoise in the deferred scope. A per-step env read is negligible. (CodeRabbit #671/#1650)
    private static bool PredictorStreamCapture =>
        System.Environment.GetEnvironmentVariable("AIDOTNET_DIFFUSION_CUDA_GRAPH") == "1";

    private Tensor<T> PredictNoiseStep(Tensor<T> noisySample, int timestep)
    {
        if (!_options.UseGpuExecutionGraph || PredictorStreamCapture)
            return PredictNoise(noisySample, timestep);

        var engine = AiDotNetEngine.Current as AiDotNet.Tensors.Engines.DirectGpuTensorEngine;
        if (engine is null || !engine.IsGpuAvailable)
        {
            // Enabled but there is no CUDA engine to record into → this IS a fallback per the
            // diagnostics contract (the "no GPU" case documented on
            // DiffusionDeferredStepDiagnostics.FellBackCount), so count it rather than returning
            // eager silently and undercounting non-CUDA fallbacks.
            DiffusionDeferredStepDiagnostics.RecordFellBack();
            return PredictNoise(noisySample, timestep);
        }

        try
        {
            // ExecuteEagerlyWhileRecording=true is REQUIRED for correctness: the RecordingGpuBackend overrides
            // only a subset of ops, so non-overridden UNet ops (GroupNorm, reductions, upsample, concat) would
            // otherwise execute eagerly mid-record reading not-yet-produced buffers → garbage (#1650/#642 trace-
            // by-execution fix). Without it the deferred path silently produces wrong-but-finite denoising.
            using var scope = engine.BeginDeferredScope(
                new AiDotNet.Tensors.Engines.Gpu.GpuExecutionOptions { ExecuteEagerlyWhileRecording = true });
            if (scope is null)
            {
                DiffusionDeferredStepDiagnostics.RecordFellBack();
                return PredictNoise(noisySample, timestep);
            }

            // Ops inside PredictNoise route through DeferredScope.Current.RecordingBackend
            // automatically; Execute() replays the recorded, optimized graph. The result tensor
            // stays GPU-resident (lazy) and is materialised on first CPU read by the caller — its
            // output buffer is owned by the activation cache, so it survives the scope dispose.
            var prediction = PredictNoise(noisySample, timestep);
            scope.Execute();
            // Materialise the result to a GC-owned CPU tensor BEFORE the deferred scope disposes.
            // The lazy result is GPU-resident and its backing buffer is owned by the scope's
            // recording backend / activation cache, which is torn down on scope dispose — reading
            // it AFTER dispose (as the denoise loop does, via AsSpan) yields recycled/garbage
            // values. ToArray() forces the GPU->CPU download while the buffers are still alive,
            // and wrapping in a fresh Tensor detaches from the scope-owned storage. (Mirrors the
            // inference-arena DetachFromArena pattern.)
            var dims = new int[prediction.Rank];
            for (int d = 0; d < dims.Length; d++) dims[d] = prediction.Shape[d];
            var materialized = new Tensor<T>(prediction.ToArray(), dims);
            DiffusionDeferredStepDiagnostics.RecordExecuted();
            return materialized;
        }
        // Fall back to eager only for RECOVERABLE failures (an op not yet deferred-correct, a
        // transient GPU/runtime fault, a deferred-scope rejection). Unrecoverable conditions
        // (host OOM, access violation, stack overflow) are NOT masked — re-running the same
        // forward eagerly cannot help and would hide a real fault behind a "never worse than
        // eager" claim, exactly the silent-wrong-output risk #1650 is meant to avoid.
        catch (System.Exception ex) when (!IsUnrecoverable(ex))
        {
            DiffusionDeferredStepDiagnostics.RecordFellBack();
            System.Diagnostics.Trace.TraceWarning(
                "DiffusionModelBase.PredictNoiseStep: deferred GPU forward failed, falling back to "
              + $"eager PredictNoise (timestep {timestep}): {ex.GetType().Name}: {ex.Message}");
            return PredictNoise(noisySample, timestep);
        }
    }

    private static bool IsUnrecoverable(System.Exception ex) =>
        ex is OutOfMemoryException
           or System.StackOverflowException
           or System.AccessViolationException;

    /// <inheritdoc />
    /// <remarks>
    /// Strict single-timestep contract. Multi-timestep batch processing (different
    /// timesteps per sample) is not implemented at the base level — concrete
    /// diffusion variants that need per-sample timesteps must override this and
    /// loop over the batch. Passing a multi-element <paramref name="timesteps"/>
    /// throws <see cref="NotSupportedException"/> rather than silently using
    /// only <c>timesteps[0]</c> and corrupting the loss.
    /// </remarks>
    public virtual T ComputeLoss(Tensor<T> cleanSamples, Tensor<T> noise, int[] timesteps)
    {
        if (cleanSamples == null)
            throw new ArgumentNullException(nameof(cleanSamples));
        if (noise == null)
            throw new ArgumentNullException(nameof(noise));
        if (timesteps == null || timesteps.Length == 0)
            throw new ArgumentException("Timesteps must be a non-empty array.", nameof(timesteps));
        if (timesteps.Length != 1)
        {
            throw new NotSupportedException(
                $"DiffusionModelBase.ComputeLoss requires exactly one timestep " +
                $"(got {timesteps.Length}). Override this method in subclasses that need " +
                $"per-sample timesteps to loop over the batch and accumulate per-sample loss.");
        }

        var cleanVector = cleanSamples.ToVector();
        var noiseVector = noise.ToVector();

        // Add noise to clean samples at the given timestep.
        var noisySample = _scheduler.AddNoise(cleanVector, noiseVector, timesteps[0]);

        // Create tensor for noise prediction
        var noisySampleTensor = new Tensor<T>(cleanSamples._shape, noisySample);

        // The target of the scheduler's prediction type; an EDM-preconditioned scheduler replaces both the
        // denoiser input and the target with its own.
        var target = ComputeTrainingTarget(cleanVector, noiseVector, timesteps[0]);
        if (PrepareEdmTrainingPair(cleanVector, noiseVector, cleanSamples._shape, timesteps) is { } edm)
        {
            noisySampleTensor = edm.Input;
            target = edm.Target;
        }

        // Predict the noise (or velocity / clean sample, per the scheduler's prediction type)
        PrepareTrainingTimestepEmbedding();
        var prediction = PredictNoise(noisySampleTensor, timesteps[0]);

        return LossFunction.CalculateLoss(prediction.ToVector(), target);
    }

    /// <summary>
    /// The regression target of the denoising loss for <paramref name="cleanSample"/> noised with
    /// <paramref name="noise"/> at <paramref name="timestep"/>: the scheduler's own target when it defines one
    /// (<see cref="INoiseSchedulerTrainingTarget{T}"/>, e.g. the velocity noise - x_0 of flow matching), otherwise the
    /// variance-preserving target of its prediction type: the noise (epsilon), sqrt(a_t) eps - sqrt(1 - a_t) x_0
    /// (v-prediction) or x_0 (sample).
    /// </summary>
    private protected Vector<T> ComputeTrainingTarget(Vector<T> cleanSample, Vector<T> noise, int timestep)
    {
        if (_scheduler is INoiseSchedulerTrainingTarget<T> schedulerTarget)
            return schedulerTarget.GetTrainingTarget(cleanSample, noise, timestep);

        switch (_scheduler.Config.PredictionType)
        {
            case DiffusionPredictionType.Sample:
                return cleanSample;

            case DiffusionPredictionType.VPrediction:
                T alphaCumprod = _scheduler.GetAlphaCumulativeProduct(timestep);
                return Engine.Subtract(
                    Engine.Multiply(noise, NumOps.Sqrt(alphaCumprod)),
                    Engine.Multiply(cleanSample, NumOps.Sqrt(NumOps.Subtract(NumOps.One, alphaCumprod))));

            default:
                return noise;
        }
    }

    /// <summary>
    /// Before a training forward: a scheduler with continuous model timesteps has the denoiser embed them, as
    /// inference does after <see cref="SetSchedulerTimesteps"/>, so training and sampling embed the same noise level.
    /// </summary>
    private void PrepareTrainingTimestepEmbedding()
    {
        if (_scheduler is IContinuousModelTimesteps)
            OnSchedulerTimestepsSet();
    }

    /// <summary>
    /// The denoiser input and regression target of an EDM-preconditioned scheduler (Karras et al. 2022, Table 1), or
    /// null for any other scheduler. Sampling scales the sigma-space sample x_0 + sigma n by
    /// c_in = 1 / sqrt(sigma^2 + sigma_data^2) and reads the output F through
    /// D = c_skip (x_0 + sigma n) + c_out F, so training feeds c_in (x_0 + sigma n) and regresses
    /// F = (x_0 - c_skip (x_0 + sigma n)) / c_out (c_out negated for v-prediction), with
    /// c_skip = sigma_data^2 / (sigma^2 + sigma_data^2) and c_out = sigma sigma_data / sqrt(sigma^2 + sigma_data^2).
    /// The plain mean squared error on F is EDM's loss weighting lambda(sigma) c_out^2 = 1.
    /// </summary>
    /// <remarks>
    /// sigma is read from the scheduler's variance-preserving view alpha = 1 / (1 + sigma^2) and c_in from its input
    /// scaling, so the pair uses exactly the noise level and preconditioning the scheduler samples with.
    /// </remarks>
    [AiDotNet.Attributes.ScalarKernel("per batch element (B scalars) EDM preconditioning coefficients")]
    private protected (Tensor<T> Input, Vector<T> Target)? PrepareEdmTrainingPair(
        Vector<T> clean, Vector<T> noise, int[] shape, int[] timesteps)
    {
        if (_scheduler is not IContinuousModelTimesteps || _scheduler is not INoiseSchedulerInputScaling<T> inputScaling)
            return null;

        int perElement = clean.Length / timesteps.Length;
        var input = new Vector<T>(clean.Length);
        var target = new Vector<T>(clean.Length);
        var inputSpan = input.AsWritableSpan();
        var targetSpan = target.AsWritableSpan();
        var unit = new Tensor<T>(new[] { 1 }, new Vector<T>(new[] { NumOps.One }));
        bool vPrediction = _scheduler.Config.PredictionType == DiffusionPredictionType.VPrediction;
        for (int b = 0; b < timesteps.Length; b++)
        {
            int timestep = timesteps[b];
            double alpha = NumOps.ToDouble(_scheduler.GetAlphaCumulativeProduct(timestep));
            double sigmaSquared = Math.Max(0.0, (1.0 / alpha) - 1.0);
            double cIn = NumOps.ToDouble(inputScaling.ScaleModelInput(unit, timestep).AsSpan()[0]);
            double total = 1.0 / (cIn * cIn); // sigma^2 + sigma_data^2
            double sigmaDataSquared = Math.Max(0.0, total - sigmaSquared);
            double cSkip = sigmaDataSquared / total;
            double cOut = Math.Sqrt(sigmaSquared * sigmaDataSquared) * cIn;
            if (vPrediction) cOut = -cOut;

            var x0 = clean.GetSubVector(b * perElement, perElement);
            var sigmaSample = Engine.Add(x0,
                Engine.Multiply(noise.GetSubVector(b * perElement, perElement), NumOps.FromDouble(Math.Sqrt(sigmaSquared))));
            Engine.Multiply(sigmaSample, NumOps.FromDouble(cIn)).AsSpan()
                .CopyTo(inputSpan.Slice(b * perElement, perElement));
            Engine.Multiply(Engine.Subtract(x0, Engine.Multiply(sigmaSample, NumOps.FromDouble(cSkip))),
                    NumOps.FromDouble(1.0 / cOut)).AsSpan()
                .CopyTo(targetSpan.Slice(b * perElement, perElement));
        }

        return (new Tensor<T>(shape, input), target);
    }

    /// <summary>
    /// <see cref="ComputeTrainingTarget(Vector{T}, Vector{T}, int)"/> for a training batch whose element b (of
    /// <c>timesteps.Length</c> equal slices) was noised at <c>timesteps[b]</c>.
    /// </summary>
    private Vector<T> ComputeTrainingTargetBatch(Tensor<T> cleanSamples, Vector<T> noise, int[] timesteps)
    {
        if (_scheduler is not INoiseSchedulerTrainingTarget<T>
            && _scheduler.Config.PredictionType == DiffusionPredictionType.Epsilon)
            return noise;

        var clean = cleanSamples.ToVector();
        if (timesteps.Length == 1)
            return ComputeTrainingTarget(clean, noise, timesteps[0]);

        int perElement = clean.Length / timesteps.Length;
        var target = new Vector<T>(clean.Length);
        var targetSpan = target.AsWritableSpan();
        for (int b = 0; b < timesteps.Length; b++)
        {
            var elementTarget = ComputeTrainingTarget(
                clean.GetSubVector(b * perElement, perElement), noise.GetSubVector(b * perElement, perElement), timesteps[b]);
            elementTarget.AsSpan().CopyTo(targetSpan.Slice(b * perElement, perElement));
        }

        return target;
    }

    #endregion

    #region IModel<Tensor<T>, Tensor<T>, ModelMetadata<T>> Implementation

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Performs one training step using the denoising score matching objective.
    /// Computes gradients and updates model parameters using the configured learning rate.
    /// </para>
    /// <para><b>For Beginners:</b> This method performs a single training iteration:
    /// <list type="number">
    /// <item><description>Computes how wrong the model's noise predictions are (gradients)</description></item>
    /// <item><description>Adjusts the model's parameters using the learning rate to make better predictions</description></item>
    /// </list>
    /// You can control the step size by setting the LearningRate in the options.</para>
    /// </remarks>
    /// <summary>
    /// Forces quantization-aware training ON (G5, #1624): from the next <see cref="Train"/> step the
    /// forward pass uses fake-quantized weights (quantize→dequantize, simulating int8 inference
    /// precision) while keeping full-precision shadow weights that the optimizer updates (a
    /// straight-through estimator), so the model learns weights that survive post-training int8
    /// quantization. QAT is opt-in and OFF by default at every model size — call this to engage it
    /// (foundation-scale models that target int8 deployment opt in here). QAT is lossy — it changes the
    /// training trajectory. Pass a
    /// <see cref="QuantizationConfiguration"/> to tune bit width / symmetry; default is symmetric int8.
    /// </summary>
    public void EnableQuantizationAwareTraining(QuantizationConfiguration? config = null)
    {
        _qatExplicit = true;
        _qatConfig = config;
        _qatHook = null; // rebuilt lazily in Train with the new config
    }

    /// <summary>Forces quantization-aware training OFF (the default); use after an explicit enable.</summary>
    public void DisableQuantizationAwareTraining()
    {
        _qatExplicit = false;
        _qatHook = null;
    }


    /// <summary>
    /// Whether quantization-aware training is engaged for <see cref="Train"/> (G5, #1624). Opt-in and OFF
    /// by default at every model size; turn it on/off explicitly via
    /// <see cref="EnableQuantizationAwareTraining"/> / <see cref="DisableQuantizationAwareTraining"/>.
    /// </summary>
    public bool IsQuantizationAwareTrainingEnabled =>
        // Opt-in, default OFF — matching the Train() contract comment, the project's
        // streaming/activation-checkpointing convention, and PyTorch (torch QAT is always
        // explicit, never engaged by model size). The previous auto-engage-by-parameter-
        // count (>= 500M) silently turned QAT ON for every foundation-scale diffusion model:
        // each train step then fake-quantized ALL ~1.8B weights (a serial ToVector copy of
        // the full weight set + per-element requantize + copy-back), which a CPU profile
        // measured at ~96s/iter of pure overhead — over half a Kandinsky train step — AND,
        // being lossy, changed the training trajectory of the vanilla-DDPM contract tests.
        // Foundation models that target int8 deployment opt in via EnableQuantizationAwareTraining().
        _qatExplicit ?? false;

    /// <summary>
    /// Prepares the clean sample that receives scheduler noise during diffusion training.
    /// </summary>
    /// <remarks>
    /// Unconditional diffusion models train directly on <paramref name="input"/>. Conditional
    /// models can override this hook to train on a transformed target while reusing the base
    /// scheduler, gradient tape, clipping, and optimizer implementation.
    /// </remarks>
    protected virtual Tensor<T> PrepareTrainingSample(
        Tensor<T> input,
        Tensor<T> expectedOutput) => input;

    /// <summary>
    /// Whether a training sample carries a leading batch axis, so each element gets its own timestep. Rank 1 is one
    /// sample; by default any higher rank is a batch along axis 0.
    /// </summary>
    protected virtual bool IsBatchedTrainingSample(Tensor<T> sample) => sample.Rank >= 2;

    /// <summary>
    /// Predicts scheduler noise for a prepared training sample.
    /// </summary>
    /// <remarks>
    /// Conditional subclasses override this hook to supply image, video, text, mask, or control
    /// inputs without duplicating the base DDPM training and optimizer implementation.
    /// </remarks>
    protected virtual Tensor<T> PredictTrainingNoise(
        Tensor<T> noisySample,
        int[] timesteps,
        bool isBatched,
        Tensor<T> input,
        Tensor<T> expectedOutput) =>
        isBatched
            ? PredictNoiseBatched(noisySample, timesteps)
            : PredictNoise(noisySample, timesteps[0]);

    /// <inheritdoc />
    public virtual void Train(Tensor<T> input, Tensor<T> expectedOutput)
    {
        _lastTrainingParameterGradients = null;
        _trainingGradientSurfaceUnavailable = false;
        // Copy-on-write: if this model shares weight tensors with a clone/parent, give it a private
        // copy before we mutate weights in place below, so the other model isn't corrupted.
        EnsureOwnWeights();

        // G5 (#1624) quantization-aware training (opt-in, default OFF). Fake-quantize the weights the
        // forward will use, keeping full-precision shadows to restore before the optimizer update — the
        // straight-through estimator: gradients computed against the quantized values update the
        // full-precision weights. Quantization happens OUTSIDE the gradient tape, so the STE is implicit
        // (the tape treats the quantized values as the leaf weights). On the very first step the lazy
        // layers aren't resolved yet (empty/zero-length collection) so this is a natural no-op warmup.
        Tensor<T>[]? qatParams = null;
        Vector<T>[]? qatShadows = null;
        if (IsQuantizationAwareTrainingEnabled)
        {
            _qatHook ??= new QATTrainingHook<T>(_qatConfig ?? new QuantizationConfiguration { QATWarmupEpochs = 0 });
            qatParams = CollectTrainableParameters();
            if (qatParams.Length > 0)
            {
                _qatHook.Reset(); // fresh per-tensor scales each step, tracking the current weight range
                qatShadows = new Vector<T>[qatParams.Length];
                for (int i = 0; i < qatParams.Length; i++)
                {
                    qatShadows[i] = qatParams[i].ToVector();
                    if (qatShadows[i].Length == 0) continue;
                    var quantized = _qatHook.ApplyFakeQuantization(qatShadows[i], "qat_param_" + i);
                    var span = qatParams[i].Data.Span;
                    quantized.AsSpan().Slice(0, Math.Min(span.Length, quantized.Length)).CopyTo(span);
                }
            }
        }

        // Tape-based direct per-tensor SGD step. The forward pass records Engine
        // ops onto the thread-local gradient tape, backward returns per-tensor
        // gradients, and we apply them in place via param -= lr * grad. This
        // bypasses the legacy flat-vector round-trip (GetParameters →
        // FlattenGradients → ApplyGradients → SetParameters) entirely — that
        // path doesn't work once the reflection walker discovers more trainable
        // tensors than GetParameters knows about, which is now the norm after
        // migrating layers like FlashAttentionLayer from Matrix<T> to Tensor<T>.

        var (noisySampleTensor, targetVector, timesteps, isBatched) = DrawDenoisingTask(input, expectedOutput);
        int batchSize = timesteps.Length;
        PrepareTrainingTimestepEmbedding();

        // Fused path: forward, loss, backward and the optimizer update as one compiled plan, on the shared
        // session every base class trains through, with the timesteps as a plan input. It must own the
        // optimizer from the first step: an eager first step would leave its Adam moments in the eager
        // optimizer, and the plan would restart them from zero (a full learning-rate step off per step). QAT
        // stays eager: its straight-through estimator restores full-precision weights between backward and update.
        if (!IsQuantizationAwareTrainingEnabled
            && CanPredictFromTimestepTensor
            && TensorCodecOptions.Current.EnableCompilation
            && PrepareFusedDenoising(noisySampleTensor, timesteps, isBatched, input, expectedOutput) is { } fusedOptimizer
            && TryFusedDenoisingStep(noisySampleTensor, targetVector, timesteps, batchSize, input, expectedOutput, fusedOptimizer))
        {
            // The fused optimizer owns its gradient buffers and does not expose them; say so rather than leave
            // a stale or empty public snapshot behind.
            if (RetainTrainingGradientSurface)
                _trainingGradientSurfaceUnavailable = true;
            FusedTrainingStepCount++;
            return;
        }

        EagerTrainingStepCount++;

        // The eager step: the shared TapeTrainingStepper loop (forward and loss under the tape, gradients of the
        // trainable tensors collected AFTER the forward so lazily initialized layers are seen, update inside the
        // tape's scope). Batched inputs route through the per-element PredictNoiseBatched (Ho et al. 2020 canonical
        // pattern); rank-1 unbatched inputs go through the scalar PredictNoise for backward compat.
        //
        // DDPM training objective (Ho et al. 2020, L_simple = E[||eps - eps_theta||^2]) is the MEAN squared error
        // between predicted and true noise, matching HuggingFace diffusers' F.mse_loss. A SUM scales the gradient by
        // the element count and destabilised plain SGD (Imagen2's Training_ShouldReducePredictionError rose
        // 0.317 -> 0.321 over 10 steps). The objective replays the same timesteps and noise when an optimizer
        // re-evaluates it (line search).
        // A model that predicts from a timestep tensor runs the whole batch through one forward, each element at its
        // own timestep; the int-array path runs one forward per element.
        var denoisingLoss = DenoisingLoss(noisySampleTensor, targetVector, timesteps, isBatched, input, expectedOutput);

        Tensor<T>[]? trainedTensors = null;
        IReadOnlyList<Tensor<T>> TrainedTensors()
        {
            trainedTensors = CollectTrainableParameters();
            if (trainedTensors.Length == 0)
            {
                throw new InvalidOperationException(
                    $"{GetType().Name} has no trainable parameters discoverable via " +
                    "CollectTrainableParameters. Make sure layers register their weights via " +
                    "LayerBase.RegisterTrainableParameter so the gradient tape can reach them.");
            }
            return trainedTensors;
        }

        // Global gradient-norm clipping (clip_grad_norm_(params, 1.0), the diffusers / SVD recipe) is the default
        // optimizer's MaxGradientNorm, applied inside its Step on the SIMD path.
        //
        // G5 (#1624): the full-precision shadow weights are restored before the optimizer step, so the update lands
        // on full precision (straight-through estimator): the forward used the quantized values, the gradients are
        // computed against them but applied to the full-precision weights.
        //
        // Default optimizer: paper-faithful Adam (DDPM: beta1=0.9, beta2=0.999, eps=1e-8, no weight decay, fixed LR
        // captured at the first Train). Supply DiffusionModelOptions.OptimizerFactory for schedules.
        var trainingOptimizer = GetOrCreateTrainingOptimizer();
        Action<IReadOnlyDictionary<Tensor<T>, Tensor<T>>>? gradientHook = RetainTrainingGradientSurface
            ? gradients => RetainTrainingParameterGradients(trainedTensors ?? CollectTrainableParameters(), gradients)
            : null;
        T eagerLoss;
        if (qatParams is { } shadowedParams && qatShadows is { } shadows)
        {
            eagerLoss = AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
                TrainedTensors,
                denoisingLoss,
                trainingOptimizer,
                onGradients: gradientHook,
                beforeUpdate: () =>
                {
                    for (int i = 0; i < shadowedParams.Length; i++)
                        RestoreShadow(shadowedParams[i], shadows[i]);
                });
        }
        else
        {
            // True eager step: models reaching this fallback either lack CanPredictFromTimestepTensor (so timesteps
            // is a host int[] that must not be baked into a compiled closure plan) or declined fused denoising above.
            var placeholder = new Tensor<T>(new[] { 1 });
            eagerLoss = AiDotNet.Training.TapeTrainingStepper<T>.EagerStep(
                new AiDotNet.Training.FusedTrainingStepRequest<T>
                {
                    Layers = Array.Empty<ITrainableLayer<T>>(),
                    Input = placeholder,
                    Target = placeholder,
                    Forward = _ => denoisingLoss(),
                    ComputeLoss = (loss, _) => loss,
                    Optimizer = trainingOptimizer,
                    ExtraParameters = new DeferredParameterList(TrainedTensors),
                    OnEagerGradients = gradientHook,
                },
                owner: this);
        }
        RecordTrainingLoss(eagerLoss);
    }

    /// <summary>
    /// The mean squared error a training step minimizes, on the noise and timesteps drawn from <paramref name="seed"/>, without
    /// training: the same seed gives the same draw, so the losses of two evaluations differ only through the weights.
    /// </summary>
    /// <remarks>No caption is dropped, and an image is encoded to the mean of its latent distribution instead of a sample of it.</remarks>
    internal T EvaluateDenoisingLoss(Tensor<T> input, Tensor<T> expectedOutput, int seed)
    {
        var training = RandomGenerator;
        RandomGenerator = Tensors.Helpers.RandomHelper.CreateSeededRandom(seed);
        _evaluatesLoss = true;
        try
        {
            using var noGrad = new NoGradScope<T>();
            var (noisySample, target, timesteps, isBatched) = DrawDenoisingTask(input, expectedOutput);
            PrepareTrainingTimestepEmbedding();
            return DenoisingLoss(noisySample, target, timesteps, isBatched, input, expectedOutput)()[0];
        }
        finally
        {
            _evaluatesLoss = false;
            RandomGenerator = training;
        }
    }

    /// <summary>Whether the current pass measures the training loss without training.</summary>
    private protected bool EvaluatesLoss => _evaluatesLoss;

    [Scratch]
    private bool _evaluatesLoss;

    // A step's noisy sample, what the network must predict from it, and the timesteps, drawn from RandomGenerator.
    private (Tensor<T> NoisySample, Vector<T> Target, int[] Timesteps, bool IsBatched) DrawDenoisingTask(
        Tensor<T> input, Tensor<T> expectedOutput)
    {
        // Conditional diffusion models can use input only as conditioning and train against a
        // transformed expected output, such as the VAE latent of an HR target.
        var trainingSample = PrepareTrainingSample(input, expectedOutput);
        if (trainingSample is null)
            throw new InvalidOperationException(
                $"{GetType().Name}.{nameof(PrepareTrainingSample)} returned null.");
        if (trainingSample.Length == 0)
            throw new InvalidOperationException(
                $"{GetType().Name}.{nameof(PrepareTrainingSample)} returned an empty tensor.");

        // Industry-standard batched-per-element timesteps (Ho et al. 2020, HuggingFace
        // diffusers reference): sample a distinct timestep per batch element instead of
        // one timestep for the whole batch. Decorrelates the noise-schedule signal
        // across the batch, which is the canonical DDPM training pattern.
        //
        // Rank-1 input (unbatched, historical AiDotNet contract) still gets a single
        // timestep; rank ≥ 2 gets per-element timesteps unless the model reads it as one sample.
        bool isBatched = IsBatchedTrainingSample(trainingSample);
        int batchSize = isBatched ? trainingSample.Shape[0] : 1;
        var timesteps = new int[batchSize];
        for (int b = 0; b < batchSize; b++)
            timesteps[b] = RandomGenerator.Next(_scheduler.Config.TrainTimesteps);
        // Legacy scalar view — retained for downstream code that reads the "current"
        // timestep (e.g. QAT hook telemetry). For batched inputs this reports element 0's
        // timestep, matching the historical single-timestep-per-Train contract.
        var timestep = timesteps[0];

        Tensor<T> noisySampleTensor;
        Vector<T> noiseVector;
        if (isBatched)
        {
            var noiseBatch = new Tensor<T>(trainingSample._shape);
            var noiseSpan = noiseBatch.AsWritableSpan();
            SeededNoiseTensors.WriteNextGaussian(noiseSpan, RandomGenerator);

            // AddNoiseBatched lives on NoiseSchedulerBase (not INoiseScheduler — that
            // interface can't carry a default implementation on net471). Fall back to
            // per-element scalar AddNoise if a caller passed a scheduler that doesn't
            // derive from NoiseSchedulerBase (shouldn't happen for framework schedulers).
            if (_scheduler is Schedulers.NoiseSchedulerBase<T> baseScheduler)
            {
                noisySampleTensor = baseScheduler.AddNoiseBatched(trainingSample, noiseBatch, timesteps);
            }
            else
            {
                noisySampleTensor = new Tensor<T>(trainingSample._shape);
                var cleanSpan = trainingSample.AsSpan();
                var noisedSpan = noisySampleTensor.AsWritableSpan();
                int perElement = trainingSample.Length / batchSize;
                for (int b = 0; b < batchSize; b++)
                {
                    var cleanVec = new Vector<T>(perElement);
                    var noiseVec = new Vector<T>(perElement);
                    cleanSpan.Slice(b * perElement, perElement).CopyTo(cleanVec.AsWritableSpan());
                    noiseSpan.Slice(b * perElement, perElement).CopyTo(noiseVec.AsWritableSpan());
                    var noised = _scheduler.AddNoise(cleanVec, noiseVec, timesteps[b]);
                    noised.AsSpan().Slice(0, perElement).CopyTo(noisedSpan.Slice(b * perElement, perElement));
                }
            }
            noiseVector = noiseBatch.ToVector();
        }
        else
        {
            var inputVector = trainingSample.ToVector();
            noiseVector = SampleNoise(inputVector.Length, RandomGenerator);
            var noisySample = _scheduler.AddNoise(inputVector, noiseVector, timestep);
            noisySampleTensor = new Tensor<T>(trainingSample._shape, noisySample);
        }

        // The loss target follows the scheduler's prediction type (noise, velocity or clean sample); an
        // EDM-preconditioned scheduler replaces both the denoiser input and the target with its own.
        var targetVector = ComputeTrainingTargetBatch(trainingSample, noiseVector, timesteps);
        if (PrepareEdmTrainingPair(trainingSample.ToVector(), noiseVector, trainingSample._shape, timesteps) is { } edm)
        {
            noisySampleTensor = edm.Input;
            targetVector = edm.Target;
        }
        return (noisySampleTensor, targetVector, timesteps, isBatched);
    }

    private Func<Tensor<T>> DenoisingLoss(Tensor<T> noisySampleTensor, Vector<T> targetVector, int[] timesteps, bool isBatched,
        Tensor<T> input, Tensor<T> expectedOutput)
    {
        Tensor<T>? timestepTensor = null;
        if (isBatched && CanPredictFromTimestepTensor)
        {
            timestepTensor = new Tensor<T>([timesteps.Length]);
            ConversionsHelper.FromDoubles<T>(Array.ConvertAll(timesteps, TrainingModelTimestep), timestepTensor.AsWritableSpan());
        }

        Tensor<T>? noiseTensor = null;
        Tensor<T> NoisePredictionLoss()
        {
            var predicted = timestepTensor is not null
                ? PredictTrainingNoise(noisySampleTensor, timestepTensor, input, expectedOutput)
                : PredictTrainingNoise(noisySampleTensor, timesteps, isBatched, input, expectedOutput);
            noiseTensor ??= new Tensor<T>(predicted._shape, targetVector);
            var diff = Engine.TensorSubtract(predicted, noiseTensor);
            var sq = Engine.TensorMultiply(diff, diff);
            return Engine.TensorMultiplyScalar(
                Engine.ReduceSum(sq, null), NumOps.FromDouble(1.0 / sq.Length));
        }

        return NoisePredictionLoss;
    }

    private sealed class DeferredParameterList(Func<IReadOnlyList<Tensor<T>>> provider) : IReadOnlyList<Tensor<T>>
    {
        private IReadOnlyList<Tensor<T>>? _resolved;
        private IReadOnlyList<Tensor<T>> Resolved => _resolved ??= provider();
        public int Count => Resolved.Count;
        public Tensor<T> this[int index] => Resolved[index];
        public IEnumerator<Tensor<T>> GetEnumerator() => Resolved.GetEnumerator();
        System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator() => GetEnumerator();
    }

    private void RecordTrainingLoss(T loss)
    {
        _lastTrainingLoss = loss;
        _lastTrainingLossRecorded = true;
    }

    bool IOwnTrainingSetup<T>.DeclaresTrainingOptimizer => _options.OptimizerFactory is not null;

    // Predict runs the sampling loop from noise, so its distance from a target says nothing about training.
    bool IOwnTrainingSetup<T>.HasValidationScore => false;

    IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> IOwnTrainingSetup<T>.ResolveTrainingOptimizer()
        => GetOrCreateTrainingOptimizer();

    void IOwnTrainingSetup<T>.EndTrainingEpoch(T epochLoss)
        => (_trainingOptimizer as GradientBasedOptimizerBase<T, Tensor<T>, Tensor<T>>)?.OnEpochEnd(NumOps.ToDouble(epochLoss));

    /// <summary>
    /// The optimizer every training step uses: the configured factory's, or the DDPM default of Adam with
    /// global gradient-norm clipping at 1.0, built once on first use.
    /// </summary>
    private IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> GetOrCreateTrainingOptimizer()
    {
        return _trainingOptimizer ??= _options.OptimizerFactory?.Invoke() ?? new AdamOptimizer<T, Tensor<T>, Tensor<T>>(
            model: null,
            options: new AdamOptimizerOptions<T, Tensor<T>, Tensor<T>>
            {
                // NumOps.ToDouble (not Convert.ToDouble) — the project's numeric abstraction converts any T
                // consistently, whereas Convert.ToDouble only works for IConvertible T and boxes.
                InitialLearningRate = NumOps.ToDouble(LearningRate),
                Beta1 = 0.9,
                Beta2 = 0.999,
                Epsilon = 1e-8,
                UseAdaptiveBetas = false,
                UseAdaptiveLearningRate = false,
                UseAMSGrad = false,
                // DDPM does no NaN-skipping; disabling the guard also drops the O(total-gradient)
                // pre-scan the lean Step kernel would otherwise run every step.
                AnomalyGuardMode = AdamAnomalyGuardMode.Never,
                EnableGradientClipping = true,
                GradientClippingMethod = GradientClippingMethod.ByNorm,
                MaxGradientNorm = 1.0,
            });
    }

    /// <summary>
    /// Trains with <paramref name="optimizer"/> from the next step on, in place of the options' one. Another optimizer starts from
    /// its own state, so the compiled plan of the previous one is dropped.
    /// </summary>
    internal void UseTrainingOptimizer(IGradientBasedOptimizer<T, Tensor<T>, Tensor<T>> optimizer)
    {
        if (optimizer is null) throw new ArgumentNullException(nameof(optimizer));
        if (ReferenceEquals(_trainingOptimizer, optimizer)) return;
        AiDotNet.Training.CompiledTapeTrainingStep<T>.Invalidate(this);
        _fusedSession?.Reset(stickyDisable: false);
        _fusedSession = null;
        _trainingOptimizer = optimizer;
    }

    /// <summary>Runs one optimizer update against a caller-built differentiable objective.</summary>
    /// <param name="computeLoss">Builds the scalar objective from the model's live parameters.</param>
    /// <returns>The objective's value before the update.</returns>
    /// <remarks>
    /// <para>
    /// For conditional models whose objective is not the noise-prediction error of <see cref="Train"/>, such
    /// as an instruction loss combined with an edit loss. The closure runs once under a gradient tape, and
    /// again whenever the optimizer re-evaluates, so it must replay the same timesteps, noise and dropout
    /// decisions each time. The step uses the same optimizer, gradient clipping and gradient-surface retention
    /// as <see cref="Train"/>.
    /// </para>
    /// <para><b>For Beginners:</b> a model with a custom training goal describes how to compute its loss; this
    /// method turns that loss into one weight update exactly the way ordinary training does.</para>
    /// </remarks>
    protected T StepWithCustomLoss(Func<Tensor<T>> computeLoss)
    {
        if (computeLoss is null) throw new ArgumentNullException(nameof(computeLoss));
        _lastTrainingParameterGradients = null;
        _trainingGradientSurfaceUnavailable = false;
        EnsureOwnWeights();
        var parameters = CollectTrainableParameters();
        if (parameters.Length == 0)
            throw new InvalidOperationException(
                $"{GetType().Name} has no trainable parameters discoverable via CollectTrainableParameters.");

        // The shared eager step: the same optimizer, clipping and gradient-surface retention as Train.
        Tensor<T> Objective()
        {
            var loss = computeLoss();
            if (loss is null || loss.Length != 1)
                throw new InvalidOperationException("A custom training objective must be a scalar tensor.");
            return loss;
        }

        return AiDotNet.Training.TapeTrainingStepper<T>.EagerObjectiveStep(
            parameters,
            Objective,
            GetOrCreateTrainingOptimizer(),
            onGradients: RetainTrainingGradientSurface
                ? gradients => RetainTrainingParameterGradients(parameters, gradients)
                : null);
    }

    /// <inheritdoc />
    public virtual Tensor<T> Predict(Tensor<T> input)
    {
        if (input is null)
            throw new ArgumentNullException(nameof(input));

        // Diffusion Predict semantics: the input IS the noisy starting sample,
        // not a seed source. The denoising loop starts from `input` and runs
        // backward through the scheduler timesteps. Hashing the input to a
        // seed and then sampling fresh noise (the previous behaviour) makes
        // the output independent of the input *values* — only of the seed —
        // which violates the "scaling the input scales the output" invariant
        // that NoiseSchedule_ShouldBeMonotonic checks. Mirrors PyTorch
        // diffusers' `pipeline(latents=...)` start-from-latents path.
        var initial = new Vector<T>(input.Length);
        var src = input.AsSpan();
        var dst = initial.AsWritableSpan();
        src.CopyTo(dst);
        return GenerateCore(input._shape, PredictionSteps, seed: null, initialSample: initial);
    }

    /// <inheritdoc />
    public virtual ModelMetadata<T> GetModelMetadata()
    {
        return new ModelMetadata<T>
        {
            Name = GetType().Name,
            FeatureCount = (int)System.Math.Min((long)int.MaxValue, ParameterCount),
            Complexity = ParameterCount,
            Description = $"Diffusion model with {ParameterCount} parameters using {_scheduler.GetType().Name} scheduler."
        };
    }

    #endregion

    #region IParameterizable<T, Tensor<T>, Tensor<T>> Implementation

    /// <inheritdoc />
    /// <remarks>
    /// Concatenates the registered components in registration order — the same order
    /// <see cref="ParameterCount"/> sums and <see cref="SetParameters"/> slices back, so all three
    /// describe one enumeration and cannot drift apart.
    /// </remarks>
    public virtual Vector<T> GetParameters()
    {
        EnsureComponentsRegistered();
        return _parameterRegistry.GetParameters();
    }

    /// <inheritdoc />
    /// <remarks>
    /// The exact inverse of <see cref="GetParameters"/>: each component is handed the slice it
    /// produced, in the same order. Slice widths come from each component's OWN vector length, not
    /// from its <c>ParameterCount</c> — those are the two numbers this whole design exists to stop
    /// treating as interchangeable.
    /// </remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        EnsureComponentsRegistered();
        if (!_parameterRegistry.HasComponents)
        {
            if (parameters.Length == 0) return;
            throw new ArgumentException(
                $"{GetType().Name} has no registered parameter components, but was given " +
                $"{parameters.Length} parameters. Register its components with " +
                "RegisterParameterComponent, or override SetParameters.", nameof(parameters));
        }

        _parameterRegistry.SetParameters(parameters);
        OnParametersRestored();
    }

    /// <inheritdoc />
    public virtual IFullModel<T, Tensor<T>, Tensor<T>> WithParameters(Vector<T> parameters)
    {
        var clone = (DiffusionModelBase<T>)Clone();
        clone.SetParameters(parameters);
        return clone;
    }

    #endregion

    #region IModelSerializer Implementation

    /// <inheritdoc />
    /// <remarks>
    /// A model whose payload cannot fit in one byte array (more than ~2 GB, which a default SDXL-scale stack
    /// passes) throws <see cref="NotSupportedException"/>; save it with <see cref="SaveModel"/> or
    /// <see cref="Serialize(Stream)"/>, which stream the same bytes.
    /// </remarks>
    public virtual byte[] Serialize()
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        // Fail before writing anything when the resolved size already rules the array out. Describe-only, so
        // this never allocates the weights it is measuring.
        if (ParameterLayout.ParameterCount is long scalars)
            AiDotNet.Helpers.StreamingModelPersistence.ThrowIfTooLargeForArray(
                this, scalars * AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.WriteWidth);
        return AiDotNet.Helpers.StreamingModelPersistence.ToByteArray(this, WriteSerializedPayload);
    }

    /// <inheritdoc />
    public virtual void Serialize(Stream destination)
    {
        AiDotNet.Helpers.StreamingModelPersistence.RequireWritable(destination, nameof(destination));
        ModelPersistenceGuard.EnforceBeforeSerialize();
        WriteSerializedPayload(destination);
    }

    /// <inheritdoc />
    public virtual void Deserialize(byte[] data)
    {
        if (data is null) throw new ArgumentNullException(nameof(data));
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        using var stream = new MemoryStream(data, writable: false);
        ReadSerializedPayload(stream);
    }

    /// <inheritdoc />
    public virtual void Deserialize(Stream source)
    {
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

    /// <inheritdoc/>
    public virtual int[] GetInputShape()
    {
        return new[] { ParameterCountHelper.ToFlatVectorSize(ParameterCount) };
    }

    /// <inheritdoc/>
    public virtual int[] GetOutputShape()
    {
        return new[] { ParameterCountHelper.ToFlatVectorSize(ParameterCount) };
    }

    /// <inheritdoc/>
    public virtual DynamicShapeInfo GetDynamicShapeInfo()
    {
        return DynamicShapeInfo.None;
    }


    /// <inheritdoc />
    /// <remarks>Streams the payload into the file, so the model's size is not limited by a byte array.</remarks>
    public virtual void SaveModel(string filePath)
    {
        ModelPersistenceGuard.EnforceBeforeSerialize();
        AiDotNet.Helpers.StreamingModelPersistence.SaveToFile(
            filePath, this, GetInputShape(), GetOutputShape(), dynamicShapeInfo: null,
            AiDotNet.Helpers.StreamingModelPersistence.SelectWriter(this, WriteSerializedPayload));
    }

    /// <inheritdoc />
    /// <remarks>Reads the payload from disk on demand rather than loading the file into one array.</remarks>
    public virtual void LoadModel(string filePath)
    {
        ModelPersistenceGuard.EnforceBeforeDeserialize();
        AiDotNet.Helpers.StreamingModelPersistence.LoadFromFile(filePath, allowHeaderless: false,
            AiDotNet.Helpers.StreamingModelPersistence.SelectReader(this, ReadSerializedPayload));
    }

    #endregion

    #region ICheckpointableModel Implementation

    /// <summary>
    /// The <see cref="SaveState"/> payload version: 3 adds the recorded seed after the weights, 2 records the scheduler family and settings; 1 (still read) recorded
    /// six scheduler config values only.
    /// </summary>
    private const int CheckpointPayloadVersion = 3;

    /// <inheritdoc />
    public virtual void SaveState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        if (!stream.CanWrite)
            throw new ArgumentException("Stream must be writable.", nameof(stream));

        using var writer = new BinaryWriter(stream, Encoding.UTF8, leaveOpen: true);

        // Version 2 records the scheduler FAMILY (a stable id) and its full settings, not only the six config values
        // version 1 wrote: those cannot tell one sampling process from another (see DiffusionSchedulerCheckpoint).
        writer.Write(CheckpointPayloadVersion);
        DiffusionSchedulerCheckpoint<T>.Write(writer, _scheduler);

        // STREAM THE WEIGHTS, DO NOT FLATTEN THEM. GetParameters() materialises every weight into
        // one Vector<T>, and a foundation-scale model crosses the CLR's ~2 GB single-array ceiling on
        // the way in -- six diffusion clone contracts failed here with "Array dimensions exceeded
        // supported range". DeepCopy was already fixed to stream chunks; this path never was.
        //
        // A sentinel keeps old files readable: it is negative, and a legacy payload starts with a
        // vector LENGTH, which never is.
        AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.Write(writer, GetParameterChunks());
        writer.Write(UsedSeed.HasValue);
        if (UsedSeed is int seed) writer.Write(seed);
        writer.Flush();
        stream.Flush();
    }

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Loads the parameters and the sampling process they were saved with. A version 2 payload records the scheduler
    /// family and settings: when the model's scheduler differs, the load throws rather than sampling under the wrong
    /// process (unless the base itself created that scheduler, which the recorded one then replaces). A version 1
    /// payload recorded six config values and no family: it loads under the model's default from before that default
    /// changed (when the values match it), otherwise it must match the current scheduler's config.
    /// </para>
    /// <para><b>For Beginners:</b> This restores a previously saved model, including how it turns noise into
    /// samples, so a checkpoint keeps producing what it produced when it was saved.</para>
    /// </remarks>
    public virtual void LoadState(Stream stream)
    {
        if (stream == null)
            throw new ArgumentNullException(nameof(stream));
        if (!stream.CanRead)
            throw new ArgumentException("Stream must be readable.", nameof(stream));

        using var reader = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);

        var version = reader.ReadInt32();
        INoiseScheduler<T> scheduler = version switch
        {
            1 => DiffusionSchedulerCheckpoint<T>.ResolveVersion1(
                GetType(),
                _scheduler,
                trainTimesteps: reader.ReadInt32(),
                betaStart: reader.ReadDouble(),
                betaEnd: reader.ReadDouble(),
                betaSchedule: (BetaSchedule)reader.ReadInt32(),
                predictionType: (DiffusionPredictionType)reader.ReadInt32(),
                clipSample: reader.ReadBoolean()),
            2 or CheckpointPayloadVersion => DiffusionSchedulerCheckpoint<T>.ReadAndResolve(reader, _scheduler),
            _ => throw new InvalidOperationException($"Unsupported model version: {version}"),
        };

        // Matches the writer above, and still reads a file written before it: a legacy payload opens
        // with the vector length, so anything that is not the sentinel is handed to the flat reader
        // with that length already consumed.
        int parameterMarker = reader.ReadInt32();
        if (parameterMarker == AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.Marker)
        {
            SetParameterChunks(AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.ReadAfterMarker(reader));
        }
        else
        {
            SetParameters(AiDotNet.Models.Parameters.ChunkedParameterPayload<T>.ReadLegacyFlatBody(reader, parameterMarker));
        }

        // Older direct checkpoints carry no seed. Never attribute loaded weights to the receiver's constructor.
        UsedSeed = version >= 3 && reader.ReadBoolean() ? reader.ReadInt32() : null;
        _scheduler = scheduler;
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
            var copy = (DiffusionModelBase<T>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);

            // Copy the weights CHUNK BY CHUNK rather than through Serialize/Deserialize. The
            // roundtrip funnels every parameter into one MemoryStream, and a ControlNet-scale model
            // crosses the CLR's ~2 GB single-array ceiling on the way in -- the clone died with
            // "Array dimensions exceeded supported range" inside BinaryWriter.Write, having
            // allocated gigabytes first. GetParameterChunks exists precisely so a whole-model
            // transfer never materialises a flat aggregate.
            //
            // Nothing is lost by not serializing. SaveState writes exactly three things: a version
            // marker, the scheduler record, and the parameters. The scheduler is already carried
            // over by CopyConfiguration above (the copy is constructed with the source's scheduler),
            // so the parameters were the sole payload this roundtrip was carrying.
            // Prefer the shared O(1)-until-write transfer for every diffusion model. Keeping this
            // decision in the base removes the last reason for concrete diffusion types to carry
            // bespoke clone overrides, and avoids both materializing a second foundation-scale
            // parameter set and depending on post-forward reflection order. The helper validates
            // the complete source/destination layer graph before rebinding anything; an unsupported
            // graph remains untouched and takes the exact streaming fallback below.
            if (!copy.TryShareParametersFrom(this))
            {
                EnsureCloneParameterLayoutMatches(this, copy);
#if AIDN_LEGACY_TFM
                // IParameterizable's chunked API is unavailable on .NET Framework, so latent
                // diffusion models deliberately expose no chunks there. Falling through to the
                // streaming restore would therefore hand a non-empty clone a zero-length vector.
                // The net471 target is retained for compatibility and cannot host foundation-scale
                // models; use the contract-preserving flat path on that target only.
                copy.SetParameters(GetParameters());
#else
                copy.SetParameterChunks(GetParameterChunks());
#endif
            }
            return copy;
        }
    }

    private static void EnsureCloneParameterLayoutMatches(
        DiffusionModelBase<T> source,
        DiffusionModelBase<T> destination)
    {
        var sourceLayout = source.ParameterLayout;
        var destinationLayout = destination.ParameterLayout;
        // Clone restoration may materialize a shape-resolved lazy child. Allocation timing is
        // not part of the durable model schema, so validate the declared layout here while the
        // exact fingerprint remains available to checkpoint/readiness boundaries.
        if (string.Equals(sourceLayout.DeclaredLayoutFingerprint,
                destinationLayout.DeclaredLayoutFingerprint,
                StringComparison.Ordinal))
            return;

        var destinationById = destinationLayout.Slots.ToDictionary(
            slot => slot.StableId,
            StringComparer.Ordinal);
        var differences = new List<string>();
        for (int i = 0; i < sourceLayout.Slots.Count && differences.Count < 8; i++)
        {
            var sourceSlot = sourceLayout.Slots[i];
            if (!destinationById.TryGetValue(sourceSlot.StableId, out var destinationSlot))
            {
                differences.Add($"missing '{sourceSlot.StableId}' ({sourceSlot.ParameterCount?.ToString() ?? "?"})");
                continue;
            }

            if (sourceSlot.ParameterCount != destinationSlot.ParameterCount
                || sourceSlot.Role != destinationSlot.Role
                || sourceSlot.UpdatePolicy != destinationSlot.UpdatePolicy
                || sourceSlot.Persistence != destinationSlot.Persistence
                || sourceSlot.Ownership != destinationSlot.Ownership
                || sourceSlot.Availability != destinationSlot.Availability
                || !string.Equals(sourceSlot.ElementType, destinationSlot.ElementType,
                    StringComparison.Ordinal)
                || !ShapesEqual(sourceSlot.Shape, destinationSlot.Shape))
            {
                differences.Add(
                    $"'{sourceSlot.StableId}' source={DescribeSlot(sourceSlot)}, "
                    + $"clone={DescribeSlot(destinationSlot)}");
            }
        }

        if (differences.Count < 8)
        {
            var sourceIds = new HashSet<string>(
                sourceLayout.Slots.Select(slot => slot.StableId),
                StringComparer.Ordinal);
            for (int i = 0; i < destinationLayout.Slots.Count && differences.Count < 8; i++)
            {
                var slot = destinationLayout.Slots[i];
                if (!sourceIds.Contains(slot.StableId))
                    differences.Add($"extra '{slot.StableId}' ({slot.ParameterCount?.ToString() ?? "?"})");
            }
        }

        throw new InvalidOperationException(
            $"Clone configuration changed the parameter manifest for {source.GetType().Name}: "
            + $"source declared/materialized={sourceLayout.ParameterCount?.ToString() ?? "?"}/"
            + $"{sourceLayout.MaterializedParameterCount}, clone={destinationLayout.ParameterCount?.ToString() ?? "?"}/"
            + $"{destinationLayout.MaterializedParameterCount}. "
            + (differences.Count == 0
                ? "Stable slot metadata or ordering differs."
                : string.Join("; ", differences)));
    }

    private static string DescribeSlot(AiDotNet.Models.Parameters.ParameterSlotDescriptor slot)
        => $"{slot.Readiness}, declared={slot.ParameterCount?.ToString() ?? "?"}, "
           + $"materialized={slot.MaterializedParameterCount}, shape={DescribeShape(slot.Shape)}";

    private static string DescribeShape(IReadOnlyList<int>? shape)
        => shape is null ? "?" : $"[{string.Join(",", shape)}]";

    private static bool ShapesEqual(IReadOnlyList<int>? left, IReadOnlyList<int>? right)
    {
        if (left is null || right is null) return left is null && right is null;
        if (left.Count != right.Count) return false;
        for (int i = 0; i < left.Count; i++)
            if (left[i] != right[i]) return false;
        return true;
    }

    /// <inheritdoc />
    IFullModel<T, Tensor<T>, Tensor<T>> ICloneable<IFullModel<T, Tensor<T>, Tensor<T>>>.Clone()
    {
        return Clone();
    }

    /// <summary>
    /// Creates a deep copy of the model.
    /// </summary>
    /// <returns>A new instance with the same parameters.</returns>
    public virtual IDiffusionModel<T> Clone() => (IDiffusionModel<T>)DeepCopy();

    #endregion

    #region IGradientComputable<T, Tensor<T>, Tensor<T>> Implementation

    /// <inheritdoc />
    /// <remarks>
    /// <para>
    /// Computes gradients for diffusion model training using the denoising score matching objective.
    /// This default implementation uses automatic differentiation via GradientTape when available,
    /// with a fallback to numerical gradients. Derived classes can override for custom gradient computation.
    /// </para>
    /// <para><b>For Beginners:</b> This is how the diffusion model learns:
    /// <list type="bullet">
    /// <item><description>Take a clean sample and add random noise</description></item>
    /// <item><description>Try to predict what noise was added</description></item>
    /// <item><description>Measure how wrong the prediction was (the loss)</description></item>
    /// <item><description>Figure out how to adjust parameters to be less wrong (the gradients)</description></item>
    /// </list></para>
    /// </remarks>
    public virtual Vector<T> ComputeGradients(Tensor<T> input, Tensor<T> target, ILossFunction<T>? lossFunction = null)
    {
        if (input == null)
            throw new ArgumentNullException(nameof(input));
        if (target == null)
            throw new ArgumentNullException(nameof(target));

        // Sample a random timestep
        var timestep = RandomGenerator.Next(_scheduler.Config.TrainTimesteps);

        // Sample noise and build the noisy sample
        var inputVector = input.ToVector();
        var noiseVector = SampleNoise(inputVector.Length, RandomGenerator);
        var noisySample = _scheduler.AddNoise(inputVector, noiseVector, timestep);
        var noisySampleTensor = new Tensor<T>(input._shape, noisySample);

        // The same objective as ComputeLoss and Train: the scheduler's prediction-type target, or, for an
        // EDM-preconditioned scheduler, its preconditioned denoiser input and regression target.
        var trainingTarget = ComputeTrainingTarget(inputVector, noiseVector, timestep);
        if (PrepareEdmTrainingPair(inputVector, noiseVector, input._shape, new[] { timestep }) is { } edm)
        {
            noisySampleTensor = edm.Input;
            trainingTarget = edm.Target;
        }
        PrepareTrainingTimestepEmbedding();

        // Tape-based automatic differentiation. Forward pass runs first so lazy
        // layer initialization (DiTNoisePredictor.EnsureLayersInitialized etc.)
        // fires before we walk for trainable parameters. Every Engine op in the
        // forward records a GradFn entry, so tape.ComputeGradients returns exact
        // per-tensor gradients without requiring a manual backward.
        using var tape = new GradientTape<T>();
        var predicted = PredictNoise(noisySampleTensor, timestep);
        var paramTensors = CollectTrainableParameters();
        if (paramTensors.Length == 0)
        {
            throw new InvalidOperationException(
                $"{GetType().Name} has no trainable parameters discoverable via " +
                "CollectTrainableParameters. Make sure layers register their weights via " +
                "LayerBase.RegisterTrainableParameter so the gradient tape can reach them.");
        }

        var noiseTensor = new Tensor<T>(predicted._shape, trainingTarget);
        var diff = Engine.TensorSubtract(predicted, noiseTensor);
        var sq = Engine.TensorMultiply(diff, diff);
        // DDPM training objective (Ho et al. 2020, the simplified loss L_simple =
        // E[||ε − ε_θ||²]) is the MEAN squared error between predicted and true
        // noise — matching the reference implementations (HuggingFace diffusers
        // trains with F.mse_loss, which uses mean reduction). A SUM here scales
        // the gradient by the element count (e.g. 1024× for a [1,4,16,16] latent),
        // which destabilised the plain-SGD update: Imagen2's
        // Training_ShouldReducePredictionError saw the error RISE (0.317 → 0.321)
        // over 10 steps because each step overshot. Mean keeps the gradient scale
        // invariant to latent size, so the same LearningRate is stable regardless
        // of resolution. d(mean)/dparam = (1/N)·d(sum)/dparam, so this is exactly
        // the mean-MSE gradient.
        var loss = Engine.TensorMultiplyScalar(
            Engine.ReduceSum(sq, null), NumOps.FromDouble(1.0 / sq.Length));
        var grads = tape.ComputeGradients(loss, paramTensors);

        // Flatten gradients into a single vector matching the tape-collected
        // parameter order. External callers that go through IGradientComputable
        // still get a flat Vector<T>, though the internal Train path prefers the
        // per-tensor direct apply via TryTapeDirectTrainStep to avoid the flat
        // round-trip entirely.
        return FlattenGradients(paramTensors, grads);
    }

    /// <summary>
    /// Collects all trainable parameter tensors from the noise predictor's layers.
    /// Used by tape-based training to identify which tensors need gradients.
    /// </summary>
    protected virtual Tensor<T>[] CollectTrainableParameters()
    {
        // Cached reflection walk: the walker traverses the full object graph to
        // find every ITrainableLayer's parameter tensors. Layer structure and
        // tensor references are stable after construction (DenseLayer.SetParameters
        // modifies in place), so we only need to walk once per model instance.
        if (_cachedTrainableParameters is not null)
            return _cachedTrainableParameters;

        var allParams = new List<Tensor<T>>();
        CollectLayerParameters(TrainingParameterRoot, allParams);
        // A frozen part gets no gradient, but an optimizer with weight decay would still shrink it.
        var frozen = new List<Tensor<T>>();
        foreach (var part in FrozenTrainingParts) CollectLayerParameters(part, frozen);
        if (frozen.Count > 0)
        {
            var excluded = new HashSet<Tensor<T>>(frozen, AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            allParams.RemoveAll(excluded.Contains);
        }

        // Only cache non-empty results. An empty result usually means lazy
        // initialization hasn't run yet — don't pin that empty list.
        if (allParams.Count > 0)
            _cachedTrainableParameters = allParams.ToArray();

        return allParams.ToArray();
    }

    /// <summary>
    /// Gets the object graph whose parameters are optimized by <see cref="Train"/>.
    /// </summary>
    /// <remarks>
    /// The default preserves the complete model. Conditional latent models can return their
    /// denoiser or adapter roots while keeping frozen encoders in checkpoint serialization.
    /// </remarks>
    protected virtual object TrainingParameterRoot => this;

    /// <summary>The parts of the model that training reads but never changes.</summary>
    private protected virtual IEnumerable<object> FrozenTrainingParts => Array.Empty<object>();

    /// <summary>
    /// Invalidates the cached trainable-parameter walk. Call this from subclasses
    /// that swap layer references at runtime so the next training step re-discovers
    /// the updated structure.
    /// </summary>
    protected void InvalidateTrainableParametersCache()
    {
        _cachedTrainableParameters = null;
    }

    private static void CollectLayerParameters(object root, List<Tensor<T>> allParams)
    {
        var visited = new HashSet<object>(AiDotNet.Helpers.TensorReferenceComparer<object>.Instance);
        var parameterSet = new HashSet<Tensor<T>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var excludedParameters = new HashSet<Tensor<T>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
        var stack = new Stack<object>();
        stack.Push(root);

        while (stack.Count > 0)
        {
            var current = stack.Pop();
            if (!visited.Add(current)) continue;
            bool isTraversalRoot = ReferenceEquals(current, root);

            // Nested owners declare live tensors and frozen children. Reflecting through them
            // would discover a second, contradictory surface. Keep the existing root/layer walk.
            if (current is IParameterChunkSource<T> chunkSource &&
                current is not DiffusionModelBase<T> && current is not Interfaces.ITrainableLayer<T>)
            {
                foreach (var chunk in chunkSource.GetParameterStateChunks())
                {
                    var parameter = chunk.SourceTensor;
                    if (parameter.Length == 0) continue;
                    if (chunk.Role == ParameterSlotRole.Trainable)
                    {
                        if (!chunk.IsWritableInPlace && ReferenceEquals(parameter, chunk.Tensor))
                            throw new InvalidOperationException("A trainable parameter chunk must identify its live source tensor, not only a detached snapshot.");
                        if (parameterSet.Add(parameter)) allParams.Add(parameter);
                    }
                    else if (chunk.Role != ParameterSlotRole.Alias)
                    {
                        // The child may also be reachable outside its declared owner. Honor its
                        // frozen/non-optimizer role regardless of field/stack visitation order.
                        excludedParameters.Add(parameter);
                    }
                }
                continue;
            }

            if (current is Interfaces.ITrainableLayer<T> trainable)
            {
                var parameters = trainable.GetTrainableParameters();
                if (parameters is not null)
                {
                    foreach (var parameter in parameters)
                        if (parameter is not null && parameter.Length > 0 && parameterSet.Add(parameter))
                            allParams.Add(parameter);
                }
            }

            // Numeric containers are leaves; never enumerate their scalar storage.
            if (current is Tensor<T>) continue;

            if (current is System.Collections.IDictionary dictionary)
            {
                foreach (System.Collections.DictionaryEntry entry in dictionary)
                    if (entry.Value is not null && IsTrainableWalkCandidate(entry.Value))
                        stack.Push(entry.Value);
                continue;
            }

            if (current is System.Collections.IEnumerable enumerable && current is not string)
            {
                if (!EnumerableElementsAreValueTypes(current.GetType()))
                {
                    foreach (var item in enumerable)
                        if (item is not null && IsTrainableWalkCandidate(item))
                            stack.Push(item);
                }

                if ((current.GetType().Namespace ?? string.Empty).StartsWith("System", StringComparison.Ordinal))
                    continue;
            }

            var type = current.GetType();
            // Consumer-defined diffusion subclasses commonly live outside the AiDotNet
            // namespace. The explicitly supplied root is always a trusted traversal boundary;
            // descendants still use the bounded type filter below.
            if (!isTraversalRoot && !CanContainTrainableLayers(type)) continue;

            // An explicit stack avoids overflowing on foundation-model object graphs.
            for (var t = type; t != null && t != typeof(object); t = t.BaseType)
            {
                foreach (var field in t.GetFields(
                    System.Reflection.BindingFlags.Instance |
                    System.Reflection.BindingFlags.NonPublic |
                    System.Reflection.BindingFlags.Public |
                    System.Reflection.BindingFlags.DeclaredOnly))
                {
                    if (field.FieldType.IsValueType || field.FieldType == typeof(string) ||
                        field.FieldType == typeof(Tensor<T>))
                        continue;

                    object? value;
                    try { value = field.GetValue(current); }
                    catch (Exception ex)
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            $"DiffusionModelBase: skipping trainable-parameter field '{field.Name}' " +
                            $"on {t.Name}: {ex.GetType().Name}: {ex.Message}");
                        continue;
                    }

                    if (value is not null && IsTrainableWalkCandidate(value))
                        stack.Push(value);
                }
            }
        }

        allParams.RemoveAll(excludedParameters.Contains);
    }

    private static bool IsTrainableWalkCandidate(object value) =>
        value is IParameterChunkSource<T> ||
        value is Interfaces.ITrainableLayer<T> ||
        value is System.Collections.IEnumerable ||
        CanContainTrainableLayers(value.GetType());

    private static bool CanContainTrainableLayers(Type type)
    {
        if (type.IsValueType || type == typeof(string)) return false;
        for (Type? candidate = type;
             candidate is not null && candidate != typeof(object);
             candidate = candidate.BaseType)
        {
            var ns = candidate.Namespace ?? string.Empty;
            if (ns.StartsWith("AiDotNet.Tensors", StringComparison.Ordinal))
                return false;
            if (ns.StartsWith("System", StringComparison.Ordinal))
                continue;
            if (ns.StartsWith("AiDotNet", StringComparison.Ordinal))
                return true;
        }

        return false;
    }

    /// <summary>
    /// #1713: true when <paramref name="enumerableType"/> is a collection of value-type elements
    /// (e.g. <c>float[]</c>, <c>List&lt;int&gt;</c>, a tensor's scalar backing array). Such collections
    /// hold data, not layers, so the trainable-parameter walk must not recurse element-by-element into
    /// them — on a foundation-scale model that is millions of boxed scalars (the Meissonic Train hang).
    /// A non-generic or reference-element enumerable returns false so genuine layer collections
    /// (List&lt;ILayer&gt;, ITrainableLayer[]) are still walked.
    /// </summary>
    private static bool EnumerableElementsAreValueTypes(Type enumerableType)
    {
        if (enumerableType.IsArray)
        {
            var elem = enumerableType.GetElementType();
            return elem is not null && elem.IsValueType;
        }

        foreach (var iface in enumerableType.GetInterfaces())
        {
            if (iface.IsGenericType &&
                iface.GetGenericTypeDefinition() == typeof(System.Collections.Generic.IEnumerable<>))
            {
                return iface.GetGenericArguments()[0].IsValueType;
            }
        }

        return false;
    }

    /// <summary>
    /// COW clone lever (#1624): shares each trainable weight tensor's STORAGE with <paramref name="source"/>
    /// via the Tensors copy-on-write <c>Tensor&lt;T&gt;.CloneShared()</c> (O(1)-until-write), instead of the
    /// flat <c>GetParameters()</c> → <c>SetParameters()</c> round-trip that materializes the entire model a
    /// second time (and a giant intermediate flat vector) — the source of the large-diffusion-model Clone
    /// OOM on the 16 GB runner. The first in-place write to either side privatizes that tensor, so the clone
    /// is observationally identical to the flat-copy clone. Before sharing, the helper verifies that
    /// the layer tensors cover the model's complete registered parameter surface; a model with raw
    /// non-layer parameter sources uses the existing parameter-chunk fallback instead.
    ///
    /// <para>Walks <paramref name="source"/> and <c>this</c> in parallel via reflection (identical type ⇒
    /// identical field order ⇒ matching layer order, the same assumption <see cref="CollectTrainableParameters"/>
    /// already relies on) and re-binds each destination layer's parameters through
    /// <see cref="Interfaces.ITrainableLayer{T}.SetTrainableParameters"/>. Returns <c>false</c> if the
    /// trainable-layer structure does not match 1:1 (the caller then falls back to the flat copy), and never
    /// leaves a half-shared clone — structure is fully verified before any sharing.</para>
    /// </summary>
    protected bool TryShareParametersFrom(DiffusionModelBase<T> source)
    {
        if (!AiDotNet.Helpers.CopyOnWriteCloneHelper.TryShareTrainableParameters<T>(
                source, this, out AiDotNet.Helpers.CopyOnWriteShareStatus status, out string mismatch))
        {
            if (status == AiDotNet.Helpers.CopyOnWriteShareStatus.AliasedLayerGraph)
                throw new InvalidOperationException(
                    $"Clone configuration for {GetType().Name} retained source-owned layers: {mismatch}.");

            // NOTHING MATERIALIZED IS NOT A MISMATCH. The share walks both graphs and declines when
            // the trainable-layer structures do not line up, and a model whose lazy layers have not
            // been resolved presents ZERO layers on both sides. That is a vacuous share, not a
            // failed one: the freshly constructed destination is already structurally identical to
            // an unmaterialized source, and there is no state to move.
            //
            // Treating it as a failure is what made WanVideo unclonable. The fallback copies
            // parameter chunks, and enumerating those calls EnsureOwnParametersMaterialized on the
            // way past, so a model that had allocated NOTHING was forced to allocate everything --
            // ~15.2 billion parameters, about 61 GB at float, to clone a model that was empty.
            // Measured in a 16 GB runner-parity container: 28 minutes, then OutOfMemoryException in
            // TensorBase..ctor under DenseLayer.EnsureInitialized, which reaches CI as the whole
            // test host dying with no test name attached.
            if (status != AiDotNet.Helpers.CopyOnWriteShareStatus.BothGraphsEmpty) return false;
        }

        InvalidateTrainableParametersCache();
        return true;
    }

    /// <summary>
    /// Flattens gradient tensors into a single vector matching GetParameters() layout.
    /// </summary>
    private Vector<T> FlattenGradients(Tensor<T>[] paramTensors, IReadOnlyDictionary<Tensor<T>, Tensor<T>> grads)
    {
        int totalSize = 0;
        foreach (var p in paramTensors) totalSize += p.Length;

        var flat = new Vector<T>(totalSize);
        int offset = 0;
        foreach (var p in paramTensors)
        {
            if (grads.TryGetValue(p, out var grad))
            {
                grad.AsSpan().CopyTo(flat.AsWritableSpan().Slice(offset));
            }
            offset += p.Length;
        }
        return flat;
    }

    private void RetainTrainingParameterGradients(
        Tensor<T>[] parameters,
        IReadOnlyDictionary<Tensor<T>, Tensor<T>> gradients)
    {
        long scalarCount = 0;
        foreach (var parameter in parameters)
        {
            scalarCount = checked(scalarCount + parameter.Length);
            if (scalarCount > MaxRetainedTrainingGradientScalars || scalarCount > int.MaxValue)
            {
                _trainingGradientSurfaceUnavailable = true;
                _lastTrainingParameterGradients = null;
                return;
            }
        }

        _lastTrainingParameterGradients = FlattenGradients(parameters, gradients);
        _trainingGradientSurfaceUnavailable = false;
    }

    /// <inheritdoc />
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        var parameters = GetParameters();

        // Vectorized SGD: params = params - lr * gradients
        var scaledGradients = Engine.Multiply(gradients, learningRate);
        parameters = Engine.Subtract(parameters, scaledGradients);

        SetParameters(parameters);
    }

    #endregion


    #region Helper Methods

    /// <summary>
    /// Samples random noise from a standard normal distribution.
    /// </summary>
    /// <param name="length">The number of elements to sample.</param>
    /// <param name="rng">The random number generator to use.</param>
    /// <returns>A vector of random noise values.</returns>
    protected virtual Vector<T> SampleNoise(int length, Random rng)
    {
        var noise = new Vector<T>(length);
        SeededNoiseTensors.WriteNextGaussian(noise.AsWritableSpan(), rng);
        return noise;
    }

    #endregion

    #region IDisposable

    /// <inheritdoc />
    public void Dispose()
    {
        Dispose(disposing: true);
        GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Cascades Dispose to every disposable component the concrete model exposes
    /// via <see cref="EnumerateDisposableComponents"/> (default: reflection walk
    /// over instance fields), plus the owned <c>_scheduler</c>. Concrete diffusion
    /// models that want to constrain WHAT gets disposed (e.g., skip injected
    /// dependencies they don't own) override <see cref="EnumerateDisposableComponents"/>
    /// to return an explicit allow-list. Models that hold additional disposable
    /// composites beyond reflection-walk reach can also override this method and
    /// call <c>base.Dispose(disposing)</c>.
    /// </summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed || !disposing) return;
        _disposed = true;
        _fusedSession?.Reset(stickyDisable: false);
        _fusedSession = null;

        // Always dispose the scheduler we own — schedulers may hold buffers
        // (precomputed alpha/beta arrays, native handles for accelerated
        // sampling) that survive model disposal otherwise. Route through the
        // guard so the scheduler instance is disposed at most once even if
        // another owner also cascades into it.
        if (_scheduler is IDisposable disposableScheduler)
        {
            AiDotNet.Helpers.DisposeOnceGuard.TryDispose(disposableScheduler);
        }

        // Cascade to every disposable component the concrete model exposes via
        // EnumerateDisposableComponents (default: reflection walk over instance
        // fields). Shared components (a predictor reused across two diffusion
        // wrappers for ensembling, a VAE loaded once and injected into several
        // models) are common — the guard ensures each instance is disposed
        // exactly once regardless of how many cascades reach it. Many
        // components aren't idempotent on double-Dispose (they'd double-return
        // pooled buffers or crash on null derefs), which is why a plain
        // try/catch around ObjectDisposedException is insufficient.
        foreach (var component in EnumerateDisposableComponents())
        {
            if (component is null) continue;
            AiDotNet.Helpers.DisposeOnceGuard.TryDispose(component);
        }
    }

    #endregion
}

/// <summary>
/// Process-wide observability for the opt-in GPU deferred denoising step
/// (<see cref="DiffusionModelOptions{T}.UseGpuExecutionGraph"/>, #642 / #1650). The step falls back
/// to the eager forward on any recoverable failure, which would otherwise be invisible — a
/// not-yet-deferred-correct op would silently run eagerly and look "fine". These counters let tests
/// (and production telemetry) assert the deferred GPU graph ACTUALLY executed, rather than trusting a
/// bit-equivalence that an eager fallback would also satisfy.
/// </summary>
internal static class DiffusionDeferredStepDiagnostics
{
    private static long _executed;
    private static long _fellBack;

    /// <summary>Number of denoising steps whose forward ran through the deferred GPU graph + Execute().</summary>
    public static long ExecutedCount => System.Threading.Interlocked.Read(ref _executed);

    /// <summary>Number of denoising steps that fell back to the eager forward (no GPU, null scope, or a recoverable deferred failure).</summary>
    public static long FellBackCount => System.Threading.Interlocked.Read(ref _fellBack);

    public static void Reset()
    {
        System.Threading.Interlocked.Exchange(ref _executed, 0);
        System.Threading.Interlocked.Exchange(ref _fellBack, 0);
    }

    internal static void RecordExecuted() => System.Threading.Interlocked.Increment(ref _executed);
    internal static void RecordFellBack() => System.Threading.Interlocked.Increment(ref _fellBack);
}
