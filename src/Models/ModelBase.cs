using System.Buffers;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.LinearAlgebra;
using AiDotNet.LossFunctions;
using AiDotNet.Models;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Models;

/// <summary>
/// Abstract base class for standalone models that directly implement <see cref="IFullModel{T, TInput, TOutput}"/>.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <typeparam name="TInput">The input data type.</typeparam>
/// <typeparam name="TOutput">The output data type.</typeparam>
/// <remarks>
/// <para>
/// Provides common infrastructure and sensible defaults for standalone model implementations
/// that are not wrappers around other models. Subclasses must implement core model behavior:
/// prediction, training, parameter management, loss function, and cloning.
/// </para>
/// <para><b>For Beginners:</b> This is the foundation for building standalone machine learning models.
/// Models like linear regression, expression trees, gradient boosting, and ensembles all inherit
/// from this class. It handles boilerplate like serialization and feature tracking so each model
/// only needs to implement its core prediction and training logic.
/// </para>
/// </remarks>
public abstract partial class ModelBase<T, TInput, TOutput> : IRecordsUsedSeed, IFullModel<T, TInput, TOutput>,
    IParameterizable<T, TInput, TOutput>, IFeatureAware, IGradientComputable<T, TInput, TOutput>,
    IParameterManifestProvider, IParameterChunkSource<T>, ITrainingRowSlotOwner
{
    /// <summary>
    /// Gets the seed the last random draws came from, or null when nothing was drawn or no seed was recorded.
    /// </summary>
    /// <remarks>
    /// With no seed set, a random one is drawn and kept here. Setting the seed to this value repeats the run. It is saved and loaded with the rest of the state.
    /// </remarks>
    public int? UsedSeed { get; private protected set; }

    /// <summary>Restores tensor-backed chunks on their device and retains custom-setter semantics.</summary>
    public virtual void SetParameterChunks(IEnumerable<Tensor<T>> chunks)
    {
        _ = Components;
        AiDotNet.Models.Parameters.ParameterChunkRestore<T>.Restore(
            this, typeof(ModelBase<T, TInput, TOutput>), chunks, _parameterRegistry, SetParameters, OnParametersRestored, GuardParameterMutation);
    }


    /// <summary>
    /// Gets the hardware-accelerated computation engine for vectorized operations.
    /// </summary>
    protected IEngine Engine => AiDotNetEngine.Current;

    /// <summary>
    /// Numeric operations for type T.
    /// </summary>
    protected static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    /// <inheritdoc/>
    public abstract ILossFunction<T> DefaultLossFunction { get; }

    /// <inheritdoc/>
    public abstract TOutput Predict(TInput input);

    /// <inheritdoc/>
    public abstract void Train(TInput input, TOutput expectedOutput);

    /// <inheritdoc/>
    public virtual ModelMetadata<T> GetModelMetadata() => new();

    // --- IParameterizable ---

    /// <summary>
    /// The components this model's parameters live in, in registration order, which is also the
    /// serialization order.
    /// </summary>
    // Per-instance bookkeeping, never learned state: the registries hold accessors that close over this instance,
    // so persisting them wrote a registry into the payload and a load replaced a copy's live registry with an
    // empty one rebuilt from JSON, after which the copy declared nothing. [Scratch] keeps them out of it.
    [AiDotNet.Attributes.Scratch]
    private ParameterComponentRegistry<T> _parameterRegistry = new();
    [AiDotNet.Attributes.Scratch]
    private bool _componentsRegistered;

    /// <summary>
    /// Declares a component whose parameters belong to this model's surface. Registration order is
    /// serialization order, so keep it stable.
    /// </summary>
    /// <remarks>
    /// <para>
    /// Register only what is TRAINED. A frozen teacher, a target copy or a cached projection is not
    /// an independent parameter: registering one inflates the count and hands an optimizer weights
    /// that are only ever meant to be written to.
    /// </para>
    /// <para>Null is tolerated, so a model may register a component a configuration did not build,
    /// and registration is idempotent by reference.</para>
    /// </remarks>
    protected void RegisterParameterComponent(
        IParameterSource<T>? component,
        [System.Runtime.CompilerServices.CallerArgumentExpression(nameof(component))]
        string? componentExpression = null,
        [System.Runtime.CompilerServices.CallerMemberName] string? memberName = null)
        => _parameterRegistry.RegisterLegacy(
            GetType().FullName ?? GetType().Name, memberName, componentExpression, component);

    /// <summary>Registers an exceptional component by stable identity.</summary>
    protected void RegisterParameterComponent(
        string stableId,
        IParameterSource<T>? component,
        ParameterSlotRole role = ParameterSlotRole.Trainable,
        ParameterAvailability availability = ParameterAvailability.Construction)
        => _parameterRegistry.Register(stableId, component, role, availability);

    /// <summary>
    /// Declare this model's trainable components here with <see cref="RegisterParameterComponent"/>.
    /// Called once, lazily, so it runs after the constructor has built them.
    /// </summary>
    protected virtual void RegisterComponents()
    {
    }

    /// <summary>Generated override chain for fields declared across the model hierarchy.</summary>
    protected virtual void RegisterGeneratedParameterComponents(ParameterComponentRegistry<T> registry)
    {
    }

    /// <summary>State that is not a flat parameter vector, declared once and persisted by the base.</summary>
    [AiDotNet.Attributes.Scratch]
    private ModelStateRegistry<T> _stateRegistry = new();
    [AiDotNet.Attributes.Scratch]
    private bool _stateRegistered;

    /// <summary>
    /// Gives a <c>MemberwiseClone</c> copy its own per-instance bookkeeping.
    /// </summary>
    /// <remarks>
    /// The parameter-component and state registries hold accessors that close over the instance that
    /// registered them. A memberwise copy shares both, so it would read and write the ORIGINAL's fields
    /// through them. Reset, the copy registers afresh against itself on first use.
    /// </remarks>
    private protected void ResetBookkeepingAfterMemberwiseClone()
    {
        _parameterRegistry = new ParameterComponentRegistry<T>();
        _componentsRegistered = false;
        _stateRegistry = new ModelStateRegistry<T>();
        _stateRegistered = false;
        _disposed = false;
        _disposeClaimed = 0;
    }

    /// <summary>
    /// Drops the registered parameter components, so the next parameter access registers them again against the
    /// fields as they are now (used when a component, such as a meta-learner's inner model, is replaced).
    /// </summary>
    private protected void InvalidateParameterComponents()
    {
        _parameterRegistry = new ParameterComponentRegistry<T>();
        _componentsRegistered = false;
    }

    /// <summary>
    /// Declare state here that <see cref="GetParameters"/> does not carry -- a retained training set,
    /// fitted knots, kernel centres, an ensemble's children.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    /// <remarks>
    /// <para>
    /// Every model whose learned state IS its parameter vector needs nothing here. The rest used to
    /// hand-write a Serialize/Deserialize pair, because there was nowhere to say "this is state too"
    /// -- and a hand-written pair is two places to forget the same field.
    /// </para>
    /// <para>
    /// A declaration is a name and an accessor pair. Both halves of the payload are driven by it, so
    /// they cannot drift; nothing here touches a writer or a reader.
    /// </para>
    /// </remarks>
    protected virtual void RegisterState(ModelStateRegistry<T> state)
    {
        AiDotNet.Helpers.FitSeed.Declare(state, nameof(UsedSeed), () => UsedSeed, seed => UsedSeed = seed);
    }

    /// <summary>
    /// Declare here state that decides the layout every other entry restores into, such as a wrapped inner model
    /// whose width sizes the model's own buffers.
    /// </summary>
    /// <param name="state">The registry to declare into.</param>
    /// <remarks>
    /// <para>These entries are registered, written and restored before the generated state and
    /// <see cref="RegisterState"/>. A restore can therefore rebuild layout-dependent members here and still have
    /// the generated entries and the parameter vector land in members of the saved size, instead of the rebuild
    /// overwriting values that were restored a moment earlier.</para>
    /// <para><b>For Beginners:</b> Most models never need this. It exists for models whose shape depends on another
    /// saved model, so that shape is put back first and everything else is loaded into it.</para>
    /// </remarks>
    protected virtual void RegisterLayoutState(ModelStateRegistry<T> state)
    {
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
    private ModelStateRegistry<T> State
    {
        get
        {
            if (!_stateRegistered)
            {
                _stateRegistered = true;
                RegisterLayoutState(_stateRegistry);
                RegisterGeneratedState(_stateRegistry);
                RegisterState(_stateRegistry);
                // Declared only where there are any, so every other model's payload stays as it was.
                if (BuffersOutsideParameters().Any())
                    _stateRegistry.DeclareBuffersInPlace("buffers-outside-parameters", BuffersOutsideParameters);
            }
            return _stateRegistry;
        }
    }

    /// <summary>
    /// The persistent tensors this model answers with that its parameter vector leaves out, in a fixed order: the
    /// running statistics of batch norms whose scale and shift alone are parameters. They are saved, restored and
    /// copied as declared state. A payload written before they were keeps the values the model was built with.
    /// </summary>
    private protected virtual IEnumerable<Tensor<T>> BuffersOutsideParameters() => Array.Empty<Tensor<T>>();

    /// <summary>What the registered parameter components report as <see cref="INonParameterBufferSource{T}"/>.</summary>
    private protected IEnumerable<Tensor<T>> ComponentBuffersOutsideParameters()
    {
        _ = Components;
        return _parameterRegistry.NonParameterBuffers();
    }

    /// <summary>
    /// Runs after <see cref="SetParameters"/> has distributed values into the components. Override
    /// to refresh anything DERIVED from them.
    /// </summary>
    protected virtual void OnParametersRestored()
    {
    }

    private IReadOnlyList<IParameterSource<T>> Components
    {
        get
        {
            if (!_componentsRegistered)
            {
                RegisterGeneratedParameterComponents(_parameterRegistry);
                RegisterComponents();

                // Generated sources hold accessors rather than snapshots, so registration can be
                // latched even when a fitted field is currently null. Its manifest entry remains
                // ShapeDeferred and observes the field when Fit materializes it later.
                _componentsRegistered = true;

            }
            return _parameterRegistry.Components;
        }
    }

    /// <inheritdoc />
    public ParameterLayoutSnapshot ParameterLayout
    {
        get
        {
            _ = Components;
            return _parameterRegistry.ParameterLayout;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Concatenates the registered components in registration order, so the length is
    /// <see cref="ParameterCount"/> by construction rather than by agreement.
    /// <para>
    /// Virtual rather than abstract: a model that registers its components inherits all three
    /// surfaces and writes no parameter plumbing at all. It was abstract, which FORCED every one of
    /// the 299 types in this hierarchy to hand-write the triple -- the identical defect LayerBase
    /// and DiffusionModelBase had, and the reason count and vector could read different sources and
    /// silently disagree.
    /// </para>
    /// </remarks>
    public virtual Vector<T> GetParameters()
    {
        var components = Components;
        if (components.Count == 0) return new Vector<T>(0);
        return _parameterRegistry.GetParameters();
    }

    /// <summary>
    /// Whether this model's weights can be written. Override and return <c>false</c> for a model
    /// running a loaded graph it does not own; the default is <c>true</c>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// A model wrapping an ONNX session cannot honour a restore: the weights belong to the loaded
    /// graph, and writing the native-side tensors would leave the model reporting new parameters
    /// while still computing with the old graph. Hundreds of models expressed that by overriding
    /// the parameter surfaces with <c>if (!_useNativeMode) throw new NotSupportedException(...)</c>
    /// and hand-rolling the rest of the method around it -- the same refusal written out hundreds
    /// of times, each free to word it differently or to guard one surface and forget another.
    /// </para>
    /// <para>
    /// Stating it once here means a model declares the fact and inherits the behaviour:
    /// <c>protected override bool SupportsParameterMutation =&gt; _useNativeMode;</c>. Read-only
    /// access -- <see cref="ParameterCount"/> and <see cref="GetParameters"/> -- is deliberately
    /// NOT gated: an ONNX-mode model can still be counted and inspected, it just cannot be written.
    /// </para>
    /// </remarks>
    protected virtual bool SupportsParameterMutation => true;

    /// <summary>
    /// Throws the standard refusal when <see cref="SupportsParameterMutation"/> is <c>false</c>.
    /// </summary>
    protected void GuardParameterMutation()
    {
        if (!SupportsParameterMutation)
        {
            throw new NotSupportedException(
                $"{GetType().Name} is not in a mode where its parameters can be written: its weights "
                + "belong to a loaded graph rather than to this model. Construct it in native mode "
                + "to train, restore or otherwise mutate parameters. Reading them -- ParameterCount "
                + "and GetParameters -- is still supported.");
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Distributes a flat vector over the same components <see cref="GetParameters"/> folds, which
    /// is exactly what <see cref="SetParameters"/> does -- the two names are one operation. Models
    /// used to override this because the interface demanded an answer and the base gave none; every
    /// such override either re-sliced the vector across the same components by hand, delegated
    /// straight back, or refused. All three are now the base's job.
    /// </remarks>
    public virtual void UpdateParameters(Vector<T> parameters) => SetParameters(parameters);

    /// <summary>Restores checkpoint values while keeping validity flags read from the same checkpoint.</summary>
    private protected virtual void RestoreCheckpointParameters(Vector<T> parameters) => SetParameters(parameters);

    /// <inheritdoc/>
    /// <remarks>The inverse of <see cref="GetParameters"/>: each component takes back the slice it
    /// contributed, then <see cref="OnParametersRestored"/> refreshes whatever derives from them.
    /// </remarks>
    public virtual void SetParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        GuardParameterMutation();

        var components = Components;
        if (components.Count == 0 && parameters.Length != 0)
            throw new ArgumentException("This model has no registered parameter layout.", nameof(parameters));
        if (components.Count > 0) _parameterRegistry.SetParameters(parameters);

        OnParametersRestored();
    }

    /// <inheritdoc/>
    /// <remarks>
    /// Folds the same enumeration the vector does, so the two cannot disagree. A model that has not
    /// registered components falls back to measuring its own <see cref="GetParameters"/>, which is
    /// what every unconverted model in this hierarchy still relies on.
    /// </remarks>
    public virtual long ParameterCount
    {
        get
        {
            var components = Components;
            if (components.Count == 0) return GetParameters().Length;
            return _parameterRegistry.ParameterCount;
        }
    }

    /// <inheritdoc/>
    public virtual bool SupportsParameterInitialization
    {
        get
        {
            _ = Components;
            return _parameterRegistry.HasComponents
                ? _parameterRegistry.CanInitializeOptimizerParameters
                : ParameterCount > 0;
        }
    }

    /// <inheritdoc/>
    /// <remarks>
    /// The registry is the single owner of ordering for count, flat values, restore, and chunks.
    /// Classical sources that do not natively store tensors are represented by one exact payload
    /// tensor per registered component, so every generated model receives a correct chunk surface
    /// without another per-model override.
    /// </remarks>
    public virtual IEnumerable<ParameterChunk<T>> GetParameterStateChunks()
    {
        // Components are registered lazily, on first access through Components. Every other
        // parameter surface - GetParameters, SetParameters, ParameterCount, ParameterLayout - goes
        // through it; this one went straight to the registry, so a caller that enumerated chunks
        // BEFORE anything else had touched the parameters saw an empty registry and got no chunks
        // at all, while GetParameters on the same model kept working. A tape-based trainer or a
        // chunk-based optimizer enumerates chunks first. Not an iterator on purpose: registration
        // must happen at the call, not whenever the sequence is first enumerated.
        _ = Components;
        return ParameterChunkRestore<T>.Read(this, typeof(ModelBase<T, TInput, TOutput>), _parameterRegistry, GetParameters);
    }

    /// <summary>
    /// Gets the number of values the optimizer trains: <see cref="ParameterCount"/> without buffers and frozen state.
    /// </summary>
    /// <remarks>
    /// <see cref="ParameterCount"/> also counts state that is saved but never learned, such as batch normalization's
    /// running statistics. This counts only the chunks whose role is <see cref="ParameterSlotRole.Trainable"/>, the
    /// size PyTorch reports as <c>sum(p.numel() for p in model.parameters() if p.requires_grad)</c>.
    /// </remarks>
    public long TrainableParameterCount
    {
        get
        {
            var seen = new HashSet<Tensor<T>>(AiDotNet.Helpers.TensorReferenceComparer<Tensor<T>>.Instance);
            long total = 0;
            foreach (var chunk in GetParameterStateChunks())
            {
                if (chunk.Role == ParameterSlotRole.Trainable && seen.Add(chunk.Tensor)) total += chunk.Tensor.Length;
            }

            return total;
        }
    }

    /// <inheritdoc/>
    public virtual IEnumerable<Tensor<T>> GetParameterChunks()
    {
        foreach (var chunk in GetParameterStateChunks())
            yield return chunk.Tensor;
    }

    /// <inheritdoc/>
    public abstract IFullModel<T, TInput, TOutput> WithParameters(Vector<T> parameters);

    /// <inheritdoc/>
    public virtual Vector<T> SanitizeParameters(Vector<T> parameters) => parameters;

    // --- ICloneable ---

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// No longer abstract. Configuration is rebuilt from the compile-time clone plan, which records
    /// the constructor the type was built with; learned state is carried through the model's own
    /// public Serialize and Deserialize, so a model that persists something extra keeps it. The
    /// persistence guard is told this is an internal operation because a clone is not a save.
    /// </para>
    /// <para>
    /// A model overrides this only when the generator reports that it cannot rebuild the type --
    /// a constructor parameter with no member holding its value -- and the build names which one.
    /// </para>
    /// </remarks>
    public virtual IFullModel<T, TInput, TOutput> DeepCopy()
    {
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[] state;
            // A copy in memory passes nothing on, so it keeps the training rows that a file leaves out.
            using (SavedTrainingRows.Include())
            {
                state = Serialize();
            }

            var copy = (ModelBase<T, TInput, TOutput>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);
            PrepareCopyForStateRestore(copy);
            // Bridging fitted topology needs a count from both sides. A model whose layout is still
            // fit-deferred cannot give one -- it throws rather than answer zero -- and has no fitted
            // topology to bridge either, so skip straight to the state restore below.
            if (TryGetParameterCount(out int expectedParameterCount))
            {
                AiDotNet.Models.CloneEngine.PrepareParameterTopology(
                    this,
                    copy,
                    expectedParameterCount,
                    () => checked((int)copy.ParameterCount));
            }
            copy.Deserialize(state);
            AiDotNet.Models.CloneEngine.RestoreMutableConstructorConfiguration(this, copy);
            return copy;
        }
    }

    /// <summary>
    /// A new instance of this model holding <paramref name="parameters"/>: <see cref="DeepCopy"/> followed by
    /// <see cref="SetParameters"/>, without round-tripping this model's own parameter values through
    /// <see cref="Serialize"/> only to overwrite them.
    /// </summary>
    /// <param name="parameters">The copy's parameter vector.</param>
    /// <returns>The new instance.</returns>
    /// <remarks>
    /// <para>
    /// DeepCopy carries the parameters as doubles in a byte payload, so building a copy only to replace its
    /// parameters held the source's vector, the payload and the decoded vector alive at once beside both
    /// models' weights. A Cascade R-CNN at 70 million parameters ran out of memory doing that. This path
    /// carries only the declared non-parameter state.
    /// </para>
    /// <para>
    /// Only for a model whose <see cref="Serialize"/> and <see cref="Deserialize"/> add nothing to this base's:
    /// a model that persists something extra in an override keeps <c>DeepCopy().SetParameters</c>. The
    /// native-precision parameter shadows (<c>ReadAfterParameters</c>) are not replayed: they are the source's
    /// working values, and the supplied vector replaces them.
    /// </para>
    /// </remarks>
    private protected IFullModel<T, TInput, TOutput> CopyWithParameters(Vector<T> parameters)
    {
        if (parameters is null) throw new ArgumentNullException(nameof(parameters));
        using (ModelPersistenceGuard.InternalOperation())
        {
            byte[]? declaredState;
            using (SavedTrainingRows.Include())
            {
                declaredState = State.Count > 0 ? WriteDeclaredState() : null;
            }

            var copy = (ModelBase<T, TInput, TOutput>)AiDotNet.Models.CloneEngine.CopyConfiguration(this);
            PrepareCopyForStateRestore(copy);
            if (TryGetParameterCount(out int expectedParameterCount))
            {
                AiDotNet.Models.CloneEngine.PrepareParameterTopology(
                    this,
                    copy,
                    expectedParameterCount,
                    () => checked((int)copy.ParameterCount));
            }

            if (declaredState is not null)
            {
                using var stream = new MemoryStream(declaredState);
                using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);
                copy.State.ReadBeforeParameters(reader);
            }

            copy.SetParameters(parameters);
            AiDotNet.Models.CloneEngine.RestoreMutableConstructorConfiguration(this, copy);
            return copy;
        }
    }

    /// <summary>
    /// The declared non-parameter state as the bytes <see cref="Serialize"/> appends after the parameters.
    /// Written on its own so its size is known before the payload stream is sized.
    /// </summary>
    private byte[] WriteDeclaredState()
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true))
        {
            State.WriteAll(writer);
            writer.Flush();
        }

        return stream.ToArray();
    }

    void ITrainingRowSlotOwner.CollectTrainingRowSlots(string prefix, HashSet<string> omitted)
    {
        _ = Components;
        _parameterRegistry.CollectTrainingRowSlots(State, prefix, omitted);
    }

    private static bool IsOmittedSlot(string id, HashSet<string> omitted)
    {
        if (omitted.Contains(id)) return true;
        for (int end = id.IndexOf('/'); end >= 0; end = id.IndexOf('/', end + 1))
            if (omitted.Contains(id.Substring(0, end))) return true;
        return false;
    }

    /// <summary>
    /// The parameter vector without the training rows this save leaves out. A model that keeps rows in a persisted
    /// buffer has them in its vector as well as in its declared state. A load restores the declared state first, so
    /// the layout then has the rows exactly when the file does, and files that carry them still load.
    /// </summary>
    private Vector<T> WithoutTrainingRows(Vector<T> parameters)
    {
        if (SavedTrainingRows.Included || Components.Count == 0) return parameters;
        var omitted = new HashSet<string>(StringComparer.Ordinal);
        _parameterRegistry.CollectTrainingRowSlots(State, string.Empty, omitted);
        if (omitted.Count == 0) return parameters;

        var kept = new List<(int Start, int Length)>();
        int position = 0, keptLength = 0;
        foreach (var slot in _parameterRegistry.ParameterLayout.Slots)
        {
            int length = checked((int)(slot.ParameterCount ?? 0));
            if (!IsOmittedSlot(slot.StableId, omitted))
            {
                kept.Add((position, length));
                keptLength += length;
            }

            position += length;
        }

        if (keptLength == position) return parameters;
        if (position != parameters.Length)
        {
            throw new InvalidOperationException(
                $"{GetType().Name}: its parameter vector has {parameters.Length} values and its layout {position}, so the "
                + "training rows cannot be left out of the saved model.");
        }

        var result = new Vector<T>(keptLength);
        int target = 0;
        foreach (var (start, length) in kept)
        {
            parameters.AsSpan().Slice(start, length).CopyTo(result.AsWritableSpan().Slice(target, length));
            target += length;
        }

        return result;
    }

    /// <summary>
    /// The exact size of a <see cref="Serialize"/> payload: magic, the length-prefixed UTF-8 type name, the
    /// parameter count, the parameters as doubles and the declared state.
    /// </summary>
    internal static long SerializedPayloadBytes(string typeName, int parameterCount, int declaredStateBytes)
    {
        int nameBytes = System.Text.Encoding.UTF8.GetByteCount(typeName);
        int prefixBytes = 1;
        for (int rest = nameBytes >> 7; rest != 0; rest >>= 7) prefixBytes++;   // BinaryWriter's 7-bit length prefix
        return sizeof(int) + prefixBytes + nameBytes + sizeof(int) + 8L * parameterCount + declaredStateBytes;
    }

    /// <summary>Reads this model's parameter count, or reports that its layout is not resolved yet.</summary>
    /// <param name="count">The parameter count when the layout is resolved; zero otherwise.</param>
    /// <returns><c>true</c> when the count was read.</returns>
    private bool TryGetParameterCount(out int count)
    {
        try
        {
            // A component-backed model reads the count from its registry, the enumeration its vector folds, so a copy
            // does not build the source's whole parameter vector only to measure it. The registry throws the same
            // not-ready exception for an unresolved layout. A model without components has only its vector.
            count = Components.Count > 0
                ? checked((int)_parameterRegistry.ParameterCount)
                : GetParameters().Length;
            return true;
        }
        catch (AiDotNet.Models.Parameters.ParameterLayoutNotReadyException)
        {
            count = 0;
            return false;
        }
    }

    /// <summary>
    /// Called by <see cref="DeepCopy"/> after the copy has been rebuilt from its recorded
    /// constructor and before this model's state is loaded into it.
    /// </summary>
    /// <param name="copy">The freshly rebuilt copy.</param>
    /// <remarks>
    /// A model built from lazily-shaped layers - layers that size their weights on their first
    /// forward pass - has, once used, more parameters than the freshly rebuilt copy, so loading the
    /// state fails on a parameter-count mismatch. Override this to bring the copy to the same
    /// parameter topology first, typically by running it once on an input of the shape this model
    /// has already seen. The default does nothing.
    /// </remarks>
    protected virtual void PrepareCopyForStateRestore(ModelBase<T, TInput, TOutput> copy)
    {
    }

    /// <inheritdoc/>
    public virtual IFullModel<T, TInput, TOutput> Clone() => DeepCopy();

    // --- IGradientComputable ---

    /// <inheritdoc/>
    public virtual Vector<T> ComputeGradients(TInput input, TOutput target, ILossFunction<T>? lossFunction = null)
    {
        throw new NotSupportedException(
            $"Gradient computation is not supported for {GetType().Name}. " +
            "Override ComputeGradients to provide an implementation.");
    }

    /// <inheritdoc/>
    public virtual void ApplyGradients(Vector<T> gradients, T learningRate)
    {
        var parameters = GetParameters();
        if (gradients.Length != parameters.Length)
        {
            throw new ArgumentException(
                $"Gradient length mismatch: expected {parameters.Length}, got {gradients.Length}.",
                nameof(gradients));
        }

        // Vectorized SGD: params = params - lr * gradients (in-place when T is double/float to avoid two full-size allocations)
        if (parameters.Length > 0)
        {
            if (typeof(T) == typeof(double))
            {
                ApplyGradientsDouble(parameters.AsWritableSpan(), gradients.AsSpan(), Unsafe.As<T, double>(ref learningRate));
            }
            else if (typeof(T) == typeof(float))
            {
                ApplyGradientsFloat(parameters.AsWritableSpan(), gradients.AsSpan(), Unsafe.As<T, float>(ref learningRate));
            }
            else
            {
                var scaledGradients = Engine.Multiply(gradients, learningRate);
                parameters = Engine.Subtract(parameters, scaledGradients);
            }
        }

        SetParameters(parameters);
    }

    [AiDotNet.Attributes.ScalarKernel("in-place SIMD SGD update on contiguous spans avoids two temporary Vector<T> allocations")]
    private static void ApplyGradientsDouble(Span<T> parameters, ReadOnlySpan<T> gradients, double lr)
    {
        int n = parameters.Length;
        ref double pRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(parameters));
        ref double gRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(gradients));
        int i = 0;
#if !AIDN_LEGACY_TFM
        var pSpan = MemoryMarshal.CreateSpan(ref pRef, n);
        var gSpan = MemoryMarshal.CreateReadOnlySpan(ref gRef, n);
        int width = System.Numerics.Vector<double>.Count;
        var lrVec = new System.Numerics.Vector<double>(lr);
        for (; i + width <= n; i += width)
        {
            var p = new System.Numerics.Vector<double>(pSpan.Slice(i));
            var g = new System.Numerics.Vector<double>(gSpan.Slice(i));
            (p - lrVec * g).CopyTo(pSpan.Slice(i));
        }
#endif
        for (; i < n; i++)
        {
            ref double pElem = ref Unsafe.Add(ref pRef, i);
            pElem -= lr * Unsafe.Add(ref gRef, i);
        }
    }

    [AiDotNet.Attributes.ScalarKernel("in-place SIMD SGD update on contiguous spans avoids two temporary Vector<T> allocations")]
    private static void ApplyGradientsFloat(Span<T> parameters, ReadOnlySpan<T> gradients, float lr)
    {
        int n = parameters.Length;
        ref float pRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(parameters));
        ref float gRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(gradients));
        int i = 0;
#if !AIDN_LEGACY_TFM
        var pSpan = MemoryMarshal.CreateSpan(ref pRef, n);
        var gSpan = MemoryMarshal.CreateReadOnlySpan(ref gRef, n);
        int width = System.Numerics.Vector<float>.Count;
        var lrVec = new System.Numerics.Vector<float>(lr);
        for (; i + width <= n; i += width)
        {
            var p = new System.Numerics.Vector<float>(pSpan.Slice(i));
            var g = new System.Numerics.Vector<float>(gSpan.Slice(i));
            (p - lrVec * g).CopyTo(pSpan.Slice(i));
        }
#endif
        for (; i < n; i++)
        {
            ref float pElem = ref Unsafe.Add(ref pRef, i);
            pElem -= lr * Unsafe.Add(ref gRef, i);
        }
    }

    // --- IModelSerializer ---

    /// <inheritdoc/>
    /// <remarks>
    /// <para>
    /// THIS USED TO THROW, with the message "Override Serialize to provide an implementation", and
    /// that instruction is the whole reason 368 hand-written Serialize/Deserialize halves exist. A
    /// base that refuses the job conscripts every author into doing it by hand, and each hand-written
    /// pair is two places to forget the same field.
    /// </para>
    /// <para>
    /// It does the job now, from what the model has already DECLARED: components registered through
    /// <see cref="RegisterParameterComponent"/> and
    /// <see cref="RegisterGeneratedParameterComponents"/> are folded by
    /// <see cref="GetParameters"/>, so the base can persist all of them without knowing anything
    /// about a particular model. Configuration is not written here -- a clone gets it from the
    /// recorded constructor, and a load applies it to a model the caller already constructed.
    /// </para>
    /// <para>
    /// The type token is not decoration. Without it, loading one model's bytes into another whose
    /// parameter vector happens to be the same length succeeds silently and yields a model that is
    /// confidently wrong, which is precisely the class of defect this work exists to remove.
    /// </para>
    /// </remarks>
    public virtual byte[] Serialize()
    {
        // ModelSave is a licensed capability. It used to be enforced only by each model's
        // hand-written Serialize, so deleting one of those in favour of this base -- which is
        // exactly what ADN0060 asks for -- silently removed the gate for that model. Enforcing
        // here means the replacement carries it for every model, and a model that still has its
        // own override keeps enforcing there. Re-entry is harmless: InternalOperation scopes
        // suppress the nested call.
        ModelPersistenceGuard.EnforceBeforeSerialize();

        var parameters = WithoutTrainingRows(GetParameters());

        // Sized exactly, up front: a growing MemoryStream doubles its buffer, holding the old and the new one at
        // once and ending with up to twice the payload, and ToArray then copies it once more. The declared state
        // is written first into its own buffer so that its size is part of the figure; left out, the first state
        // byte past the capacity doubled a buffer that was already the size of the parameters. A stream that ends
        // exactly at its capacity hands its own buffer back instead of copying it.
        string typeName = GetType().FullName ?? GetType().Name;
        byte[] declaredState = State.Count > 0 ? WriteDeclaredState() : Array.Empty<byte>();
        long payloadBytes = SerializedPayloadBytes(typeName, parameters.Length, declaredState.Length);
        byte[]? exactBuffer = payloadBytes <= MaxExactPayloadBytes ? new byte[(int)payloadBytes] : null;
        using var stream = exactBuffer is null ? new MemoryStream() : new MemoryStream(exactBuffer, 0, exactBuffer.Length, writable: true, publiclyVisible: false);
        using var writer = new BinaryWriter(stream, System.Text.Encoding.UTF8, leaveOpen: true);

        writer.Write(ModelSerializationMagic);
        writer.Write(typeName);
        writer.Write(parameters.Length);
        WriteParametersAsDoubles(writer, stream, exactBuffer, parameters.AsSpan());

        // Whatever the model declared that the parameter vector does not carry: a retained training
        // set, fitted knots, kernel centres, an ensemble's children.
        if (declaredState.Length > 0)
        {
            writer.Write(declaredState);
        }

        writer.Flush();
        if (exactBuffer is null) return stream.ToArray();
        if (stream.Position != exactBuffer.Length)
        {
            throw new InvalidOperationException(
                $"{typeName} serialized {stream.Position:N0} bytes into a payload sized for {exactBuffer.Length:N0}.");
        }

        return exactBuffer;
    }

    // The largest array a payload can be written into directly; above it the stream grows on its own, as before.
    private const long MaxExactPayloadBytes = 0x7FFFFFC7;

    /// <summary>The parameter vector restored from the doubles the serialization payload stores.</summary>
    private static Vector<T> ParametersFromPayload(double[] payload) =>
        payload.Length == 0 ? new Vector<T>(0) : new Tensor<double>(payload, new[] { payload.Length }).Cast<T>().ToVector();

    [AiDotNet.Attributes.ScalarKernel("bulk little-endian byte copy for double/float avoids per-block Tensor allocation and per-element BinaryWriter.Write")]
    private static void WriteParametersAsDoubles(BinaryWriter writer, MemoryStream stream, byte[]? exactBuffer, ReadOnlySpan<T> parameters)
    {
        int total = parameters.Length;
        if (total == 0) return;

        const int SerializationBlockSize = 16384;
        if (typeof(T) == typeof(double))
        {
            ref double srcRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(parameters));
#if !AIDN_LEGACY_TFM
            if (BitConverter.IsLittleEndian)
            {
                writer.Flush();
                var srcDoubles = MemoryMarshal.CreateReadOnlySpan(ref srcRef, total);
                var srcBytes = MemoryMarshal.AsBytes(srcDoubles);
                if (exactBuffer is not null)
                {
                    int pos = (int)stream.Position;
                    srcBytes.CopyTo(exactBuffer.AsSpan(pos));
                    stream.Position = pos + srcBytes.Length;
                }
                else
                {
                    stream.Write(srcBytes);
                }
                return;
            }
#endif
            for (int i = 0; i < total; i++) writer.Write(Unsafe.Add(ref srcRef, i));
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ref float srcRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(parameters));
#if !AIDN_LEGACY_TFM
            if (BitConverter.IsLittleEndian)
            {
                writer.Flush();
                int chunkCap = Math.Min(SerializationBlockSize, total);
                double[] rented = ArrayPool<double>.Shared.Rent(chunkCap);
                try
                {
                    for (int start = 0; start < total;)
                    {
                        int count = Math.Min(chunkCap, total - start);
                        for (int i = 0; i < count; i++) rented[i] = Unsafe.Add(ref srcRef, start + i);
                        var chunkBytes = MemoryMarshal.AsBytes(rented.AsSpan(0, count));
                        if (exactBuffer is not null)
                        {
                            int pos = (int)stream.Position;
                            chunkBytes.CopyTo(exactBuffer.AsSpan(pos));
                            stream.Position = pos + chunkBytes.Length;
                        }
                        else
                        {
                            stream.Write(chunkBytes);
                        }
                        start += count;
                    }
                }
                finally
                {
                    ArrayPool<double>.Shared.Return(rented);
                }
                return;
            }
#endif
            for (int i = 0; i < total; i++) writer.Write((double)Unsafe.Add(ref srcRef, i));
            return;
        }

        // Convert in bounded blocks: Half is not IConvertible, and a full double copy can be very large.
        for (int start = 0; start < total;)
        {
            int count = Math.Min(SerializationBlockSize, total - start);
            var values = new Tensor<T>(parameters.Slice(start, count).ToArray(), [count]).Cast<double>();
            foreach (double value in values) writer.Write(value);
            start += count;
        }
    }

    [AiDotNet.Attributes.ScalarKernel("bulk little-endian byte copy for double/float avoids intermediate double[] block, Tensor<double>.Cast, and per-element BinaryReader.ReadDouble")]
    private static void ReadParametersFromDoubles(BinaryReader reader, MemoryStream stream, byte[] data, Span<T> destination)
    {
        int total = destination.Length;
        if (total == 0) return;

        if (typeof(T) == typeof(double))
        {
            ref double dstRef = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(destination));
#if !AIDN_LEGACY_TFM
            if (BitConverter.IsLittleEndian)
            {
                long byteCountLong = (long)total * sizeof(double);
                if (byteCountLong > stream.Length - stream.Position)
                {
                    throw new EndOfStreamException();
                }
                int pos = (int)stream.Position;
                int byteCount = (int)byteCountLong;
                var dstBytes = MemoryMarshal.AsBytes(MemoryMarshal.CreateSpan(ref dstRef, total));
                data.AsSpan(pos, byteCount).CopyTo(dstBytes);
                stream.Position = pos + byteCount;
                return;
            }
#endif
            for (int i = 0; i < total; i++) Unsafe.Add(ref dstRef, i) = reader.ReadDouble();
            return;
        }

        if (typeof(T) == typeof(float))
        {
            ref float dstRef = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(destination));
#if !AIDN_LEGACY_TFM
            if (BitConverter.IsLittleEndian)
            {
                long byteCountLong = (long)total * sizeof(double);
                if (byteCountLong > stream.Length - stream.Position)
                {
                    throw new EndOfStreamException();
                }
                int pos = (int)stream.Position;
                int byteCount = (int)byteCountLong;
                var srcDoubles = MemoryMarshal.Cast<byte, double>(data.AsSpan(pos, byteCount));
                for (int i = 0; i < total; i++) Unsafe.Add(ref dstRef, i) = (float)srcDoubles[i];
                stream.Position = pos + byteCount;
                return;
            }
#endif
            for (int i = 0; i < total; i++) Unsafe.Add(ref dstRef, i) = (float)reader.ReadDouble();
            return;
        }

        // Decode in bounded blocks straight into the parameter vector.
        const int DeserializationBlockSize = 16384;
        var block = new double[Math.Min(total, DeserializationBlockSize)];
        for (int start = 0; start < total;)
        {
            int length = Math.Min(DeserializationBlockSize, total - start);
            for (int i = 0; i < length; i++)
            {
                block[i] = reader.ReadDouble();
            }

            var decoded = length == block.Length ? block : block.AsSpan(0, length).ToArray();
            ParametersFromPayload(decoded).AsSpan().CopyTo(destination.Slice(start, length));
            start += length;
        }
    }

    /// <inheritdoc/>
    public virtual void Deserialize(byte[] data)
    {
        // Load is not a paid gate, but it is still gated on an Active licence, and for the same
        // reason as Serialize above: this base is now the replacement for the hand-written halves.
        ModelPersistenceGuard.EnforceBeforeDeserialize();

        if (data is null) throw new ArgumentNullException(nameof(data));

        using var stream = new MemoryStream(data);
        using var reader = new BinaryReader(stream, System.Text.Encoding.UTF8, leaveOpen: true);

        int magic = reader.ReadInt32();
        if (magic != ModelSerializationMagic)
        {
            throw new InvalidDataException(
                $"{GetType().Name}: payload is not an AiDotNet model state block. A checkpoint written "
                + "by an earlier hand-written Serialize must be regenerated.");
        }

        string savedType = reader.ReadString();
        string liveType = GetType().FullName ?? GetType().Name;
        if (!string.Equals(savedType, liveType, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"State was saved from '{savedType}' and is being loaded into '{liveType}'. Loading it "
                + "would produce a model that is confidently wrong rather than one that fails.");
        }

        int count = reader.ReadInt32();
        var parameters = new Vector<T>(count);
        ReadParametersFromDoubles(reader, stream, data, parameters.AsWritableSpan());

        // Restore STRUCTURE before pouring the flat parameter vector into it. A fitted tree can have
        // one constant in its constructor-created shell and two after its declared node graph is
        // restored; setting parameters against the shell first rejects a perfectly valid payload.
        // The vector remains authoritative for learned numeric values because it is applied last.
        long declaredStatePosition = reader.BaseStream.Position;
        bool hasDeclaredState = declaredStatePosition < reader.BaseStream.Length;
        if (hasDeclaredState)
        {
            State.ReadBeforeParameters(reader);
        }

        RestoreCheckpointParameters(parameters);

        // A model can deliberately keep a trainable value in wider CLR storage than T (most
        // commonly double working weights in a float model). The flat vector is still the public
        // parameter contract, but narrowing it cannot reproduce those exact working values. The
        // generator declares only those precision shadows for this second phase; ordinary fitted
        // state is not replayed.
        if (hasDeclaredState)
        {
            reader.BaseStream.Position = declaredStatePosition;
            State.ReadAfterParameters(reader);
        }
        else
        {
            // A payload older than every declared entry still owes its layout migrations.
            State.RestoreAbsentAfterParameters();
        }
    }

    /// <summary>Identifies a model state payload written by <see cref="Serialize"/>.</summary>
    internal const int ModelSerializationMagic = unchecked((int)0xA1D00DE1);

    /// <inheritdoc/>
    public virtual void SaveModel(string filePath)
    {
        File.WriteAllBytes(filePath, Serialize());
    }

    /// <inheritdoc/>
    public virtual void LoadModel(string filePath)
    {
        Deserialize(File.ReadAllBytes(filePath));
    }

    // --- ICheckpointableModel ---

    /// <inheritdoc/>
    public virtual void SaveState(Stream stream)
    {
        var data = Serialize();
        stream.Write(data, 0, data.Length);
        stream.Flush();
    }

    /// <inheritdoc/>
    public virtual void LoadState(Stream stream)
    {
        using var ms = new MemoryStream();
        stream.CopyTo(ms);
        Deserialize(ms.ToArray());
    }

    // --- IFeatureAware ---

    /// <inheritdoc/>
    public virtual IEnumerable<int> GetActiveFeatureIndices() => Array.Empty<int>();

    /// <inheritdoc/>
    /// <exception cref="NotSupportedException">Always, unless the model can restrict itself to some of its inputs and
    /// overrides this method.</exception>
    public virtual void SetActiveFeatureIndices(IEnumerable<int> featureIndices)
        => throw new NotSupportedException(
            $"{GetType().Name} cannot be restricted to some of its input features. Pass it data with only those columns.");

    /// <inheritdoc/>
    public virtual bool IsFeatureUsed(int featureIndex) => false;

    // --- IFeatureImportance ---

    /// <inheritdoc/>
    public virtual Dictionary<string, T> GetFeatureImportance() => new(StringComparer.Ordinal);

    // --- IDisposable ---

    [AiDotNet.Attributes.Scratch]
    private bool _disposed;

    /// <summary>
    /// Claims the one run of derived teardown. Zero until a caller wins the claim, one afterwards.
    /// </summary>
    /// <remarks>
    /// <see cref="_disposed"/> cannot serve as the claim. It is set inside <see cref="Dispose(bool)"/>,
    /// which runs after the derived override has already torn its own state down, so two threads can
    /// both read it as false and both enter that override. It also cannot be set before the dispatch:
    /// <see cref="Dispose(bool)"/> would then see it already set and skip its own cleanup entirely.
    /// A separate flag claimed atomically keeps both properties.
    /// </remarks>
    [AiDotNet.Attributes.Scratch]
    private int _disposeClaimed;

    /// <inheritdoc/>
    /// <remarks>
    /// Implements <see cref="System.IDisposable.Dispose"/>. Calls
    /// <see cref="Dispose(bool)"/> with disposing=true and
    /// suppresses finalization. Derived classes that own disposable
    /// resources (neural-network layers, GPU handles, rented tensor
    /// buffers from <c>TensorAllocator</c>) should override the
    /// protected <see cref="Dispose(bool)"/> overload — issue #1136
    /// plan part 3.
    /// </remarks>
    public void Dispose()
    {
        // A repeated call must not re-enter a derived Dispose(bool) override: overrides do their
        // own teardown before calling base, so only this entry point can keep that teardown to one run.
        // Reading a plain field is not enough -- two concurrent callers both read false and both
        // enter the override, and WaveNet.Dispose(bool) closes its OnnxSession before delegating to
        // base, so that teardown would run twice. Claim the run atomically instead.
        if (System.Threading.Interlocked.Exchange(ref _disposeClaimed, 1) != 0) return;
        Dispose(disposing: true);
        System.GC.SuppressFinalize(this);
    }

    /// <summary>
    /// Releases resources held by this model. Derived classes with
    /// disposable state (layers, GPU handles, rented tensors)
    /// override and call <c>base.Dispose(disposing)</c> at the end.
    /// Default is a no-op for value-only models (linear regressors,
    /// naive Bayes, etc.) that have nothing to release.
    /// </summary>
    protected virtual void Dispose(bool disposing)
    {
        if (_disposed) return;
        _disposed = true;
    }
}
