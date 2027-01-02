using AiDotNet.Tensors.Helpers;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Thread-local source of deterministic per-layer initialization seeds, reset at
/// the start of each model's construction.
/// </summary>
/// <remarks>
/// <para>
/// <b>Why this exists.</b> Layers initialize their weights inside their
/// constructors, which run BEFORE <see cref="LayerBase{T}.RandomSeed"/> is wired
/// (<c>LayerHelper.Wire</c> / <c>NeuralNetworkBase.EnsureLayerRandomSeedsWired</c>
/// both set it AFTER the layer object already exists). With no seed set at
/// construction time, weight initialization falls back to the process-shared,
/// fixed-seed <see cref="RandomHelper.ThreadSafeRandom"/>, whose state advances
/// cumulatively across every prior draw in the process. That made a model's
/// INITIAL WEIGHTS depend on how much unrelated work ran first — so two
/// constructions of the same architecture at the same <c>architecture.RandomSeed</c>
/// produced DIFFERENT initial weights depending on execution order (the systemic
/// cross-process / cross-test training-determinism bug: an invariant that holds in
/// isolation flips once other work has advanced the shared RNG).
/// </para>
/// <para>
/// <b>How it fixes it.</b> <see cref="NeuralNetworkBase{T}"/>'s constructor calls
/// <see cref="ResetForModelConstruction"/> with the architecture's seed BEFORE the
/// derived constructor builds its layers. Each <see cref="LayerBase{T}"/>
/// constructor then pulls a deterministic seed from this scope via
/// <see cref="NextSeedOrNull"/> when no explicit seed was set. Because the
/// sequence is RESET at the start of every model construction, the per-layer init
/// seeds depend only on the model's own (deterministic) layer-construction order
/// and its architecture seed — never on prior, unrelated work. When the
/// architecture has no seed (the production default), the scope is inert and
/// layers keep their existing non-reproducible <see cref="RandomHelper.ThreadSafeRandom"/>
/// behaviour, preserving the "reproducible iff a seed was requested" contract.
/// </para>
/// </remarks>
internal static class LayerInitializationSeedScope
{
    [ThreadStatic]
    private static Random? _rng;

    [ThreadStatic]
    private static int? _ambientFallbackSeed;

    /// <summary>
    /// Test-only ambient fallback init seed for the current thread. When set,
    /// model constructions whose architecture carries NO explicit
    /// <see cref="NeuralNetworks.NeuralNetworkArchitecture{T}.RandomSeed"/> derive
    /// their per-layer weight init from THIS seed instead of the process-shared,
    /// order-dependent <see cref="RandomHelper.ThreadSafeRandom"/>.
    /// </summary>
    /// <remarks>
    /// <para>
    /// This exists solely so the ModelFamily test harness can pin weight init for
    /// deep, init-sensitive models (e.g. the end-to-end TTS family — VITS, VITS2,
    /// NaturalSpeech, Kokoro, MeloTTS, Piper, YourTTS — whose VAE+flow+decoder
    /// stack diverges from a poorly-scaled init). Those models otherwise inherit a
    /// non-reproducible init whose scale depends on how many sibling tests ran on
    /// the same xUnit worker thread first, so an invariant like
    /// <c>MoreData_ShouldNotDegrade</c> passes in isolation but fails when
    /// interleaved with other classes. The generated test's factory sets this seed
    /// around construction (and clears it in a <c>finally</c>) so the fix is scoped
    /// to exactly those tests.
    /// </para>
    /// <para>
    /// Production code never sets this (the property is internal and only the test
    /// assembly is granted access via <c>InternalsVisibleTo</c>), so the
    /// "reproducible iff a seed was requested" contract is preserved: when neither
    /// an architecture seed nor this ambient seed is present, the scope stays inert
    /// and layers keep their existing non-reproducible behaviour.
    /// </para>
    /// </remarks>
    internal static int? AmbientFallbackSeed
    {
        get => _ambientFallbackSeed;
        set => _ambientFallbackSeed = value;
    }

    /// <summary>
    /// The random stream a model keeps for its own draws (sampling, exploration, augmentation): seeded from
    /// <paramref name="seed"/> (the model's <c>Options.Seed</c>), else from <see cref="AmbientFallbackSeed"/>, else
    /// secure entropy. Create it once per model, never per call: a per-call seeded stream repeats the same draws.
    /// </summary>
    /// <remarks>
    /// Reading the ambient seed does not consume the per-layer seed sequence, so a model's weights are the same
    /// whether or not it creates this stream.
    /// </remarks>
    /// <param name="seed">The model's configured seed, or null when it has none.</param>
    internal static Random CreateComponentRandom(int? seed)
    {
        int? effectiveSeed = seed ?? _ambientFallbackSeed;
        return effectiveSeed.HasValue
            ? RandomHelper.CreateSeededRandom(effectiveSeed.Value)
            : RandomHelper.CreateSecureRandom();
    }

    /// <summary>
    /// Begins a fresh deterministic per-layer init-seed sequence for the model
    /// about to be constructed on this thread. Pass the architecture's resolved
    /// seed (or <c>null</c> to fall back to <see cref="AmbientFallbackSeed"/>, then
    /// to the existing non-reproducible initialization when neither is set). Called
    /// from the <see cref="NeuralNetworkBase{T}"/> constructor, which runs before
    /// the derived model constructor builds its layers.
    /// </summary>
    internal static void ResetForModelConstruction(int? architectureSeed)
    {
        int? effectiveSeed = architectureSeed ?? _ambientFallbackSeed;
        _rng = effectiveSeed.HasValue
            ? RandomHelper.CreateSeededRandom(effectiveSeed.Value)
            : null;
        _generation++;
        _seedsDrawn = 0;
        _pendingModelSeed = null;
    }

    [ThreadStatic]
    private static int _generation;

    [ThreadStatic]
    private static int _seedsDrawn;

    /// <summary>
    /// Where this thread's construction scope stands: which reset it is on and how many seeds that reset has handed
    /// out. A model records it after its own reset and compares later (<see cref="HasDrawnSince"/>).
    /// </summary>
    internal static (int Generation, int SeedsDrawn) Position => (_generation, _seedsDrawn);

    /// <summary>
    /// Whether the scope a model recorded with <see cref="Position"/> is still current and has handed out a seed
    /// since, meaning some layer of that model already initialised from it. This needs no walk of the model's members:
    /// a layer kept in a field or a generated group is counted the moment its constructor draws.
    /// </summary>
    internal static bool HasDrawnSince((int Generation, int SeedsDrawn) recorded)
        => _generation == recorded.Generation && _seedsDrawn > recorded.SeedsDrawn;

    // A seed the model under construction holds but has not handed to the base yet. Most models keep their options
    // in a field of their own (_options) that the base reads only through GetOptions(), so the base constructor,
    // which runs first, cannot see the options seed when it resets this scope. It defers instead: the first layer
    // that asks for a seed once the model's options exist applies that seed, exactly as assigning Options would have.
    [ThreadStatic]
    private static Func<bool>? _pendingModelSeed;

    /// <summary>
    /// Defers this construction's seed to the model being constructed. <paramref name="tryApply"/> runs when a layer
    /// next asks for a seed; it returns <c>false</c> while the model has no options yet (it is asked again on the
    /// next request) and <c>true</c> once it has applied its options' seed or found none.
    /// </summary>
    internal static void DeferToModelSeed(Func<bool> tryApply) => _pendingModelSeed = tryApply;

    /// <summary>
    /// Captures the current construction scope so a caller that reseeds it for a nested construction can
    /// put it back afterwards. Pair with <see cref="RestoreScope"/> in a <c>finally</c>.
    /// </summary>
    /// <remarks>
    /// <see cref="ResetForModelConstruction"/> is normally called by a model's own constructor, which owns
    /// the scope for the rest of that construction. A caller that reseeds the scope to build something
    /// NESTED (cloning an architecture per network, say) leaves the sequence armed with a seed that does not
    /// belong to whatever is constructed next. That matters because of the lazy arming in
    /// <see cref="NextSeedOrNull"/>: layers passed as constructor ARGUMENTS are built before the model
    /// constructor body runs, so they would draw from the stale seed rather than their own.
    /// <para>
    /// The snapshot also holds the enclosing model's deferred options seed (<see cref="DeferToModelSeed"/>). A nested
    /// model's own constructor resets the scope and clears that deferral, so without it the enclosing model's later
    /// layers could no longer apply its options seed.
    /// </para>
    /// </remarks>
    internal static ScopeSnapshot CaptureScope() => new ScopeSnapshot(_rng, _pendingModelSeed);

    /// <summary>The construction scope <see cref="CaptureScope"/> saved: the seed sequence and any deferred seed.</summary>
    internal readonly struct ScopeSnapshot
    {
        internal ScopeSnapshot(Random? rng, Func<bool>? pendingModelSeed)
        {
            Rng = rng;
            PendingModelSeed = pendingModelSeed;
        }

        internal Random? Rng { get; }

        internal Func<bool>? PendingModelSeed { get; }
    }

    [ThreadStatic]
    private static bool _nestedBackboneSeedOffered;

    /// <summary>
    /// Offers the armed scope to the ONE backbone the model under construction is about to build. Called by the
    /// detector bases right after <see cref="ResetForModelConstruction"/>.
    /// </summary>
    /// <remarks>
    /// A backbone draws its architecture seed before its own constructor resets the scope, so it cannot tell a
    /// detector that is still being built from one that finished earlier on the thread: the scope stays armed after
    /// construction, and C# offers no hook at the end of a derived constructor. A standalone backbone built later
    /// therefore inherited a seed derived from the previous detector - reproducible although nobody asked for it.
    /// The offer is consumed by the first backbone that takes it, so it cannot reach one built afterwards.
    /// </remarks>
    internal static void OfferSeedToNestedBackbone() => _nestedBackboneSeedOffered = true;

    /// <summary>
    /// The next seed when a detector under construction offered one (<see cref="OfferSeedToNestedBackbone"/>),
    /// consuming the offer; otherwise null, so a standalone backbone seeds only from its own architecture or the
    /// ambient fallback.
    /// </summary>
    internal static int? TakeNestedBackboneSeed()
    {
        if (!_nestedBackboneSeedOffered) return null;
        _nestedBackboneSeedOffered = false;
        return NextSeedOrNull();
    }

    /// <summary>
    /// The seed sequence this thread's scope draws from. A model keeps the one its constructor armed, so layers it
    /// builds after the constructor returned can continue it (<see cref="ResumeSequence"/>).
    /// </summary>
    internal static Random? CurrentSequence => _rng;

    /// <summary>
    /// A layer-seed sequence of its own for one named component a model builds after construction: seeded from the
    /// model's construction seed mixed with a stable hash of <paramref name="component"/>, or null for an unseeded model.
    /// </summary>
    /// <remarks>
    /// Components built on first use that continue the model's shared construction sequence get seeds that depend on
    /// which other components were built first. A derived sequence gives each one the same seeds whatever ran before it.
    /// </remarks>
    /// <param name="constructionSeed">The seed the model's construction armed the scope with, or null.</param>
    /// <param name="component">A stable name for the component, unique within the model.</param>
    internal static Random? ComponentSequence(int? constructionSeed, string component)
    {
        if (component is null) throw new ArgumentNullException(nameof(component));
        if (constructionSeed is not int seed) return null;
        return RandomHelper.CreateSeededRandom(AiDotNet.Helpers.FitSeed.Derive(seed, component));
    }

    /// <summary>
    /// Makes <paramref name="sequence"/> the one layers draw from, with no seed deferred to any model. Capture the
    /// scope first and restore it in a <c>finally</c>.
    /// </summary>
    /// <remarks>
    /// The scope stays armed after a model finishes constructing, so a model that builds its layers on first use drew
    /// them from whichever model was constructed last on the thread: two models with the same seed got different
    /// weights whenever another was built between the constructor and the first use.
    /// </remarks>
    internal static void ResumeSequence(Random? sequence)
    {
        _rng = sequence;
        _pendingModelSeed = null;
    }

    /// <summary>Restores a scope captured by <see cref="CaptureScope"/>, including its deferred seed.</summary>
    internal static void RestoreScope(ScopeSnapshot capturedScope)
    {
        _rng = capturedScope.Rng;
        _pendingModelSeed = capturedScope.PendingModelSeed;
    }

    /// <summary>
    /// Pins <see cref="AmbientFallbackSeed"/> to the test harness fallback (1337) when no outer ambient seed is active,
    /// clearing any leftover sequence from an earlier construction on the same worker thread, and restores both on dispose.
    /// Invocable via reflection from dynamically compiled generator contract tests whose assembly name is not in
    /// <c>InternalsVisibleTo</c>.
    /// </summary>
    internal static IDisposable EnterDefaultAmbientFallbackSeedScope() => new AmbientFallbackSeedGuard(1337);

    /// <summary>
    /// Pins <see cref="AmbientFallbackSeed"/> to <paramref name="seed"/> when no outer ambient seed is active, as
    /// <see cref="EnterDefaultAmbientFallbackSeedScope"/> does with the harness seed, and restores it on dispose.
    /// </summary>
    /// <param name="seed">The seed a model's own construction scope was armed with.</param>
    internal static IDisposable EnterAmbientFallbackSeedScope(int seed) => new AmbientFallbackSeedGuard(seed);

    private sealed class AmbientFallbackSeedGuard : IDisposable
    {
        private readonly int? _prevSeed;
        private readonly ScopeSnapshot _prevScope;
        private bool _disposed;

        internal AmbientFallbackSeedGuard(int fallbackSeed)
        {
            _prevSeed = _ambientFallbackSeed;
            _prevScope = CaptureScope();
            _ambientFallbackSeed = _prevSeed ?? fallbackSeed;
            if (!_prevSeed.HasValue)
            {
                ResumeSequence(null);
            }
        }

        public void Dispose()
        {
            if (_disposed) return;
            _disposed = true;
            _ambientFallbackSeed = _prevSeed;
            RestoreScope(_prevScope);
        }
    }

    /// <summary>
    /// Returns the next deterministic per-layer init seed, or <c>null</c> when no
    /// seeded construction scope is active (no architecture seed was set). A
    /// <c>null</c> return tells the layer to keep its existing initialization
    /// behaviour.
    /// </summary>
    internal static int? NextSeedOrNull()
    {
        // Cleared before the call: applying the seed resets this scope, and that reset must not re-enter it.
        if (_pendingModelSeed is { } pending)
        {
            _pendingModelSeed = null;
            if (!pending())
                _pendingModelSeed ??= pending;
        }
        // ARM LAZILY FROM THE AMBIENT SEED.
        //
        // ResetForModelConstruction runs inside the model's constructor, but a layer can be built
        // BEFORE that: an architecture carrying explicit Layers is constructed as an ARGUMENT to
        // the model constructor, and C# evaluates arguments first. Those layers called this, found
        // _rng still null, took no seed, and fell back to the process-shared
        // RandomHelper.ThreadSafeRandom -- whose position depends on every draw made before it on
        // the thread.
        //
        // Measured on the Dessurt fixture, whose architecture supplies FlattenLayer + DenseLayer
        // (12,292 parameters): archSeed=1234 yet 0 of 2 layers carried a RandomSeed, and the
        // initial parameter sum was 3.27575872 running alone against 0.739498765 with one sibling
        // fixture ahead of it -- which carried training loss from 4.80392122 to 0.0138604036 and
        // decided a pass/fail purely on ordering.
        //
        // AmbientFallbackSeed was already being set around construction for this exact purpose, but
        // only ResetForModelConstruction consumed it, so it never reached anything built ahead of
        // the constructor body. Arming here on first use closes that window without changing the
        // contract: with no ambient seed and no reset, this still returns null and initialization
        // stays exactly as it was.
        if (_rng is null && _ambientFallbackSeed.HasValue)
            _rng = RandomHelper.CreateSeededRandom(_ambientFallbackSeed.Value);

        if (_rng is null)
            return null;
        _seedsDrawn++;
        return _rng.Next();
    }

    /// <summary>
    /// A Random for a model component that initializes its own tensors instead of through a layer
    /// (necks, query embeddings, relative-position tables). It draws the next seed from the active
    /// scope, so it follows the model's configured seed exactly as layers do; with no scope and no
    /// ambient seed it is a secure, unseeded Random, matching an unseeded layer.
    /// </summary>
    internal static Random NextRandom()
    {
        int? seed = NextSeedOrNull();
        return seed.HasValue
            ? RandomHelper.CreateSeededRandom(seed.Value)
            : RandomHelper.CreateSecureRandom();
    }
}
