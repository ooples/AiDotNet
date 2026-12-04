using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// Non-generic lifecycle contract for layer-owned derived parameter caches so <see cref="LayerBase{T}"/> can
/// invalidate and release persistent device buffers uniformly during weight updates and disposal.
/// </summary>
internal interface IDerivedParameterCache
{
    void Invalidate();
    void Release();
}

/// <summary>
/// Process-wide and thread-local runtime switch controlling whether inference derived-parameter caches are active.
/// Configured end-to-end via <c>AiModelBuilder.ConfigureExecutionAcceleration</c> and <c>AiModelResult.Predict</c>.
/// </summary>
internal static class DerivedTensorCacheSettings
{
    private static int s_defaultEnabled = 1;

    [ThreadStatic]
    private static int t_threadOverride;

    [ThreadStatic]
    private static int t_inferenceCompileDepth;

    [ThreadStatic]
    private static int t_inferenceCompileCacheHits;

    internal static bool DefaultEnabled
    {
        get => Volatile.Read(ref s_defaultEnabled) != 0;
        set => Interlocked.Exchange(ref s_defaultEnabled, value ? 1 : 0);
    }

    internal static void SetThreadOverride(bool? enabled)
        => t_threadOverride = enabled.HasValue ? (enabled.Value ? 1 : -1) : 0;

    /// <summary>The calling thread's override (<c>null</c> when it follows <see cref="DefaultEnabled"/>).</summary>
    internal static bool? ThreadOverride => t_threadOverride == 0 ? null : t_threadOverride > 0;

    internal static bool IsEnabled
        => t_threadOverride != 0 ? t_threadOverride > 0 : DefaultEnabled;

    internal static bool InInferenceCompileScope => t_inferenceCompileDepth > 0;

    internal static void NoteInferenceCompileHit()
    {
        if (t_inferenceCompileDepth > 0)
            t_inferenceCompileCacheHits++;
    }

    internal static InferenceCompileScope EnterInferenceCompileScope() => new(active: true);

    internal struct InferenceCompileScope : IDisposable
    {
        private bool _active;
        private readonly int _hitsBefore;

        internal InferenceCompileScope(bool active)
        {
            _active = active;
            _hitsBefore = t_inferenceCompileCacheHits;
            if (active)
                t_inferenceCompileDepth++;
        }

        internal bool HadCacheHits => _active && t_inferenceCompileCacheHits != _hitsBefore;

        public void Dispose()
        {
            if (!_active) return;
            _active = false;
            if (t_inferenceCompileDepth > 0)
                t_inferenceCompileDepth--;
        }
    }
}

/// <summary>
/// Thread-safe inference cache holding one tensor derived from up to four source tensors (such as a stacked gate
/// weight, a weight-normalized convolution kernel, or a transposed projection matrix) and rebuilding it only when a
/// source reference, storage identity, tensor <see cref="TensorBase{T}.Version"/>, shared storage
/// <see cref="TensorBase{T}.GpuCacheVersion"/>, training generation, variant key, or execution <see cref="IEngine"/>
/// changes.
/// </summary>
/// <typeparam name="T">The numeric type of the tensors.</typeparam>
internal sealed class DerivedTensorCache<T> : IDerivedParameterCache
{
    private const int MaxSources = 4;

    /// <summary>The number of training steps or weight-surface mutations noted so far, process-wide.</summary>
    internal static long TrainingGeneration => DerivedTensorCacheGeneration.Current;

    /// <summary>Records that a training step or parameter mutation occurred so cached derivations verify or rebuild.</summary>
    internal static void NoteTrainingStep() => DerivedTensorCacheGeneration.Advance();

    /// <summary>
    /// Returns <c>true</c> when the current execution context is a non-differentiable, non-tracing pass
    /// eligible to serve cached derived parameter tensors, or a predictor-managed inference trace that tracks
    /// <see cref="DerivedTensorCacheGeneration"/>.
    /// </summary>
    internal static bool CanUse(IEngine engine, bool requireEvalMode = false, bool isTrainingMode = false)
        => (!requireEvalMode || !isTrainingMode)
           && DerivedTensorCacheSettings.IsEnabled
           && ((DerivedTensorCacheSettings.InInferenceCompileScope
                && AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>.IsSuppressed)
               || ((AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>.IsSuppressed
                    || (AiDotNet.Tensors.Engines.Autodiff.GradientTape<T>.Current is null
                        && !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsRecording<T>()
                        && !AiDotNet.Tensors.Engines.Autodiff.GradientRecording.IsTrainingTrace))
                   && !AiDotNet.Tensors.Engines.Compilation.GraphMode.IsActive
                   && !AiDotNet.NeuralNetworks.GraphCaptureCompatibility.IsActive
                   && ReferenceEquals(engine, engine.Unwrap())));

    private readonly object _gate = new();
    private readonly Tensor<T>?[] _sources = new Tensor<T>?[MaxSources];
    private readonly object?[] _storageIdentities = new object?[MaxSources];
    private readonly int[] _storageMutationVersions = new int[MaxSources];
    private readonly int[] _versions = new int[MaxSources];
    private readonly int[] _gpuCacheVersions = new int[MaxSources];
    private readonly DerivedTensorCacheGeneration.MutationCounterBox?[] _mutationBoxes = new DerivedTensorCacheGeneration.MutationCounterBox?[MaxSources];
    private readonly long[] _mutationEpochs = new long[MaxSources];
    private readonly bool _disposeReplacedValues;
    private readonly bool _registerPersistent;
    private readonly PersistentTensorRole _persistentRole;

    private long _generation;
    private long _unscopedGeneration;
    private long _variantKey;
    private int _sourceCount;
    private bool _released;
    private IEngine? _engine;
    private Tensor<T>? _value;
    private bool _registeredPersistent;

    internal DerivedTensorCache(
        bool disposeReplacedValues = false,
        bool registerPersistent = false,
        PersistentTensorRole persistentRole = PersistentTensorRole.Weights)
    {
        _disposeReplacedValues = disposeReplacedValues;
        _registerPersistent = registerPersistent;
        _persistentRole = persistentRole;
    }

    private bool OwnsCachedValue(Tensor<T>? value)
    {
        if (value is null) return false;
        for (int i = 0; i < _sourceCount; i++)
        {
            if (ReferenceEquals(value, _sources[i])) return false;
        }
        return true;
    }

    private static bool IsSource(Tensor<T> candidate, Tensor<T>[] sources, int count)
    {
        for (int i = 0; i < count; i++)
        {
            if (ReferenceEquals(candidate, sources[i])) return true;
        }
        return false;
    }

    private static bool IsSparseTensor(Tensor<T> tensor)
        => tensor.GetType().Name.StartsWith("SparseTensor", StringComparison.Ordinal);

    private static void Retire(Tensor<T> value, IEngine? engine, bool unregisterPersistent, bool disposeValue)
    {
        if (engine is not null)
        {
            if (unregisterPersistent && !IsSparseTensor(value))
            {
                engine.UnregisterPersistentTensor(value);
            }
            engine.InvalidatePersistentTensor(value);
        }

        if (disposeValue)
        {
            value.Dispose();
        }
    }

    /// <summary>
    /// Gets the cached derivation of the supplied source tensors, or computes and caches it under
    /// <see cref="TensorScope.Suspend"/> and <see cref="AiDotNet.Tensors.Engines.Autodiff.NoGradScope{T}"/>.
    /// </summary>
    internal Tensor<T> GetOrBuild(
        IEngine engine,
        Func<IEngine, Tensor<T>[], Tensor<T>> build,
        Tensor<T> source0,
        Tensor<T>? source1 = null,
        Tensor<T>? source2 = null,
        Tensor<T>? source3 = null,
        long variantKey = 0)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (build is null) throw new ArgumentNullException(nameof(build));
        if (source0 is null) throw new ArgumentNullException(nameof(source0));

        int count = DerivedTensorCacheSources.Count(source1, source2, source3);
        var executionEngine = engine.Unwrap();
        DerivedTensorCacheSettings.NoteInferenceCompileHit();
        lock (_gate)
        {
            if (_released)
                throw new ObjectDisposedException(GetType().Name,
                    "This derived-tensor cache slot was released with its owning layer and cannot build again.");
            long generation = TrainingGeneration;
            long unscoped = DerivedTensorCacheGeneration.UnscopedCurrent;
            if (_value is { } cached
                && _unscopedGeneration == unscoped
                && _variantKey == variantKey
                && ReferenceEquals(_engine, executionEngine)
                && SourcesMatch(count, source0, source1, source2, source3)
                && (_generation == generation || SourceEpochsMatch(count)))
            {
                _generation = generation;
                return cached;
            }

            var sources = new Tensor<T>[count];
            sources[0] = source0;
            if (count > 1 && source1 is not null) sources[1] = source1;
            if (count > 2 && source2 is not null) sources[2] = source2;
            if (count > 3 && source3 is not null) sources[3] = source3;

            Tensor<T> value;
            bool registeredNew = false;
            using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
            using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
            using (TensorScope.Suspend())
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                value = build(executionEngine, sources)
                    ?? throw new InvalidOperationException("DerivedTensorCache build callback returned null.");
                if (_registerPersistent && !IsSource(value, sources, count) && !IsSparseTensor(value))
                {
                    executionEngine.RegisterPersistentTensor(value, _persistentRole);
                    registeredNew = true;
                }
            }

            var replaced = _value;
            var replacedEngine = _engine;
            bool replacedRegistered = _registeredPersistent;
            bool ownsReplaced = !ReferenceEquals(replaced, value) && OwnsCachedValue(replaced);

            Array.Clear(_sources, 0, MaxSources);
            Array.Clear(_storageIdentities, 0, MaxSources);
            Array.Clear(_mutationBoxes, 0, MaxSources);
            for (int i = 0; i < count; i++)
            {
                _sources[i] = sources[i];
                object storageKey = sources[i].StorageIdentity ?? sources[i];
                _storageIdentities[i] = sources[i].StorageIdentity;
                _storageMutationVersions[i] = sources[i].StorageMutationVersion;
                _versions[i] = sources[i].Version;
                _gpuCacheVersions[i] = sources[i].GpuCacheVersion;
                var box = DerivedTensorCacheGeneration.GetBox(storageKey);
                _mutationBoxes[i] = box;
                _mutationEpochs[i] = box.Current;
            }

            _sourceCount = count;
            _engine = executionEngine;
            _generation = generation;
            _unscopedGeneration = unscoped;
            _variantKey = variantKey;
            _value = value;
            _registeredPersistent = registeredNew;

            if (ownsReplaced && replaced is not null)
            {
                Retire(replaced, replacedEngine, replacedRegistered, _disposeReplacedValues);
            }

            return value;
        }
    }

    /// <summary>Drops the cached value so the next <see cref="GetOrBuild"/> rebuilds it.</summary>
    public void Invalidate() => ClearCore(disposeOwned: _disposeReplacedValues);

    /// <summary>Releases persistent engine registrations and drops cached references during layer disposal.</summary>
    public void Release()
    {
        lock (_gate)
        {
            // Terminal: a forward that obtained this slot before its owner was disposed must not rebuild (and
            // re-register a persistent engine tensor for) a value nothing will ever release again.
            _released = true;
        }
        ClearCore(disposeOwned: _disposeReplacedValues);
    }

    private void ClearCore(bool disposeOwned)
    {
        lock (_gate)
        {
            var replaced = _value;
            var engine = _engine;
            bool wasRegistered = _registeredPersistent;
            bool ownsReplaced = OwnsCachedValue(replaced);

            _value = null;
            _engine = null;
            _registeredPersistent = false;
            _sourceCount = 0;
            Array.Clear(_sources, 0, MaxSources);
            Array.Clear(_storageIdentities, 0, MaxSources);
            Array.Clear(_mutationBoxes, 0, MaxSources);

            if (ownsReplaced && replaced is not null)
            {
                Retire(replaced, engine, wasRegistered, disposeOwned);
            }
        }
    }

    private bool SourcesMatch(int count, Tensor<T> source0, Tensor<T>? source1, Tensor<T>? source2, Tensor<T>? source3)
    {
        if (_sourceCount != count || !Matches(0, source0)) return false;
        if (count > 1 && !Matches(1, source1)) return false;
        if (count > 2 && !Matches(2, source2)) return false;
        return count < 4 || Matches(3, source3);
    }

    private bool SourceEpochsMatch(int count)
    {
        for (int i = 0; i < count; i++)
        {
            var box = _mutationBoxes[i];
            if (box is null || box.Current != _mutationEpochs[i])
                return false;
        }
        return true;
    }

    private bool Matches(int index, Tensor<T>? source)
        => source is not null
           && ReferenceEquals((object?)_sources[index], (object)source)
           && ReferenceEquals(_storageIdentities[index], source.StorageIdentity)
           && _storageMutationVersions[index] == source.StorageMutationVersion
           && _versions[index] == source.Version
           && _gpuCacheVersions[index] == source.GpuCacheVersion;
}

/// <summary>
/// Thread-safe inference cache holding one or two tensors derived together from up to four source tensors (such as
/// Compact WY reflector factors <c>(UHatCol, TUHat)</c> or a materialized orthogonal operator <c>(Q, null)</c>).
/// </summary>
/// <typeparam name="T">The numeric type of the tensors.</typeparam>
internal sealed class DerivedTensorPairCache<T> : IDerivedParameterCache
{
    private const int MaxSources = 4;

    private readonly object _gate = new();
    private readonly Tensor<T>?[] _sources = new Tensor<T>?[MaxSources];
    private readonly object?[] _storageIdentities = new object?[MaxSources];
    private readonly int[] _storageMutationVersions = new int[MaxSources];
    private readonly int[] _versions = new int[MaxSources];
    private readonly int[] _gpuCacheVersions = new int[MaxSources];
    private readonly DerivedTensorCacheGeneration.MutationCounterBox?[] _mutationBoxes = new DerivedTensorCacheGeneration.MutationCounterBox?[MaxSources];
    private readonly long[] _mutationEpochs = new long[MaxSources];
    private readonly bool _disposeReplacedValues;
    private readonly bool _registerPersistent;
    private readonly PersistentTensorRole _persistentRole;

    private long _generation;
    private long _unscopedGeneration;
    private long _variantKey;
    private int _sourceCount;
    private bool _released;
    private IEngine? _engine;
    private Tensor<T>? _first;
    private Tensor<T>? _second;
    private bool _hasValue;
    private bool _firstRegistered;
    private bool _secondRegistered;

    internal DerivedTensorPairCache(
        bool disposeReplacedValues = false,
        bool registerPersistent = true,
        PersistentTensorRole persistentRole = PersistentTensorRole.Weights)
    {
        _disposeReplacedValues = disposeReplacedValues;
        _registerPersistent = registerPersistent;
        _persistentRole = persistentRole;
    }

    private bool OwnsCachedValue(Tensor<T>? value)
    {
        if (value is null) return false;
        for (int i = 0; i < _sourceCount; i++)
        {
            if (ReferenceEquals(value, _sources[i])) return false;
        }
        return true;
    }

    private static bool IsSource(Tensor<T> candidate, Tensor<T>[] sources, int count)
    {
        for (int i = 0; i < count; i++)
        {
            if (ReferenceEquals(candidate, sources[i])) return true;
        }
        return false;
    }

    private static bool IsSparseTensor(Tensor<T> tensor)
        => tensor.GetType().Name.StartsWith("SparseTensor", StringComparison.Ordinal);

    private static void Retire(Tensor<T> value, IEngine? engine, bool unregisterPersistent, bool disposeValue)
    {
        if (engine is not null)
        {
            if (unregisterPersistent && !IsSparseTensor(value))
            {
                engine.UnregisterPersistentTensor(value);
            }
            engine.InvalidatePersistentTensor(value);
        }

        if (disposeValue)
        {
            value.Dispose();
        }
    }

    internal (Tensor<T> First, Tensor<T>? Second) GetOrBuild(
        IEngine engine,
        Func<IEngine, Tensor<T>[], (Tensor<T> First, Tensor<T>? Second)> build,
        Tensor<T> source0,
        Tensor<T>? source1 = null,
        Tensor<T>? source2 = null,
        Tensor<T>? source3 = null,
        long variantKey = 0)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (build is null) throw new ArgumentNullException(nameof(build));
        if (source0 is null) throw new ArgumentNullException(nameof(source0));

        int count = DerivedTensorCacheSources.Count(source1, source2, source3);
        var executionEngine = engine.Unwrap();
        DerivedTensorCacheSettings.NoteInferenceCompileHit();
        lock (_gate)
        {
            if (_released)
                throw new ObjectDisposedException(GetType().Name,
                    "This derived-tensor cache slot was released with its owning layer and cannot build again.");
            long generation = DerivedTensorCacheGeneration.Current;
            long unscoped = DerivedTensorCacheGeneration.UnscopedCurrent;
            if (_hasValue
                && _first is { } cachedFirst
                && _unscopedGeneration == unscoped
                && _variantKey == variantKey
                && ReferenceEquals(_engine, executionEngine)
                && SourcesMatch(count, source0, source1, source2, source3)
                && (_generation == generation || SourceEpochsMatch(count)))
            {
                _generation = generation;
                return (cachedFirst, _second);
            }

            var sources = new Tensor<T>[count];
            sources[0] = source0;
            if (count > 1 && source1 is not null) sources[1] = source1;
            if (count > 2 && source2 is not null) sources[2] = source2;
            if (count > 3 && source3 is not null) sources[3] = source3;

            (Tensor<T> First, Tensor<T>? Second) pair;
            bool regFirst = false;
            bool regSecond = false;
            using (AiDotNet.Tensors.Engines.Compilation.GraphMode.SuspendRecording())
            using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
            using (TensorScope.Suspend())
            using (new AiDotNet.Tensors.Engines.Autodiff.NoGradScope<T>())
            {
                pair = build(executionEngine, sources);
                if (pair.First is null)
                    throw new InvalidOperationException("DerivedTensorPairCache build callback returned a null First tensor.");
                if (_registerPersistent && !IsSource(pair.First, sources, count) && !IsSparseTensor(pair.First))
                {
                    executionEngine.RegisterPersistentTensor(pair.First, _persistentRole);
                    regFirst = true;
                }
                if (_registerPersistent && pair.Second is not null && !ReferenceEquals(pair.Second, pair.First)
                    && !IsSource(pair.Second, sources, count) && !IsSparseTensor(pair.Second))
                {
                    executionEngine.RegisterPersistentTensor(pair.Second, _persistentRole);
                    regSecond = true;
                }
            }

            var oldFirst = _first;
            var oldSecond = _second;
            var oldEngine = _engine;
            bool oldFirstReg = _firstRegistered;
            bool oldSecondReg = _secondRegistered;
            bool retireFirst = !ReferenceEquals(oldFirst, pair.First) && !ReferenceEquals(oldFirst, pair.Second) && OwnsCachedValue(oldFirst);
            bool retireSecond = !ReferenceEquals(oldSecond, pair.First) && !ReferenceEquals(oldSecond, pair.Second)
                && !ReferenceEquals(oldSecond, oldFirst) && OwnsCachedValue(oldSecond);

            Array.Clear(_sources, 0, MaxSources);
            Array.Clear(_storageIdentities, 0, MaxSources);
            Array.Clear(_mutationBoxes, 0, MaxSources);
            for (int i = 0; i < count; i++)
            {
                _sources[i] = sources[i];
                object storageKey = sources[i].StorageIdentity ?? sources[i];
                _storageIdentities[i] = sources[i].StorageIdentity;
                _storageMutationVersions[i] = sources[i].StorageMutationVersion;
                _versions[i] = sources[i].Version;
                _gpuCacheVersions[i] = sources[i].GpuCacheVersion;
                var box = DerivedTensorCacheGeneration.GetBox(storageKey);
                _mutationBoxes[i] = box;
                _mutationEpochs[i] = box.Current;
            }

            _sourceCount = count;
            _engine = executionEngine;
            _generation = generation;
            _unscopedGeneration = unscoped;
            _variantKey = variantKey;
            _first = pair.First;
            _second = pair.Second;
            _hasValue = true;
            _firstRegistered = regFirst;
            _secondRegistered = regSecond;

            if (retireFirst && oldFirst is not null)
            {
                Retire(oldFirst, oldEngine, oldFirstReg, _disposeReplacedValues);
            }
            if (retireSecond && oldSecond is not null)
            {
                Retire(oldSecond, oldEngine, oldSecondReg, _disposeReplacedValues);
            }

            return pair;
        }
    }

    public void Invalidate() => ClearCore(disposeOwned: _disposeReplacedValues);

    public void Release()
    {
        lock (_gate)
        {
            // Terminal: a forward that obtained this slot before its owner was disposed must not rebuild (and
            // re-register a persistent engine tensor for) a value nothing will ever release again.
            _released = true;
        }
        ClearCore(disposeOwned: _disposeReplacedValues);
    }

    private void ClearCore(bool disposeOwned)
    {
        lock (_gate)
        {
            var oldFirst = _first;
            var oldSecond = _second;
            var oldEngine = _engine;
            bool oldFirstReg = _firstRegistered;
            bool oldSecondReg = _secondRegistered;
            bool retireFirst = OwnsCachedValue(oldFirst);
            bool retireSecond = !ReferenceEquals(oldSecond, oldFirst) && OwnsCachedValue(oldSecond);

            _first = null;
            _second = null;
            _hasValue = false;
            _engine = null;
            _firstRegistered = false;
            _secondRegistered = false;
            _sourceCount = 0;
            Array.Clear(_sources, 0, MaxSources);
            Array.Clear(_storageIdentities, 0, MaxSources);
            Array.Clear(_mutationBoxes, 0, MaxSources);

            if (retireFirst && oldFirst is not null)
            {
                Retire(oldFirst, oldEngine, oldFirstReg, disposeOwned);
            }
            if (retireSecond && oldSecond is not null)
            {
                Retire(oldSecond, oldEngine, oldSecondReg, disposeOwned);
            }
        }
    }

    private bool SourcesMatch(int count, Tensor<T> source0, Tensor<T>? source1, Tensor<T>? source2, Tensor<T>? source3)
    {
        if (_sourceCount != count || !Matches(0, source0)) return false;
        if (count > 1 && !Matches(1, source1)) return false;
        if (count > 2 && !Matches(2, source2)) return false;
        return count < 4 || Matches(3, source3);
    }

    private bool SourceEpochsMatch(int count)
    {
        for (int i = 0; i < count; i++)
        {
            var box = _mutationBoxes[i];
            if (box is null || box.Current != _mutationEpochs[i])
                return false;
        }
        return true;
    }

    private bool Matches(int index, Tensor<T>? source)
        => source is not null
           && ReferenceEquals((object?)_sources[index], (object)source)
           && ReferenceEquals(_storageIdentities[index], source.StorageIdentity)
           && _storageMutationVersions[index] == source.StorageMutationVersion
           && _versions[index] == source.Version
           && _gpuCacheVersions[index] == source.GpuCacheVersion;
}

/// <summary>
/// The process-wide training generation every <see cref="DerivedTensorCache{T}"/> checks, advanced by every training step
/// (eager, taped, traced, or a compiled replay that updates weights on the device without advancing their versions)
/// and parameter-surface mutation.
/// </summary>
internal static class DerivedTensorCacheSources
{
    /// <summary>
    /// Counts the optional dependencies after the required first source. They must be contiguous: a supplied source
    /// after an omitted one would otherwise be neither passed to the builder nor tracked for invalidation.
    /// </summary>
    internal static int Count<T>(Tensor<T>? source1, Tensor<T>? source2, Tensor<T>? source3)
    {
        if (source1 is null)
        {
            if (source2 is not null || source3 is not null)
                throw new ArgumentException(
                    "Derived-tensor cache sources must be contiguous: source1 is null but a later source was supplied.",
                    source2 is not null ? nameof(source2) : nameof(source3));
            return 1;
        }

        if (source2 is null)
        {
            if (source3 is not null)
                throw new ArgumentException(
                    "Derived-tensor cache sources must be contiguous: source2 is null but source3 was supplied.",
                    nameof(source3));
            return 2;
        }

        return source3 is null ? 3 : 4;
    }
}

internal static class DerivedTensorCacheGeneration
{
    internal sealed class MutationCounterBox
    {
        private long _epoch;

        internal long Current => Interlocked.Read(ref _epoch);

        internal void Advance() => Interlocked.Increment(ref _epoch);
    }

    private static readonly ConditionalWeakTable<object, MutationCounterBox> s_boxes = new();
    private static long s_generation;
    private static long s_unscopedGeneration;

    internal static long Current => Interlocked.Read(ref s_generation);

    internal static long UnscopedCurrent => Interlocked.Read(ref s_unscopedGeneration);

    internal static MutationCounterBox GetBox(object key) => s_boxes.GetOrCreateValue(key);

    internal static void Advance()
    {
        Interlocked.Increment(ref s_unscopedGeneration);
        Interlocked.Increment(ref s_generation);
    }

    internal static void NoteMutated<T>(Tensor<T>? tensor)
    {
        if (tensor is not null)
        {
            GetBox(tensor.StorageIdentity ?? tensor).Advance();
        }
        Interlocked.Increment(ref s_generation);
    }

    internal static void NoteMutatedMany<T>(IReadOnlyList<Tensor<T>>? tensors)
    {
        if (tensors is not null)
        {
            for (int i = 0; i < tensors.Count; i++)
            {
                var t = tensors[i];
                if (t is not null)
                {
                    GetBox(t.StorageIdentity ?? t).Advance();
                }
            }
        }
        Interlocked.Increment(ref s_generation);
    }

    internal static void NoteLayersMutated<T>(
        IReadOnlyList<ITrainableLayer<T>>? layers,
        IReadOnlyList<Tensor<T>>? extraTensors = null)
    {
        if (layers is not null)
        {
            for (int i = 0; i < layers.Count; i++)
            {
                NoteLayerTreeMutated(layers[i]);
            }
        }

        if (extraTensors is not null)
        {
            for (int i = 0; i < extraTensors.Count; i++)
            {
                var t = extraTensors[i];
                if (t is not null)
                {
                    GetBox(t.StorageIdentity ?? t).Advance();
                }
            }
        }

        Interlocked.Increment(ref s_generation);
    }

    internal static void NoteModelMutated<T>(AiDotNet.NeuralNetworks.NeuralNetworkBase<T>? model)
    {
        // Non-materializing: enumerating parameter chunks would resolve lazy shapes and allocate every weight before
        // training has configured streaming storage.
        model?.VisitExistingParameterTensors(static t => GetBox(t.StorageIdentity ?? t).Advance());

        Interlocked.Increment(ref s_generation);
    }

    private static void NoteLayerTreeMutated<T>(ILayer<T>? layer)
    {
        if (layer is null) return;
        if (layer is Interfaces.ITrainableLayer<T> trainableLayer)
        {
            var trainable = trainableLayer.GetTrainableParameters();
            for (int i = 0; i < trainable.Count; i++)
            {
                var t = trainable[i];
                if (t is not null)
                {
                    GetBox(t.StorageIdentity ?? t).Advance();
                }
            }
        }

        var subs = layer.GetSubLayers();
        var parent = layer as LayerBase<T>;
        for (int i = 0; i < subs.Count; i++)
        {
            // A frozen child is never updated by the optimizer, so its derived caches stay valid.
            if (parent is not null && parent.IsSubLayerParameterFrozen(subs[i])) continue;
            NoteLayerTreeMutated(subs[i]);
        }
    }
}
