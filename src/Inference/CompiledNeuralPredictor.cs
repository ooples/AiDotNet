using System.Collections.Concurrent;
using AiDotNet.Configuration;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Engines.Export;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Inference;

/// <summary>
/// The expensive forward of a fixed sampling loop has mutable inputs at each step. Compiling that
/// forward keeps those inputs live and avoids allocating one graph for every step of every path.
/// </summary>
internal interface ICompiledPredictionLoop<T>
{
    bool CompilePerStep { get; }
    Tensor<T> PredictWithCompiledSteps(Tensor<T> input, bool throwOnFailure);
}

/// <summary>
/// Compiled inference for a neural network, used by the model facade for every prediction when JIT compilation is
/// on (the default).
/// </summary>
/// <remarks>
/// <para>Three tiers, best first:</para>
/// <list type="number">
/// <item>A portable <see cref="TensorProgram"/> of the network's forward, traced once with the network's own
/// parameter tensors bound, and run through a <see cref="ProgramPackage"/>: a compiled plan per device and input
/// shape, replayed with no re-trace. Tracing verifies the program against the forward on the example and on a
/// value-reversed copy of it, so a network that reads its input on the host (token ids used as indices) is detected
/// up front and never served from a stale plan. The package is what a saved model embeds, so a loaded model predicts
/// from a compiled plan on its first call, and recompiles itself from the program on new hardware.</item>
/// <item>The graph-capture plan cache, for a network the program tracer cannot record (an op with no portable form),
/// with its value-stability guard: until a differing input shows the plan responds to its input, answers come from
/// the eager forward.</item>
/// <item>The eager forward.</item>
/// </list>
/// <para>A model that chooses its next step from computed values (<see cref="NeuralNetworkBase{T}.ChoosesNextStepWhilePredicting"/>)
/// always takes the eager forward. For every other model, the first input that differs from the traced one and its
/// reversed copy is also run eagerly, once per program or captured shape, and a plan that disagrees is dropped.</para>
/// </remarks>
internal sealed class CompiledNeuralPredictor<T> : IDisposable
{
    private readonly NeuralNetworkBase<T> _model;
    private readonly JitCompilationConfig _config;
    private readonly object _programGate = new();
    private ProgramPackage? _package;
    private bool _programDisabled;
    private Tensor<T>? _example;

    // The input the program was traced on, until an input the trace did not check has confirmed the program. A program
    // loaded with a model has no traced input, so its first input confirms it.
    private bool _programConfirmed;
    private T[]? _programTracedValues;
    // Set when a program disagreed with the eager forward: no plan of this model is trusted again.
    private volatile bool _planDisagreed;
    private int _uncompiledReported;

    private readonly CompiledModelCache<T> _cache = new();

    // The model's own invalidation keys, as last seen by the compiled tiers: NeuralNetworkBase.LayerStructureVersion
    // (layers added, removed or rebuilt, as Deserialize does) and LayerBase.ParameterSurfaceEpoch (a parameter tensor
    // registered, replaced or adopted anywhere). The program binds the model's parameter TENSORS, so an in-place weight
    // update reaches it for free, but a replaced tensor does not: when either key moves, the program is rebound to the
    // model's current tensors (or re-traced when they no longer match it) and the graph-capture plans are dropped.
    private int _seenStructureVersion = int.MinValue;
    private int _seenParameterEpoch = int.MinValue;
    private Tensor<T>[] _boundParameters = Array.Empty<Tensor<T>>();
    private readonly object _graphGate = new();
    private int _graphStructureVersion = int.MinValue;
    private int _graphParameterEpoch = int.MinValue;
    private Tensor<T>[] _graphParameters = Array.Empty<Tensor<T>>();
    private readonly ConcurrentDictionary<TensorShape, GraphShapeSlot> _graphSlotsByShape = new();

    private sealed class GraphShapeSlot
    {
        internal readonly object Gate = new();
        internal readonly JitValueStability<T> Stability = new();
        internal Tensor<T>? StagedInput;
        internal T[]? TracedValues;
        internal volatile bool Confirmed;

        // The weight swaps the traced forward performed (see PredictionWeightSwaps), repeated around each replay.
        internal Action[]? WeightSwaps;

        // For a plan the reversed input could not check (the model refuses it): the positions at which one input that was
        // compared with the network differed from the traced one. Positions compared in different inputs are not joined:
        // the plan may hold a value that depends on several of them together.
        internal bool[]? CheckedPositions;
        internal T[]? CheckedValues;
        internal bool ProbeRefused;

        /// <summary>Whether every coordinate of <paramref name="input"/> matches either the traced value or a previously verified value.</summary>
        internal bool Covers(Tensor<T> input)
        {
            if (CheckedPositions is not { } seen || CheckedValues is not { } checkedVals || TracedValues is not { } traced || input.Length != traced.Length) return false;
            var current = input.Contiguous().AsSpan();
            var cmp = EqualityComparer<T>.Default;
            for (int i = 0; i < traced.Length; i++)
            {
                if (cmp.Equals(traced[i], current[i])) continue;
                if (seen[i] && cmp.Equals(checkedVals[i], current[i])) continue;
                return false;
            }
            return true;
        }

        /// <summary>Records that the plan agreed with the network on <paramref name="input"/>.</summary>
        /// <returns>Whether this input differs from the traced one at every position.</returns>
        internal bool MarkChecked(Tensor<T> input)
        {
            if (TracedValues is not { } traced || input.Length != traced.Length) return false;
            var differs = new bool[traced.Length];
            var current = input.Contiguous().AsSpan();
            int count = 0;
            for (int i = 0; i < traced.Length; i++)
            {
                differs[i] = !EqualityComparer<T>.Default.Equals(traced[i], current[i]);
                if (differs[i]) count++;
            }

            if (CheckedPositions is null || count > CheckedPositions.Count(position => position))
            {
                CheckedPositions = differs;
                CheckedValues = current.ToArray();
            }
            return count == traced.Length;
        }
    }

    private sealed class ParameterMutationStamp
    {
        private readonly long _unscopedGeneration;
        private readonly Tensor<T>[] _tensors;
        private readonly object?[] _storages;
        private readonly int[] _versions;
        private readonly int[] _storageVersions;
        private readonly int[] _gpuVersions;
        private readonly AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.MutationCounterBox[] _boxes;
        private readonly long[] _boxEpochs;

        internal ParameterMutationStamp(NeuralNetworkBase<T> model)
        {
            _unscopedGeneration = AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.UnscopedCurrent;
            _tensors = model.GetParameterStateChunks().Select(c => c.Tensor).ToArray();
            _storages = new object?[_tensors.Length];
            _versions = new int[_tensors.Length];
            _storageVersions = new int[_tensors.Length];
            _gpuVersions = new int[_tensors.Length];
            _boxes = new AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.MutationCounterBox[_tensors.Length];
            _boxEpochs = new long[_tensors.Length];
            for (int i = 0; i < _tensors.Length; i++)
            {
                var t = _tensors[i];
                _storages[i] = t.StorageIdentity;
                _versions[i] = t.Version;
                _storageVersions[i] = t.StorageMutationVersion;
                _gpuVersions[i] = t.GpuCacheVersion;
                var box = AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.GetBox(t.StorageIdentity ?? t);
                _boxes[i] = box;
                _boxEpochs[i] = box.Current;
            }
        }

        internal bool IsCurrent()
        {
            if (AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheGeneration.UnscopedCurrent != _unscopedGeneration)
                return false;
            for (int i = 0; i < _tensors.Length; i++)
            {
                var t = _tensors[i];
                if (t.Version != _versions[i]
                    || t.StorageMutationVersion != _storageVersions[i]
                    || t.GpuCacheVersion != _gpuVersions[i]
                    || !ReferenceEquals(t.StorageIdentity, _storages[i])
                    || _boxes[i].Current != _boxEpochs[i])
                {
                    return false;
                }
            }
            return true;
        }
    }

    /// <summary>How far a replayed graph-capture plan may sit from the eager forward before it is not value-stable.</summary>
    internal const double ValueStabilityTolerance = 1e-3;

    internal CompiledNeuralPredictor(NeuralNetworkBase<T> model, JitCompilationConfig config, ProgramPackage? package = null)
    {
        _model = model ?? throw new ArgumentNullException(nameof(model));
        _config = config ?? throw new ArgumentNullException(nameof(config));
        if (package is not null && TryBind(package))
        {
            _package = package;
            _programBinding = _model.CompiledBindingVersion;
        }
    }

    /// <summary>
    /// Releases the compiled plans: their captured device graphs, scratch and pinned inputs belong to the engine that
    /// compiled them and would otherwise stay allocated until a garbage collection finalized them. A prediction still
    /// running keeps its plan until it returns. The network is not touched.
    /// </summary>
    public void Dispose()
    {
        lock (_programGate)
        {
            DropPackage();
            _example = null;
            _programDisabled = true;
        }
        lock (_graphGate) _graphSlotsByShape.Clear();
        _cache.Dispose();
    }

    // Under _programGate.
    private void DropPackage()
    {
        var package = _package;
        _package = null;
        _programConfirmed = false;
        _programTracedValues = null;
        package?.ClearTargets();
    }

    /// <summary>The network this predictor serves.</summary>
    internal NeuralNetworkBase<T> Model => _model;

    /// <summary>True when a saved package's compiled plans gained a target for this machine (re-save to keep it).</summary>
    internal bool HasNewCompiledTargets => _package?.IsDirty == true;

    private static readonly Func<ProgramPackage, IEngine, Tensor<T>[], Action<Tensor<T>>, bool>? s_tryExecuteBorrowed = BindBorrowedExecutor();

    private static Func<ProgramPackage, IEngine, Tensor<T>[], Action<Tensor<T>>, bool>? BindBorrowedExecutor()
    {
        try
        {
            var flags = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.Public | System.Reflection.BindingFlags.NonPublic;
            var methods = typeof(ProgramPackage).GetMethods(flags);
            for (int i = 0; i < methods.Length; i++)
            {
                var candidate = methods[i];
                if (!string.Equals(candidate.Name, "TryExecuteCompiledBorrowed", StringComparison.Ordinal)
                    || !candidate.IsGenericMethodDefinition
                    || candidate.GetGenericArguments().Length != 1
                    || candidate.GetParameters().Length != 3)
                {
                    continue;
                }

                var closed = candidate.MakeGenericMethod(typeof(T));
                if (Delegate.CreateDelegate(
                        typeof(Func<ProgramPackage, IEngine, Tensor<T>[], Action<Tensor<T>>, bool>),
                        closed,
                        throwOnBindFailure: false) is Func<ProgramPackage, IEngine, Tensor<T>[], Action<Tensor<T>>, bool> bound)
                {
                    return bound;
                }
            }

            return null;
        }
        catch (Exception ex) when (ex is ArgumentException
            || ex is NotSupportedException
            || ex is MemberAccessException
            || ex is System.Reflection.TargetInvocationException)
        {
            return null;
        }
    }

    /// <summary>How many answers came from a compiled program or plan; one that was refused for its answer does not count.</summary>
    internal int CompiledPredictionCount => System.Threading.Volatile.Read(ref _compiledPredictions);

    private int _compiledPredictions;

    private Tensor<T>[] Compiled(Tensor<T> answer)
    {
        System.Threading.Interlocked.Increment(ref _compiledPredictions);
        return new[] { answer };
    }

    /// <summary>Predicts through the best available tier.</summary>
    internal Tensor<T>[] Predict(Tensor<T>[] inputs)
    {
        if (inputs is null || inputs.Length == 0)
            throw new ArgumentException("A compiled prediction requires at least one input tensor.", nameof(inputs));
        var input = inputs[0];
        // Request-pool workers don't inherit the thread-static codec options set on the builder thread.
        _config.ApplyToTensorCodec();

        if (_model is ICompiledPredictionLoop<T> { CompilePerStep: true } loop)
        {
            using var noGrad = new NoGradScope<T>();
            return [loop.PredictWithCompiledSteps(input, _config.ThrowOnFailure)];
        }

        // A network that predicts uncompiled goes through its own Predict, which runs large inputs in batches itself.
        if (PredictsUncompiled()) return new[] { EagerPredict(_model, input) };
        // Many rows run in batches, as in the model's own Predict: a plan holds every layer's output for its input shape.
        if (inputs.Length == 1 && _model.PredictionBatchRows(input) is int rows)
            return [NeuralNetworkBase<T>.PredictBatches(input, rows, batch => PredictInOnePass([batch])[0])];
        return PredictInOnePass(inputs);
    }

    // Asked for every batch: a batch can show that the plan traced on an earlier one answers wrongly.
    private Tensor<T>[] PredictInOnePass(Tensor<T>[] inputs)
    {
        if (PredictsUncompiled()) return [EagerPredict(_model, inputs[0])];
        if (inputs.Length == 1)
        {
            ValidateInputContractIfConstrained(inputs[0]);
            if (TryProgram(inputs[0], out var programOutput)) return programOutput;
        }
        return GraphCapturePredict(inputs[0]);
    }

    private void ValidateInputContractIfConstrained(Tensor<T> input)
    {
        var shape = input.Shape.ToArray();
        if (_model.GetInputDomain(shape).Kind == AiDotNet.NeuralNetworks.Layers.LayerInputDomainKind.Continuous)
            return;

        _model.BindInputContract(shape).Validate(input);
    }

    /// <summary>
    /// Executes the forward pass and invokes <paramref name="consumer"/> on the output tensor while holding the
    /// active compiled plan slot exclusively, avoiding a full-output device clone when the caller immediately
    /// reduces the output (e.g., sparse Top-K teacher logit extraction).
    /// </summary>
    internal void PredictWithScopedOutput(Tensor<T> input, Action<Tensor<T>> consumer)
    {
        if (input is null) throw new ArgumentNullException(nameof(input));
        if (consumer is null) throw new ArgumentNullException(nameof(consumer));
        _config.ApplyToTensorCodec();

        if (_model is not ICompiledPredictionLoop<T> { CompilePerStep: true } && !PredictsUncompiled())
        {
            ValidateInputContractIfConstrained(input);
            if (s_tryExecuteBorrowed is not null && TryProgramBorrowed(input, consumer))
                return;

            if (TryGraphCaptureBorrowed(input, consumer))
                return;
        }

        var owned = Predict(new[] { input });
        if (owned.Length == 0)
            return;
        try
        {
            consumer(owned[0]);
        }
        finally
        {
            if (!ReferenceEquals(owned[0], input))
                owned[0].Dispose();
        }
    }

    /// <summary>
    /// The package to embed in a saved model: traced from an input seen so far (or <paramref name="example"/>) and
    /// compiled for this device, so the loaded model starts warm. Null when the network cannot be traced.
    /// </summary>
    internal ProgramPackage? Export(Tensor<T>? example)
    {
        // A single-input whole-model program cannot represent the loop's multi-input step.
        // Save the weights normally and compile the denoiser on the loaded model's device.
        if (_model is ICompiledPredictionLoop<T> { CompilePerStep: true } || PredictsUncompiled()) return null;
        lock (_programGate)
        {
            var sample = _example ?? example;
            DropProgramIfBindingsMoved();
            if (_programDerivedStamp is not null)
            {
                DropPackage();
                _programDerivedStamp = null;
            }
            if (_package is { } bound && !EnsureBoundToCurrentParameters(bound)) DropPackage();
            if (_package is null && sample is not null) TryTrace(sample, allowDerivedCaches: false);
            if (_package is null || sample is null) return _package;
            try
            {
                _package.Precompile(AiDotNetEngine.Current, new[] { new[] { sample } });
            }
            catch (Exception ex) when (ex is InvalidOperationException or NotSupportedException or ArgumentException)
            {
                System.Diagnostics.Trace.TraceWarning($"Compiled plan not embedded for {_model.GetType().Name}: {ex.Message}");
            }
            return _package;
        }
    }

    private bool TryProgram(Tensor<T> input, out Tensor<T>[] output)
    {
        output = Array.Empty<Tensor<T>>();
        lock (_programGate)
        {
            if (_programDisabled) return false;
            if (_example is null)
            {
                using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
                {
                    _example = input.Clone();
                }
            }
            DropProgramIfBindingsMoved();
            bool useDerivedCaches = AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheSettings.IsEnabled;
            if (_package is not null
                && _programDerivedStamp is { } derivedStamp
                && (!useDerivedCaches || !derivedStamp.IsCurrent()))
            {
                DropPackage();
                _programDerivedStamp = null;
            }
            if (_package is { } bound && !EnsureBoundToCurrentParameters(bound))
            {
                DropPackage();
                _programDerivedStamp = null;
            }
            if (_package is null && !TryTrace(input, allowDerivedCaches: useDerivedCaches)) return false;
            if (_package is not { } package) return false;
            if (package.Program.InputDimensions[0].Count != input.Rank) return false;
            try
            {
                using var noGrad = new NoGradScope<T>();
                if (!package.TryExecuteCompiled(AiDotNetEngine.Current, new[] { input }, out output)) return false;
                if (_programConfirmed || (_programTracedValues is { } traced && IsTracedOrReversed(input, traced)))
                {
                    System.Threading.Interlocked.Increment(ref _compiledPredictions);
                    return true;
                }

                var reference = CaptureCompatiblePredict(_model, input);
                if (Agrees(output[0], reference))
                {
                    _programConfirmed = true;
                    _programTracedValues = null;
                    System.Threading.Interlocked.Increment(ref _compiledPredictions);
                    return true;
                }

                DropPackage();
                _programDerivedStamp = null;
                _programDisabled = true;
                _planDisagreed = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"Program tier disabled for {_model.GetType().FullName}: the compiled program answers differently from the " +
                    "network on a new input, so it holds values of the input it was traced on. Predictions run uncompiled.");
                output = new[] { reference };
                return true;
            }
            catch (ArgumentException ex) when (ex is not AiDotNet.NeuralNetworks.InputContractViolationException)
            {
                // An input shape the program fixed (a non-batch axis): this shape takes the next tier.
                return false;
            }
            catch (Exception ex) when (!_config.ThrowOnFailure
                                       && ex is InvalidOperationException or NotSupportedException or ProgramFormatException)
            {
                // A compiled or replayed program that fails is never allowed to fail the prediction: stop using the
                // program tier for this model and answer from the next one.
                _programDisabled = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"Program tier disabled for {_model.GetType().FullName}: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
        }
    }

    private bool TryProgramBorrowed(Tensor<T> input, Action<Tensor<T>> consumer)
    {
        var borrowedFn = s_tryExecuteBorrowed;
        if (borrowedFn is null) return false;
        lock (_programGate)
        {
            if (_programDisabled) return false;
            if (_example is null)
            {
                using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
                {
                    _example = input.Clone();
                }
            }
            DropProgramIfBindingsMoved();
            bool useDerivedCaches = AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheSettings.IsEnabled;
            if (_package is not null
                && _programDerivedStamp is { } derivedStamp
                && (!useDerivedCaches || !derivedStamp.IsCurrent()))
            {
                DropPackage();
                _programDerivedStamp = null;
            }
            if (_package is { } bound && !EnsureBoundToCurrentParameters(bound))
            {
                DropPackage();
                _programDerivedStamp = null;
            }
            if (_package is null && !TryTrace(input, allowDerivedCaches: useDerivedCaches)) return false;
            if (_package is not { } package) return false;
            if (package.Program.InputDimensions[0].Count != input.Rank) return false;
            // The owned path compares the program with the eager forward first.
            if (!_programConfirmed) return false;
            bool consumerEntered = false;
            try
            {
                using var noGrad = new NoGradScope<T>();
                bool answered = borrowedFn(package, AiDotNetEngine.Current, new[] { input }, t =>
                {
                    consumerEntered = true;
                    consumer(t);
                });
                if (answered) System.Threading.Interlocked.Increment(ref _compiledPredictions);
                return answered;
            }
            catch (ArgumentException) when (!consumerEntered)
            {
                return false;
            }
            catch (Exception ex) when (!consumerEntered
                                       && !_config.ThrowOnFailure
                                       && ex is InvalidOperationException or NotSupportedException or ProgramFormatException)
            {
                _programDisabled = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"Program tier disabled for {_model.GetType().FullName}: {ex.GetType().Name}: {ex.Message}");
                return false;
            }
        }
    }

    // NeuralNetworkBase.CompiledBindingVersion as last seen by each tier: a layer's graph (adjacency or edge list) is
    // not a parameter, so the program and the graph-capture plans hold it as traced. When it moves (a new graph was
    // set, or the matrix was written in place) the program is traced again and the plans are dropped.
    private long _programBinding = long.MinValue;
    private long _graphBinding = long.MinValue;
    private ParameterMutationStamp? _programDerivedStamp;
    private ParameterMutationStamp? _graphDerivedStamp;

    private void DropProgramIfBindingsMoved()
    {
        long binding = _model.CompiledBindingVersion;
        if (binding == _programBinding) return;
        if (_programBinding != long.MinValue)
        {
            DropPackage();
            _programDerivedStamp = null;
        }
        _programBinding = binding;
    }

    /// <summary>
    /// Traces the network's forward. To find the axes that may vary, the tracer also runs it on inputs of other sizes; a
    /// layer that sizes itself on its input can answer such a run by drawing new weights. Then the network gets its own
    /// weights back and the result is null: the next trace runs at <paramref name="example"/>'s size alone.
    /// </summary>
    private TensorProgram? TraceKeepingWeights(Tensor<T> example, AiDotNet.Tensors.Engines.Export.TraceOptions options)
    {
        if (_replacesWeightsForOtherSizes) options.InferDynamicDimensions = false;
        int[] size = example.Shape.ToArray();
        (string Id, Tensor<T> Tensor)[]? own = null;
        IReadOnlyList<Tensor<T>> buffers = Array.Empty<Tensor<T>>();
        bool replaced = false;
        TensorProgram? program = null;
        try
        {
            var tracedInput = example.Clone();
            program = TensorProgram.Trace(x =>
            {
                bool otherSize = !x.Shape.ToArray().SequenceEqual(size);
                if (otherSize && replaced) throw new InvalidOperationException("the network replaces its weights for another input size.");
                // TensorProgram also verifies reversed values at the original shape.
                // Only the actual example belongs in the caller's layer observations.
                using var isolated = ReferenceEquals(x, tracedInput)
                    ? null : NeuralNetworks.Graph.LayerForwardObserver<T>.SuspendForSizeProbe();
                try
                {
                    return CaptureCompatiblePredict(_model, x);
                }
                finally
                {
                    // The first run, at the example's size, may be the one that creates the weights.
                    if (!otherSize && own is null)
                    {
                        own = CurrentWeights();
                        buffers = _model.CollectRegisteredBuffers();
                    }
                    else if (otherSize && own is not null) replaced |= !SameTensors(own, CurrentWeights());
                }
            }, tracedInput, options);
        }
        catch (Exception ex) when (replaced)
        {
            // Restored below, and traced again.
            System.Diagnostics.Trace.TraceWarning(
                $"Compiling {_model.GetType().Name} again at the size of its input: the trace at other sizes ended with {ex.GetType().Name}: {ex.Message}");
        }

        if (!replaced || own is null)
            return program ?? throw new InvalidOperationException("the network could not be traced.");

        _replacesWeightsForOtherSizes = true;
        RestoreWeights(own, buffers, example);
        return null;
    }

    private bool _replacesWeightsForOtherSizes;

    private (string Id, Tensor<T> Tensor)[] CurrentWeights()
        => _model.GetParameterStateChunks().Select(chunk => (chunk.StableId, chunk.Tensor)).ToArray();

    private static bool SameTensors((string Id, Tensor<T> Tensor)[] left, (string Id, Tensor<T> Tensor)[] right)
    {
        bool same = left.Length == right.Length;
        for (int i = 0; same && i < left.Length; i++) same = ReferenceEquals(left[i].Tensor, right[i].Tensor);
        return same;
    }

    private void RestoreWeights((string Id, Tensor<T> Tensor)[] own, IReadOnlyList<Tensor<T>> buffers, Tensor<T> example)
    {
        // An input of the example's size makes the network build its layers for that size again.
        CaptureCompatiblePredict(_model, example);
        var current = CurrentWeights().ToDictionary(weight => weight.Id, weight => weight.Tensor, StringComparer.Ordinal);
        foreach (var (id, tensor) in own)
        {
            if (!current.TryGetValue(id, out var target) || !target.Shape.ToArray().SequenceEqual(tensor.Shape.ToArray()))
            {
                throw new WeightsLostException(
                    $"{_model.GetType().Name} replaced its weights while it was compiled and they cannot be put back. " +
                    "Load the model again and switch compilation off for it (JitCompilationConfig.Disabled).");
            }
            if (!ReferenceEquals(target, tensor)) AiDotNetEngine.Current.TensorCopy(tensor.Contiguous(), target);
        }
        var currentBuffers = _model.CollectRegisteredBuffers();
        for (int i = 0; i < Math.Min(buffers.Count, currentBuffers.Count); i++)
        {
            if (!ReferenceEquals(currentBuffers[i], buffers[i]) && currentBuffers[i].Shape.ToArray().SequenceEqual(buffers[i].Shape.ToArray()))
                AiDotNetEngine.Current.TensorCopy(buffers[i].Contiguous(), currentBuffers[i]);
        }
        _model.WeightsWrittenInPlace();
    }

    // Not one of the exceptions a failed trace is allowed to end with: predicting on would answer from random weights.
    private sealed class WeightsLostException(string message) : Exception(message);

    private bool TryTrace(Tensor<T> example, bool allowDerivedCaches = false)
    {
        try
        {
            using var derivedScope = allowDerivedCaches
                ? AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheSettings.EnterInferenceCompileScope()
                : default;
            // The parameters are named before the forward runs, but a lazily sized model materializes its weights IN
            // that first forward: the trace then saw tensors it was never told were parameters and baked them in as
            // constants, so training never reached the program. Such a forward moves the parameter-surface keys, so
            // the trace is repeated once over the materialized tensors.
            TensorProgram program;
            int attempt = 0;
            while (true)
            {
                int structure = _model.LayerStructureVersion;
                int epoch = AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
                var chunks = _model.GetParameterStateChunks().ToList();
                var names = new Dictionary<object, string>(ReferenceComparer.Instance);
                foreach (var chunk in chunks) names[chunk.Tensor] = chunk.StableId;
                if (TraceKeepingWeights(example, new AiDotNet.Tensors.Engines.Export.TraceOptions { Parameters = chunks.Select(c => (object)c.Tensor), Names = names }) is not { } made)
                    continue;
                program = made;
                bool stable = structure == _model.LayerStructureVersion
                              && epoch == AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
                if (stable || ++attempt >= 2) break;
            }
            if (program.Nodes.Count == 0)
            {
                // A forward that recorded zero tensor operations (such as an identity or host-only override) has no
                // compilable program; defer to the graph-capture tier so per-shape capture limitations and
                // ThrowOnFailure are enforced consistently.
                _programDisabled = true;
                return false;
            }
            var package = new ProgramPackage(program);
            if (ResolveParameters(package) is not { } traced)
            {
                // Every traced parameter is named by stable id, so this only fails if the trace and the model disagree.
                throw new InvalidOperationException("the traced program names parameters the model does not have.");
            }
            _package = package;
            _programConfirmed = false;
            _programTracedValues = example.Contiguous().AsSpan().ToArray();
            _programDerivedStamp = derivedScope.HadCacheHits ? new ParameterMutationStamp(_model) : null;
            RecordBinding(traced);
            return true;
        }
        catch (Exception ex) when (ex is TraceException or NotSupportedException or InvalidOperationException or ArgumentException)
        {
            _programDisabled = true;
            System.Diagnostics.Trace.TraceWarning(
                $"Portable program unavailable for {_model.GetType().FullName}: {ex.Message} Using the graph-capture plan cache.");
            return false;
        }
    }

    // A loaded package's parameters were saved by stable id and shape only; attach the model's live tensors.
    private bool TryBind(ProgramPackage package)
    {
        if (package.Program.Nodes.Count == 0) return false;
        if (ResolveParameters(package) is not { } bound)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"The saved compiled program does not match {_model.GetType().Name}'s parameters; it will be re-traced.");
            return false;
        }
        try
        {
            package.Program.BindParameters(bound);
            RecordBinding(bound);
            return true;
        }
        catch (ArgumentException ex)
        {
            System.Diagnostics.Trace.TraceWarning($"The saved compiled program does not fit {_model.GetType().Name}: {ex.Message} It will be re-traced.");
            return false;
        }
    }

    // The model's current tensor for each of the program's parameters (matched by stable id), or null when the program
    // names a parameter the model no longer has.
    private Tensor<T>[]? ResolveParameters(ProgramPackage package)
    {
        var byId = new Dictionary<string, Tensor<T>>(StringComparer.Ordinal);
        foreach (var chunk in _model.GetParameterStateChunks()) byId[chunk.StableId] = chunk.Tensor;
        var ids = package.Program.ParameterIds.ToArray();
        var resolved = new Tensor<T>[ids.Length];
        for (int i = 0; i < ids.Length; i++)
        {
            var name = package.Program.Values[ids[i]].Name;
            if (name is null || !byId.TryGetValue(name, out var tensor)) return null;
            resolved[i] = tensor;
        }
        return resolved;
    }

    private void RecordBinding(Tensor<T>[] bound)
    {
        _boundParameters = bound;
        _seenStructureVersion = _model.LayerStructureVersion;
        _seenParameterEpoch = AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
    }

    /// <summary>
    /// Keeps <paramref name="package"/> bound to the model's current parameter tensors. False when the program no longer
    /// fits the model (its parameters changed identity in a way a rebind cannot express), so the caller re-traces.
    /// </summary>
    private bool EnsureBoundToCurrentParameters(ProgramPackage package)
    {
        if (_seenStructureVersion == _model.LayerStructureVersion
            && _seenParameterEpoch == AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch)
            return true;

        if (ResolveParameters(package) is not { } current) return false;
        bool same = current.Length == _boundParameters.Length;
        for (int i = 0; same && i < current.Length; i++) same = ReferenceEquals(current[i], _boundParameters[i]);
        if (!same)
        {
            try
            {
                package.Program.BindParameters(current);
            }
            catch (ArgumentException ex)
            {
                // A replaced tensor of a new shape: the program's shapes are stale, so it is traced again.
                System.Diagnostics.Trace.TraceWarning(
                    $"Re-tracing the compiled program for {_model.GetType().Name}: its parameters changed shape ({ex.Message}).");
                return false;
            }
        }
        RecordBinding(current);
        return true;
    }

    // A compiled plan whose replays repeat the weight swaps its traced forward performed.
    private readonly struct SwappedPlan
    {
        private readonly ICompiledPlan<T> _plan;
        private readonly Action[]? _swaps;

        internal SwappedPlan(ICompiledPlan<T> plan, Action[]? swaps)
        {
            _plan = plan;
            _swaps = swaps;
        }

        internal Tensor<T> Execute()
        {
            var plan = _plan;
            return PredictionWeightSwaps.Apply(_swaps, () => plan.Execute());
        }
    }

    // ── Graph-capture tier (with value-stability guard) ──────────────────────────────────────────────────

    private Tensor<T>[] GraphCapturePredict(Tensor<T> input)
    {
        lock (_graphGate)
        {
            int structure = _model.LayerStructureVersion;
            int epoch = AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch;
            if (structure != _graphStructureVersion || epoch != _graphParameterEpoch)
            {
                // The epoch is process-wide, so compare the tensors themselves: only a real replacement in THIS model
                // drops the plans. A captured plan holds the tensors it was traced over and would keep answering with
                // the old weights, so every plan and every value-stability verdict starts again.
                var current = _model.GetParameterStateChunks().Select(c => c.Tensor).ToArray();
                bool same = current.Length == _graphParameters.Length;
                for (int i = 0; same && i < current.Length; i++) same = ReferenceEquals(current[i], _graphParameters[i]);
                if (!same && _graphStructureVersion != int.MinValue)
                {
                    _cache.Invalidate();
                    _graphSlotsByShape.Clear();
                    _graphDerivedStamp = null;
                }
                _graphParameters = current;
                _graphStructureVersion = structure;
                _graphParameterEpoch = epoch;
            }

            long binding = _model.CompiledBindingVersion;
            if (binding != _graphBinding)
            {
                if (_graphBinding != long.MinValue)
                {
                    _cache.Invalidate();
                    _graphSlotsByShape.Clear();
                    _graphDerivedStamp = null;
                }
                _graphBinding = binding;
            }

            if (_graphDerivedStamp is { } graphStamp
                && (!AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheSettings.IsEnabled || !graphStamp.IsCurrent()))
            {
                _cache.Invalidate();
                _graphSlotsByShape.Clear();
                _graphDerivedStamp = null;
            }
        }
        var slot = _graphSlotsByShape.GetOrAdd(input.Shape, static _ => new GraphShapeSlot());
        var stability = slot.Stability;
        try
        {
            if (stability.IsPermanentlyDisabled) return new[] { EagerPredict(_model, input) };

            Tensor<T> replayed;
            lock (slot.Gate)
            {
                if (stability.IsPermanentlyDisabled) return new[] { EagerPredict(_model, input) };

                using var derivedScope = AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheSettings.IsEnabled
                    ? AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheSettings.EnterInferenceCompileScope()
                    : default;

                var staged = slot.StagedInput;
                if (staged is null)
                {
                    using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
                    {
                        staged = new Tensor<T>(input.Shape.ToArray());
                    }
                    slot.StagedInput = staged;
                }
                AiDotNetEngine.Current.TensorCopy(input.Contiguous(), staged);

                bool traceRan = false;
                var swaps = new List<Action>();
                Func<Tensor<T>> traceForward = () =>
                {
                    traceRan = true;
                    swaps.Clear();   // the swaps of the last trace run, once each (applying one twice undoes it)
                    return PredictionWeightSwaps.Collect(swaps, () => CaptureCompatiblePredict(_model, staged));
                };
                var compiled = NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
                    ? _cache.GetOrCompileInference(staged, traceForward)
                    : NeuralNetworks.Graph.LayerForwardObserver<T>.RecordSuccessfulCapture(
                        () => _cache.GetOrCompileInference(staged, traceForward));
                if (traceRan) slot.WeightSwaps = swaps.Count == 0 ? null : swaps.ToArray();
                var plan = new SwappedPlan(compiled, slot.WeightSwaps);
                if (derivedScope.HadCacheHits)
                {
                    lock (_graphGate)
                    {
                        _graphDerivedStamp ??= new ParameterMutationStamp(_model);
                    }
                }
                if (stability.IsVerified)
                {
                    if (slot.Confirmed || (slot.TracedValues is { } traced && IsTracedOrReversed(input, traced)))
                        return Compiled(ClonePlanOutput(plan.Execute()));

                    var answer = ClonePlanOutput(plan.Execute());
                    var expected = CaptureCompatiblePredict(_model, input);
                    if (Agrees(answer, expected))
                    {
                        slot.Confirmed = true;
                        slot.TracedValues = null;
                        return Compiled(answer);
                    }

                    if (stability.TryMarkPermanentlyDisabled())
                    {
                        _planDisagreed = true;
                        System.Diagnostics.Trace.TraceWarning(
                            $"JIT disabled for {_model.GetType().FullName}: the compiled plan answers differently from the network on " +
                            "a new input, so it holds values of the input it was traced on. Predictions run uncompiled.");
                    }
                    return new[] { expected };
                }

                if (slot.Covers(input)) return Compiled(ClonePlanOutput(plan.Execute()));

                Tensor<T>? probeReference = null;
                if (!slot.ProbeRefused && TryCreateReversedProbe(input, out var probe) && !(slot.ProbeRefused = !TryPredictProbe(probe, out probeReference)))
                {
                    AiDotNetEngine.Current.TensorCopy(probe, staged);
                    var probeReplayed = plan.Execute();
                    double probeDiscrepancy = MaxAbsoluteDifference(probeReplayed, probeReference);
                    if (probeDiscrepancy <= ValueStabilityTolerance)
                    {
                        AiDotNetEngine.Current.TensorCopy(input.Contiguous(), staged);
                        var originalReplayed = ClonePlanOutput(plan.Execute());
                        var originalExpected = CaptureCompatiblePredict(_model, input);
                        if (Agrees(originalReplayed, originalExpected))
                        {
                            slot.TracedValues = input.Contiguous().AsSpan().ToArray();
                            stability.MarkVerified();
                            return Compiled(originalReplayed);
                        }
                        if (stability.TryMarkPermanentlyDisabled())
                        {
                            _planDisagreed = true;
                            System.Diagnostics.Trace.TraceWarning(
                                $"JIT disabled for {_model.GetType().FullName}: compiled plan disagreed on the original input " +
                                $"at shape [{string.Join(", ", input.Shape)}]. Falling back to eager inference.");
                        }
                        return new[] { originalExpected };
                    }
                    if (stability.TryMarkPermanentlyDisabled())
                    {
                        System.Diagnostics.Trace.TraceWarning(
                            $"JIT disabled for {_model.GetType().FullName}: the compiled plan is not value-stable at shape " +
                            $"[{string.Join(", ", input.Shape)}] (off by {probeDiscrepancy:E3}); the trace captured input values as " +
                            "constants. Falling back to eager inference for this shape.");
                    }
                    return new[] { CaptureCompatiblePredict(_model, input) };
                }

                var reference = CaptureCompatiblePredict(_model, input);
                // At the traced input a broken plan and a correct one agree, so wait for an input that differs.
                if (!stability.RecordAndCheckDiffers(input))
                {
                    slot.TracedValues ??= input.Contiguous().AsSpan().ToArray();
                    return new[] { reference };
                }

                replayed = ClonePlanOutput(plan.Execute());
                double discrepancy = MaxAbsoluteDifference(replayed, reference);
                if (discrepancy <= ValueStabilityTolerance)
                {
                    if (slot.MarkChecked(input))
                    {
                        slot.Confirmed = true;
                        slot.TracedValues = null;
                        slot.CheckedPositions = null;
                        stability.MarkVerified();
                    }
                    return Compiled(replayed);
                }
                if (stability.TryMarkPermanentlyDisabled())
                {
                    System.Diagnostics.Trace.TraceWarning(
                        $"JIT disabled for {_model.GetType().FullName}: the compiled plan is not value-stable at shape " +
                        $"[{string.Join(", ", input.Shape)}] (off by {discrepancy:E3}); the trace captured input values as " +
                        "constants. Falling back to eager inference for this shape.");
                }
                return new[] { reference };
            }
        }
        catch (GraphCaptureNotSupportedException ex) when (!_config.ThrowOnFailure)
        {
            if (stability.TryMarkPermanentlyDisabled())
            {
                System.Diagnostics.Trace.TraceWarning(
                    $"JIT disabled for {_model.GetType().FullName}: graph capture is not supported for input shape " +
                    $"[{string.Join(", ", input.Shape)}] ({ex.Limitation}). {ex.Message}");
            }
            return new[] { EagerPredict(_model, input) };
        }
        catch (Exception ex) when (!_config.ThrowOnFailure)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"JIT fallback for {_model.GetType().FullName} with input shape [{string.Join(", ", input.Shape)}]: " +
                $"{ex.GetType().Name}: {ex.Message}");
            return new[] { EagerPredict(_model, input) };
        }
    }

    // Whether this model never runs a compiled plan: it declares so, or a plan was caught answering wrongly.
    // A loop owns this cache for ONE prediction, including its checks against the actual
    // uncompiled forward. Keeping no cross-request state also handles weight replacement,
    // cloning and a change of device. One entry per shape (full batch and possibly a tail).
    internal sealed class StepCompiler : IDisposable
    {
        private readonly CompiledModelCache<T> _plans = new();
        private readonly Dictionary<int, (int Step, bool Confirmed)> _checks = new();
        private readonly Dictionary<int, Tensor<T>[]> _leaves = new();
        private readonly bool _strict;
        private bool _unavailable;

        internal StepCompiler(bool throwOnFailure) => _strict = throwOnFailure;

        internal long Replays { get; private set; }

        internal Tensor<T> Execute(Tensor<T>[] inputs, int step, Func<Tensor<T>[], Tensor<T>> forward)
        {
            if (_unavailable) return forward(inputs);
            int rows = inputs[0].Shape[0];
            try
            {
                Tensor<T> result;
                using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
                {
                    // The plan writes new values into its first traced input tensors on rebind.
                    // A view into the live sampler state would overwrite earlier paths before the
                    // posterior update. Keep private, non-arena leaves for each batch width.
                    if (!_leaves.TryGetValue(rows, out var leaves))
                    {
                        leaves = inputs.Select(ClonePlanOutput).ToArray();
                        _leaves.Add(rows, leaves);
                    }
                    else
                    {
                        for (int i = 0; i < inputs.Length; i++)
                            AiDotNetEngine.Current.TensorCopy(inputs[i].Contiguous(), leaves[i]);
                    }
                    var plan = _plans.GetOrCompileInference(leaves, () =>
                    {
                        using var compatibility = GraphCaptureCompatibility.Enter();
                        return forward(leaves);
                    });
                    result = ClonePlanOutput(plan.Execute());
                }
                // Test the initial capture and a real rebind at a different timestep. A
                // baked time embedding can agree perfectly on the initial capture.
                bool seen = _checks.TryGetValue(rows, out var check);
                if (!seen || (!check.Confirmed && step != check.Step))
                {
                    var expected = forward(inputs);
                    if (!Agrees(result, expected))
                        throw new InvalidOperationException("The compiled denoiser disagrees with its eager forward.");
                    _checks[rows] = (step, seen);
                }
                Replays++;
                return result;
            }
            catch (Exception ex) when (!_strict && ex is not (OutOfMemoryException or StackOverflowException
                                                or AccessViolationException or BadImageFormatException or InvalidProgramException))
            {
                _unavailable = true;
                System.Diagnostics.Trace.TraceWarning(
                    $"Step compilation failed at timestep {step}. Continuing with the eager denoiser. {ex}");
                return forward(inputs);
            }
        }

        public void Dispose()
        {
            _plans.Dispose();
            foreach (var inputs in _leaves.Values)
                foreach (var input in inputs) input.Dispose();
            _leaves.Clear();
        }
    }

    private bool PredictsUncompiled()
    {
        if (!_model.ChoosesNextStepWhilePredicting) return _planDisagreed;
        if (System.Threading.Interlocked.Exchange(ref _uncompiledReported, 1) == 0)
        {
            System.Diagnostics.Trace.TraceInformation(
                $"JIT disabled for {_model.GetType().FullName}: runs uncompiled on purpose, because it chooses its next step " +
                "from computed values while predicting.");
        }
        return true;
    }

    private static bool IsTracedOrReversed(Tensor<T> input, T[] traced)
    {
        if (input.Length != traced.Length) return false;
        var current = input.Contiguous().AsSpan().ToArray();
        if (AllElementsEqual(current, traced)) return true;
        Array.Reverse(current);
        return AllElementsEqual(current, traced);
    }

    // Bound each output coordinate against its own expected magnitude so one large entry cannot mask errors in another.
    private static bool Agrees(Tensor<T> answer, Tensor<T> expected)
    {
        if (!answer.Shape.ToArray().SequenceEqual(expected.Shape.ToArray())) return false;
        var left = ConversionsHelper.ToDoubles<T>(answer.Contiguous().AsSpan());
        var right = ConversionsHelper.ToDoubles<T>(expected.Contiguous().AsSpan());
        for (int i = 0; i < left.Length; i++)
        {
            double a = left[i], b = right[i];
            if (a.Equals(b)) continue;

            double distance = Math.Abs(a - b);
            if (double.IsNaN(distance) || double.IsInfinity(distance)) return false;
            double coordScale = Math.Max(1.0, Math.Abs(b));
            if (distance > ValueStabilityTolerance * coordScale) return false;
        }
        return true;
    }

    private static Tensor<T> EagerPredict(NeuralNetworkBase<T> model, Tensor<T> input)
    {
        using var noGrad = new NoGradScope<T>();
        return model.Predict(input);
    }

    /// <summary>The canonical forward used for program tracing, graph capture and its value-stability check.</summary>
    internal static Tensor<T> CaptureCompatiblePredict(NeuralNetworkBase<T> model, Tensor<T> input)
    {
        // Guard against nested GraphMode: a model's own compiled path would open a second scope and drop the outer
        // trace's operations. The compatibility scope also selects the same graph-safe fast paths outside GraphMode.
        var savedOptions = AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.Current;
        var captureOptions = GraphCaptureCompatibility.CreateOptionsWithoutCompilation(savedOptions);
        AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(captureOptions);
        try
        {
            using var compatibility = GraphCaptureCompatibility.Enter();
            using var noGrad = new NoGradScope<T>();
            return model.Predict(input);
        }
        finally
        {
            AiDotNet.Tensors.Engines.Optimization.TensorCodecOptions.SetCurrent(savedOptions);
        }
    }

    internal static Tensor<T> ClonePlanOutput(Tensor<T> output)
    {
        if (AiDotNetEngine.Current.TryGet<DirectGpuTensorEngine>(out var gpu)
            && gpu.TryCloneOwnedOnDevice(output) is { } gpuOwned)
        {
            return gpuOwned;
        }

        return (Tensor<T>)output.CloneDeepCopy();
    }

    private bool TryGraphCaptureBorrowed(Tensor<T> input, Action<Tensor<T>> consumer)
    {
        if (!_graphSlotsByShape.TryGetValue(input.Shape, out var slot) || !slot.Confirmed || !slot.Stability.IsVerified || slot.Stability.IsPermanentlyDisabled)
            return false;

        if (!IsBorrowedSlotCurrent(input.Shape, slot))
            return false;

        bool consumerEntered = false;
        try
        {
            lock (slot.Gate)
            {
                if (!slot.Stability.IsVerified || slot.Stability.IsPermanentlyDisabled || slot.StagedInput is not { } staged)
                    return false;
                // Invalidation can retire this slot between the check above and taking slot.Gate; replaying a retired
                // slot would compile a plan whose value stability was never verified for the current epoch.
                // Lock order slot.Gate -> _graphGate matches the capture path.
                if (!IsBorrowedSlotCurrent(input.Shape, slot))
                    return false;
                Tensor<T> planOutput;
                using (new NoGradScope<T>())
                {
                    AiDotNetEngine.Current.TensorCopy(input.Contiguous(), staged);
                    Func<Tensor<T>> traceForward = () => CaptureCompatiblePredict(_model, staged);
                    var plan = NeuralNetworks.Graph.LayerForwardObserver<T>.Current is null
                        ? _cache.GetOrCompileInference(staged, traceForward)
                        : NeuralNetworks.Graph.LayerForwardObserver<T>.RecordSuccessfulCapture(
                            () => _cache.GetOrCompileInference(staged, traceForward));
                    planOutput = plan.Execute();
                }

                consumerEntered = true;
                consumer(planOutput);
                System.Threading.Interlocked.Increment(ref _compiledPredictions);
                return true;
            }
        }
        catch (Exception ex) when (!consumerEntered && !_config.ThrowOnFailure)
        {
            System.Diagnostics.Trace.TraceWarning(
                $"JIT borrowed fallback for {_model.GetType().FullName} with input shape [{string.Join(", ", input.Shape)}]: " +
                $"{ex.GetType().Name}: {ex.Message}");
            return false;
        }
    }

    private bool IsBorrowedSlotCurrent(TensorShape shape, GraphShapeSlot slot)
    {
        lock (_graphGate)
        {
            if (!_graphSlotsByShape.TryGetValue(shape, out var current) || !ReferenceEquals(current, slot))
                return false;

            if (_model.LayerStructureVersion != _graphStructureVersion
                || AiDotNet.NeuralNetworks.Layers.LayerBase<T>.ParameterSurfaceEpoch != _graphParameterEpoch
                || _model.CompiledBindingVersion != _graphBinding)
            {
                return false;
            }

            return _graphDerivedStamp is not { } graphStamp
                || (AiDotNet.NeuralNetworks.Layers.DerivedTensorCacheSettings.IsEnabled && graphStamp.IsCurrent());
        }
    }

    // Reversed values need not be an input the model accepts: in rows of a token id and a box, a coordinate lands in the
    // id's place. The plan is then checked on the next input that differs.
    private bool TryPredictProbe(Tensor<T> probe, out Tensor<T> reference)
    {
        try
        {
            using var isolated = NeuralNetworks.Graph.LayerForwardObserver<T>.SuspendForSizeProbe();
            reference = CaptureCompatiblePredict(_model, probe);
            return true;
        }
        catch (AiDotNet.NeuralNetworks.InputContractViolationException)
        {
            reference = probe;
            return false;
        }
    }

    private static bool TryCreateReversedProbe(Tensor<T> input, out Tensor<T> probe)
    {
        if (input.Length <= 1)
        {
            probe = input;
            return false;
        }

        var original = input.Contiguous().AsSpan().ToArray();
        var reversed = (T[])original.Clone();
        Array.Reverse(reversed);
        if (AllElementsEqual(reversed, original))
        {
            probe = input;
            return false;
        }

        using (AiDotNet.Tensors.Helpers.TensorArena.Suspend())
        {
            probe = new Tensor<T>(reversed, input.Shape.ToArray());
        }
        return true;
    }

    private static bool AllElementsEqual(T[] left, T[] right)
    {
#if NET6_0_OR_GREATER
        return left.AsSpan().SequenceEqual(right);
#else
        if (left.Length != right.Length) return false;
        var cmp = System.Collections.Generic.EqualityComparer<T>.Default;
        for (int i = 0; i < left.Length; i++)
        {
            if (!cmp.Equals(left[i], right[i])) return false;
        }
        return true;
#endif
    }

    private static double MaxAbsoluteDifference(Tensor<T> left, Tensor<T> right)
    {
        if (left.Length != right.Length) return double.PositiveInfinity;
        var engine = AiDotNetEngine.Current;
        var ops = MathHelper.GetNumericOperations<T>();
        return ops.ToDouble(engine.TensorMaxValue(engine.TensorAbs(engine.TensorSubtract(left, right))));
    }

    private sealed class ReferenceComparer : IEqualityComparer<object>
    {
        internal static readonly ReferenceComparer Instance = new();
        public new bool Equals(object? x, object? y) => ReferenceEquals(x, y);
        public int GetHashCode(object obj) => System.Runtime.CompilerServices.RuntimeHelpers.GetHashCode(obj);
    }
}
