using System;
using System.Collections.Generic;
using System.Runtime.CompilerServices;
using System.Threading;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.NeuralNetworks.Graph;

/// <summary>
/// Records layer calls during one forward pass so a model's real dataflow can be recovered from it.
/// </summary>
/// <typeparam name="T">Numeric type.</typeparam>
/// <remarks>
/// <para>
/// THE POINT IS TO STOP ASKING MODELS TO DECLARE THEIR TOPOLOGY. A <c>List&lt;ILayer&gt;</c> cannot say
/// "these are two independent branches", so validation reading it as a chain pairs layers that never
/// meet — measured on every constructible model, that produced four reports and not one was a real
/// defect. The information was never missing though: every model's forward method states the topology
/// exactly, in imperative C#. It simply was not readable. Running the forward with an observer attached
/// makes it readable, and then no model has to repeat itself in a declaration that can drift.
/// </para>
/// <para>
/// EDGES COME FROM TENSOR IDENTITY, not from ordering or naming. If layer B's input is reference-equal to
/// layer A's output then A feeds B — that is a fact about what ran, not an inference from a list. It
/// follows branches, skips, and reuse without being told any of them exist.
/// </para>
/// <para>
/// A TRACE IS EVIDENCE, NOT PROOF, and the limit is the same one <c>ShapeRelationDiscovery</c> carries: a
/// trace describes the input it was taken with. A model whose forward branches on data can do something
/// else next time. That is why the recovered graph is checked against a model's declared one where both
/// exist, rather than silently replacing it.
/// </para>
/// </remarks>
internal sealed class LayerForwardObserver<T> : IDisposable
{
    private static readonly AsyncLocal<LayerForwardObserver<T>?> s_current = new();

    private readonly List<(ILayer<T> Layer, Tensor<T> Input, Tensor<T> Output)> _calls = new();
    // Chain diagnostics need layer identities and producer indices, never the activation
    // buffers. A weak key is enough: while a consumer can still read that tensor, the
    // lookup must succeed. After that, the recorded edge survives independently.
    private sealed class RunRecording
    {
        private sealed class Producer
        {
            internal int Batch;
            internal int Index;
        }

        private readonly ConditionalWeakTable<Tensor<T>, Producer> _latest = new();
        private int _batch;
        internal readonly List<ILayer<T>> Layers = new();
        internal readonly List<int> Producers = new();
        internal readonly List<IReadOnlyList<ILayer<T>>> Completed = new();

        internal int Find(Tensor<T> input) =>
            _latest.TryGetValue(input, out var producer) && producer.Batch == _batch ? producer.Index : -1;

        internal void Add(ILayer<T> layer, Tensor<T> input, Tensor<T> output)
        {
            // Resolve before replacing the producer: an in-place layer may return its input.
            Producers.Add(Find(input));
            var latest = _latest.GetValue(output, static _ => new Producer());
            latest.Batch = _batch;
            latest.Index = Layers.Count;
            Layers.Add(layer);
        }

        internal void ResetBatch()
        {
            // A later batch may reuse the very same tensor object as fresh scratch.
            _batch++;
            Layers.Clear();
            Producers.Clear();
        }
    }

    private readonly RunRecording? _runs;
    private readonly LayerForwardObserver<T>? _previous;
    private bool _disposed;

    /// <summary>The observer recording on this async context, if any.</summary>
    /// <remarks>
    /// <c>AsyncLocal</c> rather than a plain static so concurrent traces on different threads cannot
    /// interleave into one another's recordings — the test suite runs fixtures in parallel by default.
    /// </remarks>
    public static LayerForwardObserver<T>? Current => s_active == 0 ? null : s_current.Value;

    /// <summary>
    /// Isolate synthetic size probes from the caller's dataflow. A nested observer created by
    /// the probe still sees its own calls. The caller remains active on other async contexts.
    /// </summary>
    internal static IDisposable? SuspendForSizeProbe()
    {
        if (Current is not { } previous) return null;
        var restore = new RestoreObserver(previous);
        s_current.Value = null;
        return restore;
    }

    /// <summary>
    /// A speculative trace may fail on a data-dependent operation halfway through a
    /// forward. Publish its layer calls only if the entire trace succeeds, in order,
    /// to every enclosing observer. Eager predictions continue to record directly.
    /// </summary>
    internal static TResult RecordSuccessfulCapture<TResult>(Func<TResult> capture)
    {
        if (Current is not { } caller) return capture();
        using var suspended = SuspendForSizeProbe();
        using var pending = new LayerForwardObserver<T>();
        var result = capture();
        foreach (var call in pending.Calls) caller.Record(call.Layer, call.Input, call.Output);
        if (pending.SuppressedFolding) caller.NoteSuppressedFolding();
        return result;
    }

    private sealed class RestoreObserver(LayerForwardObserver<T> previous) : IDisposable
    {
        private LayerForwardObserver<T>? _previous = previous;

        public void Dispose()
        {
            if (_previous is not { } prior) return;
            _previous = null;
            s_current.Value = prior;
        }
    }

    /// <summary>
    /// How many observers exist process-wide. Read INSTEAD of the AsyncLocal on the common path.
    /// </summary>
    /// <remarks>
    /// This is a hot-path guard, not bookkeeping. <c>LayerBase.Forward</c> consults <see cref="Current"/>
    /// on EVERY layer call in the library, and <c>AsyncLocal&lt;T&gt;.Value</c> costs roughly 20-50ns
    /// against ~1ns for a static int - a cost paid per layer, per step, per model, in production as well
    /// as in tests. Measured consequence of getting this wrong: with the AsyncLocal read unconditional,
    /// a full-suite run went from a handful of timeouts to 315, purely from the added per-forward cost
    /// under load.
    ///
    /// A plain int is sufficient because it only ever gates whether the AsyncLocal is worth reading. When
    /// it is zero no observer exists anywhere, so the answer is null without further work; when it is
    /// non-zero the AsyncLocal decides whether one exists on THIS context. A stale read can only cost one
    /// unnecessary AsyncLocal lookup, never a missed recording, because the count is incremented before
    /// the observer becomes reachable.
    /// </remarks>
    private static int s_active;

    /// <summary>Begins recording, restoring whatever was recording before on dispose.</summary>
    public LayerForwardObserver() : this(runsOnly: false) { }

    internal LayerForwardObserver(bool runsOnly)
    {
        _previous = s_current.Value;
        if (runsOnly && _previous is null) _runs = new RunRecording();
        Interlocked.Increment(ref s_active);
        s_current.Value = this;
    }

    /// <summary>Every layer call in a full observation. Chain-only observations retain just the edges.</summary>
    public IReadOnlyList<(ILayer<T> Layer, Tensor<T> Input, Tensor<T> Output)> Calls => _calls;

    /// <summary>
    /// True once a convolution/batch-norm pair ran unfolded only because this observer was attached, so
    /// the traced forward differs by rounding from the same forward without an observer.
    /// </summary>
    public bool SuppressedFolding { get; private set; }

    /// <summary>Records that <see cref="ConvolutionBatchNormFolding{T}"/> declined a fold for this trace.</summary>
    public void NoteSuppressedFolding() => SuppressedFolding = true;

    /// <summary>
    /// Validates the actual producer-consumer edge before the consumer kernel executes.
    /// Tensor identity makes this branch-safe: unrelated neighbors in a flattened layer registry
    /// are never compared.
    /// </summary>
    public void ValidateInput(ILayer<T> layer, Tensor<T> input, string? portName)
    {
        if (_disposed || layer is null || input is null) return;

        if (_runs is not null)
        {
            int index = _runs.Find(input);
            if (index >= 0) LayerContractValidator.EnsureValueDomainCompatible(_runs.Layers[index], layer, portName);
            return;
        }

        for (int i = _calls.Count - 1; i >= 0; i--)
        {
            if (!ReferenceEquals(_calls[i].Output, input)) continue;
            LayerContractValidator.EnsureValueDomainCompatible(_calls[i].Layer, layer, portName);
            return;
        }

        _previous?.ValidateInput(layer, input, portName);
    }

    /// <summary>Records one layer call. Called by <c>LayerBase.Forward</c>; not for direct use.</summary>
    /// <remarks>
    /// FORWARDS TO THE ENCLOSING OBSERVER TOO, so nesting composes instead of stealing. Only one observer
    /// can be Current, so an inner trace would otherwise silently blind an outer one - and the outer
    /// caller has no way to detect that its trace came back empty because someone nested inside it. This
    /// is not hypothetical: the base's own one-shot chain validation traces the first forward, which
    /// swallowed the trace of any caller who was already observing.
    /// </remarks>
    public void Record(ILayer<T> layer, Tensor<T> input, Tensor<T> output)
    {
        if (_disposed || layer is null || input is null || output is null) return;
        if (_runs is not null) _runs.Add(layer, input, output);
        else _calls.Add((layer, input, output));
        _previous?.Record(layer, input, output);
    }

    /// <summary>
    /// Recovers the dataflow edges: for each recorded call, which earlier call produced its input.
    /// </summary>
    /// <returns>
    /// One entry per recorded call, giving the index of the call that produced its input, or -1 when the
    /// input came from outside the traced layers (the model's own input, or a tensor some non-layer step
    /// such as a reshape or concat produced).
    /// </returns>
    /// <remarks>
    /// <para>
    /// Scans BACKWARDS for the most recent producer, which matters when a tensor is reused: the nearest
    /// preceding producer is the one that actually fed this call.
    /// </para>
    /// <para>
    /// A -1 is informative rather than a gap. It marks exactly where the dataflow left the layer list —
    /// a branch entry point, or an edge transform like ABCNet's permute+reshape between its last
    /// recognition convolution and its dense head. Those are the boundaries a chain validator must not
    /// read across, and this is how it learns where they are without being told.
    /// </para>
    /// </remarks>
    public IReadOnlyList<int> ResolveProducers()
    {
        if (_runs is not null) return _runs.Producers.ToArray();
        var producers = new int[_calls.Count];
        for (int i = 0; i < _calls.Count; i++)
        {
            producers[i] = -1;
            for (int j = i - 1; j >= 0; j--)
            {
                if (ReferenceEquals(_calls[j].Output, _calls[i].Input))
                {
                    producers[i] = j;
                    break;
                }
            }
        }

        return producers;
    }

    /// <summary>
    /// The maximal runs of calls that are genuinely sequential — each consuming the previous one's output
    /// exclusively.
    /// </summary>
    /// <remarks>
    /// The traced counterpart of <c>LayerGraph.ContiguousRuns</c>, and what chain validation should walk.
    /// A run breaks wherever a call's input did not come from its immediate predecessor, which is exactly
    /// where two layers stop meeting — at a branch, at a rejoin, or across a transform that is not a layer.
    /// </remarks>
    public IReadOnlyList<IReadOnlyList<ILayer<T>>> ContiguousRuns()
    {
        if (_runs is null || _runs.Completed.Count == 0) return CurrentRuns();
        var runs = new List<IReadOnlyList<ILayer<T>>>(_runs.Completed);
        runs.AddRange(CurrentRuns());
        return runs;
    }

    // A named-activation observer, including any enclosing one, still needs every real tensor.
    internal bool CanRecycleIndependentBatch => _runs is not null;

    /// <summary>
    /// Saves the actual producer-consumer runs before scratch storage is reused. Only valid when
    /// the next batch consumes none of these layer outputs, including as a branch or skip input.
    /// </summary>
    internal void CompleteIndependentBatch()
    {
        if (_runs is null || _runs.Layers.Count == 0) return;
        _runs.Completed.AddRange(CurrentRuns());
        _runs.ResetBatch();
    }

    private IReadOnlyList<IReadOnlyList<ILayer<T>>> CurrentRuns()
    {
        var producers = ResolveProducers();
        var consumerCount = new int[producers.Count];
        foreach (int p in producers)
        {
            if (p >= 0) consumerCount[p]++;
        }

        var runs = new List<IReadOnlyList<ILayer<T>>>();
        var current = new List<ILayer<T>>();

        for (int i = 0; i < producers.Count; i++)
        {
            bool continues =
                current.Count > 0
                && producers[i] == i - 1
                && consumerCount[i - 1] == 1;

            if (!continues)
            {
                if (current.Count > 1) runs.Add(current);
                current = new List<ILayer<T>>();
            }

            current.Add(_runs is null ? _calls[i].Layer : _runs.Layers[i]);
        }

        if (current.Count > 1) runs.Add(current);
        return runs;
    }

    /// <summary>True when some tensor fed more than one call — the model branches.</summary>
    public bool HasFanOut
    {
        get
        {
            var producers = ResolveProducers();
            var seen = new HashSet<int>();
            foreach (int p in producers)
            {
                if (p >= 0 && !seen.Add(p)) return true;
            }

            return false;
        }
    }

    /// <summary>Drops the recorded calls and the tensors they reference, once they have been read.</summary>
    public void ReleaseRecording()
    {
        _calls.Clear();
        _runs?.Completed.Clear();
        _runs?.ResetBatch();
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        s_current.Value = _previous;
        Interlocked.Decrement(ref s_active);
    }
}
