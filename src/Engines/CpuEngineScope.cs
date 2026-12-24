using System;
using System.Threading;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.DirectGpu;
using AiDotNet.Tensors.Engines.Gpu;

namespace AiDotNet.Engines;

/// <summary>Runs CPU offload in the caller's execution context and restores its model on disposal.</summary>
internal static class CpuEngineScope
{
    // The process default can differ from the enclosing model's engine. Writing either one to
    // Current would also affect unrelated models and could retain an engine past its lifetime.
    internal static IDisposable Enter() => ModelEngineLease.EnterCpu();
}

/// <summary>
/// Keeps a model's engine alive across builder calls, result copies and in-flight operations.
/// Each handle owns one reference. The engine supplied by a caller remains caller-owned.
/// </summary>
internal sealed class ModelEngineLease : IDisposable
{
    private static readonly AsyncLocal<ModelEngineLease?> Ambient = new();
    private static readonly Lazy<ModelEngineLease> Cpu = new(() => Create(new CpuEngine(), ownsEngine: false));
    private readonly SharedEngine _shared;
    private bool _released;

    private ModelEngineLease(SharedEngine shared) => _shared = shared;

    internal static ModelEngineLease Create(IEngine engine, bool ownsEngine,
        IDisposable? ownedBackend = null, GpuExecutionOptions? options = null)
    {
        if (engine is null) throw new ArgumentNullException(nameof(engine));
        if (!ownsEngine && ownedBackend is not null)
            throw new ArgumentException("A borrowed engine must keep its backend.", nameof(ownedBackend));

        return new ModelEngineLease(new SharedEngine(engine, ownsEngine, ownedBackend, options));
    }

    internal static ModelEngineLease? Current => Ambient.Value;
    internal static IDisposable EnterCpu()
    {
        // An ordinary CPU engine may have been installed by the caller. Preserve its
        // identity while pinning it to this operation, even if another task changes
        // the process default. Derived engines can dispatch work to the GPU.
        var engine = AiDotNetEngine.Current;
        if (engine is null || engine.GetType() != typeof(CpuEngine))
            return Cpu.Value.Enter();

        var ambient = Current;
        if (ambient is not null && ReferenceEquals(ambient.Engine, engine) && ambient._shared.Options is null)
            return ambient.Enter();

        using var borrowed = Create(engine, ownsEngine: false);
        return borrowed.Enter();
    }

    internal static GpuExecutionOptions? CurrentOptions => Current?._shared.Options;
    internal IEngine Engine => _shared.Engine;

    internal ModelEngineLease Retain()
    {
        lock (_shared)
        {
            if (_released) throw new ObjectDisposedException(nameof(ModelEngineLease));
            _shared.References++;
            return new ModelEngineLease(_shared);
        }
    }

    internal IDisposable Enter()
    {
        var retained = Retain();
        try
        {
            return new Scope(retained);
        }
        catch
        {
            retained.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        lock (_shared)
        {
            if (_released) return;
            _released = true;
            if (--_shared.References != 0 || !_shared.OwnsEngine) return;
        }

        // A DirectGpuTensorEngine constructed with an explicit backend borrows it.
        // On a drain timeout the wrapper can still have live work on that backend.
        try
        {
            (Engine as IDisposable)?.Dispose();
        }
        finally
        {
            // The wrapper can close successfully and then report a cache cleanup failure.
            // A drain timeout, on the other hand, leaves operations using the backend.
            if (Engine is not DirectGpuTensorEngine gpu || gpu.IsDisposed)
                _shared.OwnedBackend?.Dispose();
        }
    }

    private sealed class SharedEngine
    {
        internal readonly IEngine Engine;
        internal readonly bool OwnsEngine;
        internal readonly IDisposable? OwnedBackend;
        internal readonly GpuExecutionOptions? Options;
        internal int References = 1;

        internal SharedEngine(IEngine engine, bool ownsEngine, IDisposable? ownedBackend, GpuExecutionOptions? options)
        {
            Engine = engine;
            OwnsEngine = ownsEngine;
            OwnedBackend = ownedBackend;
            Options = options;
        }
    }

    private sealed class Scope : IDisposable
    {
        private readonly ModelEngineLease? _previous;
        private readonly IDisposable _override;
        private ModelEngineLease? _retained;

        internal Scope(ModelEngineLease retained)
        {
            _previous = Ambient.Value;
            _retained = retained;
            _override = AiDotNetEngine.UseInCurrentContext(retained.Engine);
            Ambient.Value = retained;
        }

        public void Dispose()
        {
            var handle = Interlocked.Exchange(ref _retained, null);
            if (handle is null) return;
            try
            {
                Ambient.Value = _previous;
                _override.Dispose();
            }
            finally
            {
                handle.Dispose();
            }
        }
    }
}
