using System;
using System.Threading;
using AiDotNet.Tensors.Engines;

namespace AiDotNet.Engines;

/// <summary>
/// Runs a block of work on the CPU engine: <see cref="Enter"/> swaps the process-wide
/// <see cref="AiDotNetEngine.Current"/> for a <see cref="CpuEngine"/> and the returned scope restores the prior engine
/// on dispose.
/// </summary>
/// <remarks>
/// <para>
/// <see cref="AiDotNetEngine.Current"/> is one process-global engine that every tensor operation reads, which has two
/// consequences for concurrent scopes. Correctness: work that must run on the CPU would silently move to the GPU if
/// another thread reassigned the global engine mid-block. Safety: two threads interleaving save, swap and restore
/// could capture each other's temporary CPU engine as "prior" and restore the wrong one. So the whole swap, work and
/// restore is serialized through one process-wide gate, the equivalent for a single global engine of an
/// execution-context-local engine stack. The gate is a reentrant Monitor, so nested scopes on one thread work.
/// </para>
/// <para>
/// When the current engine is already the CPU engine nothing is swapped, but the gate is still held until the scope is
/// disposed, so another scope cannot install a different engine under it. Code that assigns
/// <see cref="AiDotNetEngine.Current"/> directly (outside any scope) is not serialized by the gate; callers that must
/// stay on the CPU check the engine as they run (see <c>GpuPINNTrainer.Train</c>).
/// </para>
/// </remarks>
internal static class CpuEngineScope
{
    private static readonly object EngineSwapGate = new();

    /// <summary>Switches the process to the CPU engine until the returned scope is disposed.</summary>
    internal static IDisposable Enter()
    {
        bool taken = false;
        Monitor.Enter(EngineSwapGate, ref taken);
        try
        {
            var prior = AiDotNetEngine.Current;

            // Already exactly the CPU engine: nothing to swap, but the gate is still held for the whole scope so no
            // other scope can swap the engine under this one. An exact type test, so an engine derived from
            // CpuEngine (or any other engine) is swapped, and no member of the prior engine is invoked.
            if (prior is null || prior.GetType() == typeof(CpuEngine))
            {
                var hold = new EngineRestore(null);
                taken = false;
                return hold;
            }

            AiDotNetEngine.Current = new CpuEngine();

            // Ownership of the held gate transfers to the restore scope, which releases it on dispose after
            // restoring the prior engine.
            var restore = new EngineRestore(prior);
            taken = false;
            return restore;
        }
        catch
        {
            if (taken)
            {
                Monitor.Exit(EngineSwapGate);
            }

            throw;
        }
    }

    private sealed class EngineRestore : IDisposable
    {
        private IEngine? _prior;
        private int _disposed;

        // prior == null: the engine was not swapped, so dispose only releases the gate.
        internal EngineRestore(IEngine? prior)
        {
            _prior = prior;
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _disposed, 1) != 0)
            {
                return;
            }

            var prior = Interlocked.Exchange(ref _prior, null);
            if (prior is not null)
            {
                AiDotNetEngine.Current = prior;
            }

            Monitor.Exit(EngineSwapGate);
        }
    }
}
