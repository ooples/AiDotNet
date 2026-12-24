using System;
using System.Threading;
using System.Threading.Tasks;
using AiDotNet.Engines;
using AiDotNet.Models.Results;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Gpu;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.Helpers;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Engines;

public class ModelEngineLeaseTests
{
    private sealed class TrackingEngine : CpuEngine, IDisposable
    {
        internal int DisposeCount;
        public void Dispose() => Interlocked.Increment(ref DisposeCount);
    }

    private sealed class ThrowingEngine : CpuEngine, IDisposable
    {
        public void Dispose() => throw new InvalidOperationException("engine cleanup failed");
    }

    private static AiModelResult<double, Matrix<double>, Vector<double>> Bind(
        ModelEngineLease handle, Action inspect, bool inference = true)
    {
        var result = new AiModelResult<double, Matrix<double>, Vector<double>>
        {
            Model = new MockFullModel(input =>
            {
                inspect();
                return new Vector<double>(input.Rows);
            })
        };
        result.BindModelEngine(handle, inference);
        return result;
    }

    [Fact]
    public async Task NestedAndParallelCallsRestoreEngineAndOptionsAfterFailures()
    {
        var outer = new CpuEngine();
        using var ambient = AiDotNetEngine.UseInCurrentContext(outer);
        var previous = ModelEngineLease.Current;
        using var first = ModelEngineLease.Create(new CpuEngine(), ownsEngine: true, options: new GpuExecutionOptions());
        using var second = ModelEngineLease.Create(new CpuEngine(), ownsEngine: true, options: new GpuExecutionOptions());
        using var child = Bind(second, () =>
        {
            Assert.Same(second.Engine, AiDotNetEngine.Current);
            throw new ArithmeticException();
        });
        using var parent = Bind(first, () =>
        {
            Assert.Same(first.Engine, AiDotNetEngine.Current);
            var options = ModelEngineLease.CurrentOptions;
            Assert.NotNull(options);
            Assert.Throws<ArithmeticException>(() => child.Predict(new Matrix<double>(1, 5)));
            Assert.Same(first.Engine, AiDotNetEngine.Current);
            Assert.Same(options, ModelEngineLease.CurrentOptions);
        });
        using var peer = Bind(second, () => Assert.Same(second.Engine, AiDotNetEngine.Current));
        await Task.WhenAll(Check(parent), Check(peer));
        Assert.Same(outer, AiDotNetEngine.Current);
        Assert.Same(previous, ModelEngineLease.Current);

        async Task Check(AiModelResult<double, Matrix<double>, Vector<double>> result)
        {
            for (int i = 0; i < 20; i++)
            {
                await Task.Yield();
                result.Predict(new Matrix<double>(1, 5));
                Assert.Same(outer, AiDotNetEngine.Current);
                Assert.Same(previous, ModelEngineLease.Current);
            }
        }
    }

    [Fact]
    public void CopiesKeepTheirEngineAliveUntilLastOperationFinishes()
    {
        var engine = new TrackingEngine();
        using var lease = ModelEngineLease.Create(engine, ownsEngine: true);
        using var result = Bind(lease, () => Assert.Same(engine, AiDotNetEngine.Current));
        using var copy = result.DeepCopy();
        using var updated = result.WithParameters(result.GetParameters());
        var outstanding = lease.Enter();
        lease.Dispose();
        result.Dispose();
        outstanding.Dispose();
        copy.Predict(new Matrix<double>(1, 5));
        copy.Dispose();
        updated.Predict(new Matrix<double>(1, 5));
        Assert.Equal(0, engine.DisposeCount);
        updated.Dispose();
        updated.Dispose();
        Assert.Equal(1, engine.DisposeCount);
        Assert.Throws<ObjectDisposedException>(() => lease.Retain());
    }

    [Fact]
    public void SequenceRetainsCleanupResourcesButCannotInvokeADisposedResult()
    {
        var caller = AiDotNetEngine.Current;
        var engine = new TrackingEngine();
        using var lease = ModelEngineLease.Create(engine, ownsEngine: true);
        using var result = Bind(lease, () => Assert.Same(engine, AiDotNetEngine.Current));
        using var session = result.BeginInferenceSession();
        using var sequence = session.CreateSequence();
        sequence.Predict(new Matrix<double>(1, 5));
        lease.Dispose();
        result.Dispose();
        Assert.Equal(0, engine.DisposeCount);
        Assert.Throws<ObjectDisposedException>(() => result.BeginInferenceSession());
        Assert.Throws<ObjectDisposedException>(() => session.CreateSequence());
        Assert.Throws<ObjectDisposedException>(() => sequence.Predict(new Matrix<double>(1, 5)));
        Assert.Throws<ObjectDisposedException>(sequence.Reset);
        sequence.Dispose();
        sequence.Dispose();
        Assert.Equal(1, engine.DisposeCount);
        Assert.Same(caller, AiDotNetEngine.Current);
    }

    [Fact]
    public void FailedWrapperCleanupStillReleasesOwnedBackendOnce()
    {
        var backend = new TrackingEngine();
        var lease = ModelEngineLease.Create(new ThrowingEngine(), ownsEngine: true, ownedBackend: backend);
        Assert.Throws<InvalidOperationException>(lease.Dispose);
        lease.Dispose();
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public void ActiveScopeRetainsEngineAndBackendEvenWhenTheOwnerIsReleased()
    {
        var engine = new TrackingEngine();
        var backend = new TrackingEngine();
        using var lease = ModelEngineLease.Create(engine, ownsEngine: true, ownedBackend: backend);
        var active = lease.Enter();
        lease.Dispose();
        Assert.Equal(0, engine.DisposeCount);
        Assert.Equal(0, backend.DisposeCount);
        active.Dispose();
        active.Dispose();
        Assert.Equal(1, engine.DisposeCount);
        Assert.Equal(1, backend.DisposeCount);
    }

    [Fact]
    public void TrainingOnlyUsesCpuForInferenceAndNeverClosesBorrowedEngine()
    {
        using var engine = new TrackingEngine();
        using var ambient = AiDotNetEngine.UseInCurrentContext(engine);
        using var lease = ModelEngineLease.Create(engine, ownsEngine: false);
        using var result = Bind(lease, () =>
        {
            Assert.IsType<CpuEngine>(AiDotNetEngine.Current);
            Assert.Null(ModelEngineLease.CurrentOptions);
        }, inference: false);
        result.Predict(new Matrix<double>(1, 5));
        Assert.Same(engine, AiDotNetEngine.Current);
        result.Dispose();
        lease.Dispose();
        Assert.Equal(0, engine.DisposeCount);
    }
}
