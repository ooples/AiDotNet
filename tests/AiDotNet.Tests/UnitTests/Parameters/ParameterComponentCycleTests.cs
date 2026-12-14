using System;
using AiDotNet.Diffusion.ThreeD;
using AiDotNet.Interfaces;
using AiDotNet.Models.Parameters;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Parameters;

/// <summary>
/// A parameter component graph that leads back to its own owner must fail as an ordinary exception, not
/// recurse until the stack overflows and the process dies.
/// </summary>
public class ParameterComponentCycleTests
{
    /// <summary>
    /// The reduced repro: DreamFusion defaulted its 2D prior to <c>this</c>, the generated registrar put that
    /// field on the model's own parameter surface, and the first parameter query recursed forever.
    /// </summary>
    [Fact]
    public void DreamFusion_DefaultConstruction_HasAFiniteParameterSurface()
    {
        var model = new DreamFusionModel<float>();

        // Describe-only: walks the whole component graph without allocating any weights.
        var layout = model.ParameterLayout;

        Assert.True(layout.ParameterCount > 0);
    }

    [Fact]
    public void Registry_ComponentThatLeadsBackToItsOwner_ThrowsInsteadOfOverflowing()
    {
        var registry = new ParameterComponentRegistry<double>();
        registry.Register("owner/loop", new LoopBackSource(registry));

        var ex = Assert.Throws<InvalidOperationException>(() => registry.PrepareParameterSurface(ParameterSurfaceIntent.Read));
        Assert.Contains("owner/loop", ex.Message);
        Assert.Contains("cycle", ex.Message);

        // Every surface read takes the same walk.
        Assert.Throws<InvalidOperationException>(() => registry.ParameterLayout);
    }

    [Fact]
    public void Registry_AfterACycleIsReported_IsNotLeftMarkedAsPreparing()
    {
        var registry = new ParameterComponentRegistry<double>();
        var loop = new LoopBackSource(registry);
        registry.Register("owner/loop", loop);
        Assert.Throws<InvalidOperationException>(() => registry.PrepareParameterSurface(ParameterSurfaceIntent.Read));

        // Break the loop: the same registry must prepare normally, so the guard was cleared on the way out.
        loop.Detach();
        registry.PrepareParameterSurface(ParameterSurfaceIntent.Read);
        Assert.Equal(1, registry.ParameterCount);
    }

    /// <summary>A component whose preparation prepares the registry that owns it.</summary>
    private sealed class LoopBackSource : IParameterSource<double>, IParameterSurfaceLifecycle
    {
        private ParameterComponentRegistry<double>? _owner;
        private Vector<double> _values = new(new[] { 1.5 });

        public LoopBackSource(ParameterComponentRegistry<double> owner) => _owner = owner;

        public void Detach() => _owner = null;

        public long ParameterCount => _values.Length;

        public Vector<double> GetParameters() => _values;

        public void SetParameters(Vector<double> parameters) => _values = parameters;

        public void PrepareParameterSurface(ParameterSurfaceIntent intent) => _owner?.PrepareParameterSurface(intent);
    }
}
