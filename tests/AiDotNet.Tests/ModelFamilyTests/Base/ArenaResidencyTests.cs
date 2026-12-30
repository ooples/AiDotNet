using System;
using System.Collections.Generic;
using AiDotNet.Attributes;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Helpers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// The arena-residency guard has to see what it claims to see: an engine result kept in a field
/// under an active arena is reported, owned storage and [Scratch] fields are not.
/// </summary>
public class ArenaResidencyTests
{
    private sealed class Holder
    {
        public Tensor<double>? Fitted;
        public List<Tensor<double>> Bases = new();
        public Dictionary<string, Tensor<double>> Named = new();
        [Scratch] public Tensor<double>? Workspace;
    }

    private static Tensor<double> EngineResult() =>
        AiDotNetEngine.Current.TensorAddScalar(new Tensor<double>(new[] { 64 }), 1.0);

    [Fact]
    public void ReportsEngineResultsKeptUnderAnArena()
    {
        var holder = new Holder();
        IReadOnlyList<string> hits;
        using (TensorArena.Create())
        {
            holder.Fitted = EngineResult();
            holder.Bases.Add(EngineResult());
            holder.Named["k"] = EngineResult();
            holder.Workspace = EngineResult();
            hits = ArenaResidency.Find(holder);
        }

        Assert.Contains("Holder.Fitted", hits);
        Assert.Contains("Holder.Bases[0]", hits);
        Assert.Contains("Holder.Named[k]", hits);
        Assert.DoesNotContain("Holder.Workspace", hits);
    }

    private sealed class ViewHolder
    {
        public Tensor<double>? View;
    }

    [Fact]
    public void ReportsAnArenaArrayBehindATransposedView()
    {
        var arenaView = new ViewHolder();
        var ownedView = new ViewHolder();
        IReadOnlyList<string> arenaHits;
        using (TensorArena.Create())
        {
            var source = AiDotNetEngine.Current.TensorAddScalar(new Tensor<double>(new[] { 8, 4 }), 1.0);
            arenaView.View = source.Transpose();
            arenaHits = ArenaResidency.Find(arenaView);
        }
        ownedView.View = new Tensor<double>(new double[32], new[] { 8, 4 }).Transpose();

        Assert.Contains("ViewHolder.View", arenaHits);
        Assert.Empty(ArenaResidency.Find(ownedView));
    }

    private sealed class CacheHolder
    {
        public System.Runtime.CompilerServices.ConditionalWeakTable<object, Tensor<double>> Cache = new();
    }

#if NET5_0_OR_GREATER
    [Fact]
    public void ReportsArenaValuesInAConditionalWeakTable()
    {
        var holder = new CacheHolder();
        var key = new object();
        IReadOnlyList<string> hits;
        using (TensorArena.Create())
        {
            holder.Cache.Add(key, EngineResult());
            hits = ArenaResidency.Find(holder);
        }

        Assert.Contains("CacheHolder.Cache[0]", hits);
        GC.KeepAlive(key);
    }
#endif

    [Fact]
    public void IgnoresOwnedAndSuspendedStorage()
    {
        var holder = new Holder();
        using (TensorArena.Create())
        {
            holder.Fitted = new Tensor<double>(new[] { 64 });
            using (TensorArena.Suspend())
                holder.Bases.Add(EngineResult());
            holder.Named["k"] = EngineResult().Clone();
        }

        Assert.Empty(ArenaResidency.Find(holder));
    }
}
