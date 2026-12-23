using System;
using System.Linq;
using AiDotNet.CausalDiscovery;
using AiDotNet.Enums;
using Newtonsoft.Json;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.CausalDiscovery;

/// <summary>Links, endpoint marks, saving and the summary graph of <see cref="LaggedCausalGraph{T}"/>.</summary>
public class LaggedCausalGraphTests
{
    private const EdgeEndpoint Tail = EdgeEndpoint.Tail;
    private const EdgeEndpoint Arrow = EdgeEndpoint.Arrow;
    private const EdgeEndpoint Circle = EdgeEndpoint.Circle;
    private const EdgeEndpoint Conflict = EdgeEndpoint.Conflict;

    [Fact]
    public void LaggedLinks_KeepDirectionLagAndSelfLinks()
    {
        var graph = new LaggedCausalGraph<double>(2, 2);
        graph.SetLink(0, 0, 1, 0.9, 0.001);
        graph.SetLink(1, 0, 2, -0.5);

        Assert.Equal((Tail, Arrow), graph.GetEndpoints(1, 0, 2));
        Assert.False(graph.HasLink(0, 1, 2));
        Assert.False(graph.HasLink(1, 0, 1));
        Assert.Null(graph.GetPValue(1, 0, 2));
        Assert.Equal(new[] { (0, 0, 1, 0.9, (double?)0.001), (1, 0, 2, -0.5, null) }, graph.GetLinks());
        Assert.Equal(0.0, graph.ToSummaryGraph().AdjacencyMatrix[0, 0]);
    }

    [Fact]
    public void ContemporaneousLink_WithoutDirection_ReadsFromBothSides()
    {
        var graph = new LaggedCausalGraph<double>(2, 0);
        graph.SetLink(1, 0, 0, 0.3, 0.02, Circle, Arrow);

        Assert.Equal((Circle, Arrow), graph.GetEndpoints(1, 0, 0));
        Assert.Equal((Arrow, Circle), graph.GetEndpoints(0, 1, 0));
        Assert.Equal(0.3, graph.GetWeight(0, 1, 0));
        Assert.Equal(2, graph.GetLinks().Count);

        // A directed link replaces it, and is stored from its cause even when written from its effect.
        graph.SetLink(0, 1, 0, 0.4, null, Arrow, Tail);
        Assert.Equal((Tail, Arrow), graph.GetEndpoints(1, 0, 0));
        Assert.False(graph.HasLink(0, 1, 0));

        // A second directed link is feedback; a link without direction replaces both.
        graph.SetLink(0, 1, 0, 0.2);
        Assert.Equal(CausalGraphKind.Cyclic, graph.ToSummaryGraph().Kind);
        graph.SetLink(1, 0, 0, 0.1, null, Conflict, Conflict);
        Assert.Equal((Conflict, Conflict), graph.GetEndpoints(0, 1, 0));
        Assert.Equal((Conflict, Conflict), graph.GetEndpoints(1, 0, 0));

        graph.SetLink(0, 1, 0, 0.0, null, Conflict, Conflict);
        Assert.Empty(graph.GetLinks());
    }

    [Fact]
    public void Summary_FeedbackOverTime_IsATwoCycleWithTheStrongestLinks()
    {
        var graph = new LaggedCausalGraph<double>(2, 3);
        graph.SetLink(0, 1, 1, 0.2);
        graph.SetLink(0, 1, 3, -0.6);
        graph.SetLink(1, 0, 2, 0.4);

        var summary = graph.ToSummaryGraph();
        Assert.Equal(CausalGraphKind.Cyclic, summary.Kind);
        Assert.Equal(-0.6, summary.AdjacencyMatrix[0, 1]);
        Assert.Equal(0.4, summary.AdjacencyMatrix[1, 0]);
    }

    [Theory]
    [InlineData(Conflict, Conflict, Circle, Circle, Conflict, Conflict, CausalGraphKind.Cpdag)]
    [InlineData(Circle, Arrow, Arrow, Arrow, Circle, Arrow, CausalGraphKind.Pag)]
    [InlineData(Tail, Tail, Tail, Tail, Tail, Tail, CausalGraphKind.Cpdag)]
    [InlineData(Arrow, Arrow, Conflict, Arrow, Conflict, Arrow, CausalGraphKind.Cpdag)]
    public void Summary_LinksWithoutDirection_AreMergedEndByEnd(EdgeEndpoint nowAt0, EdgeEndpoint nowAt1,
        EdgeEndpoint laterAt0, EdgeEndpoint laterAt1, EdgeEndpoint summaryAt0, EdgeEndpoint summaryAt1,
        CausalGraphKind kind)
    {
        var graph = new LaggedCausalGraph<double>(2, 2);
        graph.SetLink(0, 1, 0, 0.3, null, nowAt0, nowAt1);
        if (laterAt1 == Tail) graph.SetLink(0, 1, 1, 0.1);
        else graph.SetLink(0, 1, 1, 0.1, null, laterAt0, laterAt1);
        graph.SetLink(1, 0, 2, -0.7);

        var summary = graph.ToSummaryGraph();
        Assert.Equal((summaryAt0, summaryAt1), summary.GetEndpoints(0, 1));
        Assert.Equal((summaryAt1, summaryAt0), summary.GetEndpoints(1, 0));
        Assert.Equal(-0.7, summary.AdjacencyMatrix[0, 1]);
        Assert.Equal(-0.7, summary.AdjacencyMatrix[1, 0]);
        Assert.Equal(kind, summary.Kind);
        Assert.Empty(summary.GetParents(0));
        Assert.Empty(summary.GetParents(1));
    }

    [Fact]
    public void Serialization_KeepsEveryLink()
    {
        var graph = new LaggedCausalGraph<double>(3, 2, new[] { "a", "b", "c" });
        graph.SetLink(0, 0, 1, 1.0 / 3.0, 1e-300);
        graph.SetLink(2, 1, 0, -0.1, 0.05, Conflict, Conflict);
        graph.SetLink(1, 0, 0, 0.2);
        graph.SetLink(2, 0, 2, 0.7, null, Circle, Arrow);

        var restored = JsonConvert.DeserializeObject<LaggedCausalGraph<double>>(JsonConvert.SerializeObject(graph));
        Assert.NotNull(restored);
        if (restored is null) return;
        Assert.Equal(graph.FeatureNames, restored.FeatureNames);
        Assert.Equal(graph.MaxLag, restored.MaxLag);
        Assert.Equal(graph.GetLinks(), restored.GetLinks());
        foreach (var (source, target, lag, _, _) in graph.GetLinks())
            Assert.Equal(graph.GetEndpoints(source, target, lag), restored.GetEndpoints(source, target, lag));

        Assert.ThrowsAny<Exception>(
            () => JsonConvert.DeserializeObject<LaggedCausalGraph<double>>("{\"NumVariables\":2,\"MaxLag\":1}"));
    }

    [Fact]
    public void SetLink_RejectsImpossibleLinks()
    {
        var graph = new LaggedCausalGraph<float>(2, 1);
        Assert.Throws<ArgumentException>(() => graph.SetLink(0, 0, 0, 1.0));
        Assert.Throws<ArgumentException>(() => graph.SetLink(0, 1, 1, 1.0, null, Tail, Tail));
        Assert.Throws<ArgumentException>(() => graph.SetLink(0, 1, 1, 1.0, null, EdgeEndpoint.None, Arrow));
        Assert.Throws<ArgumentException>(() => graph.SetLink(0, 1, 1, double.NaN));
        Assert.Throws<ArgumentException>(() => graph.SetLink(0, 1, 1, 1e300));
        Assert.Throws<ArgumentOutOfRangeException>(() => graph.SetLink(0, 1, 1, 1.0, 1.5));
        Assert.Throws<ArgumentOutOfRangeException>(() => graph.SetLink(0, 1, 2, 1.0));
        Assert.Throws<ArgumentOutOfRangeException>(() => graph.HasLink(2, 0, 0));
        Assert.Empty(graph.GetLinks());
    }
}
