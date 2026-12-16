using System;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using AiDotNet.Document;
using AiDotNet.Document.Analysis.PageSegmentation;
using AiDotNet.Document.GraphBased;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// Issue #2949: reading order must follow the page geometry. Regions on one text line (vertical overlap of at
/// least half the smaller height) are read left to right, lines top to bottom, wherever the line falls on the page.
/// </summary>
public class DocumentReadingOrderGeometryTests
{
    private static IReadOnlyList<int> DocBankOrder(params double[][] boxes)
    {
        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 224, inputWidth: 224, inputDepth: 3, outputSize: 13);
        var db = new DocBank<double>(arch);
        var regions = boxes.Select(b => new DocumentRegion<double> { BoundingBox = new Vector<double>(b), Confidence = 1.0 }).ToList();
        var method = typeof(DocBank<double>).GetMethod("ComputeReadingOrder", BindingFlags.NonPublic | BindingFlags.Instance);
        Assert.NotNull(method);
        var result = method?.Invoke(db, new object[] { regions });
        return Assert.IsAssignableFrom<IReadOnlyList<int>>(result);
    }

    [Fact]
    public void DocBank_SameLineWordsAcrossABandMidpoint_AreReadLeftToRight()
    {
        // The issue's pair: centres 75 and 72 straddle the old 50 px band midpoint (75 rounded to 100, 72 to 50),
        // but the boxes overlap vertically for 8 of their 10 and 12 pixels, so they are one line.
        var order = DocBankOrder(
            new double[] { 10, 70, 60, 80 },    // left word
            new double[] { 100, 66, 150, 78 }); // right word
        Assert.Equal(new[] { 0, 1 }, order);
    }

    [Fact]
    public void DocBank_LinesAreReadTopToBottomAndLeftToRightWithinALine()
    {
        var order = DocBankOrder(
            new double[] { 200, 40, 260, 52 },  // line 2, right
            new double[] { 10, 10, 80, 22 },    // line 1, left
            new double[] { 20, 41, 90, 53 },    // line 2, left
            new double[] { 120, 12, 190, 23 }); // line 1, right
        Assert.Equal(new[] { 1, 3, 2, 0 }, order);
    }

    [Fact]
    public void GeometricReadingOrder_BoxesOverlappingLessThanHalf_AreSeparateLines()
    {
        // Overlap 2 px of heights 10 and 10 (< 5): the lower box is a new line even though it is further left.
        var boxes = new double[] { 100, 0, 150, 10, 0, 8, 50, 18 };
        Assert.Equal(new[] { 0, 1 }, DocumentTensorOps.GeometricReadingOrder(boxes, 2));
    }

    private static LayoutGraph<double> NewLayoutGraph() => new(new NeuralNetworkArchitecture<double>(
            inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 4, inputWidth: 8, outputSize: 4),
        new LayoutGraphOptions { NodeDim = 8, EdgeDim = 8, GraphLayers = 1, NumClasses = 4, MaxNodes = 8 });

    [Fact]
    public void LayoutGraph_DetectReadingOrderOfALayout_FollowsTheBoxesNotTheDetectionIndex()
    {
        using var lg = NewLayoutGraph();
        var layout = new DocumentLayoutResult<double>
        {
            Regions = new List<LayoutRegion<double>>
            {
                new() { Index = 0, BoundingBox = new Vector<double>(new double[] { 10, 900, 500, 950 }), Confidence = 1.0 }, // footer
                new() { Index = 1, BoundingBox = new Vector<double>(new double[] { 10, 10, 500, 60 }), Confidence = 1.0 },   // title
            }
        };

        var ordered = lg.DetectReadingOrder(layout).OrderedElements
            .OrderBy(e => e.ReadingOrderPosition).Select(e => e.ElementIndex).ToArray();
        Assert.Equal(new[] { 1, 0 }, ordered);
    }

    [Fact]
    public void LayoutGraph_PredictedReadingOrder_IsTheGeometricOrderOfTheNodes()
    {
        // Node 0 is lowest on the page, node 2 highest: the order is 2, 1, 0, not the node order 0, 1, 2.
        using var lg = NewLayoutGraph();
        var logits = new Tensor<double>(new[] { 3, 4 }, new Vector<double>(new[] { 1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0 }));
        var boxes = new Tensor<double>(new[] { 3, 4 }, new Vector<double>(new[]
        {
            0.1, 0.7, 0.9, 0.8,
            0.1, 0.4, 0.9, 0.5,
            0.1, 0.1, 0.9, 0.2,
        }));

        var order = lg.PredictReadingOrder(logits, boxes);
        Assert.Equal(new[] { 2, 1, 0 }, order.Select(e => e.ElementIndex).ToArray());
        Assert.Equal(new[] { 0, 1, 2 }, order.Select(e => e.ReadingOrderPosition).ToArray());
    }
}
