using AiDotNet.NeuralNetworks.Metrics;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Metrics;

/// <summary>
/// Regression test for issue #2909 item 4: a valid ground-truth pixel whose prediction is out of range is a miss
/// (false negative) for its class, as in mmsegmentation's intersect_and_union.
/// </summary>
public class SegmentationMetricsInvalidPredictionTests
{
    private static readonly int[] Gt = { 0, 0, 0, 1, 1, 2, 2, 3, 255 };
    private static readonly int[] Pred = { 0, 255, 0, 1, 1, 2, 255, 3, 1 };

    [Fact(Timeout = 60000)]
    public async Task OutOfRangePredictions_CountAsFalseNegatives()
    {
        await Task.Yield();

        // class 0: TP 2, FN 1 (invalid); class 1: TP 2; class 2: TP 1, FN 1 (invalid); class 3: TP 1.
        var perClass = SegmentationMetrics<double>.PerClassIoU(Pred, Gt, 4, 255);
        Assert.Equal(2.0 / 3.0, perClass[0], 12);
        Assert.Equal(1.0, perClass[1], 12);
        Assert.Equal(0.5, perClass[2], 12);
        Assert.Equal(1.0, perClass[3], 12);

        Assert.Equal((2.0 / 3.0 + 1.0 + 0.5 + 1.0) / 4.0, SegmentationMetrics<double>.MeanIoU(Pred, Gt, 4, 255), 12);

        var recall = SegmentationMetrics<double>.Recall(Pred, Gt, 4, 255);
        Assert.Equal(2.0 / 3.0, recall[0], 12);
        Assert.Equal(0.5, recall[2], 12);

        // Precision is unaffected: an out-of-range prediction is not a prediction of any class.
        var precision = SegmentationMetrics<double>.Precision(Pred, Gt, 4, 255);
        Assert.Equal(1.0, precision[0], 12);
        Assert.Equal(1.0, precision[2], 12);

        // Consistent with Accuracy, which already counted these pixels as wrong: 6 of 8 valid pixels correct.
        Assert.Equal(6.0 / 8.0, SegmentationMetrics<double>.Accuracy(Pred, Gt, 255), 12);
    }
}
