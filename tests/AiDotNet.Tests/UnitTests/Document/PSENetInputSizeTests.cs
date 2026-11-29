using AiDotNet.Document.OCR.TextDetection;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// PSENet is fully convolutional, so a page smaller than the architecture's 640 pixels is a valid input. The layer-shape
/// walk pinned every layer's spatial size from the architecture, and max pooling (which declares no coarse shape relation)
/// kept claiming [64, 159, 159]: the training forward on a 128-pixel page threw while Predict on the same page worked.
/// </summary>
public sealed class PSENetInputSizeTests
{
    private const int KernelCount = 7;

    private static Tensor<double> Page(int size)
    {
        var page = new Tensor<double>(new[] { 1, 3, size, size });
        for (int i = 0; i < page.Length; i++) page[i] = (i % 13) / 13.0;
        return page;
    }

    [Fact]
    public void TrainingForward_OnAPageSmallerThanTheArchitecture_Runs()
    {
        using var model = new PSENet<double>();

        var output = model.ForwardPreparedForTraining(Page(128));

        Assert.Equal(4, output.Rank);
        Assert.Equal(KernelCount, output.Shape[1]);
    }

    [Fact]
    public void TrainingForward_AndPredict_AgreeOnTheOutputShape()
    {
        using var training = new PSENet<double>();
        using var inference = new PSENet<double>();

        var trained = training.ForwardPreparedForTraining(Page(128));
        var predicted = inference.Predict(Page(128));

        Assert.Equal(predicted.Shape.ToArray(), trained.Shape.ToArray());
    }
}
