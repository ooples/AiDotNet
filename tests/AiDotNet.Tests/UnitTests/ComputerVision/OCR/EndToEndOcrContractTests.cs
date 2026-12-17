using AiDotNet.ComputerVision.OCR;
using AiDotNet.ComputerVision.OCR.EndToEnd;
using AiDotNet.ComputerVision.OCR.Recognition;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.ComputerVision.OCR;

/// <summary>
/// Regression tests for issue #2988 item 8: narrow crops are padded to a minimum recognition width, and the
/// end-to-end readers reject Train instead of discarding the data.
/// </summary>
public class EndToEndOcrContractTests
{
    private static Tensor<double> Crop(int h, int w)
    {
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(h * 100 + w);
        var t = new Tensor<double>(new[] { 1, 3, h, w });
        for (int i = 0; i < t.Length; i++) t[i] = r.NextDouble() * 255.0;
        return t;
    }

    [Theory]
    [InlineData(32, 6)]
    [InlineData(40, 4)]
    [InlineData(32, 1)]
    public void CRNN_RecognizesNarrowCrops(int h, int w)
    {
        // Both used to throw inside the CNN (the width collapsed below the kernel / pool size).
        var crnn = new CRNN<double>(new OCROptions<double> { RecognitionHeight = 32, MaxRecognitionWidth = 64, CharacterSet = "0123456789", RandomSeed = 1 });
        var ex = Record.Exception(() => crnn.RecognizeText(Crop(h, w)));
        Assert.Null(ex);
    }

    [Fact]
    public void PadWidthReplicate_RepeatsTheLastColumn()
    {
        var t = new Tensor<double>(new[] { 1, 1, 2, 2 });
        t[0] = 1; t[1] = 2; t[2] = 3; t[3] = 4;
        var padded = OCRBase<double>.PadWidthReplicate(t, 4);
        Assert.Equal(new[] { 1, 1, 2, 4 }, padded.Shape.ToArray());
        double[] expected = { 1, 2, 2, 2, 3, 4, 4, 4 };
        for (int i = 0; i < expected.Length; i++) Assert.Equal(expected[i], padded[i]);
    }

    [Fact]
    public void SceneTextReader_Train_IsNotSupported()
    {
        var reader = new SceneTextReader<double>(new OCROptions<double>());
        Assert.Throws<NotSupportedException>(() => reader.Train(Crop(32, 32), new Tensor<double>(new[] { 1, 6 })));
    }
}
