using AiDotNet.ComputerVision.OCR;
using AiDotNet.ComputerVision.OCR.EndToEnd;
using AiDotNet.Tensors;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ModelFamilyTests.NeuralNetworks;

/// <summary>
/// Manual test scaffold for <see cref="DocumentReader{T}"/> (LayoutLMv3-derived
/// document OCR + layout analysis pipeline). Unlike the standard NN models,
/// DocumentReader is a composite — its <c>Predict</c> override returns the
/// preprocessed image and the real OCR work lives in <c>ReadDocument</c> —
/// so it doesn't fit any of the NN-invariant test bases that exercise
/// gradient flow, parameter changes, or training loops. The auto-generator
/// can't construct one because the only ctor requires an
/// <see cref="OCROptions{T}"/>; with cluster 5(a)'s generator awareness in
/// place, the runtime-throwing stub no longer gets emitted, so this manual
/// scaffold is what surfaces real coverage for the model.
/// </summary>
public class DocumentReaderTests
{
    private static DocumentReader<double> CreateReader()
    {
        // Defaults match the original DocumentReader.cs:53 — DBNet detector
        // with the lower confidence threshold (0.3) tuned for clean
        // documents, CRNN recognizer for the recognition pass.
        var options = new OCROptions<double>
        {
            Mode = OCRMode.Document,
        };
        return new DocumentReader<double>(options);
    }

    /// <summary>
    /// Construction smoke: the composite must initialize without throwing.
    /// Covers the DBNet detection-options wiring + CRNN/TrOCR factory
    /// switch in the ctor (DocumentReader.cs:53-72).
    /// </summary>
    [Fact]
    public void Constructor_DefaultOptions_DoesNotThrow()
    {
        var reader = CreateReader();
        Assert.NotNull(reader);
        Assert.Contains("DocumentReader", reader.Name);
        // Behavioural assertions: a freshly-constructed reader must be
        // immediately usable for Predict (no LoadModel call required) and
        // expose the family-standard Name format. A regression that
        // breaks default-ctor inference would surface here.
        var probe = new Tensor<double>([1, 3, 32, 32]);
        var output = reader.Predict(probe);
        Assert.NotNull(output);
        Assert.Equal(2, output.Rank);
        Assert.Equal(6, output.Shape[1]);
    }

    /// <summary>
    /// Predict contract (#2988 item 8): <c>DocumentReader.Predict</c> runs the full ReadDocument pipeline and returns
    /// one row per recognized word, <c>[words, 6]</c> (confidence, text length, x1, y1, x2, y2), like
    /// <c>SceneTextReader.Predict</c>. It used to return the preprocessed input image without running a network.
    /// Running the pipeline also shapes the sub-models, so GetParameters works afterwards.
    /// </summary>
    [Fact]
    public void Predict_RunsThePipeline_AndReturnsWordRows()
    {
        var reader = CreateReader();
        var image = new Tensor<double>([1, 3, 64, 64]);
        var r = AiDotNet.Tensors.Helpers.RandomHelper.CreateSeededRandom(1);
        for (int i = 0; i < image.Length; i++)
            image[i] = r.NextDouble() * 255.0;

        var output = reader.Predict(image);

        Assert.Equal(2, output.Rank);
        Assert.Equal(6, output.Shape[1]);
        for (int i = 0; i < output.Length; i++)
            Assert.False(double.IsNaN(output[i]) || double.IsInfinity(output[i]));
        Assert.NotNull(reader.GetParameters());
    }

    /// <summary>
    /// Train contract (#2988 item 8): the detector and recognizer need different targets, so Train throws
    /// <see cref="NotSupportedException"/> instead of silently discarding the data.
    /// </summary>
    [Fact]
    public void Train_IsNotSupported()
    {
        var reader = CreateReader();
        Assert.Throws<NotSupportedException>(() =>
            reader.Train(new Tensor<double>([1, 3, 16, 16]), new Tensor<double>([1, 6])));
    }
}
