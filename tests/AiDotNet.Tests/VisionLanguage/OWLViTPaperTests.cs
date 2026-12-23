using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Segmentation;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.ComputerVision;
using AiDotNet.VisionLanguage.Grounding;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>OWL-ViT (Minderer et al. 2022) against Hugging Face's port set to the official code's details, and the parts of
/// the paper that the port leaves out.</summary>
public class OWLViTPaperTests
{
    [Fact(Timeout = 600000)]
    public async Task Network_MatchesTheReference_AndAfterOneSgdStep()
    {
        await Task.Yield();
        OwlReferenceData.CheckNetwork(objectness: false);
    }

    [Fact(Timeout = 120000)]
    public async Task Preprocessing_ResizesLikeTheOfficialCode()
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        foreach (var c in OwlReferenceData.Fixture().GetProperty("resize").EnumerateArray())
        {
            int h = c.GetProperty("height").GetInt32(), w = c.GetProperty("width").GetInt32(), side = Math.Max(h, w), size = c.GetProperty("size").GetInt32();
            var image = new Tensor<double>(EastReferenceTests.Uniforms("resize", 3 * h * w), new[] { 3, h, w });
            var padded = Tensor<double>.CreateDefault(new[] { 1, 3, side, side }, 0.5);
            for (int k = 0; k < 3; k++)
                for (int y = 0; y < h; y++)
                    for (int x = 0; x < w; x++) padded[0, k, y, x] = image[k, y, x];
            OwlReferenceData.Close(OwlReferenceData.Numbers(c.GetProperty("values")),
                SpatialResampling.ResizeSkimageLinear(engine, padded, size, size).ToArray(), 1e-9, $"{h}x{w}");
        }
    }

    [Theory]
    [InlineData("A photo of a T-shirt, size: XL!", "a photo of a t-shirt size xl")]
    [InlineData("  two   red--cars. ", "two red-cars")]
    [InlineData("caf\u00e9", "caf")]
    [InlineData("?!", "")]
    public void Queries_AreWrittenInTheOfficialForm(string phrase, string expected)
        => Assert.Equal(expected, OwlQueries.Canonical(phrase));

    [Fact]
    public void Queries_HaveAStartAndAnEnd_AndLongOnesAreCut()
    {
        var queries = new OwlQueries(OwlReferenceData.Letters(), 60, 6);
        var (ids, ends) = queries.Encode(new[] { "ab c", "abcdefgh" });
        // Letters are 0-25, letters that end a word 26-51, start 52, end 53.
        Assert.Equal(new double[] { 52, 0, 27, 28, 53, 0, 52, 0, 1, 2, 3, 53 }, ids);
        Assert.Equal(new double[] { 4, 11 }, ends);
    }

    [Fact]
    public void Defaults_AreThePapersB32Model()
    {
        var c = new OWLViTOptions().NetworkConfiguration;
        Assert.Equal((768, 32, 768, 12, 12, 3072), (c.Vision.ImageSize, c.Vision.PatchSize, c.Vision.Hidden, c.Vision.Layers, c.Vision.Heads, c.Vision.Intermediate));
        Assert.Equal((49408, 16, 512, 12, 8, 2048, 512), (c.VocabSize, c.QueryLength, c.TextHidden, c.TextLayers, c.TextHeads, c.TextIntermediate, c.ProjectionDim));
        Assert.False(c.Objectness);
        Assert.Equal(80, new OWLViTOptions().TrainingPromptTemplates.Length);
        Assert.Equal(7, new OWLViTOptions().PromptTemplates.Length);
    }

    [Fact(Timeout = 600000)]
    public async Task WithoutATokenizer_WordsSayWhatIsMissing_AndImagesStillWork()
    {
        await Task.Yield();
        var options = OwlReferenceData.Small(new OWLViTOptions());
        options.Tokenizer = null;
        using var model = new OWLViT<double>(OwlReferenceData.Architecture(), options);
        Assert.Equal(new[] { 16, 24 }, model.EncodeImage(OwlReferenceData.Image()).Shape.ToArray());
        Assert.Contains("Tokenizer", Assert.Throws<InvalidOperationException>(() => model.Ground(OwlReferenceData.Image(), "cat")).Message);
    }

    [Fact(Timeout = 600000)]
    public async Task Detections_AreFractionsOfTheOriginalImage()
    {
        await Task.Yield();
        var options = OwlReferenceData.Small(new OWLViTOptions());
        options.ConfidenceThreshold = 0;
        using var model = new OWLViT<double>(OwlReferenceData.Architecture(), options);
        // The untrained model predicts the grid itself. A 32 x 64 image fills the upper half of the square, so its
        // detections are twice as tall in fractions of the image as in fractions of the square.
        var wide = model.Ground(OwlReferenceData.Image(height: 32), "cat");
        Assert.Equal(16, wide.Count);
        Assert.All(wide, d => Assert.Equal(2.0, (d.Y2 - d.Y1) / (d.X2 - d.X1), 6));
        Assert.Equal(6, model.DetectObjects(OwlReferenceData.Image(), new[] { "cat", "dog" }).Shape[1]);
        Assert.Equal(5, model.GroundText(OwlReferenceData.Image(), "cat").Shape[1]);

        var like = model.FindLike(OwlReferenceData.Image(), OwlReferenceData.Image(8), new GroundingBox("toy", 0.1, 0.1, 0.4, 0.4));
        Assert.All(like, d => Assert.Equal("toy", d.Phrase));
        Assert.Throws<ArgumentException>(() => model.FindLike(OwlReferenceData.Image(), OwlReferenceData.Image(8)));
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsOnSamples_AndTheModelSurvivesSavingAndCloning()
    {
        await Task.Yield();
        using var model = new OWLViT<double>(OwlReferenceData.Architecture(), OwlReferenceData.Small(new OWLViTOptions()));
        using var blank = new OWLViT<double>(OwlReferenceData.Architecture(), OwlReferenceData.Small(new OWLViTOptions()));
        OwlReferenceData.CheckBuilder(model, blank);
        Assert.Throws<NotSupportedException>(() => model.Train(OwlReferenceData.Image(), OwlReferenceData.Image()));
    }

    [Fact(Timeout = 600000)]
    public async Task BoxesThatOverlap_BecomeOneObjectWithBothNames()
    {
        await Task.Yield();
        using var model = new OWLViT<double>(OwlReferenceData.Architecture(), OwlReferenceData.Small(new OWLViTOptions()));
        var image = OwlReferenceData.Image();
        double Loss(double right) => model.EvaluateGroundingLoss(image, "cat . pet", new[]
        {
            new GroundingBox("cat", 0.2, 0.3, 0.6, 0.7), new GroundingBox("pet", 0.2, 0.3, right, 0.7),
        });
        double one = Loss(0.6);
        Assert.Equal(one, Loss(0.61), 12);          // overlap 0.98: the first box stands for both
        Assert.NotEqual(one, Loss(0.7), 6);         // overlap 0.8: two objects
    }
}
