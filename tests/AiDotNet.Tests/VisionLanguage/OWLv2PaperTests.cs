using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.VisionLanguage.Grounding;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>OWLv2 (Minderer et al. 2023) against Hugging Face's port set to the official code's details, and its
/// self-training as the paper describes it.</summary>
public class OWLv2PaperTests
{
    [Fact(Timeout = 600000)]
    public async Task Network_MatchesTheReference_AndAfterOneSgdStep()
    {
        await Task.Yield();
        OwlReferenceData.CheckNetwork(objectness: true);
    }

    [Fact]
    public void Defaults_AreThePapersClipL14Model()
    {
        var options = new OWLv2Options();
        var c = OWLv2<double>.Configured(options.NetworkConfiguration, options);
        Assert.Equal((1008, 14, 1024, 24, 16, 4096), (c.Vision.ImageSize, c.Vision.PatchSize, c.Vision.Hidden, c.Vision.Layers, c.Vision.Heads, c.Vision.Intermediate));
        Assert.Equal((768, 12, 12, 3072, 768), (c.TextHidden, c.TextLayers, c.TextHeads, c.TextIntermediate, c.ProjectionDim));
        Assert.True(c.Objectness);
        Assert.Equal((0.5, 512), (c.TokenDropRate, c.InstanceTopK));
        Assert.Empty(new OWLv2Options().TrainingPromptTemplates);
    }

    [Fact]
    public void CaptionQueries_AreItsRunsOfWords_WithoutGenericWordsAndStopWordsAlone()
    {
        // "photo" is generic; "of" and "the" alone say nothing.
        Assert.Equal(new[] { "of the red", "of the red cat", "the red", "the red cat", "red", "red cat", "cat" },
            OwlCaptionQueries.Of("Photo of the red cat", 300, 10));
        Assert.Equal(new[] { "red", "cat" }, OwlCaptionQueries.Of("red cat", 300, 1));
        Assert.Equal(2, OwlCaptionQueries.Of("red cat", 2, 10).Count);
        Assert.Empty(OwlCaptionQueries.Of("stock photo of the", 300, 10));
    }

    [Fact(Timeout = 600000)]
    public async Task PseudoLabel_TurnsACaptionIntoATrainingSample()
    {
        await Task.Yield();
        using var annotator = new OWLViT<double>(OwlReferenceData.Architecture(), OwlReferenceData.Small(new OWLViTOptions()));
        var options = OwlReferenceData.Small(new OWLv2Options());
        options.PseudoLabelThreshold = options.PseudoLabelImageThreshold = 0;
        using var model = new OWLv2<double>(OwlReferenceData.Architecture(), options);
        var sample = model.PseudoLabel(annotator, OwlReferenceData.Image(), "photo of a red cat");
        Assert.NotNull(sample);
        if (sample is null) return;
        Assert.Contains("red cat", sample.Caption);
        Assert.NotEmpty(sample.Boxes);
        Assert.True(model.Train(sample) > 0);

        var strict = OwlReferenceData.Small(new OWLv2Options());
        strict.PseudoLabelImageThreshold = 1.01;
        using var none = new OWLv2<double>(OwlReferenceData.Architecture(), strict);
        Assert.Null(none.PseudoLabel(annotator, OwlReferenceData.Image(), "red cat"));
        Assert.Null(none.PseudoLabel(annotator, OwlReferenceData.Image(), "stock photo"));
    }

    [Fact(Timeout = 600000)]
    public async Task Builder_TrainsOnSamples_AndTheModelSurvivesSavingAndCloning()
    {
        await Task.Yield();
        OWLv2Options Options()
        {
            var options = OwlReferenceData.Small(new OWLv2Options());
            options.InstanceTopK = 5;
            return options;
        }
        using var model = new OWLv2<double>(OwlReferenceData.Architecture(), Options());
        using var blank = new OWLv2<double>(OwlReferenceData.Architecture(), Options());
        OwlReferenceData.CheckBuilder(model, blank);
        Assert.NotNull(model.FindLike(OwlReferenceData.Image(), OwlReferenceData.Image(8)));
    }
}
