using AiDotNet.Document.Options;
using AiDotNet.Document.PixelToSequence;
using AiDotNet.Tensors.LinearAlgebra;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// Nougat's own parts: an output layer apart from the word embeddings, AdamW with its schedule, margins, the rule for repeating text and
/// the text clean-up, against tools/reference-data/donut_reference.py. <see cref="DonutPaperTests"/> covers the network it shares.
/// </summary>
public sealed class NougatPaperTests
{
    public NougatPaperTests() => TestModuleInitializer.EnsureInitialized();

    [Fact]
    public void ScoresTextAndTheDefaultOptimizersSteps_MatchTheOfficialCode()
    {
        var options = Small();
        options.LearningRate = DonutPaperTests.Number("peak");
        options.FinalLearningRate = DonutPaperTests.Number("last");
        options.LearningRateDecay = DonutPaperTests.Number("factor");
        options.LearningRateDecaySteps = (int)DonutPaperTests.Number("every");
        options.WeightDecay = DonutPaperTests.Number("decay");
        using var model = new Nougat<double>(DonutPaperTests.Architecture(), options);
        DonutPaperTests.Load(model, tied: false);
        DonutPaperTests.AssertClose("untied_scores", model.Predict(DonutPaperTests.Pages()));
        Assert.Equal(DonutPaperTests.Expected("untied_written").Select(v => (int)v), model.GenerateTokens(DonutPaperTests.FirstPage()));
        for (int step = 0; step < 3; step++)
        {
            model.Train(DonutPaperTests.Pages(), DonutPaperTests.Texts());
            DonutPaperTests.AssertClose($"nougat_loss_{step}", model.GetLastLoss());
        }
        DonutPaperTests.AssertClose("nougat_scores", model.Predict(DonutPaperTests.Pages()));
    }

    [Fact]
    public void Margins_AreCutLikeTheOfficialCode()
    {
        // The fixture holds bytes as [H, W, C].
        double[] bytes = DonutPaperTests.Value(DonutPaperTests.Fixture.Value, "bytes").Select(v => (double)v).ToArray();
        var page = new Tensor<double>(new[] { 1, 3, 14, 11 });
        for (int i = 0; i < 14 * 11; i++)
            for (int c = 0; c < 3; c++) page[0, c, i / 11, i % 11] = bytes[(i * 3) + c];
        int[] box = DonutPaperTests.Expected("margins").Select(v => (int)v).ToArray();   // Left, top, width, height.
        var cut = DonutModelBase<double>.CutMargins(page, 255);
        Assert.Equal(new[] { 1, 3, box[3], box[2] }, cut.Shape.ToArray());
        Assert.Equal(page[0, 1, box[1], box[0]], cut[0, 1, 0, 0]);
        var flat = Tensor<double>.CreateDefault(new[] { 1, 3, 4, 5 }, 1.0);
        Assert.Equal(new[] { 1, 3, 4, 5 }, DonutModelBase<double>.CutMargins(flat, 1.0).Shape.ToArray());
    }

    [Fact]
    public void RepeatingText_IsStoppedAndCutLikeTheOfficialCode()
    {
        double[][] series = DonutPaperTests.Value(DonutPaperTests.Fixture.Value, "series").Select(row => row.Select(v => (double)v).ToArray()).ToArray();
        Assert.Equal(DonutPaperTests.Expected("stops").Select(v => (int)v), series.Select(scores =>
        {
            var stop = Nougat<double>.RepetitionStop();
            int read = 0;
            foreach (double score in scores)
            {
                read++;
                if (stop(score)) break;
            }
            return read;
        }));
        Assert.Equal(DonutPaperTests.Expected("kept").Select(v => (int)v), series.Select(Nougat<double>.LengthBeforeRepetition));
    }

    [Fact]
    public void WrittenText_IsCleanedLikeTheOfficialCode()
    {
        string[] texts = DonutPaperTests.Strings(DonutPaperTests.Fixture.Value, "written_texts");
        JToken expected = DonutPaperTests.Value(DonutPaperTests.Fixture.Value, "expected");
        string[] cleaned = DonutPaperTests.Strings(expected, "cleaned"), markdown = DonutPaperTests.Strings(expected, "markdown");
        for (int i = 0; i < texts.Length; i++)
        {
            string text = NougatText.Clean(texts[i]);
            Assert.Equal(cleaned[i], text);
            Assert.Equal(markdown[i], NougatText.ForMarkdown(text));
        }
        Assert.Equal(new[] { @"\(a\)", @"\[b = c\]", "$d$" }, Nougat<double>.Equations(@"Let \(a\) be" + "\n" + @"\[b = c\] or $d$."));
    }

    [Fact]
    public void Pages_AreReadAndOtherQuestionsRefused()
    {
        var options = Small();
        using var model = new Nougat<double>(DonutPaperTests.Architecture(), options, DonutPaperTests.Tokenizer());
        DonutPaperTests.Load(model, tied: false);
        var page = DonutPaperTests.FirstPage();
        string text = model.ParseAcademicDocument(page);
        Assert.Contains("total", text);
        Assert.Equal(text, model.AnswerQuestion(page, "Convert to Markdown").Answer);
        Assert.Throws<NotSupportedException>(() => model.AnswerQuestion(page, "What is the total?"));
        Assert.StartsWith(text, model.ParseAcademicDocument(new[] { page, page }));
        Assert.Empty(model.ExtractEquations(page));
        var field = Assert.Single(model.ExtractFields(page, new[] { "Date" }));
        Assert.Equal(0.0, field.Value.ConfidenceValue);
    }

    [Fact]
    public void Defaults_AreTheBaseModelAndThePapersSettings()
    {
        var o = new NougatOptions();
        Assert.Equal((896, 672, 4, 128, 7), (o.ImageHeight, o.ImageWidth, o.PatchSize, o.EmbedDim, o.WindowSize));
        Assert.Equal((1024, 4096, 16, 10, 50000, 4096, false), (o.HiddenDim, o.FeedForwardDim, o.NumHeads, o.NumDecoderLayers, o.VocabSize, o.MaxSequenceLength, o.TieWordEmbeddings));
        Assert.Equal((5e-5, 0.9996, 15, 7.5e-6, 0.01, 0.5), (o.LearningRate, o.LearningRateDecay, o.LearningRateDecaySteps, o.FinalLearningRate, o.WeightDecay, o.MaxGradNorm));
        Assert.True(o.CropMargins && o.StopOnRepetition && o.FixMarkdown && o.RandomPadding);
        o.Validate();
    }

    [Fact]
    public void SavedAndClonedModels_GiveTheSameScores()
    {
        using var model = new Nougat<double>(DonutPaperTests.Architecture(), Small());
        double[] own = model.Predict(DonutPaperTests.Pages()).ToArray();
        using var clone = Assert.IsType<Nougat<double>>(model.Clone());
        Assert.Equal(own, clone.Predict(DonutPaperTests.Pages()).ToArray());
        using var loaded = new Nougat<double>(DonutPaperTests.Architecture(), Small());
        loaded.Deserialize(model.Serialize());
        Assert.Equal(own, loaded.Predict(DonutPaperTests.Pages()).ToArray());
    }

    private static NougatOptions Small()
    {
        var options = DonutPaperTests.Shrink(new NougatOptions());
        options.CropMargins = false;
        return options;
    }
}
