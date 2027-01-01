using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.VoiceCloning;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public sealed class MetaVoiceCodebookTests
{
    [Theory]
    [InlineData(512)]
    [InlineData(1024)]
    [InlineData(1025)]
    public async Task BuilderTrainsAndClonesWithConfiguredTokenRanges(int size)
    {
        var options = new MetaVoice1BOptions
        {
            CodebookSize = size,
            FirstStageDim = 8, NumFirstStageLayers = 2, NumHeads = 2, FirstStageContext = 16,
            SecondStageDim = 8, NumSecondStageLayers = 2, SecondStageHeads = 2, SecondStageContext = 16,
            SpeakerHiddenDim = 8, SpeakerEmbeddingDim = 3, SpeakerMelChannels = 5, SwiGLUMultipleOf = 4,
            MaximumNewTokens = 5, FirstStageTopP = 1, TrainingDropout = 0, FineTuneLastBlocks = 1
        };
        var model = new MetaVoice1B<float>(new NeuralNetworkArchitecture<float>(
            InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 4, outputSize: 640)
            { RandomSeed = 2294 }, options);
        options.CodebookSize = size + 17;
        Assert.Equal(size, Assert.IsType<MetaVoice1BOptions>(model.GetOptions()).CodebookSize);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(model);
        var domain = model.GetInputDomain(new[] { 4 });
        Assert.Equal(2 * size + 1, domain.MinInclusive);
        Assert.Equal(2 * size + 514, domain.MaxExclusive);
        Assert.Equal(size, model.CodecTokenVocabulary);
        if (size != 1024)
        {
            var directory = Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData");
            Assert.Throws<InvalidDataException>(() => model.LoadLanguageModelCheckpoints(
                Path.Combine(directory, "metavoice_public_first.pt"), Path.Combine(directory, "metavoice_public_second.pt")));
        }

        var sample = new TtsTrainingSample<float>
        {
            Tokens = new Tensor<float>(new float[] { 2 * size + 1, 2 * size + 513 }, new[] { 2 }),
            SpeakerReference = new Tensor<float>(new float[] { .2f, .1f, .3f }, new[] { 3 }),
            CodecTokens = new Tensor<float>(new float[] { 0, size - 1, 1, 2, 3, 4, 5, 6 }, new[] { 1, 8 })
        };
        float before = model.EvaluateTrainingObjective(sample);
        using var result = await builder.ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 1 })
            .BuildAsync(new[] { sample });
        var trained = Assert.IsType<MetaVoice1B<float>>(result.Model);
        float after = trained.EvaluateTrainingObjective(sample);
        Assert.True(!float.IsNaN(after) && !float.IsInfinity(after));
        Assert.NotEqual(before, after);
        using var clone = Assert.IsType<AiModelResult<float, Tensor<float>, Tensor<float>>>(result.Clone());
        var copied = Assert.IsType<MetaVoice1B<float>>(clone.Model);
        Assert.Equal(size, copied.CodecTokenVocabulary);
        Assert.Equal(after, copied.EvaluateTrainingObjective(sample));
        sample.CodecTokens![0, 1] = size;
        Assert.Throws<ArgumentException>(() => copied.EvaluateTrainingObjective(sample));
    }
}
