using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Models.Options;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.FromPapers;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech.FromPapers;

/// <summary>What <c>AiModelBuilder</c> finishes at the end of an epoch: steps on left-over samples, and rates that fall per epoch.</summary>
public class EpochEndTrainingTests
{
    private static SampleObjectiveTrainingOptions Epochs(int count) => new() { Epochs = count, ValidationFraction = 0 };

    private static Task Train<TModel>(TModel model, int epochs, params TtsTrainingSample<double>[] samples)
        where TModel : TtsModelBase<double> =>
        new AiModelBuilder<double, Tensor<double>, Tensor<double>>().ConfigureModel(model)
            .ConfigureSampleObjectiveTraining(Epochs(epochs)).BuildAsync(samples);

    [Fact]
    public async Task XTTS_StepsOnFewerSamplesThanAFullStep()
    {
        var model = XTTSv2PaperTests.LanguageStage(2, 2);
        double[] Weights() => XTTSv2PaperTests.Values(model.ComponentParts()["language"]);
        var before = Weights();
        await Train(model, 1, XTTSv2PaperTests.Sample(), XTTSv2PaperTests.Sample(), XTTSv2PaperTests.Sample());
        Assert.NotEqual(before, Weights());
        Assert.Equal(0.0, model.CompleteTrainingStep());                                              // nothing is waiting
    }

    [Fact]
    public async Task XTTS_LowersTheDecodersRateEveryEpoch()
    {
        var model = XTTSv2PaperTests.LanguageStage(1, 1);
        model.TrainingStage = XTTSv2TrainingStage.Decoder;
        double start = model.DecoderLearningRates().Decoder;
        await Train(model, 2, XTTSv2PaperTests.Sample());
        var (decoder, discriminators) = model.DecoderLearningRates();
        Assert.Equal(start * 0.999875 * 0.999875, decoder, 12);
        Assert.Equal(decoder, discriminators, 12);
    }

    [Fact]
    public async Task KaniTTS_StepsOnFewerSamplesThanAFullStep()
    {
        var model = KaniTTSFixture.Create<double>(gradientAccumulationSteps: 4);
        var before = model.GetParameters().ToArray();
        TtsTrainingSample<double> Sample(int shift) => new()
        {
            Tokens = new Tensor<double>(new[] { 1.0, 2.0, 3.0 }, new[] { 3 }),
            CodecTokens = new Tensor<double>(Enumerable.Range(0, 12).Select(i => (double)((5 * i + shift) % 9)).ToArray(), new[] { 3, 4 }),
        };
        await Train(model, 1, Sample(0), Sample(1));
        Assert.NotEqual(before, model.GetParameters().ToArray());
        Assert.Equal(0.0, model.CompleteTrainingStep());
    }
}
