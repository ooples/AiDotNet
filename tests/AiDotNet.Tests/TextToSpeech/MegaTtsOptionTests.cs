using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Latest;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public class MegaTtsOptionTests
{
    private static NeuralNetworkArchitecture<double> Architecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 1, outputSize: 1);

    // SyntaSpeech multi_window_disc.py:29-30 projects every spatial cell in the final feature map.
    [Theory]
    [InlineData(false, 8, 16, 12)]
    [InlineData(true, 8, 16, 12)]
    [InlineData(false, 9, 10, 24)]
    [InlineData(true, 9, 10, 24)]
    public async Task FirstAdversarialStepKeepsTheDiscriminatorProjectionWidth(
        bool second, int window, int bins, int expectedWidth)
    {
        var firstOptions = MegaTtsModelReferenceTests.TinyOptions();
        var secondOptions = MegaTts2ModelReferenceTests.TinyOptions();
        firstOptions.MelChannels = secondOptions.MelChannels = bins;
        firstOptions.DiscriminatorWindows = secondOptions.DiscriminatorWindows = new[] { window };
        TtsModelBase<double> model = second
            ? new MegaTTS2<double>(Architecture(), secondOptions)
            : new MegaTTS<double>(Architecture(), firstOptions);
        var builder = new AiModelBuilder<double, Tensor<double>, Tensor<double>>();
        builder.ConfigureModel(model);

        static double[] Projection(TtsModelBase<double> owner)
        {
            var discriminator = owner is MegaTTS2<double> next
                ? next.Network.Discriminator
                : ((MegaTTS<double>)owner).Network.Discriminator;
            return Assert.Single(discriminator.Windows).Output.GetParameters().ToArray();
        }

        var before = model.GetParameterChunks().Select(chunk => chunk.Length).ToArray();
        var projection = Projection(model);
        Assert.Equal(expectedWidth + 1, projection.Length); // Includes the scalar bias.
        var sample = new TtsTrainingSample<double>
        {
            Tokens = new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 8 }),
            Durations = Enumerable.Repeat(2, 8).ToArray(),
            Mel = new Tensor<double>(Enumerable.Range(0, 16 * bins)
                .Select(i => (i % 19) * 0.1 - 1.0).ToArray(), new[] { 16, bins })
        };
        using var result = await builder.ConfigureSampleObjectiveTraining(
            new AiDotNet.Models.Options.SampleObjectiveTrainingOptions { Epochs = 1 }).BuildAsync(new[] { sample });
        var trained = Assert.IsAssignableFrom<TtsModelBase<double>>(result.Model);
        Assert.Equal(before, trained.GetParameterChunks().Select(chunk => chunk.Length).ToArray());
        Assert.False(projection.SequenceEqual(Projection(trained)));
    }

    [Fact]
    public void PhoneVocabularySize_MustMatchTheConfiguredSymbols()
    {
        var first = MegaTtsModelReferenceTests.TinyOptions();
        first.VocabSize = int.MaxValue;
        Assert.Throws<ArgumentException>("VocabSize", () => new MegaTTS<double>(Architecture(), first));
        var second = MegaTts2ModelReferenceTests.TinyOptions();
        second.VocabSize = int.MaxValue;
        Assert.Throws<ArgumentException>("VocabSize", () => new MegaTTS2<double>(Architecture(), second));
    }

    [Fact]
    public void ContentDropout_ActsOnlyWhileTraining()
    {
        int[,] phones = { { 1, 2, 3, 4, 5, 6, 7, 8 } };
        var firstOptions = MegaTtsModelReferenceTests.TinyOptions();
        firstOptions.DropoutRate = 0.5;
        using var first = new MegaTTS<double>(Architecture(), firstOptions);
        Check(first, () => first.Network.Content.Forward(phones).ToArray());

        var secondOptions = MegaTts2ModelReferenceTests.TinyOptions();
        secondOptions.DropoutRate = 0.5;
        using var second = new MegaTTS2<double>(Architecture(), secondOptions);
        Check(second, () => second.Network.Content.Forward(phones).ToArray());

        static void Check(TtsModelBase<double> model, Func<double[]> forward)
        {
            model.SetTrainingMode(false);
            var evaluation = forward();
            model.SetTrainingMode(true);
            Assert.False(evaluation.SequenceEqual(forward()));
            model.SetTrainingMode(false);
            Assert.Equal(evaluation, forward());
        }
    }

    [Theory(Timeout = 120000)]
    [InlineData(false)]
    [InlineData(true)]
    public async Task AlternatingUpdates_AfterClone_KeepTheSnapshotAndReplayTheAcousticStep(bool second)
    {
        await Task.Yield();
        var firstOptions = MegaTtsModelReferenceTests.TinyOptions();
        var secondOptions = MegaTts2ModelReferenceTests.TinyOptions();
        firstOptions.MelChannels = secondOptions.MelChannels = 16;
        // A full-length window fixes the start at zero so the next step reuses the same acoustic plan.
        firstOptions.DiscriminatorWindows = secondOptions.DiscriminatorWindows = new[] { 16 };
        using TtsModelBase<double> model = second
            ? new MegaTTS2<double>(Architecture(), secondOptions)
            : new MegaTTS<double>(Architecture(), firstOptions);
        var sample = new TtsTrainingSample<double>
        {
            Tokens = new Tensor<double>(new double[] { 1, 2, 3, 4, 5, 6, 7, 8 }, new[] { 8 }),
            Durations = Enumerable.Repeat(2, 8).ToArray(),
            Mel = new Tensor<double>(Enumerable.Range(0, 16 * 16).Select(i => (i % 19) * 0.1 - 1.0).ToArray(), new[] { 16, 16 }),
        };
        var initial = model.EvaluateTrainingObjective(sample);
        using var snapshot = (TtsModelBase<double>)model.Clone();
        var weights = FirstDiscriminatorKernel(model);
        var before = weights.ToArray();
        Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(model.Train(sample)));
        Assert.False(before.SequenceEqual(weights.ToArray()));
        Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(model.Train(sample)));
        Assert.Equal(before, FirstDiscriminatorKernel(snapshot).ToArray());
        Assert.Equal(initial, snapshot.EvaluateTrainingObjective(sample));

        static Tensor<double> FirstDiscriminatorKernel(TtsModelBase<double> network)
        {
            var discriminator = network is MegaTTS<double> first
                ? first.Network.Discriminator
                : ((MegaTTS2<double>)network).Network.Discriminator;
            return discriminator.Windows[0].Convs[0].GetTrainableParameters()[0];
        }
    }

    [Fact(Timeout = 120000)]
    public async Task ContextLimit_RejectsAnExtraSentenceInProsodyTraining()
    {
        await Task.Yield();
        using var model = MegaTtsFixture.Create<double>();
        ((MegaTTSOptions)model.GetOptions()).ContextSentences = 1;
        var first = MegaTtsOptionFixture.Sample(model);
        var second = MegaTtsOptionFixture.Sample(model, "Good morning.");
        Assert.Throws<ArgumentException>("sentences", () => model.TrainProsodyModel(new[] { first, second }));
        Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(model.TrainProsodyModel(new[] { first })));
    }

    [Fact(Timeout = 120000)]
    public async Task ProsodyBudget_RejectsTheActualOversizeLanguageModelSequence()
    {
        await Task.Yield();
        using var model = MegaTts2Fixture.Create<double>();
        var options = (MegaTTS2Options)model.GetOptions();
        options.Stage = MegaTts2Stage.LanguageModels;
        var speakers = new IReadOnlyList<TtsTrainingSample<double>>[] { new[] { MegaTtsOptionFixture.Sample(model) } };
        int actualTokens = model.LanguageSequenceOf(speakers).Tokens.Length;
        Assert.True(actualTokens > 1);
        options.ProsodyTokenBudget = actualTokens - 1;
        Assert.Throws<ArgumentException>("speakers", () => model.TrainLanguageModels(speakers));
        options.ProsodyTokenBudget = actualTokens;
        Assert.True(AiDotNet.Helpers.NumericalStabilityHelper.IsFinite(model.TrainLanguageModels(speakers)));
    }
}
