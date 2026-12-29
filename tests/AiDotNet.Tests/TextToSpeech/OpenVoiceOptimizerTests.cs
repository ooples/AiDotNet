using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.VoiceCloning;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public class OpenVoiceOptimizerTests
{
    [Theory]
    [InlineData(0.0003, 0.0002, 0.0002, false)]
    [InlineData(0.0007, 0.0002, 0.0007, false)]
    [InlineData(0.0007, 0.0002, 0.0005, true)]
    public async Task BuilderOptimizerTakesTheGeneratorStep(double rate, double trainingRate, double expected, bool configureOverride)
    {
        var options = new OpenVoiceV2Options
        {
            HiddenDim = 4, DecoderDim = 4, SpeakerEmbeddingDim = 3, FftSize = 512, LearningRate = rate,
            Training = new OpenVoiceTrainingOptions
            {
                LearningRate = trainingRate, IpaVocabularySize = 17, IpaFilterChannels = 8, IpaHeads = 1,
                IpaLayers = 1, IpaDropout = 0, SegmentFrames = 4, MelChannels = 4, DiscriminatorWidthDivisor = 64
            }
        };
        var supplied = configureOverride ? new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(null) : null;
        var model = new OpenVoiceV2<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.Generative, inputSize: 1024, outputSize: 1024) { RandomSeed = 2294 }, options, supplied);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(model);
        var optimizer = Assert.IsType<AdamWOptimizer<float, Tensor<float>, Tensor<float>>>(model.ResolveTrainingOptimizer());
        if (configureOverride)
        {
            Assert.Same(supplied, optimizer);
            optimizer = new AdamWOptimizer<float, Tensor<float>, Tensor<float>>(model,
                new AdamWOptimizerOptions<float, Tensor<float>, Tensor<float>> { InitialLearningRate = expected });
            builder.ConfigureOptimizer(optimizer);
        }
        var phases = new List<(string Group, int Step)>();
        model.TrainingForAudit.AfterStepForAudit = group => phases.Add((group, optimizer.CurrentStep));
        var sample = new TtsTrainingSample<float>
        {
            Tokens = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 4 }),
            Audio = new Tensor<float>(Enumerable.Range(0, 1024).Select(i => (float)Math.Sin(i * 0.17)).ToArray(), new[] { 1024 })
        };
        using var result = await builder.ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 1 })
            .BuildAsync(new[] { sample });
        var trained = Assert.IsType<OpenVoiceV2<float>>(result.Model);
        Assert.Same(optimizer, trained.ResolveTrainingOptimizer());
        int first = configureOverride ? 1 : 0;
        Assert.Equal(new[] { ("discriminator", first), ("generator", first + 1) }, phases);
        Assert.Equal(first + 1, optimizer.CurrentStep);
        if (supplied is not null) Assert.Equal(0, supplied.CurrentStep);
        Assert.Equal(expected, optimizer.GetOptions().InitialLearningRate);
        Assert.Equal(trainingRate, options.Training.LearningRate);
        Assert.All(result.Predict(sample.Audio).ToArray(), value => Assert.True(!float.IsNaN(value) && !float.IsInfinity(value)));
    }
}
