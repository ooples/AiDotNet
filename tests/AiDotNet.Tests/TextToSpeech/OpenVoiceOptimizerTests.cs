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
    [InlineData(0.0003, 0.0002, 0.0002)]
    [InlineData(0.0007, 0.0002, 0.0007)]
    public async Task BuilderOptimizerTakesTheGeneratorStep(double rate, double trainingRate, double expected)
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
        var model = new OpenVoiceV2<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.Generative, inputSize: 1024, outputSize: 1024) { RandomSeed = 2294 }, options);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(model);
        var optimizer = Assert.IsType<AdamWOptimizer<float, Tensor<float>, Tensor<float>>>(model.ResolveTrainingOptimizer());
        var sample = new TtsTrainingSample<float>
        {
            Tokens = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 4 }),
            Audio = new Tensor<float>(Enumerable.Range(0, 1024).Select(i => (float)Math.Sin(i * 0.17)).ToArray(), new[] { 1024 })
        };
        using var result = await builder.ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 1 })
            .BuildAsync(new[] { sample });
        var trained = Assert.IsType<OpenVoiceV2<float>>(result.Model);
        Assert.Same(optimizer, trained.ResolveTrainingOptimizer());
        Assert.Equal(1, optimizer.CurrentStep);
        Assert.Equal(expected, optimizer.GetOptions().InitialLearningRate);
        Assert.Equal(trainingRate, options.Training.LearningRate);
        Assert.All(result.Predict(sample.Audio).ToArray(), value => Assert.True(!float.IsNaN(value) && !float.IsInfinity(value)));
    }
}
