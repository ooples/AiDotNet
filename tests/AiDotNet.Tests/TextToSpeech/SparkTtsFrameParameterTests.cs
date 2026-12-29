using System;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.Models.Results;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.CodecBased;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public class SparkTtsFrameParameterTests
{
    // The official speaker_encoder.py passes input_dim to ECAPA at construction. In
    // ecapa_tdnn.py layer1 is a width-five convolution and the later widths are fixed.
    [Theory]
    [InlineData(8, false)]
    [InlineData(6, true)]
    public async Task FirstRecordingKeepsTheParameterLayoutAndFrozenBiCodec(int melChannels, bool silence)
    {
        var settings = SparkTTSPaperTests.SmallOptions();
        settings.MelChannels = melChannels;
        settings.MaxTextLength = 128;
        var model = new SparkTTS<float>(new NeuralNetworkArchitecture<float>(InputType.OneDimensional,
            NeuralNetworkTaskType.Generative, inputSize: 4, outputSize: 320) { RandomSeed = 2294 }, settings);
        var builder = new AiModelBuilder<float, Tensor<float>, Tensor<float>>();
        builder.ConfigureModel(model);

        var before = model.GetParameterChunks().Select(chunk => chunk.Shape.ToArray()).ToArray();
        var codec = (SparkBiCodec<float>)typeof(SparkTTS<float>).GetField("_biCodec",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(model)!;
        var frozen = codec.TrainableLayers.Select(layer => layer.GetParameters().ToArray()).ToArray();
        var sample = new TtsTrainingSample<float>
        {
            Tokens = new Tensor<float>(new float[] { 1, 2, 3, 4 }, new[] { 4 }),
            Audio = silence ? new Tensor<float>(new[] { 320 }) : SparkNativeFixture.Recording<float>(),
            Text = "Hello world."
        };
        using var result = await builder.ConfigureSampleObjectiveTraining(new SampleObjectiveTrainingOptions { Epochs = 1 })
            .BuildAsync(new[] { sample });

        var trained = Assert.IsType<SparkTTS<float>>(result.Model);
        var after = trained.GetParameterChunks().Select(chunk => chunk.Shape.ToArray()).ToArray();
        Assert.Equal(before.Length, after.Length);
        for (int i = 0; i < before.Length; i++) Assert.Equal(before[i], after[i]);
        for (int i = 0; i < frozen.Length; i++) Assert.Equal(frozen[i], codec.TrainableLayers[i].GetParameters().ToArray());

        var logits = result.Predict(sample.Tokens).ToArray();
        Assert.All(logits, value => Assert.True(!float.IsNaN(value) && !float.IsInfinity(value)));
        using var clone = Assert.IsType<AiModelResult<float, Tensor<float>, Tensor<float>>>(result.Clone());
        Assert.Equal(logits, clone.Predict(sample.Tokens).ToArray());
    }
}
