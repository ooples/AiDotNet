using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.StyleEmotion;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>What the StyleTTS models keep, copy and freeze when training moves to its second stage.</summary>
public class StyleTtsStageTests
{
    private static double[] Values(IEnumerable<LayerBase<double>> layers) => layers.SelectMany(layer => layer.GetParameters().ToArray()).ToArray();

    /// <summary><c>train_second.py</c>: <c>predictor_encoder = copy.deepcopy(style_encoder)</c>.</summary>
    [Fact]
    public void StyleTts2_StartsTheProsodicStyleEncoderFromTheAcousticOne()
    {
        using var model = StyleTts2Fixture.Create(StyleTts2Fixture.Options());
        var acoustic = model.StyleEncoderNetwork.Trunk;
        var prosodic = model.PredictorEncoderNetwork.Trunk;
        double[] Trunk(StyleTtsTrunk2d<double> trunk) => Values(new LayerBase<double>[] { trunk.Input, trunk.Output });
        model.Train(StyleTts2Fixture.Sample());
        Assert.Equal(1, model.PretrainingUpdates);
        Assert.NotEqual(Trunk(acoustic), Trunk(prosodic));

        model.CurrentStage = StyleTts2TrainingStage.Joint;
        Assert.Equal(Trunk(acoustic), Trunk(prosodic));
        Assert.Equal(model.StyleEncoderNetwork.Projection.GetParameters().ToArray(), model.PredictorEncoderNetwork.Projection.GetParameters().ToArray());

        model.Train(StyleTts2Fixture.Sample());
        var trained = Trunk(prosodic);
        model.CurrentStage = StyleTts2TrainingStage.Pretraining;
        model.CurrentStage = StyleTts2TrainingStage.Joint;
        Assert.Equal(trained, Trunk(prosodic));
    }

    /// <summary>A model that has not been pretrained here keeps the encoder it was given.</summary>
    [Fact]
    public void StyleTts2_KeepsTheProsodicStyleEncoderWithoutPretraining()
    {
        using var model = StyleTts2Fixture.Create(StyleTts2Fixture.Options());
        var before = Values(new LayerBase<double>[] { model.PredictorEncoderNetwork.Trunk.Input });
        model.CurrentStage = StyleTts2TrainingStage.Joint;
        Assert.Equal(before, Values(new LayerBase<double>[] { model.PredictorEncoderNetwork.Trunk.Input }));
    }

    /// <summary>The closing pad symbol is there in training whether or not the caller's ids carry it.</summary>
    [Fact]
    public void StyleTts2_TrainsWithTheClosingPadSymbol()
    {
        using var model = StyleTts2Fixture.Create(StyleTts2Fixture.Options());
        var open = StyleTts2Fixture.Sample();
        var closed = new TtsTrainingSample<double> { Tokens = new Tensor<double>(new[] { 1.0, 2.0, 3.0, 0.0 }, new[] { 4 }), Audio = open.Audio };
        Assert.Equal(model.EvaluateTrainingObjective(closed), model.EvaluateTrainingObjective(open), 12);
    }

    /// <summary>The frozen modules run in inference mode, so even their running statistics stay.</summary>
    [Fact]
    public void StyleTts_ProsodyStage_LeavesTheFrozenModulesAsTheyAre()
    {
        using var model = new StyleTTS<double>(new NeuralNetworkArchitecture<double>(InputType.OneDimensional, NeuralNetworkTaskType.Generative,
            inputSize: 1, outputSize: 1) { RandomSeed = 7 }, new StyleTTSOptions
        {
            HiddenDim = 16, StyleDim = 8, TextLayers = 2, StyleEncoderDim = 4, MaxConvDim = 16, ResidualDim = 8, AlignerHidden = 16,
            AlignerTokenEmbedding = 8, AlignerConvLayers = 1, PitchExtractorChannels = new[] { 4, 8, 8, 8 }, PitchExtractorLstm = 8, TmaStartStep = 0,
        }) { CurrentStage = StyleTtsTrainingStage.Prosody };
        var mel = new Tensor<double>(new[] { 96, 80 });
        for (int f = 0; f < 96; f++)
            for (int c = 0; c < 80; c++) mel[f, c] = Math.Sin(0.17 * f + 0.05 * c) - 1.5;
        var tokens = new Tensor<double>(Enumerable.Range(0, 24).Select(i => (double)((i * 7) % 178)).ToArray(), new[] { 24 });
        var frozen = model.FrozenProsodyLayers.ToList();
        var before = Values(frozen);
        model.Train(new TtsTrainingSample<double> { Tokens = tokens, Mel = mel });
        Assert.Equal(before, Values(frozen));
    }
}
