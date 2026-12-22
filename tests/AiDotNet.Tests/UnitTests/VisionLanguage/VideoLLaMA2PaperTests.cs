using System.Collections.Generic;
using System.Linq;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading.Pretrained;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.Tests.UnitTests.Diffusion.Conditioning;
using AiDotNet.VisionLanguage.VideoLanguage;
using Newtonsoft.Json.Linq;
using Xunit;

namespace AiDotNet.Tests.UnitTests.VisionLanguage;

/// <summary>VideoLLaMA2's language decoder (Mistral-7B-Instruct-v0.2) against Hugging Face transformers.</summary>
public class VideoLLaMA2PaperTests
{
    private const int Width = 12;

    // The decoder of the fixture's Llama case: Mistral-7B-Instruct-v0.2 has no attention window, which makes the two the same network.
    private static VideoLLaMA2Options Small() => new()
    {
        ImageSize = 28, PatchSize = 14, VisionDim = 8, VisionNumHeads = 2, VisionFfnDim = 16, NumVisionLayers = 1, STCStageDepth = 1,
        DecoderDim = Width, DecoderNumHeads = 6, DecoderNumKeyValueHeads = 2, DecoderFfnDim = 20, NumDecoderLayers = 2,
        RoPETheta = 500, MaxSequenceLength = 32, VocabSize = 16,
    };

    private static VideoLLaMA2<double> Model() => new(new NeuralNetworkArchitecture<double>(
        inputType: InputType.FourDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: 28, inputWidth: 28, inputDepth: 3, inputFrames: 4, outputSize: Width), Small());

    [Fact]
    public void Generating_WithoutAHeadAndTokenizer_Throws()
    {
        using var model = Model();
        var image = new Tensor<double>(new[] { 3, 28, 28 });
        Assert.Contains("language-model head", Assert.Throws<System.NotSupportedException>(() => model.GenerateFromImage(image, "What is this?")).Message);
        Assert.Throws<System.NotSupportedException>(() => model.GenerateFromVideo(new[] { image }, "What is this?"));
    }

    [Fact]
    public void Decoder_MatchesTransformers()
    {
        using var reference = new TextEncoderReference("llama");
        using var model = Model();

        // The decoder is what follows the connector. The reference's token table takes the place of the visual tokens.
        var decoder = model.Layers.SkipWhile(layer => layer is not STCConnectorLayer<double>).Skip(1).ToList();
        var layers = new List<ILayer<double>> { new EmbeddingLayer<double>(16, Width) }.Concat(decoder).ToList();
        var config = new DecoderConfiguration(16, Width, 20, 2, 6, 2, 2, 32, 500, 1e-5);
        using (var weights = new PretrainedFiles(reference.Checkpoint()).OpenWeights(PretrainedFiles.TransformersWeights, _ => true))
            DecoderStack<double>.Load(layers, config, weights.Weights);

        var states = reference.Ids;
        foreach (var layer in layers) states = layer.Forward(states);

        // The reference records logits: its head times the final states.
        var head = TextEncoderReference.Values(TextEncoderReference.Required<JObject>(reference.Case, "state"), "lm_head.weight");
        var values = states.ToArray();
        int positions = values.Length / Width, vocabulary = head.Length / Width;
        var logits = new Tensor<double>(new[] { positions, vocabulary });
        for (int p = 0; p < positions; p++)
            for (int v = 0; v < vocabulary; v++)
            {
                double sum = 0;
                for (int d = 0; d < Width; d++) sum += values[(p * Width) + d] * head[(v * Width) + d];
                logits[p, v] = sum;
            }
        TextEncoderReference.Same(TextEncoderReference.Values(reference.Case, "output"), logits, "logits");
    }

    [Fact]
    public void DecoderDefaults_AreThePublishedConfiguration()
    {
        // huggingface.co/DAMO-NLP-SG/VideoLLaMA2-7B config.json.
        var options = new VideoLLaMA2Options();
        Assert.Equal((4096, 32, 32, 8, 14336, 32000), (options.DecoderDim, options.NumDecoderLayers, options.DecoderNumHeads,
            options.DecoderNumKeyValueHeads, options.DecoderFfnDim, options.VocabSize));
        Assert.Equal(1000000.0, options.RoPETheta);
        Assert.Equal(0.0, options.DropoutRate);
    }
}
