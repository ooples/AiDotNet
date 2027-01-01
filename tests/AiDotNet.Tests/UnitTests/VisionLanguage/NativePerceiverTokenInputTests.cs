using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.VisionLanguage.Generative;
using AiDotNet.VisionLanguage.InstructionTuned;
using Xunit;

namespace AiDotNet.Tests.UnitTests.VisionLanguage;

public class NativePerceiverTokenInputTests
{
    [Theory]
    [InlineData("OpenFlamingo")]
    [InlineData("IDEFICS")]
    [InlineData("IDEFICS2")]
    [InlineData("IDEFICS3")]
    [InlineData("MPLUGOwl")]
    [InlineData("MPLUGOwl2")]
    [InlineData("MPLUGOwl3")]
    [InlineData("QwenVL")]
    [InlineData("Qwen25VL")]
    [InlineData("Qwen3VL")]
    public void NativeTokens_PredictAndTrainingDoNotApplyImageNormalization(string name)
    {
        var architecture = new NeuralNetworkArchitecture<double>(InputType.OneDimensional,
            NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 4);
        using NeuralNetworkBase<double> model = name switch
        {
            "OpenFlamingo" => new OpenFlamingo<double>(architecture, Bounded(new OpenFlamingoOptions())),
            "IDEFICS" => new IDEFICS<double>(architecture, Bounded(new IDEFICSOptions())),
            "IDEFICS2" => new IDEFICS2<double>(architecture, Bounded(new IDEFICS2Options())),
            "IDEFICS3" => new IDEFICS3<double>(architecture, Bounded(new IDEFICS3Options())),
            "MPLUGOwl" => new MPLUGOwl<double>(architecture, Bounded(new MPLUGOwlOptions())),
            "MPLUGOwl2" => new MPLUGOwl2<double>(architecture, Bounded(new MPLUGOwl2Options())),
            "MPLUGOwl3" => new MPLUGOwl3<double>(architecture, Bounded(new MPLUGOwl3Options())),
            "QwenVL" => new QwenVL<double>(architecture, Bounded(new QwenVLOptions())),
            "Qwen25VL" => new Qwen25VL<double>(architecture, Bounded(new Qwen25VLOptions())),
            "Qwen3VL" => new Qwen3VL<double>(architecture, Bounded(new Qwen3VLOptions())),
            _ => throw new ArgumentOutOfRangeException(nameof(name))
        };
        var input = new Tensor<double>(new[] { 1, 4, 8 });
        for (int i = 0; i < input.Length; i++) input[i] = 0.1 + 0.01 * i;
        var output = model.Predict(input);
        Assert.Equal(new[] { 1, 4, 8 }, output.Shape.ToArray());
        var before = model.GetParameters().ToArray();
        model.Train(input, new Tensor<double>(output.Shape.ToArray()));
        Assert.False(before.SequenceEqual(model.GetParameters().ToArray()), name + " must update its vision stack.");
        Assert.All(model.Predict(input).ToArray(), value => Assert.True(!double.IsNaN(value) && !double.IsInfinity(value)));
    }

    [Fact]
    public void RectangularImage_OnThreeDimensionalVlm_IsNormalizedConsistentlyAcrossCalls()
    {
        var options = new AriaOptions
        {
            ImageSize = 16,
            VisionDim = 16,
            ProjectionDim = 16,
            DecoderDim = 16,
            NumVisionLayers = 1,
            NumDecoderLayers = 1,
            NumHeads = 2,
            DropoutRate = 0.0,
        };
        var layers = new List<AiDotNet.Interfaces.ILayer<double>>
        {
            new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(16),
        };
        var architecture = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: 8,
            inputWidth: 16,
            inputDepth: 3,
            outputSize: 16,
            layers: layers);
        using var model = new Aria<double>(architecture, options);

        // Rectangular [C=3, H=8, W=16] where Layers[0] is DenseLayer with input width W (16) and H != W:
        // must normalize identically on both call 1 (before lazy DenseLayer resolution) and call 2 (after resolution).
        var image = new Tensor<double>(new[] { 3, 8, 16 });
        for (int i = 0; i < image.Length; i++) image[i] = 0.1 + 0.001 * i;

        var first = model.Predict(image).ToArray();
        var second = model.Predict(image).ToArray();
        Assert.Equal(first, second);

        // Verify NormalizeImage actually ran (not bypassed on both calls) by comparing with identity stats.
        var unnormalizedOptions = new AriaOptions
        {
            ImageSize = 16,
            VisionDim = 16,
            ProjectionDim = 16,
            DecoderDim = 16,
            NumVisionLayers = 1,
            NumDecoderLayers = 1,
            NumHeads = 2,
            DropoutRate = 0.0,
            ImageMean = new[] { 0.0, 0.0, 0.0 },
            ImageStd = new[] { 1.0, 1.0, 1.0 },
        };
        var unnormalizedLayers = new List<AiDotNet.Interfaces.ILayer<double>>
        {
            new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(16),
        };
        var unnormalizedArch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression,
            inputHeight: 8,
            inputWidth: 16,
            inputDepth: 3,
            outputSize: 16,
            layers: unnormalizedLayers);
        using var unnormalizedModel = new Aria<double>(unnormalizedArch, unnormalizedOptions);
        _ = unnormalizedModel.Predict(image);
        unnormalizedModel.SetParameters(model.GetParameters());
        var rawOutput = unnormalizedModel.Predict(image).ToArray();
        Assert.False(first.SequenceEqual(rawOutput), "Rectangular [C,H,W] image must reach NormalizeImage.");
    }

    [Fact]
    public void Rank3TokenBatch_WithBatchSizeEqualToImageChannels_SkipsImageNormalization()
    {
        var architecture = new NeuralNetworkArchitecture<double>(
            InputType.OneDimensional,
            NeuralNetworkTaskType.Regression,
            inputSize: 8,
            outputSize: 4);
        using var model = new MPLUGOwl<double>(architecture, Bounded(new MPLUGOwlOptions()));

        // Batch size 3 equals ImageChannels (3); identical samples across the 3 batch items
        // must produce identical outputs (no per-channel RGB mean/std shift across batch index).
        var batch = new Tensor<double>(new[] { 3, 4, 8 });
        for (int b = 0; b < 3; b++)
            for (int t = 0; t < 4; t++)
                for (int f = 0; f < 8; f++)
                    batch[b, t, f] = 0.2 + 0.05 * t + 0.01 * f;

        var output = model.Predict(batch);
        Assert.Equal(new[] { 3, 4, 8 }, output.Shape.ToArray());
        for (int t = 0; t < 4; t++)
        {
            for (int f = 0; f < 8; f++)
            {
                Assert.Equal(output[0, t, f], output[1, t, f], precision: 10);
                Assert.Equal(output[0, t, f], output[2, t, f], precision: 10);
            }
        }
    }

    private static TOptions Bounded<TOptions>(TOptions options) where TOptions : ModelOptions
    {
        var type = options.GetType();
        foreach (string property in new[] { "VisionDim", "DecoderDim", "PerceiverDim", "AbstractorDim", "ResamplerDim" })
            type.GetProperty(property)?.SetValue(options, 8);
        foreach (string property in new[] { "NumVisionLayers", "NumDecoderLayers", "NumPerceiverLayers", "NumAbstractorLayers", "NumResamplerLayers" })
            type.GetProperty(property)?.SetValue(options, 1);
        foreach (string property in new[] { "NumHeads", "NumPerceiverHeads", "NumAbstractorHeads", "NumResamplerHeads" })
            type.GetProperty(property)?.SetValue(options, 2);
        type.GetProperty("DropoutRate")!.SetValue(options, 0.0);
        return options;
    }
}
