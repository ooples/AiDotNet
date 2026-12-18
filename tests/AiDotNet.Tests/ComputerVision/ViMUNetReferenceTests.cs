using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Mamba;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// ViM-UNet against torch_em's implementation (tools/reference-data/vimunet_reference.py): the official ViM encoder
/// (hustvl/Vim's VisionMamba, with both directions of its bidirectional Mamba layers computed by the repository's
/// pure-PyTorch reference kernels) and torch_em's UNETR decoder, built as <c>get_vimunet_model</c> builds them with a
/// small encoder. Every state-dict tensor is filled from the same formula on both sides (a 32-bit hash of the tensor's
/// name and index, scaled by its role) and the float64 output on fixed inputs must match, for a batch of two images at
/// the encoder's size and for a smaller image the UNETR pads and crops.
/// </summary>
public class ViMUNetReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "vimunet_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    // sum((i + 1) * ord(c)) mod 9973, as the generator's name_hash.
    private static uint NameHash(string name)
    {
        long h = 0;
        for (int i = 0; i < name.Length; i++) h += (i + 1) * (long)name[i];
        return (uint)(h % 9973);
    }

    // The generator's uniform(): a murmur3-style 32-bit mix of (index, name), mapped to [-1, 1).
    private static double Uniform(uint nameHash, int index)
    {
        uint x = unchecked((uint)index * 0x9E3779B1u + nameHash * 0x85EBCA77u);
        x ^= x >> 16;
        x = unchecked(x * 0x85EBCA6Bu);
        x ^= x >> 13;
        x = unchecked(x * 0xC2B2AE35u);
        x ^= x >> 16;
        return x / 2147483648.0 - 1.0;
    }

    // The generator's value(): norm scales and running variances near 1, biases and running means small, other
    // tensors uniform with variance 1 / fan_in.
    private static double[] Weights(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = name.EndsWith("norm.weight", StringComparison.Ordinal) || name.EndsWith("running_var", StringComparison.Ordinal)
                ? 1.0 + 0.2 * u
                : name.EndsWith(".bias", StringComparison.Ordinal) || name.EndsWith("running_mean", StringComparison.Ordinal)
                    ? 0.1 * u
                    : Math.Sqrt(3.0 / fanIn) * u;
        }
        return values;
    }

    // The generator's sample_input(): 0.5 + 0.5 sin(0.1 i + 0.3) over the flat index.
    private static Tensor<double> Input(int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = 0.5 + 0.5 * Math.Sin(0.1 * i + 0.3);
        return new Tensor<double>(values, shape);
    }

    [Theory]
    [InlineData("Image32Batch2")]
    [InlineData("Image48Padded")]
    public void ViMUNet_MatchesTorchEm(string name)
    {
        var expected = Data.Value.GetProperty("cases").GetProperty(name);
        int imageSize = expected.GetProperty("img_size").GetInt32();
        int[] inputShape = Ints(expected.GetProperty("input_shape"));
        var output = expected.GetProperty("output");
        int[] outputShape = Ints(output.GetProperty("shape"));

        // get_vim_encoder's configuration with the reference's small width, depth, state and image.
        var encoder = new VimConfiguration
        {
            ImageHeight = imageSize, ImageWidth = imageSize, Channels = inputShape[1], PatchSize = 16, Stride = 16,
            Dim = 16, Depth = 2, StateDim = 4, DropPathRate = 0.0, ClassToken = true,
        };
        var layers = new List<LayerBase<double>>();
        var network = new ViMUNetNetwork<double>(AiDotNetEngine.Current, layers, encoder, outputShape[1]);

        network.LoadTorchWeights(TorchTensorSource.From(Weights));

        // The reference also holds VisionMamba's 1000-class head, which ViM-UNet never runs. torch's parameters() leaves
        // out BatchNorm's running statistics, which ParameterCount includes as buffers, so the trainable count is
        // compared; it is taken after loading, because the Vim dt projections size their input on first use.
        long expectedParameters = expected.GetProperty("parameter_count").GetInt64()
            - expected.GetProperty("classifier_head_parameters").GetInt64();
        Assert.Equal(expectedParameters, layers.Sum(l => l.TrainableParameterCount));
        foreach (var layer in layers) layer.SetTrainingMode(false);
        var actual = network.Forward(Input(inputShape), training: false, new Random(0));

        Assert.Equal(outputShape, actual.Shape.ToArray());
        double[] values = actual.Contiguous().ToArray();
        int stride = Data.Value.GetProperty("sample_stride").GetInt32();
        double[] samples = output.GetProperty("samples").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        for (int k = 0; k < samples.Length; k++)
            Assert.True(Math.Abs(samples[k] - values[k * stride]) <= Tolerance,
                $"{name}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
        double sum = output.GetProperty("sum").GetDouble(), absSum = output.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(sum - values.Sum()) <= Tolerance * Math.Max(1.0, absSum), $"{name} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");
    }

    [Fact]
    public void ViMUNet_DefaultsToVimTinyAtTheReferenceImageSize()
    {
        // The paper's encoder, Vim-Tiny (width 192, 24 layers, a class token), sized to the architecture's image.
        var options = new ViMUNetOptions();
        Assert.Equal(VisionMambaModelSize.Tiny, options.ModelSize);
        var model = new ViMUNet<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep, inputSize: 0, inputHeight: 32,
            inputWidth: 32, inputDepth: 3, outputSize: 2), options: new ViMUNetOptions { NumClasses = 2 });
        var configuration = model.Network.Encoder.Configuration;
        Assert.Equal(192, configuration.Dim);
        Assert.Equal(24, configuration.Depth);
        Assert.Equal(32, configuration.ImageHeight);
        Assert.True(configuration.ClassToken);

        var output = model.Predict(Input(new[] { 3, 32, 32 }));
        Assert.Equal(new[] { 2, 32, 32 }, output.Shape.ToArray());
    }

    [Theory]
    [InlineData("Batch2Sum")]
    [InlineData("Batch2Mean")]
    [InlineData("Batch1Sum")]
    [InlineData("Volume")]
    public void ChannelwiseDiceLoss_MatchesTorchEmDiceLoss(string name)
    {
        var data = Data.Value.GetProperty("dice_loss").GetProperty(name);
        int[] shape = Ints(data.GetProperty("shape"));
        double expected = data.GetProperty("loss").GetDouble();
        var predicted = Input(shape);
        var targetValues = new double[predicted.Length];
        for (int i = 0; i < targetValues.Length; i++) targetValues[i] = Math.Cos(0.7 * i) > 0 ? 1.0 : 0.0;
        var target = new Tensor<double>(targetValues, shape);
        var loss = new ChannelwiseDiceLoss<double>(averageChannels: data.GetProperty("reduce_channel").GetString() == "mean");
        double actual = loss.ComputeTapeLoss(predicted, target).ToArray()[0];
        Assert.True(Math.Abs(actual - expected) <= 1e-12, $"{name}: torch_em {expected:R}, AiDotNet {actual:R}.");

        if (shape[0] == 1)
        {
            // With the spatial rank given, the unbatched sample reads axis 0 as its channel axis: the same loss.
            int[] unbatched = shape.Skip(1).ToArray();
            var sample = new ChannelwiseDiceLoss<double>(spatialDimensions: unbatched.Length - 1);
            double single = sample.ComputeTapeLoss(new Tensor<double>(predicted.ToArray(), unbatched),
                new Tensor<double>(targetValues, unbatched)).ToArray()[0];
            Assert.True(Math.Abs(single - expected) <= 1e-12, $"{name} unbatched: torch_em {expected:R}, AiDotNet {single:R}.");
        }
    }

    [Fact]
    public void ViMUNet_DefaultsToTorchEmChannelwiseDiceLoss()
    {
        var model = new ViMUNet<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
            NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep, inputSize: 0, inputHeight: 32,
            inputWidth: 32, inputDepth: 3, outputSize: 2), options: new ViMUNetOptions { NumClasses = 2 });
        Assert.IsType<ChannelwiseDiceLoss<double>>(model.DefaultLossFunction);
    }
}
