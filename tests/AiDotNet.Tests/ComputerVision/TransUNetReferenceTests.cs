using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// TransUNet against the official implementation (Beckschen/TransUNet, tools/reference-data/transunet_reference.py):
/// <c>VisionTransformer</c> built from the R50-ViT-B_16 configuration as train.py builds it, with a small transformer
/// (width 32, 2 layers, 4 heads, MLP 64) over the published ResNetV2 stem. Every state-dict tensor is filled from the
/// same formula on both sides (a 32-bit hash of the tensor's name and index, scaled by its role) and the float64 logits
/// must match for a batch of two 3-channel 32x32 images and for a 1-channel 48x48 image (repeated to three channels,
/// with the zero-padded stride-4 map). The training loss (0.5 · cross-entropy + 0.5 · the repository's DiceLoss) is
/// compared too.
/// </summary>
public class TransUNetReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "transunet_reference.json";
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

    // The generator's value(): 1-D weights (norm scales) and running variances near 1, biases, running means and
    // position embeddings small, other tensors uniform with variance 1 / fan_in.
    private static double[] Weights(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        bool scale = (name.EndsWith(".weight", StringComparison.Ordinal) && shape.Length == 1) || name.EndsWith("running_var", StringComparison.Ordinal);
        bool small = name.EndsWith(".bias", StringComparison.Ordinal) || name.EndsWith("running_mean", StringComparison.Ordinal)
            || name.EndsWith("position_embeddings", StringComparison.Ordinal);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = scale ? 1.0 + 0.2 * u : small ? 0.1 * u : Math.Sqrt(3.0 / fanIn) * u;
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

    private static TransUNet<double> SmallModel(int imageSize, int channels, int classes) =>
        new(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
                NetworkComplexity.Deep, inputSize: 0, inputHeight: imageSize, inputWidth: imageSize, inputDepth: channels, outputSize: classes),
            options: new TransUNetOptions { NumClasses = classes, HiddenSize = 32, TransformerLayers = 2, AttentionHeads = 4, MlpSize = 64 });

    [Theory]
    [InlineData("Image32Batch2")]
    [InlineData("Image48Gray")]
    public void TransUNet_MatchesOfficialImplementation(string name)
    {
        var expected = Data.Value.GetProperty("cases").GetProperty(name);
        int imageSize = expected.GetProperty("img_size").GetInt32();
        int[] inputShape = Ints(expected.GetProperty("input_shape"));
        int classes = expected.GetProperty("classes").GetInt32();
        var output = expected.GetProperty("output");
        int[] outputShape = Ints(output.GetProperty("shape"));

        var model = SmallModel(imageSize, inputShape[1], classes);
        model.LoadTorchWeights(TorchTensorSource.From(Weights));
        // torch counts trainable tensors; this library's BatchNorm also counts its two running-statistic buffers.
        long torchCount = expected.GetProperty("parameter_count").GetInt64();
        long trainable = model.Layers.OfType<LayerBase<double>>().Sum(l => (long)l.GetTrainableParameters().Sum(t => t.Length));
        long buffers = model.Layers.OfType<BatchNormalizationLayer<double>>().Sum(n => 2L * n.GetGamma().Length);
        Assert.Equal(torchCount, trainable);
        Assert.Equal(torchCount + buffers, (long)model.GetParameters().Length);
        model.SetTrainingMode(false);
        var actual = model.Predict(Input(inputShape));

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

    [Theory]
    [InlineData("Batch2Classes3")]
    [InlineData("Batch1Classes4")]
    public void TransUNet_TrainingLoss_MatchesTrainerPy(string name)
    {
        var expected = Data.Value.GetProperty("loss").GetProperty(name);
        int[] shape = Ints(expected.GetProperty("shape"));
        int b = shape[0], c = shape[1], h = shape[2], w = shape[3];
        var logitValues = new double[b * c * h * w];
        for (int i = 0; i < logitValues.Length; i++) logitValues[i] = 2.0 * Math.Sin(0.37 * i + 0.1);
        var labelValues = new double[b * h * w];
        var oneHotValues = new double[b * c * h * w];
        for (int j = 0; j < labelValues.Length; j++)
        {
            int label = (int)((long)j * 7 / 5 % c);
            labelValues[j] = label;
            int n = j / (h * w), pixel = j % (h * w);
            oneHotValues[(n * c + label) * h * w + pixel] = 1.0;
        }
        var logits = new Tensor<double>(logitValues, shape);
        var loss = new TransUNetDiceCrossEntropyLoss<double>(c);
        double reference = expected.GetProperty("loss").GetDouble();

        double fromLabels = loss.ComputeTapeLoss(logits, new Tensor<double>(labelValues, new[] { b, h, w })).ToArray()[0];
        double fromOneHot = loss.ComputeTapeLoss(logits, new Tensor<double>(oneHotValues, shape)).ToArray()[0];
        Assert.True(Math.Abs(fromLabels - reference) <= 1e-10, $"{name}: reference {reference:R}, AiDotNet {fromLabels:R}.");
        Assert.True(Math.Abs(fromOneHot - reference) <= 1e-10, $"{name} one-hot: reference {reference:R}, AiDotNet {fromOneHot:R}.");
    }

    [Fact]
    public void TransUNet_DefaultsAreThePapers()
    {
        // R50-ViT-B_16 keeps its depth when only the widths are reduced; the loss and the optimizer recipe are the paper's.
        var options = new TransUNetOptions();
        Assert.Equal(TransUNetModelSize.Base, options.ModelSize);
        Assert.Equal(9, options.NumClasses);
        var model = new TransUNet<double>(new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional,
                NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep, inputSize: 0, inputHeight: 32, inputWidth: 32,
                inputDepth: 1, outputSize: 9),
            options: new TransUNetOptions { HiddenSize = 32, AttentionHeads = 4, MlpSize = 64 });
        var configuration = model.Network.Configuration;
        Assert.Equal(12, configuration.Depth);
        Assert.Equal(new[] { 3, 4, 9 }, configuration.BlockUnits);
        Assert.Equal(new[] { 256, 128, 64, 16 }, configuration.DecoderChannels);
        Assert.Equal(3, configuration.InputChannels);
        Assert.IsType<TransUNetDiceCrossEntropyLoss<double>>(model.DefaultLossFunction);
        var recipe = PaperOptimizerFactory.Find(model);
        Assert.NotNull(recipe);
        Assert.Equal(OptimizerKind.SgdMomentum, recipe?.Optimizer);
        Assert.Equal(0.9, recipe?.DecayRate);

        // Another image size is resized to the network's and back.
        var output = model.Predict(Input(new[] { 1, 40, 40 }));
        Assert.Equal(new[] { 9, 40, 40 }, output.Shape.ToArray());
    }
}
