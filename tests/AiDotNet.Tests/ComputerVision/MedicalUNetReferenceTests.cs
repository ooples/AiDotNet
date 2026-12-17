using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.Interfaces;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// The medical U-Nets against their official implementations (tools/reference-data/medical_unet_reference.py): each
/// network is built with the reference package, every state-dict tensor is filled from the same formula on both sides
/// (a 32-bit hash of the tensor's name and index, scaled by its role), and the float64 forward pass on a fixed input
/// must reproduce the reference logits.
/// <list type="bullet">
/// <item>NnUNet (2D and 3D): dynamic_network_architectures' <c>PlainConvUNet</c>, the nnU-Net default network, with
/// the nnU-Net plan for the patch, including the deep-supervision outputs, and its default training loss against
/// nnunetv2's <c>DC_and_CE_loss</c> in <c>DeepSupervisionWrapper</c>.</item>
/// <item>MedNeXt (2D S and B-k5, 3D S): nnunet_mednext's <c>MedNeXt</c> from the official repository, with its
/// deep-supervision heads.</item>
/// <item>UMamba (Bot and Enc in 2D, Bot in 3D): bowang-lab/U-Mamba's <c>UMambaBot</c> / <c>UMambaEnc</c> with
/// mamba_ssm's Python sources and its pure-PyTorch <c>selective_scan_ref</c> (the CUDA scan cannot be built here),
/// in float64.</item>
/// </list>
/// </summary>
public class MedicalUNetReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() =>
    {
        const string name = "medical_unet_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    });

    private static JsonElement Model(string name) => Data.Value.GetProperty("models").GetProperty(name);

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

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

    // The generator's value(): norm scales near 1, biases small, other weights uniform with variance gain^2 / fan_in.
    private static double[] Weights(string name, int[] shape, double gain)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        int fanIn = shape.Length > 1 ? shape.Skip(1).Aggregate(1, (a, b) => a * b) : 1;
        uint hash = NameHash(name);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            values[j] = name.EndsWith("norm.weight", StringComparison.Ordinal) ? 1.0 + 0.2 * u
                : name.EndsWith(".bias", StringComparison.Ordinal) ? 0.1 * u
                : gain * Math.Sqrt(3.0 / fanIn) * u;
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

    private static NeuralNetworkArchitecture<double> Architecture(int size, int channels, int classes) =>
        new(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification, NetworkComplexity.Deep,
            inputSize: 0, inputHeight: size, inputWidth: size, inputDepth: channels, outputSize: classes);

    private static void AssertMatches(string label, JsonElement expected, Tensor<double> actual, double tolerance)
    {
        Assert.Equal(Ints(expected.GetProperty("shape")), actual.Shape.ToArray());
        double[] values = actual.Contiguous().ToArray();
        int stride = Data.Value.GetProperty("sample_stride").GetInt32();
        double[] samples = Values(expected.GetProperty("samples"));
        double scale = Math.Max(1.0, values.Max(v => Math.Abs(v)));
        for (int k = 0; k < samples.Length; k++)
            Assert.True(Math.Abs(samples[k] - values[k * stride]) <= tolerance * scale,
                $"{label}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
        double sum = expected.GetProperty("sum").GetDouble(), absSum = expected.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(sum - values.Sum()) <= tolerance * Math.Max(1.0, absSum), $"{label} sum: reference {sum:R}, AiDotNet {values.Sum():R}.");
        Assert.True(Math.Abs(absSum - values.Sum(v => Math.Abs(v))) <= tolerance * Math.Max(1.0, absSum),
            $"{label} |sum|: reference {absSum:R}, AiDotNet {values.Sum(v => Math.Abs(v)):R}.");
    }

    [Theory]
    [InlineData("NnUNet2D", NnUNetModelSize.UNet2D)]
    [InlineData("NnUNet3D", NnUNetModelSize.UNet3DFull)]
    public void NnUNet_MatchesPlainConvUNet(string name, NnUNetModelSize size)
    {
        var expected = Model(name);
        int[] inputShape = Ints(expected.GetProperty("input_shape"));
        int channels = inputShape[1], side = inputShape[inputShape.Length - 1];
        int classes = expected.GetProperty("output").GetProperty("shape")[1].GetInt32();
        var model = new NnUNet<double>(Architecture(side, channels, classes),
            options: new NnUNetOptions { NumClasses = classes, ModelSize = size });

        // The 3D transposed convolution projects to out·8 channels with a bias per projected channel (PyTorch has one
        // per output channel), so it holds 7 more biases per output channel.
        long extra = 0;
        if (size != NnUNetModelSize.UNet2D)
        {
            var features = model.Network.Features;
            for (int s = 0; s < features.Length - 1; s++) extra += 7L * features[s];
        }
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64() + extra, model.ParameterCount);

        double gain = expected.GetProperty("gain").GetDouble();
        model.LoadTorchWeights(TorchTensorSource.From((n, shape) => Weights(n, shape, gain)));
        var input = Input(inputShape);
        var outputs = model.Network.ForwardDeepSupervision(input);
        AssertMatches(name, expected.GetProperty("output"), outputs[0], Tolerance);
        var deep = expected.GetProperty("deep_supervision").EnumerateArray().ToArray();
        Assert.Equal(deep.Length + 1, outputs.Count);
        for (int i = 0; i < deep.Length; i++) AssertMatches($"{name} deep supervision {i + 1}", deep[i], outputs[i + 1], Tolerance);

        // Predict runs the same network, with or without the batch axis.
        AssertMatches($"{name} Predict", expected.GetProperty("output"), model.Predict(input), Tolerance);
        var single = model.Predict(new Tensor<double>(input.Contiguous().ToArray(), inputShape.Skip(1).ToArray()));
        Assert.Equal(inputShape.Skip(1).Select((d, i) => i == 0 ? classes : d), single.Shape.ToArray());
        // The unbatched logits are the reference's too, not only of its shape.
        var batchedSingle = new Tensor<double>(single.Contiguous().ToArray(), new[] { 1 }.Concat(single.Shape.ToArray()).ToArray());
        AssertMatches($"{name} unbatched Predict", expected.GetProperty("output"), batchedSingle, Tolerance);
    }

    [Theory]
    [InlineData("MedNeXt2D", MedNeXtModelSize.Small, 2, 3)]
    [InlineData("MedNeXt2DBaseK5", MedNeXtModelSize.Base, 2, 5)]
    [InlineData("MedNeXt3D", MedNeXtModelSize.Small, 3, 3)]
    public void MedNeXt_MatchesTheOfficialImplementation(string name, MedNeXtModelSize size, int dims, int kernel)
    {
        var expected = Model(name);
        int[] inputShape = Ints(expected.GetProperty("input_shape"));
        int channels = inputShape[1], side = inputShape[inputShape.Length - 1];
        int classes = expected.GetProperty("output").GetProperty("shape")[1].GetInt32();
        var model = new MedNeXt<double>(Architecture(side, channels, classes),
            options: new MedNeXtOptions { NumClasses = classes, ModelSize = size, SpatialDimensions = dims, KernelSize = kernel });
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64(), model.ParameterCount);

        double gain = expected.GetProperty("gain").GetDouble();
        model.LoadTorchWeights(TorchTensorSource.From((n, shape) => Weights(n, shape, gain)));
        var input = Input(inputShape);
        var outputs = model.Network.ForwardDeepSupervision(input);
        AssertMatches(name, expected.GetProperty("output"), outputs[0], Tolerance);
        var deep = expected.GetProperty("deep_supervision").EnumerateArray().ToArray();
        Assert.Equal(deep.Length + 1, outputs.Count);
        for (int i = 0; i < deep.Length; i++) AssertMatches($"{name} deep supervision {i + 1}", deep[i], outputs[i + 1], Tolerance);
        AssertMatches($"{name} Predict", expected.GetProperty("output"), model.Predict(input), Tolerance);
    }

    [Theory]
    [InlineData("UMambaBot2D", UMambaVariant.Bot, 2)]
    [InlineData("UMambaEnc2D", UMambaVariant.Enc, 2)]
    [InlineData("UMambaBot3D", UMambaVariant.Bot, 3)]
    public void UMamba_MatchesTheOfficialImplementation(string name, UMambaVariant variant, int dims)
    {
        var expected = Model(name);
        int[] inputShape = Ints(expected.GetProperty("input_shape"));
        int channels = inputShape[1], side = inputShape[inputShape.Length - 1];
        int classes = expected.GetProperty("output").GetProperty("shape")[1].GetInt32();
        var model = new UMamba<double>(Architecture(side, channels, classes),
            options: new UMambaOptions { NumClasses = classes, Variant = variant, SpatialDimensions = dims });

        // The Mamba block carries input- and output-projection biases mamba_ssm does not have: 2 · 2d + d per layer.
        long extra = 0;
        foreach (var layer in model.Layers)
            if (layer is AiDotNet.NeuralNetworks.Layers.SSM.MambaBlock<double> mamba)
                extra += mamba.GetLiveParameterTensors()[1].Length + mamba.GetLiveParameterTensors()[10].Length;
        Assert.True(extra > 0, "The network has no Mamba layer.");
        Assert.Equal(expected.GetProperty("parameter_count").GetInt64() + extra, model.ParameterCount);

        double gain = expected.GetProperty("gain").GetDouble();
        model.LoadTorchWeights(TorchTensorSource.From((n, shape) => Weights(n, shape, gain)));
        var input = Input(inputShape);
        var outputs = model.Network.ForwardDeepSupervision(input);
        AssertMatches(name, expected.GetProperty("output"), outputs[0], Tolerance);
        var deep = expected.GetProperty("deep_supervision").EnumerateArray().ToArray();
        Assert.Equal(deep.Length + 1, outputs.Count);
        for (int i = 0; i < deep.Length; i++) AssertMatches($"{name} deep supervision {i + 1}", deep[i], outputs[i + 1], Tolerance);
        AssertMatches($"{name} Predict", expected.GetProperty("output"), model.Predict(input), Tolerance);
    }

    [Theory]
    [InlineData("NnUNet2D", NnUNetModelSize.UNet2D)]
    [InlineData("NnUNet3D", NnUNetModelSize.UNet3DFull)]
    public void NnUNet_TrainingLoss_MatchesNnUNetV2(string name, NnUNetModelSize size)
    {
        var expected = Model(name);
        var reference = expected.GetProperty("training_loss");
        int[] inputShape = Ints(reference.GetProperty("input_shape"));
        int dims = inputShape.Length - 2, channels = inputShape[1], side = inputShape[inputShape.Length - 1];
        int classes = expected.GetProperty("output").GetProperty("shape")[1].GetInt32();
        var model = new NnUNet<double>(Architecture(side, channels, classes),
            options: new NnUNetOptions { NumClasses = classes, ModelSize = size });
        model.LoadTorchWeights(TorchTensorSource.From((n, shape) => Weights(n, shape, expected.GetProperty("gain").GetDouble())));

        // The default loss is nnU-Net's, with batch Dice.
        var defaultLoss = Assert.IsType<NnUNetDiceCrossEntropyLoss<double>>(model.DefaultLossFunction);
        Assert.True(defaultLoss.BatchDice);
        Assert.Equal(Values(reference.GetProperty("weights")), NnUNetDiceCrossEntropyLoss<double>.DeepSupervisionWeights(
            model.Network.ForwardDeepSupervision(Input(inputShape)).Count), new ToleranceComparer(1e-15));

        // Labels floor(i * 7 / 5) % classes over [2, 1, ...], as the generator; and the same target one-hot.
        var labelShape = new[] { inputShape[0], 1 }.Concat(inputShape.Skip(2)).ToArray();
        int count = labelShape.Aggregate(1, (a, b) => a * b);
        var labelValues = new double[count];
        for (int i = 0; i < count; i++) labelValues[i] = Math.Floor(i * 7.0 / 5) % classes;
        var labels = new Tensor<double>(labelValues, labelShape);
        int spatial = count / inputShape[0];
        var oneHotValues = new double[count * classes];
        for (int i = 0; i < count; i++)
            oneHotValues[((i / spatial) * classes + (int)labelValues[i]) * spatial + i % spatial] = 1.0;
        var oneHot = new Tensor<double>(oneHotValues, new[] { inputShape[0], classes }.Concat(inputShape.Skip(2)).ToArray());

        var input = Input(inputShape);
        foreach (var (key, batchDice) in new[] { ("batch_dice", true), ("sample_dice", false) })
        {
            var loss = new NnUNetDiceCrossEntropyLoss<double>(dims, classes, batchDice);
            double want = reference.GetProperty(key).GetDouble();
            double fromLabels = model.DeepSupervisionLoss(loss, input, labels).ToArray()[0];
            double fromOneHot = model.DeepSupervisionLoss(loss, input, oneHot).ToArray()[0];
            Assert.True(Math.Abs(want - fromLabels) <= 1e-10, $"{name} {key}: nnunetv2 {want:R}, AiDotNet {fromLabels:R}.");
            Assert.True(Math.Abs(want - fromOneHot) <= 1e-10, $"{name} {key} (one-hot): nnunetv2 {want:R}, AiDotNet {fromOneHot:R}.");
        }

        // The objective a training step minimizes is that loss.
        double objective = ((ITrainingObjectiveProvider<double>)model).EvaluateTrainingObjective(input, labels);
        Assert.True(Math.Abs(reference.GetProperty("batch_dice").GetDouble() - objective) <= 1e-10,
            $"{name} training objective {objective:R}.");
    }

    private sealed class ToleranceComparer : IEqualityComparer<double>
    {
        private readonly double _tolerance;

        public ToleranceComparer(double tolerance) => _tolerance = tolerance;

        public bool Equals(double x, double y) => Math.Abs(x - y) <= _tolerance;

        public int GetHashCode(double obj) => 0;
    }

    [Fact]
    public void NnUNet_DeepSupervisionWeights_HalveAndDropTheLowestResolution()
    {
        // nnUNetTrainer._build_loss: 1 / 2^i, the last set to 0, normalized.
        var weights = NnUNetDiceCrossEntropyLoss<double>.DeepSupervisionWeights(4);
        double[] expected = { 1 / 1.75, 0.5 / 1.75, 0.25 / 1.75, 0 };
        for (int i = 0; i < 4; i++) Assert.Equal(expected[i], weights[i], 15);
        Assert.Equal(new[] { 1.0 }, NnUNetDiceCrossEntropyLoss<double>.DeepSupervisionWeights(1));
    }

    [Fact]
    public void NnUNet_PlansLikeTheNnUNetPlanner()
    {
        // 256x256 2D: six halvings down to 4, widths capped at 512.
        var (features2d, strides2d, _, _) = PlainConvUNet<double>.Plan(2, new[] { 256, 256 });
        Assert.Equal(new[] { 32, 64, 128, 256, 512, 512, 512 }, features2d);
        Assert.Equal(new[] { 1, 2, 2, 2, 2, 2, 2 }, strides2d);
        // 128^3 3D: five halvings, widths capped at 320.
        var (features3d, _, _, _) = PlainConvUNet<double>.Plan(3, new[] { 128, 128 });
        Assert.Equal(new[] { 32, 64, 128, 256, 320, 320 }, features3d);
    }
}
