using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ComputerVision.Detection.Backbones;
using AiDotNet.ComputerVision.Detection.TextDetection;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// CRAFT and its VGG16-BN basenet against clovaai/CRAFT-pytorch's craft.py and basenet/vgg16_bn.py on top of
/// torchvision's vgg16_bn (tools/reference-data/craft_reference.py): the slice taps, the double_conv U-network with
/// align_corners=False upsampling, and conv_cls's raw region and affinity scores (issues #3031 and #3036). The weights
/// are generated from a hash of each state-dict name, identically on both sides.
/// </summary>
public class CraftReferenceTests
{
    private static JsonElement Fixture()
    {
        const string name = "craft_reference.json";
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    /// <summary>The fixture's synthetic(): batch-norm scales and variances in [0.5, 1.5), biases and means in
    /// [-0.1, 0.1), kernels uniform with Kaiming variance.</summary>
    private static double[] Synthetic(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        var u = EastReferenceTests.Uniforms(name, count);
        if (name.EndsWith("running_var", StringComparison.Ordinal) || (shape.Length == 1 && name.EndsWith(".weight", StringComparison.Ordinal)))
            return u.Select(v => 0.5 + v).ToArray();
        if (name.EndsWith("running_mean", StringComparison.Ordinal) || name.EndsWith(".bias", StringComparison.Ordinal))
            return u.Select(v => 0.1 * (2 * v - 1)).ToArray();
        double bound = Math.Sqrt(6.0 / (count / shape[0]));
        return u.Select(v => bound * (2 * v - 1)).ToArray();
    }

    private static Tensor<double> Image() =>
        new(new[] { 1, 3, 64, 64 }, new Vector<double>(EastReferenceTests.Uniforms("image", 3 * 64 * 64)));

    private static void AssertClose(double[] expected, Tensor<double> actual, double tolerance, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - actual[i]) <= tolerance * Math.Max(1, Math.Abs(expected[i])), $"{what}[{i}]: {expected[i]} vs {actual[i]}");
    }

    [Fact(Timeout = 600000)]
    public async Task Network_MatchesCraftPytorch_RawScoresAtXLarge()
    {
        await Task.Yield();
        var k = Fixture();
        // XLarge is the published decoder: double_conv(1024, 512, 256) ... double_conv(128, 64, 32), conv_cls 32/32/16/16/2.
        var craft = new CRAFT<double>(new TextDetectionOptions<double>
        {
            InputSize = new[] { 64, 64 },
            Size = AiDotNet.Models.Options.ModelSize.XLarge
        });
        craft.LoadTorchWeights(Synthetic);
        craft.SetTrainingMode(false);
        List<Tensor<double>> maps;
        using (new NoGradScope<double>())
            maps = craft.Maps(Image());
        Assert.Equal(new[] { 1, 1, 32, 32 }, maps[0].Shape.ToArray());
        AssertClose(Values(k.GetProperty("region")), maps[0], 1e-8, "region");
        AssertClose(Values(k.GetProperty("affinity")), maps[1], 1e-8, "affinity");
    }

    [Fact(Timeout = 120000)]
    public async Task LoadWeights_RejectsAVersion3FileWithTheNarrowClassifier()
    {
        var craft = new CRAFT<double>(new TextDetectionOptions<double>
        {
            InputSize = new[] { 64, 64 },
            Size = AiDotNet.Models.Options.ModelSize.Small
        });
        string path = Path.Combine(Path.GetTempPath(), "craft_v3_" + Guid.NewGuid().ToString("N") + ".bin");
        try
        {
            // The header alone: the file must be refused before any parameter is read.
            using (var writer = new BinaryWriter(File.Create(path)))
            {
                writer.Write(0x43524146);
                writer.Write(3);
                writer.Write(craft.Name);
                writer.Write(128);
            }

            var error = await Assert.ThrowsAsync<InvalidDataException>(() => craft.LoadWeightsAsync(path));
            Assert.Contains("must be retrained", error.Message, StringComparison.Ordinal);
            Assert.Contains("classifier has 8 and 4 channels", error.Message, StringComparison.Ordinal);
        }
        finally
        {
            File.Delete(path);
        }
    }

    [Fact(Timeout = 600000)]
    public async Task Vgg16BnBackbone_TapsAreCraftsBasenetSlices()
    {
        await Task.Yield();
        var k = Fixture();
        var backbone = new VGG16BNBackbone<double>();
        using (new NoGradScope<double>())
            backbone.ExtractFeatures(new Tensor<double>(new[] { 1, 3, 32, 32 }));
        backbone.LoadTorchWeights(AiDotNet.ModelLoading.TorchTensorSource.From(Synthetic).WithPrefix("basenet."));
        backbone.SetTrainingMode(false);
        List<Tensor<double>> taps;
        using (new NoGradScope<double>())
            taps = backbone.ExtractFeatures(Image());

        var shapes = k.GetProperty("tap_shapes").EnumerateArray().Select(s => s.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        var sums = Values(k.GetProperty("tap_sums"));
        var squares = Values(k.GetProperty("tap_squares"));
        Assert.Equal(5, taps.Count);
        for (int t = 0; t < taps.Count; t++)
        {
            Assert.Equal(shapes[t], taps[t].Shape.ToArray());
            var values = taps[t].ToArray();
            double sum = values.Sum(), square = values.Sum(v => v * v);
            Assert.True(Math.Abs(sum - sums[t]) <= 1e-8 * Math.Max(1, Math.Abs(sums[t])), $"tap {t} sum: {sums[t]} vs {sum}");
            Assert.True(Math.Abs(square - squares[t]) <= 1e-8 * Math.Max(1, squares[t]), $"tap {t} sum of squares: {squares[t]} vs {square}");
        }
    }
}
