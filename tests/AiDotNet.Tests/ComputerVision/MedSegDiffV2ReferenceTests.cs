using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.ComputerVision.Segmentation.Diffusion;
using AiDotNet.ComputerVision.Segmentation.Medical;
using AiDotNet.Enums;
using AiDotNet.LossFunctions;
using AiDotNet.ModelLoading;
using AiDotNet.Models.Options;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// MedSegDiff-V2 against the official implementation (KidsWithTokens/MedSegDiff, <c>UNetModel_newpreview</c> and its
/// <c>SpacedDiffusion</c>; tools/reference-data/medsegdiffv2_reference.py): the network's noise, variance and
/// calibration outputs, the reverse-diffusion posterior, and the training loss, with every weight loaded by name.
/// </summary>
public class MedSegDiffV2ReferenceTests
{
    private const double Tolerance = 1e-8;

    private static readonly Lazy<JsonElement> Data = new(() => ReadFixture("medsegdiffv2_reference.json"));
    private static readonly Lazy<JsonElement> CleanMask = new(() => ReadFixture("medsegdiffv2_xstart.json"));

    private static JsonElement ReadFixture(string name)
    {
        string relative = Path.Combine("ComputerVision", "ReferenceData", name);
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static int[] Ints(JsonElement e) => e.EnumerateArray().Select(v => v.GetInt32()).ToArray();

    private static uint NameHash(string name)
    {
        long h = 0;
        for (int i = 0; i < name.Length; i++) h += (i + 1) * (long)name[i];
        return (uint)(h % 9973);
    }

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

    // The generator's value(): running variances near 1, running means and biases small, norm scales near 1, highway
    // kernels with variance 2 / fan_in and other kernels with variance 1 / fan_in.
    private static double[] Weights(string name, int[] shape)
    {
        int count = shape.Aggregate(1, (a, b) => a * b);
        uint hash = NameHash(name);
        var values = new double[count];
        for (int j = 0; j < count; j++)
        {
            double u = Uniform(hash, j);
            if (name.EndsWith("running_var", StringComparison.Ordinal)) values[j] = 1.0 + 0.25 * u;
            else if (name.EndsWith("running_mean", StringComparison.Ordinal) || name.EndsWith(".bias", StringComparison.Ordinal)) values[j] = 0.1 * u;
            else if (shape.Length == 1) values[j] = 1.0 + 0.1 * u;
            else
            {
                int fanIn = shape.Skip(1).Aggregate(1, (a, b) => a * b);
                values[j] = Math.Sqrt((name.StartsWith("hwm.", StringComparison.Ordinal) ? 6.0 : 3.0) / fanIn) * u;
            }
        }
        return values;
    }

    private static Tensor<double> Pattern(int[] shape, double a, double b, double scale = 0.5, double offset = 0.5)
    {
        int count = shape.Aggregate(1, (x, y) => x * y);
        var values = new double[count];
        for (int i = 0; i < count; i++) values[i] = offset + scale * Math.Sin(a * i + b);
        return new Tensor<double>(values, shape);
    }

    private static Tensor<double> Concat(Tensor<double> image, Tensor<double> mask)
        => AiDotNet.Tensors.Engines.AiDotNetEngine.Current.TensorConcatenate(new[] { image, mask }, 1);

    private static void AssertMatches(string label, JsonElement expected, Tensor<double> actual)
    {
        Assert.Equal(Ints(expected.GetProperty("shape")), actual.Shape.ToArray());
        double[] values = actual.Contiguous().ToArray();
        int stride = Data.Value.GetProperty("sample_stride").GetInt32();
        double[] samples = expected.GetProperty("samples").EnumerateArray().Select(v => v.GetDouble()).ToArray();
        double scale = Math.Max(1.0, values.Max(v => Math.Abs(v)));
        for (int k = 0; k < samples.Length; k++)
            Assert.True(Math.Abs(samples[k] - values[k * stride]) <= Tolerance * scale,
                $"{label}[{k * stride}]: reference {samples[k]:R}, AiDotNet {values[k * stride]:R}.");
        double absSum = expected.GetProperty("abs_sum").GetDouble();
        Assert.True(Math.Abs(expected.GetProperty("sum").GetDouble() - values.Sum()) <= Tolerance * Math.Max(1.0, absSum), $"{label} sum");
        Assert.True(Math.Abs(absSum - values.Sum(v => Math.Abs(v))) <= Tolerance * Math.Max(1.0, absSum), $"{label} |sum|");
    }

    // The fixture's network: model_channels 64, channel_mult (1, 2), the case's blocks, attention and heads, loaded by name.
    private static MedSegDiffV2Diffusion<double> Build(JsonElement c, out long parameters,
        DiffusionPredictionType predictionType = DiffusionPredictionType.Epsilon)
    {
        var configuration = new MedSegDiffV2Configuration
        {
            ImageChannels = c.GetProperty("image_channels").GetInt32(),
            MaskChannels = 1,
            ModelChannels = 64,
            ChannelMultipliers = new[] { 1, 2 },
            ResBlocks = c.GetProperty("res_blocks").GetInt32(),
            AttentionRates = Ints(c.GetProperty("attention")),
            Heads = c.GetProperty("heads").GetInt32(),
            UseScaleShiftNorm = c.GetProperty("scale_shift").GetBoolean(),
        };
        var layers = new List<LayerBase<double>>();
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var network = new MedSegDiffV2Network<double>(engine, layers, configuration);
        network.LoadTorchWeights(TorchTensorSource.From(Weights));
        foreach (var layer in layers) layer.SetTrainingMode(false);
        parameters = layers.Sum(l => l.GetTrainableParameters().Sum(t => (long)t.Length));
        return new MedSegDiffV2Diffusion<double>(engine, network, 1000, predictionType);
    }

    private static (Tensor<double> Image, Tensor<double> Noisy) Inputs(JsonElement c)
    {
        int b = c.GetProperty("batch").GetInt32(), ch = c.GetProperty("image_channels").GetInt32();
        int h = c.GetProperty("height").GetInt32(), w = c.GetProperty("width").GetInt32();
        return (Pattern(new[] { b, ch, h, w }, 0.1, 0.3), Pattern(new[] { b, 1, h, w }, 0.21, 0.4, 1.3, 0.0));
    }

    [Theory]
    [InlineData("Heads1Plain")]
    [InlineData("Heads2ScaleShift")]
    public void Network_MatchesTheOfficialUNet(string name)
    {
        var c = Data.Value.GetProperty("cases").GetProperty(name);
        var diffusion = Build(c, out long parameters);
        Assert.Equal(c.GetProperty("parameter_count").GetInt64(), parameters);
        var (image, noisy) = Inputs(c);
        var (output, calibration) = diffusion.Network.Forward(Concat(image, noisy), diffusion.Embedding(Ints(c.GetProperty("timesteps"))));
        AssertMatches($"{name} output", c.GetProperty("output"), output);
        AssertMatches($"{name} calibration", c.GetProperty("calibration"), calibration);
    }

    [Theory]
    [InlineData(640, DiffusionPredictionType.Epsilon)]
    [InlineData(0, DiffusionPredictionType.Epsilon)]
    [InlineData(640, DiffusionPredictionType.Sample)]
    [InlineData(0, DiffusionPredictionType.Sample)]
    public void Posterior_MatchesPMeanVariance(int timestep, DiffusionPredictionType predictionType)
    {
        var c = Data.Value.GetProperty("cases").GetProperty("Heads1Plain");
        var diffusion = Build(c, out _, predictionType);
        var (image, noisy) = Inputs(c);
        var (mean, logVariance) = diffusion.Posterior(Concat(image, noisy), timestep);
        var reference = predictionType == DiffusionPredictionType.Sample ? CleanMask.Value : Data.Value;
        var expected = reference.GetProperty("posterior_steps").GetProperty(timestep.ToString(System.Globalization.CultureInfo.InvariantCulture));
        AssertMatches($"t={timestep} mean", expected.GetProperty("mean"), mean);
        AssertMatches($"t={timestep} log variance", expected.GetProperty("log_variance"), logVariance);
    }

    [Theory]
    [InlineData(DiffusionPredictionType.Epsilon)]
    [InlineData(DiffusionPredictionType.Sample)]
    public void TrainingLoss_MatchesTheRepositoryObjective(DiffusionPredictionType predictionType)
    {
        var c = Data.Value.GetProperty("cases").GetProperty("Heads1Plain");
        var diffusion = Build(c, out _, predictionType);
        var (image, _) = Inputs(c);
        int b = c.GetProperty("batch").GetInt32(), h = c.GetProperty("height").GetInt32(), w = c.GetProperty("width").GetInt32();
        var raw = Pattern(new[] { b, 1, h, w }, 0.013, 0.5).ToArray().Select(v => v > 0.6 ? 1.0 : 0.0).ToArray();
        var mask = new Tensor<double>(raw, new[] { b, 1, h, w });
        var noise = Pattern(new[] { b, 1, h, w }, 0.17, 0.9, 1.3, 0.0);
        bool direct = predictionType == DiffusionPredictionType.Sample;
        var expected = (direct ? CleanMask.Value : Data.Value).GetProperty("training_loss");
        var data = diffusion.TrainingData(image, mask, Ints(expected.GetProperty("timesteps")), noise);
        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(diffusion.Network.Layers);
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        Tensor<double> loss;
        using (var tape = new GradientTape<double>())
        {
            loss = diffusion.Loss(data, new MeanSquaredErrorLoss<double>());
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }
        double total = loss.ToArray()[0];
        double reference = expected.GetProperty("total").GetDouble();
        Assert.True(Math.Abs(total - reference) <= Tolerance * Math.Max(1.0, Math.Abs(reference)), $"loss: reference {reference:R}, AiDotNet {total:R}.");

        var step = (direct ? CleanMask.Value : ReadFixture("medsegdiffv2_adamw.json")).GetProperty("adamw_step");
        var checkedWeights = new Dictionary<string, Tensor<double>>
        {
            ["input_blocks.0.0.weight"] = diffusion.Network.InputConv.Weight,
            ["out.2.weight"] = diffusion.Network.OutConv.Weight,
            ["hwm.seg_outputs.0.weight"] = diffusion.Network.HighwaySegmentation.Weight
        };
        foreach (var item in checkedWeights)
            AssertMatches(item.Key + " gradient", step.GetProperty(item.Key).GetProperty("gradient"), gradients[item.Value]);

        var optimizer = new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(null,
            new AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>>
            {
                InitialLearningRate = 1e-4, WeightDecay = 0, EnableGradientClipping = false
            });
        optimizer.Step(new TapeStepContext<double>(parameters, gradients, total));
        foreach (var item in checkedWeights)
            AssertMatches(item.Key + " weight", step.GetProperty(item.Key).GetProperty("weight"), item.Value);
    }

    // ImprintLab/MedSegDiff 28b343f, guided_diffusion/script_util.py create_model.
    // The absent channel_mult argument selects a layout at runtime from the image size.
    [Theory]
    [InlineData(64, new int[] { 1, 2, 3, 4 })]
    [InlineData(128, new int[] { 1, 1, 2, 3, 4 })]
    [InlineData(256, new int[] { 1, 1, 2, 2, 4, 4 })]
    [InlineData(512, new int[] { 1, 1, 2, 2, 4, 4 })]
    public void DefaultChannelMultipliersFollowTheImageSize(int side, int[] expected)
    {
        var medical = new MedSegDiffV2Options();
        var diffusion = new MedSegDiffV2SegmentationOptions();
        foreach (var options in new IMedSegDiffV2Settings[] { medical, diffusion })
        {
            Assert.Null(options.ChannelMultipliers);
            var config = MedSegDiffV2Settings.Configuration(options, 3, 1, side, 0);
            Assert.Equal(expected, config.ChannelMultipliers);
            Assert.Equal(new[] { side / 16 }, config.AttentionRates);
        }
        medical.ChannelMultipliers = [1, 2];
        diffusion.ChannelMultipliers = [1, 2];
        foreach (var options in new IMedSegDiffV2Settings[] { medical, diffusion })
            Assert.Equal(new[] { 1, 2 }, MedSegDiffV2Settings.Configuration(options, 3, 1, side, 0).ChannelMultipliers);
    }

    [Fact]
    public void Defaults_AreTheRepositorys()
    {
        var options = new MedSegDiffV2Options();
        Assert.Equal(128, options.ModelChannels);
        Assert.Equal(2, options.ResBlocksPerLevel);
        Assert.Equal(new[] { 16 }, options.AttentionResolutions);
        Assert.Equal(1000, options.DiffusionSteps);
        Assert.Equal(5, options.EnsembleSize);
        var configuration = MedSegDiffV2Settings.Configuration(options, 3, 1, 256, 0.0);
        Assert.Equal(new[] { 1, 1, 2, 2, 4, 4 }, configuration.ChannelMultipliers);
        Assert.Equal(new[] { 16 }, configuration.AttentionRates);

        var arch = new NeuralNetworkArchitecture<double>(InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
            NetworkComplexity.Deep, inputSize: 0, inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 1);
        var small = new MedSegDiffV2Options { NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1 };
        var model = new MedSegDiffV2<double>(arch, options: small);
        Assert.IsType<MeanSquaredErrorLoss<double>>(model.DefaultLossFunction);
        var recipe = PaperOptimizerFactory.Find(model);
        Assert.NotNull(recipe);
        Assert.Equal(OptimizerKind.AdamW, recipe?.Optimizer);
        Assert.Equal(1e-4, recipe?.LearningRate);
        Assert.Equal(0.9999, recipe?.EmaDecay);

        // Prediction is the fused foreground probability at the image size, reproducible under the seed.
        var image = Pattern(new[] { 1, 3, 32, 32 }, 0.1, 0.3);
        var first = model.Predict(image);
        Assert.Equal(new[] { 1, 1, 32, 32 }, first.Shape.ToArray());
        Assert.All(first.ToArray(), v => Assert.InRange(v, 0.0, 1.0));
        Assert.Equal(first.ToArray(), model.Predict(image).ToArray());

        // A training step runs the denoising objective on a binary mask.
        var mask = new Tensor<double>(Pattern(new[] { 1, 1, 32, 32 }, 0.013, 0.5).ToArray().Select(v => v > 0.6 ? 1.0 : 0.0).ToArray(), new[] { 1, 1, 32, 32 });
        model.Train(image, mask);
        var segmentation = new MedSegDiffV2Segmentation<double>(arch, options: new MedSegDiffV2SegmentationOptions
        {
            NumClasses = 1, ModelChannels = 32, ChannelMultipliers = new[] { 1, 2 }, ResBlocksPerLevel = 1, DiffusionSteps = 21, EnsembleSize = 1,
        });
        Assert.Equal(new[] { 1, 1, 32, 32 }, segmentation.Predict(image).Shape.ToArray());
    }
}
