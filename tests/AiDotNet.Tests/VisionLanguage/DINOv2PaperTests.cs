using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.Data.Loaders;
using AiDotNet.Enums;
using AiDotNet.Models.Options;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.Optimizers;
using AiDotNet.Tensors.LinearAlgebra;
using AiDotNet.VisionLanguage.Encoders;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// DINOv2 (Oquab et al. 2024) against the original code (tools/reference-data/dinov2_reference.py), and its training, saving
/// and cloning through the builder.
/// </summary>
public class DINOv2PaperTests
{
    private const int Side = 16, Width = 16;

    /// <summary>The reference's networks; the images are given normalized, so the options' mean and deviation leave them alone.</summary>
    private static DINOv2Options Settings(bool registers) => new()
    {
        Seed = 5, ImageSize = Side, PatchSize = 4, EmbeddingDim = Width, NumLayers = 2, NumHeads = 2, UseRegisterTokens = registers,
        NumRegisterTokens = 2, UseSwiGLU = registers, ImageMean = [0, 0, 0], ImageStd = [1, 1, 1],
    };

    private static NeuralNetworkArchitecture<double> Architecture(int side = Side, int outputs = Width) => new(
        inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
        inputHeight: side, inputWidth: side, inputDepth: 3, outputSize: outputs);

    private static AdamWOptimizerOptions<double, Tensor<double>, Tensor<double>> AdamW(double rate) => new()
    {
        InitialLearningRate = rate, WeightDecay = 0.04, MaxIterations = 3, BatchSize = 4, EnableGradientClipping = true,
        MaxGradientNorm = 3,
    };

    private static Tensor<double> Images(JsonElement fixture, string size) => new(
        size == "own" ? new[] { 2, 3, 16, 16 } : new[] { 2, 3, 20, 12 },
        new Vector<double>(VisionTowerReferenceTests.Values(fixture.GetProperty("images").GetProperty(size))));

    private static DINOv2<double> Loaded(JsonElement reference, bool registers)
    {
        var model = new DINOv2<double>(Architecture(), Settings(registers));
        model.LoadTorchWeights(Stored(reference));
        return model;
    }

    /// <summary>A recorded state dict; it also knows which names it holds, as a checkpoint file does.</summary>
    private static TorchTensorSource Stored(JsonElement reference) => TorchTensorSource.From((string name) =>
        reference.GetProperty("state").TryGetProperty(name, out var stored)
            ? VisionTowerReferenceTests.Values(stored.GetProperty("values")) : null);

    [Theory(Timeout = 300000)]
    [InlineData("plain")]
    [InlineData("registers")]
    public async Task Features_AndOneAdamWStep_MatchTheOriginalCode(string name)
    {
        await Task.Yield();
        var fixture = VisionTowerReferenceTests.Fixture("dinov2_reference.json");
        var reference = fixture.GetProperty("cases").GetProperty(name);
        using var model = Loaded(reference, registers: name == "registers");
        foreach (var size in new[] { "own", "other" })
        {
            var embedding = model.EncodeImage(Images(fixture, size));
            Assert.Equal(new[] { 2, Width }, embedding.Shape.ToArray());
            VisionTowerReferenceTests.AssertClose(
                VisionTowerReferenceTests.Values(reference.GetProperty("class").GetProperty(size)), embedding, $"{size} class token");
        }

        // The reference lists the patches row by row; the model gives them as a map.
        var map = model.EncodePatches(Images(fixture, "own"));
        Assert.Equal(new[] { 2, Width, 4, 4 }, map.Shape.ToArray());
        var patches = VisionTowerReferenceTests.Values(reference.GetProperty("patches"));
        for (int b = 0; b < 2; b++)
            for (int p = 0; p < 16; p++)
                for (int c = 0; c < Width; c++)
                    Assert.Equal(patches[(b * 16 + p) * Width + c], map[b, c, p / 4, p % 4], 10);

        using var trained = Loaded(reference, registers: name == "registers");
        trained.SetBaseTrainOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(trained, AdamW(1e-3)));
        trained.Train(Images(fixture, "own"), new Tensor<double>(new[] { 2, Width }));
        VisionTowerReferenceTests.AssertClose(VisionTowerReferenceTests.Values(reference.GetProperty("class_after_adamw")),
            trained.EncodeImage(Images(fixture, "own")), "class token after one step");
    }

    [Fact]
    public void OneImage_GivesTheBatchsRow()
    {
        using var model = new DINOv2<double>(Architecture(), Settings(registers: false));
        var random = new Random(8);
        var batch = new Tensor<double>(new[] { 2, 3, Side, Side },
            new Vector<double>(Enumerable.Range(0, 2 * 3 * Side * Side).Select(_ => random.NextDouble()).ToArray()));
        var second = new Tensor<double>(new[] { 3, Side, Side }, new Vector<double>(batch.ToArray().Skip(3 * Side * Side).ToArray()));
        var embedding = model.EncodeImage(second);
        Assert.Equal(new[] { Width }, embedding.Shape.ToArray());
        VisionTowerReferenceTests.AssertClose(model.EncodeImage(batch).ToArray().Skip(Width).ToArray(), embedding, "the second image");
        Assert.Equal(new[] { Width, 4, 4 }, model.EncodePatches(second).Shape.ToArray());
        Assert.Equal(embedding.ToArray(), model.Predict(second).ToArray());
    }

    [Fact]
    public void Images_AreNormalizedWithTheOptionsMeanAndDeviation()
    {
        var settings = Settings(registers: false);
        settings.ImageMean = new DINOv2Options().ImageMean;
        settings.ImageStd = new DINOv2Options().ImageStd;
        using var normalizing = new DINOv2<double>(Architecture(), settings);
        using var plain = new DINOv2<double>(Architecture(), Settings(registers: false));
        var random = new Random(8);
        var pixels = Enumerable.Range(0, 3 * Side * Side).Select(_ => random.NextDouble()).ToArray();
        var normalized = pixels.Select((v, i) => (v - settings.ImageMean[i / (Side * Side)]) / settings.ImageStd[i / (Side * Side)]).ToArray();
        VisionTowerReferenceTests.AssertClose(
            plain.EncodeImage(new Tensor<double>(new[] { 1, 3, Side, Side }, new Vector<double>(normalized))).ToArray(),
            normalizing.EncodeImage(new Tensor<double>(new[] { 1, 3, Side, Side }, new Vector<double>(pixels))), "the normalized image");
    }

    [Fact]
    public void Options_ShapeTheNetwork()
    {
        // The published ViT-g/14's gated block: 1536 * 4 * 2 / 3 rounded up to a multiple of 8.
        var giant = new DINOv2Options { EmbeddingDim = 1536 };
        Assert.Equal(4096, giant.EmbeddingDim * giant.FfnMultiplier * 2 / 3);
        using var plain = new DINOv2<double>(Architecture(), Settings(registers: false));
        using var registers = new DINOv2<double>(Architecture(), Settings(registers: true));
        Assert.Equal(0, plain.Tower.Configuration.RegisterTokens);
        Assert.Equal(64, plain.Tower.Configuration.Intermediate);
        Assert.Equal(2, registers.Tower.Configuration.RegisterTokens);
        Assert.Equal(48, registers.Tower.Configuration.Intermediate);

        // An input of another size keeps the network of the options, whose positions it resizes.
        using var larger = new DINOv2<double>(Architecture(side: 24), Settings(registers: false));
        Assert.Equal(24, larger.ImageSize);
        Assert.Equal(plain.ParameterCount, larger.ParameterCount);
        Assert.Equal(new[] { 1, Width }, larger.EncodeImage(new Tensor<double>(new[] { 1, 3, 24, 24 })).Shape.ToArray());
    }

    [Fact]
    public void ACheckpointOfAnotherSize_NamesTheWeight()
    {
        var reference = VisionTowerReferenceTests.Fixture("dinov2_reference.json").GetProperty("cases").GetProperty("plain");
        var settings = Settings(registers: false);
        settings.NumLayers = 3;
        using var model = new DINOv2<double>(Architecture(), settings);
        Assert.Contains("encoder.layer.2", Assert.ThrowsAny<Exception>(() => model.LoadTorchWeights(Stored(reference))).Message);
        string missing = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N") + ".safetensors");
        Assert.Contains(missing, Assert.Throws<FileNotFoundException>(() => model.LoadPretrainedWeights(missing)).Message);
    }

    [Fact(Timeout = 300000)]
    public async Task Builder_TrainsPredictsSavesAndClones()
    {
        await Task.Yield();
        const int count = 12;
        var settings = Settings(registers: true);
        settings.DropPathRate = 0.2;
        settings.DropoutRate = 0.1;
        using var model = new DINOv2<double>(Architecture(), settings);
        var random = new Random(4);
        var x = new Tensor<double>(new[] { count, 3, Side, Side },
            new Vector<double>(Enumerable.Range(0, count * 3 * Side * Side).Select(_ => random.NextDouble()).ToArray()));
        var y = new Tensor<double>(new[] { count, Width },
            new Vector<double>(Enumerable.Range(0, count * Width).Select(i => i % 2 == 0 ? 0.5 : -0.5).ToArray()));
        var untrained = model.Predict(x).ToArray();
        Assert.Equal(untrained, model.Predict(x).ToArray());
        var result = await new AiModelBuilder<double, Tensor<double>, Tensor<double>>()
            .ConfigureModel(model)
            .ConfigureDataLoader(DataLoaders.FromTensors(x, y))
            .ConfigureOptimizer(new AdamWOptimizer<double, Tensor<double>, Tensor<double>>(model, AdamW(1e-2)))
            .BuildAsync();
        var trained = result.Predict(x).ToArray();
        Assert.All(trained, v => Assert.False(double.IsNaN(v) || double.IsInfinity(v)));
        double Error(double[] values) => values.Zip(y.ToArray(), (a, b) => (a - b) * (a - b)).Average();
        Assert.True(Error(trained) < Error(untrained), $"{Error(untrained)} became {Error(trained)}");

        var built = Assert.IsType<DINOv2<double>>(result.Model);
        var direct = built.Predict(x).ToArray();
        for (int i = 0; i < direct.Length; i++) Assert.Equal(direct[i], trained[i], 10);
        var other = Settings(registers: true);
        other.Seed = 9;
        using var restored = new DINOv2<double>(Architecture(), other);
        restored.Deserialize(built.Serialize());
        Assert.Equal(direct, restored.Predict(x).ToArray());
        using var clone = (DINOv2<double>)built.DeepCopy();
        Assert.Equal(direct, clone.Predict(x).ToArray());
        Assert.Equal(built.EncodePatches(x).ToArray(), clone.EncodePatches(x).ToArray());
    }
}
