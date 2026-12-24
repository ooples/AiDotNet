using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.ModelLoading;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.VisionLanguage;

/// <summary>
/// The shared vision transformer against the official ones (tools/reference-data/vision_tower_reference.py): the tokens and
/// the pooled embedding on the configured and on another image size, and the loss after one SGD step.
/// </summary>
public class VisionTowerReferenceTests
{
    private static readonly VisionTowerConfiguration Small = new()
    {
        ImageHeight = 16, ImageWidth = 16, PatchSize = 4, Hidden = 16, Layers = 2, Heads = 2, Intermediate = 24,
    };

    internal static JsonElement Fixture(string name = "vision_tower_reference.json")
    {
        string relative = Path.Combine("NeuralNetworks", "ReferenceData", name);
        string path = Path.Combine(AppContext.BaseDirectory, relative);
        if (!File.Exists(path))
        {
            var dir = new DirectoryInfo(AppContext.BaseDirectory);
            while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
            path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        }
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    internal static double[] Values(JsonElement e) => e.EnumerateArray().Select(v => v.GetDouble()).ToArray();

    private static (VisionTowerConfiguration Configuration, VisionTowerNames Names, bool Masked) Case(string name) => name switch
    {
        "clip" => (Small with
        {
            PatchBias = false, PreNorm = true, NormEpsilon = 1e-5, Activation = VisionActivation.QuickGelu, ProjectionDim = 10,
        }, VisionTowerNames.Clip, false),
        "siglip" => (Small with
        {
            ClassToken = false, Positions = VisionPositions.Patches, Activation = VisionActivation.GeluTanh,
            Pooling = VisionPooling.AttentionHead,
        }, VisionTowerNames.Siglip, false),
        // timm resizes positions with antialiasing.
        "vit" => (Small with { PositionResize = VisionPositionResize.BicubicAntialias }, VisionTowerNames.Timm, false),
        "dinov2" => (Small with { Intermediate = 32, MaskToken = true, LayerScale = 1.0 }, VisionTowerNames.Dinov2, true),
        "dinov2reg" => (Small with
        {
            MaskToken = true, LayerScale = 1.0, RegisterTokens = 2, GatedFeedForward = true, Activation = VisionActivation.Silu,
            PositionResize = VisionPositionResize.BicubicAntialias,
        }, VisionTowerNames.Dinov2Gated, false),
        "dinov3" => (Small with
        {
            MaskToken = true, LayerScale = 1.0, RegisterTokens = 2, GatedFeedForward = true, Activation = VisionActivation.Silu,
            Positions = VisionPositions.None, RotaryBase = 100, KeyBias = false, NormEpsilon = 1e-5,
        }, VisionTowerNames.Dinov3, true),
        "eva02" => (Small with
        {
            GatedFeedForward = true, Activation = VisionActivation.Silu, FeedForwardNorm = true, KeyBias = false, RotaryBase = 10000,
            RotaryLayout = VisionRotaryLayout.Indexed, RotaryReferenceGrid = 3, PositionResize = VisionPositionResize.BicubicAntialias,
        }, VisionTowerNames.Eva02, false),
        "internvit300m" => (Small with { LayerScale = 0.1, FinalNorm = false, Pooling = VisionPooling.Mean }, VisionTowerNames.InternVit, false),
        "internvit6b" => (Small with
        {
            LayerScale = 0.1, FinalNorm = false, Pooling = VisionPooling.Mean, Norm = VisionNorm.RmsNorm, QueryKeyNorm = true,
            QueryKeyValueBias = false,
        }, VisionTowerNames.InternVit, false),
        // ViTDet: the first block attends in windows of 3x3 on grids of 4x4 and 5x3, the second globally.
        "windows" => (Small with
        {
            Intermediate = 32, ClassToken = false, Positions = VisionPositions.Patches, WindowSize = 3, GlobalBlocks = new[] { 1 },
            Pooling = VisionPooling.Mean,
        }, VisionTowerNames.Timm, false),
        _ => throw new ArgumentOutOfRangeException(nameof(name)),
    };

    internal static void AssertClose(double[] expected, Tensor<double> actual, string what)
    {
        Assert.Equal(expected.Length, actual.Length);
        var values = actual.Contiguous().ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.True(Math.Abs(expected[i] - values[i]) < 1e-10, $"{what}[{i}]: {expected[i]} vs {values[i]}");
    }

    [Theory(Timeout = 300000)]
    [InlineData("clip")]
    [InlineData("siglip")]
    [InlineData("vit")]
    [InlineData("dinov2")]
    [InlineData("dinov2reg")]
    [InlineData("dinov3")]
    [InlineData("eva02")]
    [InlineData("windows")]
    [InlineData("internvit300m")]
    [InlineData("internvit6b")]
    public async Task Tower_MatchesTheOfficialModel_AndAfterOneSgdStep(string name)
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var fixture = Fixture();
        var k = fixture.GetProperty("cases").GetProperty(name);
        var (configuration, names, masked) = Case(name);
        var layers = new List<LayerBase<double>>();
        var tower = new VisionTower<double>(engine, layers, configuration);
        var state = k.GetProperty("state");
        var used = new HashSet<string>();
        tower.LoadTorchWeights(TorchTensorSource.From((key, shape) =>
        {
            var stored = state.GetProperty(key);
            Assert.Equal(stored.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()), shape);
            used.Add(key);
            return Values(stored.GetProperty("values"));
        }), names);
        Assert.Empty(state.EnumerateObject().Select(p => p.Name).Where(key => !used.Contains(key)));

        var sizes = new (string Name, int Height, int Width)[] { ("own", 16, 16), ("other", 20, 12) };
        VisionTowerOutput<double> Encode((string Name, int Height, int Width) size)
        {
            var images = new Tensor<double>(new[] { 2, 3, size.Height, size.Width },
                new Vector<double>(Values(fixture.GetProperty("images").GetProperty(size.Name))));
            var mask = new Tensor<double>(new[] { 2, (size.Height / 4) * (size.Width / 4) },
                new Vector<double>(Values(fixture.GetProperty("masks").GetProperty(size.Name))));
            return tower.Forward(images, new VisionTowerCall<double> { MaskedPatches = masked ? mask : null });
        }
        Tensor<double> Mean(Tensor<double> x) =>
            engine.ReduceMean(engine.TensorMultiply(x, x), Enumerable.Range(0, x.Rank).ToArray(), false);
        Tensor<double> Pooled(VisionTowerOutput<double> output) => output.Pooled ?? throw new InvalidOperationException("No pooled embedding.");
        Tensor<double> Loss(VisionTowerOutput<double>[] outputs) =>
            outputs.Select(o => engine.TensorAdd(Mean(o.Tokens), Mean(Pooled(o)))).Aggregate(engine.TensorAdd);

        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        VisionTowerOutput<double>[] encoded;
        Tensor<double> loss;
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            encoded = sizes.Select(Encode).ToArray();
            loss = Loss(encoded);
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }
        for (int s = 0; s < sizes.Length; s++)
        {
            var expected = k.GetProperty("sizes").GetProperty(sizes[s].Name);
            AssertClose(Values(expected.GetProperty("tokens")), encoded[s].Tokens, $"{sizes[s].Name} tokens");
            AssertClose(Values(expected.GetProperty("pooled")), Pooled(encoded[s]), $"{sizes[s].Name} pooled");
        }
        Assert.True(Math.Abs(k.GetProperty("loss").GetDouble() - loss[0]) < 1e-10, $"{k.GetProperty("loss").GetDouble()} vs {loss[0]}");

        foreach (var p in parameters)
        {
            if (!gradients.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= 0.01 * g[i];
            engine.InvalidatePersistentTensor(p);
        }
        double after;
        using (new NoGradScope<double>())
            after = Loss(sizes.Select(Encode).ToArray())[0];
        double expectedAfter = k.GetProperty("loss_after_sgd").GetDouble();
        Assert.True(Math.Abs(expectedAfter - after) < 1e-10, $"{expectedAfter} vs {after}");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ClassPooling_FollowsTheClassTokenWhenHooksInsertBeforeAndAfterIt(bool prepend)
    {
        var engine = AiDotNetEngine.Current;
        var tower = new VisionTower<double>(engine, new List<LayerBase<double>>(), Small);
        tower.InitializeLikeReference(new Random(3));
        using var noGrad = new NoGradScope<double>();
        var result = tower.Forward(new Tensor<double>(new[] { 1, 3, 16, 16 }), new VisionTowerCall<double>
        {
            BeforeBlock = (i, x, cls) =>
            {
                var extra = new Tensor<double>(new[] { 1, 1, 16 });
                if (i == 0) return prepend ? (engine.TensorConcatenate(new[] { extra, x }, 1), cls + 1) : (x, cls);
                // Insert a token between the class token and the patches without moving the class token.
                int start = cls + 1;
                var prefix = engine.TensorSlice(x, new[] { 0, 0, 0 }, new[] { 1, start, 16 });
                var patches = engine.TensorSlice(x, new[] { 0, start, 0 }, new[] { 1, 16, 16 });
                return (engine.TensorConcatenate(new[] { prefix, extra, patches }, 1), cls);
            },
        });
        var cls = engine.TensorSlice(result.Tokens, new[] { 0, prepend ? 1 : 0, 0 }, new[] { 1, 1, 16 });
        AssertClose(cls.Contiguous().ToArray(), result.Pooled!, "class token after both hooks");
    }

    [Fact]
    public void BlockHooks_AddTokensAndBlockAttention()
    {
        var engine = AiDotNetEngine.Current;
        var configuration = Small with { Pooling = VisionPooling.None };
        var tower = new VisionTower<double>(engine, new List<LayerBase<double>>(), configuration);
        tower.InitializeLikeReference(new Random(3));
        var random = new Random(4);
        var images = new Tensor<double>(new[] { 1, 3, 16, 16 },
            new Vector<double>(Enumerable.Range(0, 768).Select(_ => random.NextDouble()).ToArray()));
        using var noGrad = new NoGradScope<double>();
        var plain = tower.Forward(images, new VisionTowerCall<double> { HiddenStates = true });
        Assert.Equal(configuration.Layers + 1, plain.HiddenStates.Count);
        Assert.Throws<ArgumentException>(() => tower.Forward(images, new VisionTowerCall<double>
        {
            BeforeBlock = (_, x, _) => (x, 1), // The first patch is not a class token.
        }));

        // Pixels beyond the last whole patch are ignored.
        var wider = engine.TensorConcatenate(new[] { images, Tensor<double>.CreateDefault(new[] { 1, 3, 16, 3 }, 7.0) }, 3);
        AssertClose(plain.Tokens.Contiguous().ToArray(), tower.Forward(wider).Tokens, "tokens of a wider image");

        // A zero bias takes the other attention path and must not change anything.
        var zeroBias = tower.Forward(images, new VisionTowerCall<double> { AttentionBias = _ => new Tensor<double>(new[] { 1, 17, 17 }) });
        AssertClose(plain.Tokens.Contiguous().ToArray(), zeroBias.Tokens, "tokens with a zero bias");

        // Two tokens put in front, which no other token may attend to, leave the others as they were.
        var blocked = new Tensor<double>(new[] { 1, 19, 19 });
        for (int row = 2; row < 19; row++)
            for (int column = 0; column < 2; column++) blocked[0, row, column] = -1e30;
        var added = tower.Forward(images, new VisionTowerCall<double>
        {
            BeforeBlock = (i, x, cls) => i > 0 ? (x, cls) :
                (engine.TensorConcatenate(new[] { new Tensor<double>(new[] { 1, 2, 16 }), x }, 1), cls + 2),
            AttentionBias = _ => blocked,
        });
        Assert.Equal(new[] { 1, 19, 16 }, added.Tokens.Shape.ToArray());
        AssertClose(plain.Tokens.Contiguous().ToArray(), engine.TensorSlice(added.Tokens, new[] { 0, 2, 0 }, new[] { 1, 17, 16 }), "tokens after the added ones");
        Assert.Equal(new[] { 1, 16, 4, 4 }, tower.PatchMap(added.Tokens, added.GridHeight, added.GridWidth).Shape.ToArray());
    }

    /// <summary>The original DINOv2 code (tools/reference-data/dinov2_reference.py), whose position resize differs from Hugging
    /// Face's for the models without registers.</summary>
    [Theory(Timeout = 300000)]
    [InlineData("plain")]
    [InlineData("registers")]
    public async Task Tower_MatchesTheOriginalDinov2Code_AndAfterOneSgdStep(string name)
    {
        await Task.Yield();
        var engine = AiDotNetEngine.Current;
        var fixture = Fixture("dinov2_reference.json");
        var k = fixture.GetProperty("cases").GetProperty(name);
        bool plain = name == "plain";
        var shared = Small with { Intermediate = 64, MaskToken = true, LayerScale = 1.0, PositionResize = VisionPositionResize.BicubicOffset };
        var configuration = plain ? shared : shared with
        {
            // (int(64 * 2 / 3) + 7) // 8 * 8
            Intermediate = 48, GatedFeedForward = true, Activation = VisionActivation.Silu, RegisterTokens = 2,
            PositionResize = VisionPositionResize.BicubicAntialias,
        };
        var layers = new List<LayerBase<double>>();
        var tower = new VisionTower<double>(engine, layers, configuration);
        var state = k.GetProperty("state");
        tower.LoadTorchWeights(TorchTensorSource.From((key, shape) =>
        {
            var stored = state.GetProperty(key);
            Assert.Equal(stored.GetProperty("shape").EnumerateArray().Select(d => d.GetInt32()), shape);
            return Values(stored.GetProperty("values"));
        }), plain ? VisionTowerNames.Dinov2 : VisionTowerNames.Dinov2OriginalGated);

        var sizes = new (string Name, int Height, int Width)[] { ("own", 16, 16), ("other", 20, 12) };
        VisionTowerOutput<double> Encode((string Name, int Height, int Width) size) => tower.Forward(
            new Tensor<double>(new[] { 2, 3, size.Height, size.Width },
                new Vector<double>(Values(fixture.GetProperty("images").GetProperty(size.Name)))),
            new VisionTowerCall<double>
            {
                MaskedPatches = plain ? new Tensor<double>(new[] { 2, size.Height / 4 * (size.Width / 4) },
                    new Vector<double>(Values(fixture.GetProperty("masks").GetProperty(size.Name)))) : null,
            });
        Tensor<double> Loss(VisionTowerOutput<double>[] outputs) => outputs.Select(o =>
        {
            var token = o.Pooled ?? throw new InvalidOperationException("No pooled embedding.");
            return engine.ReduceMean(engine.TensorMultiply(token, token), new[] { 0, 1 }, false);
        }).Aggregate(engine.TensorAdd);

        var parameters = AiDotNet.Training.TapeTrainingStep<double>.CollectParameters(layers);
        VisionTowerOutput<double>[] encoded;
        Tensor<double> loss;
        Dictionary<Tensor<double>, Tensor<double>> gradients;
        using (var tape = new GradientTape<double>())
        {
            encoded = sizes.Select(Encode).ToArray();
            loss = Loss(encoded);
            gradients = tape.ComputeGradients(loss, sources: parameters);
        }
        for (int i = 0; i < sizes.Length; i++)
            AssertClose(Values(k.GetProperty("tokens").GetProperty(sizes[i].Name)), encoded[i].Tokens, $"{sizes[i].Name} tokens");
        Assert.True(Math.Abs(k.GetProperty("loss").GetDouble() - loss[0]) < 1e-10, $"{k.GetProperty("loss").GetDouble()} vs {loss[0]}");
        foreach (var p in parameters)
        {
            if (!gradients.TryGetValue(p, out var g)) continue;
            for (int i = 0; i < p.Length; i++) p[i] -= 0.01 * g[i];
            engine.InvalidatePersistentTensor(p);
        }
        using var noGrad = new NoGradScope<double>();
        double after = Loss(sizes.Select(Encode).ToArray())[0], expected = k.GetProperty("loss_after_sgd").GetDouble();
        Assert.True(Math.Abs(expected - after) < 1e-10, $"{expected} vs {after}");
    }

    private static (VisionTower<double> Tower, Tensor<double> Images) Drawn(VisionTowerConfiguration configuration)
    {
        var tower = new VisionTower<double>(AiDotNetEngine.Current, new List<LayerBase<double>>(), configuration);
        tower.InitializeLikeReference(new Random(3));
        var random = new Random(4);
        return (tower, new Tensor<double>(new[] { 1, 3, 16, 16 },
            new Vector<double>(Enumerable.Range(0, 768).Select(_ => random.NextDouble()).ToArray())));
    }

    [Fact]
    public void Encode_OfSomePatches_EqualsHidingTheOthersFromAttention()
    {
        var engine = AiDotNetEngine.Current;
        var (tower, images) = Drawn(Small);
        using var noGrad = new NoGradScope<double>();
        var patches = tower.AddPositions(tower.EmbedPatches(images), 4, 4);
        AssertClose(tower.Forward(images).Tokens.Contiguous().ToArray(), tower.Encode(patches, 4, 4).Tokens, "tokens of all patches");

        var kept = new[] { 1, 6, 7, 12 };
        var some = tower.Encode(engine.TensorIndexSelect(patches, new Tensor<int>(kept, new[] { 4 }), 1), 4, 4).Tokens;
        var hidden = new Tensor<double>(new[] { 1, 17, 17 });
        for (int column = 1; column < 17; column++)
            if (!kept.Contains(column - 1))
                for (int row = 0; row < 17; row++) hidden[0, row, column] = -1e30;
        var all = tower.Encode(patches, 4, 4, new VisionTowerCall<double> { AttentionBias = _ => hidden }).Tokens;
        var rows = new[] { 0 }.Concat(kept.Select(i => i + 1)).ToArray();
        AssertClose(engine.TensorIndexSelect(all, new Tensor<int>(rows, new[] { 5 }), 1).Contiguous().ToArray(), some, "tokens of four patches");

        var (rotary, _) = Drawn(Small with { Positions = VisionPositions.None, RotaryBase = 100 });
        Assert.Throws<ArgumentException>(() => rotary.Encode(engine.TensorSlice(patches, new[] { 0, 0, 0 }, new[] { 1, 4, 16 }), 4, 4));
    }

    [Fact]
    public void RebindLayerAliases_RunsTheReplacedLayers()
    {
        var configuration = Small with { LayerScale = 0.5, RegisterTokens = 2, Pooling = VisionPooling.AttentionHead, ProjectionDim = 5 };
        var engine = AiDotNetEngine.Current;
        List<LayerBase<double>> own = new(), others = new();
        var tower = new VisionTower<double>(engine, own, configuration);
        var other = new VisionTower<double>(engine, others, configuration);
        tower.InitializeLikeReference(new Random(3));
        other.InitializeLikeReference(new Random(9));
        var images = Drawn(Small).Images;
        using var noGrad = new NoGradScope<double>();
        var expected = other.Forward(images);
        double[] Pooled(VisionTowerOutput<double> output) =>
            (output.Pooled ?? throw new InvalidOperationException("No pooled embedding.")).Contiguous().ToArray();
        Assert.NotEqual(Pooled(expected), Pooled(tower.Forward(images)));

        tower.RebindLayerAliases(own, others);
        var actual = tower.Forward(images);
        Assert.Equal(expected.Tokens.Contiguous().ToArray(), actual.Tokens.Contiguous().ToArray());
        Assert.Equal(Pooled(expected), Pooled(actual));
        Assert.Throws<InvalidDataException>(() => tower.RebindLayerAliases(others, own.Take(3).ToList()));
    }

    [Fact]
    public void DropPath_GrowsFromZeroInTheFirstBlock()
    {
        var (tower, images) = Drawn(Small with { DropPathRate = 0.999999, DropPathIncreases = true });
        using var noGrad = new NoGradScope<double>();
        var plain = tower.Forward(images, new VisionTowerCall<double> { HiddenStates = true }).HiddenStates;
        var training = tower.Forward(images, new VisionTowerCall<double> { HiddenStates = true, DropPath = new Random(5) }).HiddenStates;
        AssertClose(plain[1].Contiguous().ToArray(), training[1], "the first block, which drops nothing");
        AssertClose(plain[1].Contiguous().ToArray(), training[2], "the last block, which drops both branches");
        Assert.Contains(Enumerable.Range(0, plain[2].Length), i => Math.Abs(plain[1].Contiguous().ToArray()[i] - plain[2].Contiguous().ToArray()[i]) > 1e-6);
    }

    [Fact]
    public void Dropout_ZeroesItsShareAndScalesTheRest()
    {
        var (tower, images) = Drawn(Small with { Dropout = 0.3 });
        using var noGrad = new NoGradScope<double>();
        double[] First(VisionTower<double> of, Random? random, int state) =>
            of.Forward(images, new VisionTowerCall<double> { HiddenStates = true, DropPath = random }).HiddenStates[state].Contiguous().ToArray();
        var plain = First(tower, null, 0);
        var dropped = First(tower, new Random(6), 0);
        Assert.InRange(dropped.Count(v => v == 0) / (double)dropped.Length, 0.18, 0.42);
        for (int i = 0; i < plain.Length; i++)
            Assert.True(dropped[i] == 0 || Math.Abs(dropped[i] - plain[i] / 0.7) < 1e-12, $"value {i}: {plain[i]} became {dropped[i]}");

        // The attention's own dropout leaves the first block's input alone and changes its output.
        var (attention, _) = Drawn(Small with { AttentionDropout = 0.3 });
        Assert.Equal(First(attention, null, 0), First(attention, new Random(6), 0));
        Assert.NotEqual(First(attention, null, 1), First(attention, new Random(6), 1));
    }

    [Fact]
    public void Dinov2StartWeights_FollowTheOriginalCode()
    {
        var (tower, _) = Drawn(Small with
        {
            MaskToken = true, RegisterTokens = 2, LayerScale = 1.0, Initialization = VisionInitialization.Dinov2,
        });
        double[] Of(LayerBase<double>? layer) => (layer ?? throw new InvalidOperationException("The layer is missing.")).GetParameters().ToArray();
        double Deviation(double[] values) => Math.Sqrt(values.Average(v => v * v));
        Assert.All(Of(tower.ClassToken).Concat(Of(tower.RegisterTokens)), v => Assert.InRange(Math.Abs(v), 0, 1e-5));
        Assert.All(Of(tower.ClassToken), v => Assert.NotEqual(0.0, v));
        Assert.All(Of(tower.MaskToken), v => Assert.Equal(0.0, v));
        Assert.All(Of(tower.Blocks[0].Scale1), v => Assert.Equal(1.0, v));
        // PyTorch's default for a convolution of 3 * 4 * 4 inputs: uniform within 1 / sqrt(48).
        double bound = 1 / Math.Sqrt(48);
        var projection = Of(tower.PatchEmbedding);
        Assert.InRange(projection.Max(v => Math.Abs(v)), 0.95 * bound, bound);
        Assert.InRange(Deviation(projection), 0.9 * bound / Math.Sqrt(3), 1.1 * bound / Math.Sqrt(3));
        Assert.InRange(Deviation(Of(tower.Positions)), 0.016, 0.024);
        Assert.InRange(Deviation(Of(tower.Blocks[1].Up).Where(v => v != 0).ToArray()), 0.016, 0.024);
    }
}
