using System;
using System.IO;
using System.Linq;
using System.Text.Json;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.ComputerVision;

/// <summary>
/// Issue #3049: LayoutLMv2/v3's concatenated layout embedding and spatial-aware attention bias against transformers
/// LayoutLMv3 (tools/reference-data/layoutlmv3_spatial_reference.py), and LayoutLMv3 reading its text boxes and fusing
/// text with the image.
/// </summary>
public class LayoutSpatialAttentionTests
{
    private static JsonElement Fixture()
    {
        const string name = "layoutlmv3_spatial_reference.json";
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

    /// <summary>The fixture's table(): 2u - 1, row-major [rows, dim].</summary>
    private static void Fill(EmbeddingLayer<double> layer, string name) =>
        layer.SetParameters(new Vector<double>(EastReferenceTests.Uniforms(name, layer.ParameterCount).Select(u => 2 * u - 1).ToArray()));

    private static Tensor<double> Rows(JsonElement fixture)
    {
        var rows = fixture.GetProperty("rows").EnumerateArray().SelectMany(r => r.EnumerateArray().Select(v => v.GetDouble())).ToArray();
        return new Tensor<double>(rows, new[] { rows.Length / 5, 5 });
    }

    [Fact]
    public void LayoutEmbedding_ConcatenatedLayout_MatchesTransformersLayoutLMv3()
    {
        var fixture = Fixture();
        var layer = new LayoutEmbeddingLayer<double>(vocabSize: 10, hiddenDim: 12, maxSequenceLength: 16, maxPosition2D: 1024,
            coordinateSize: 2);
        var word = layer.WordEmbeddings ?? throw new InvalidOperationException("word table");
        var tables = layer.LayoutTables;
        Fill(word, "word");
        Fill(tables.Position, "position");
        Fill(tables.X, "x");
        Fill(tables.Y, "y");
        Fill(tables.Height, "h");
        Fill(tables.Width, "w");

        var output = layer.Forward(Rows(fixture)).ToArray();
        var expected = Values(fixture.GetProperty("layout_embedding"));
        Assert.Equal(expected.Length, output.Length);
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], output[i], 10);
    }

    [Fact]
    public void RelativePositionBuckets_MatchTransformers()
    {
        var fixture = Fixture();
        var b1 = fixture.GetProperty("buckets_1d").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        var b2 = fixture.GetProperty("buckets_2d").EnumerateArray().Select(v => v.GetInt32()).ToArray();
        for (int k = 0; k < b1.Length; k++)
        {
            Assert.Equal(b1[k], LayoutSpatialAttentionBias.Bucket(k - 300, 32, 128));
            Assert.Equal(b2[k], LayoutSpatialAttentionBias.Bucket(k - 300, 64, 256));
        }
    }

    [Fact]
    public void SpatialAttentionBias_MatchesTransformersLayoutLMv3()
    {
        var fixture = Fixture();
        var tables = LayoutSpatialAttentionBias.CreateTables<double>(2);
        Fill(tables[0], "rel1d");
        Fill(tables[1], "relx");
        Fill(tables[2], "rely");
        var rows = fixture.GetProperty("rows").EnumerateArray().Select(r => r.EnumerateArray().Select(v => v.GetInt32()).ToArray()).ToArray();
        var positions = fixture.GetProperty("positions").EnumerateArray().Select(v => v.GetInt32()).ToArray();

        var bias = LayoutSpatialAttentionBias.Compute(AiDotNetEngine.Current, tables, 1, rows.Length, positions,
            rows.Select(r => r[1]).ToArray(), rows.Select(r => r[4]).ToArray(), 1.0 / Math.Sqrt(8 / 2));

        Assert.Equal(new[] { 1, 2, 6, 6 }, bias.Shape.ToArray());
        var expected = Values(fixture.GetProperty("attention_bias"));
        var actual = bias.ToArray();
        for (int i = 0; i < expected.Length; i++)
            Assert.Equal(expected[i], actual[i], 10);
    }

    private static LayoutLMv3<double> SmallV3() => new(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 16, outputSize: 4),
        options: new LayoutLMv3Options { NumClasses = 4, ImageSize = 32, PatchSize = 16, MaxSequenceLength = 64, HiddenDim = 24, NumLayers = 1, NumHeads = 2, VocabSize = 100 });

    [Fact]
    public void LayoutLMv3_TextTokensReadTheirBoxes()
    {
        // Same tokens, one box moved: a word-only text embedding gave identical outputs.
        using var model = SmallV3();
        var rows = new Tensor<double>(new double[] { 5, 10, 10, 50, 30, 7, 60, 10, 120, 30, 9, 10, 40, 90, 60 }, new[] { 3, 5 });
        var moved = rows.Clone();
        moved[1, 1] = 600;
        moved[1, 3] = 660;
        var a = model.Predict(rows).ToArray();
        var b = model.Predict(moved).ToArray();
        Assert.Equal(a.Length, b.Length);
        Assert.True(a.Zip(b, (x, y) => Math.Abs(x - y)).Max() > 1e-6);
    }

    [Fact]
    public void LayoutLMv3_EncodeMultimodal_FusesTextAndImage()
    {
        // 3 text tokens + (32 / 16)^2 = 4 patches in one sequence; the text outputs depend on the image.
        using var model = SmallV3();
        var rows = new Tensor<double>(new double[] { 5, 10, 10, 50, 30, 7, 60, 10, 120, 30, 9, 10, 40, 90, 60 }, new[] { 3, 5 });
        var dark = Tensor<double>.CreateDefault(new[] { 3, 32, 32 }, 0.1);
        var bright = Tensor<double>.CreateDefault(new[] { 3, 32, 32 }, 0.9);
        var withDark = model.EncodeMultimodal(rows, dark);
        var withBright = model.EncodeMultimodal(rows, bright);
        Assert.Equal(new[] { 1, 7, 4 }, withDark.Shape.ToArray());
        double textDelta = 0;
        for (int t = 0; t < 3; t++)
            for (int c = 0; c < 4; c++)
                textDelta = Math.Max(textDelta, Math.Abs(withDark[0, t, c] - withBright[0, t, c]));
        Assert.True(textDelta > 1e-6);
    }
}
