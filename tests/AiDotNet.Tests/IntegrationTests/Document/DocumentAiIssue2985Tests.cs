using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Document.GraphBased;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Document.OCR.TextDetection;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.IntegrationTests.Document;

/// <summary>
/// Regression tests for issue #2985: PSENet coordinates and rotated polygons, PICK / LiLT serialize round
/// trips, and batched packed <c>[B, S, 5]</c> layout input on the token document models.
/// </summary>
public class DocumentAiIssue2985Tests
{
    private static NeuralNetworkArchitecture<double> Arch(int size = 224) => new(
        InputType.ThreeDimensional, NeuralNetworkTaskType.MultiClassClassification,
        inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: 5);

    // ---- Bug 1: PSENet kernel maps are upsampled to the page before the expansion ----

    [Fact(Timeout = 120000)]
    public async Task PSENet_ProbabilityMap_IsAtPageResolution()
    {
        using var pse = new PSENet<double>(Arch(64), options: new PSENetOptions { ImageSize = 64 });
        using var page = new Tensor<double>(new[] { 1, 3, 64, 64 });
        var map = pse.GetProbabilityMap(page);
        Assert.Equal(new[] { 64, 64 }, map.Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task PSENet_UpsampleToInput_MatchesTorchBilinear()
    {
        // torch: x = sin(0.7 * arange(32, float64)).reshape(1, 2, 4, 4)
        //        y = F.interpolate(x, size=(16, 16), mode='bilinear', align_corners=False)
        //        y[0,0,0,0], y[0,0,5,7], y[0,1,15,15], y[0,1,9,2]
        using var pse = new PSENet<double>(Arch(64), options: new PSENetOptions { ImageSize = 64 });
        using var head = new Tensor<double>(new[] { 1, 2, 4, 4 });
        for (int c = 0; c < 2; c++)
            for (int y = 0; y < 4; y++)
                for (int x = 0; x < 4; x++)
                    head[0, c, y, x] = Math.Sin(0.7 * ((c * 16) + (y * 4) + x));
        using var target = new Tensor<double>(new[] { 1, 3, 16, 16 });
        var up = pse.UpsampleToInput(head, target);
        Assert.Equal(new[] { 1, 2, 16, 16 }, up.Shape.ToArray());
        Assert.Equal(0.0, up[0, 0, 0, 0], 12);
        Assert.Equal(-0.381297915057316, up[0, 0, 5, 7], 12);
        Assert.Equal(0.287052651327728, up[0, 1, 15, 15], 12);
        Assert.Equal(-0.664690130668183, up[0, 1, 9, 2], 12);
    }

    [Fact(Timeout = 120000)]
    public async Task PSENet_RegionBox_IsInPagePixels()
    {
        // One text blob at map rows 3-5, columns 2-10 of a 14 x 14 head output for a 224 x 224 page: after the
        // reference upsampling (bilinear to the page), the region spans page pixels, not map indices.
        using var pse = new PSENet<double>(Arch(224), options: new PSENetOptions { ImageSize = 224 });
        int kernels = (int)pse.GetModelMetadata().Complexity;
        using var head = new Tensor<double>(new[] { 1, kernels, 14, 14 });
        for (int k = 0; k < kernels; k++)
            for (int y = 0; y < 14; y++)
                for (int x = 0; x < 14; x++)
                    head[0, k, y, x] = y >= 3 && y <= 5 && x >= 2 && x <= 10 ? 6.0 : -6.0;
        using var target = new Tensor<double>(new[] { 1, 3, 224, 224 });
        var up = pse.UpsampleToInput(head, target);
        var regions = pse.ParsePSENetOutput(up, 0.5);
        var region = Assert.Single(regions);
        double x0 = region.BoundingBox[0], y0 = region.BoundingBox[1], x1 = region.BoundingBox[2], y1 = region.BoundingBox[3];
        // torch: h = full((1,1,14,14), -6.0); h[0,0,3:6,2:11] = 6.0
        //        u = F.interpolate(h, size=(224,224), mode='bilinear', align_corners=False)[0,0] > 0
        //        x0, y0, x1, y1 of nonzero(u) = 32, 48, 175, 95
        Assert.Equal(32.0, x0);
        Assert.Equal(48.0, y0);
        Assert.Equal(175.0, x1);
        Assert.Equal(95.0, y1);
    }

    // ---- Bug 2: rotated text gets its minimum-area rectangle ----

    private static List<(int y, int x)> RotatedBar()
    {
        var pixels = new List<(int y, int x)>();
        for (int y = 0; y < 40; y++)
            for (int x = 0; x < 40; x++)
            {
                double u = ((x - 20) + (y - 20)) / Math.Sqrt(2), v = ((x - 20) - (y - 20)) / Math.Sqrt(2);
                if (Math.Abs(u) <= 15 && Math.Abs(v) <= 4) pixels.Add((y, x));
            }
        return pixels;
    }

    private static double ShoelaceArea(IReadOnlyList<(double x, double y)> polygon)
    {
        double twice = 0;
        for (int i = 0; i < polygon.Count; i++)
        {
            var a = polygon[i];
            var b = polygon[(i + 1) % polygon.Count];
            twice += (a.x * b.y) - (b.x * a.y);
        }
        return Math.Abs(twice) / 2;
    }

    [Fact(Timeout = 120000)]
    public async Task PSENet_RotatedText_ConvexHullMatchesScipy()
    {
        // scipy.spatial.ConvexHull(points): 237 points, 4 vertices [[7,12],[12,7],[33,28],[28,33]], volume 210.0
        var pixels = RotatedBar();
        Assert.Equal(237, pixels.Count);
        var hull = PSENet<double>.ConvexHull(pixels);
        Assert.Equal(4, hull.Count);
        Assert.Equal(210.0, ShoelaceArea(hull), 9);
    }

    [Fact(Timeout = 120000)]
    public async Task PSENet_RotatedText_MinAreaRectMatchesOpenCv()
    {
        // cv2.minAreaRect(points.astype(float32)) = ((20, 20), (7.0710664, 29.698484), -45), area 209.99995;
        // cv2.boxPoints = [[28, 33], [7, 12], [12, 7], [33, 28]]
        var rect = PSENet<double>.MinAreaRectangle(RotatedBar());
        Assert.Equal(4, rect.Count);
        Assert.Equal(210.0, ShoelaceArea(rect), 6);
        var expected = new[] { (28.0, 33.0), (7.0, 12.0), (12.0, 7.0), (33.0, 28.0) };
        foreach (var (ex, ey) in expected)
            Assert.Contains(rect, c => Math.Abs(c.x - ex) < 1e-6 && Math.Abs(c.y - ey) < 1e-6);
    }

    // ---- Bug 3: PICK round trip ----

    private static Tensor<double> PackedRows(int seq, int seed, int vocab = 1000)
    {
        var x = new Tensor<double>(new[] { seq, 5 });
        var r = new Random(seed);
        for (int i = 0; i < seq; i++)
        {
            x[i, 0] = r.Next(1, vocab);
            x[i, 1] = (10 * i) + r.Next(0, 5); x[i, 2] = 20 + r.Next(0, 50);
            x[i, 3] = x[i, 1] + 8 + r.Next(0, 30); x[i, 4] = x[i, 2] + 10 + r.Next(0, 30);
        }
        return x;
    }

    private static void AssertSame(Tensor<double> expected, Tensor<double> actual, double tol = 1e-9)
    {
        Assert.Equal(expected.Shape.ToArray(), actual.Shape.ToArray());
        var e = expected.ToArray();
        var a = actual.ToArray();
        for (int i = 0; i < e.Length; i++)
            Assert.True(Math.Abs(e[i] - a[i]) <= tol, $"index {i}: expected {e[i]}, got {a[i]}");
    }

    [Fact(Timeout = 120000)]
    public async Task PICK_SerializeRoundTrip_ReproducesPredictions()
    {
        using var pick = new PICK<double>(Arch());
        using var x = PackedRows(6, 1);
        var y = pick.Predict(x);
        using var copy = new PICK<double>(Arch());
        copy.Deserialize(pick.Serialize());
        AssertSame(y, copy.Predict(x));
    }

    // ---- Bug 4: LiLT round trip with HiddenDim not a multiple of 6 ----

    [Theory(Timeout = 120000)]
    [InlineData(16, 2)]
    [InlineData(64, 4)]
    public async Task LiLT_SerializeRoundTrip_HiddenDimNotMultipleOfSix(int hidden, int heads)
    {
        using var lilt = new LiLT<double>(Arch(), new LiLTOptions { HiddenDim = hidden, NumHeads = heads, NumLayers = 1 });
        using var x = PackedRows(6, 1);
        var y = lilt.Predict(x);
        using var copy = new LiLT<double>(Arch(), new LiLTOptions { HiddenDim = hidden, NumHeads = heads, NumLayers = 1 });
        copy.Deserialize(lilt.Serialize());
        AssertSame(y, copy.Predict(x));
    }

    // ---- Bug 5: batched packed [B, S, 5] gives B per-document outputs ----

    private static Tensor<double> Stack(Tensor<double> a, Tensor<double> b)
    {
        int seq = a.Shape[0];
        var x = new Tensor<double>(new[] { 2, seq, 5 });
        for (int i = 0; i < seq; i++)
            for (int j = 0; j < 5; j++)
            {
                x[0, i, j] = a[i, j];
                x[1, i, j] = b[i, j];
            }
        return x;
    }

    private static void AssertBatchMatchesSingles(Func<Tensor<double>, Tensor<double>> predict, int seq = 6)
    {
        using var a = PackedRows(seq, 1);
        using var b = PackedRows(seq, 2);
        var ya = predict(a).ToArray();
        var yb = predict(b).ToArray();
        using var stacked = Stack(a, b);
        var batched = predict(stacked);
        Assert.Equal(2, batched.Shape[0]);
        var y = batched.ToArray();
        Assert.Equal(ya.Length + yb.Length, y.Length);
        for (int i = 0; i < ya.Length; i++)
            Assert.True(Math.Abs(ya[i] - y[i]) <= 1e-9, $"doc 0 index {i}: {ya[i]} vs {y[i]}");
        for (int i = 0; i < yb.Length; i++)
            Assert.True(Math.Abs(yb[i] - y[ya.Length + i]) <= 1e-9, $"doc 1 index {i}: {yb[i]} vs {y[ya.Length + i]}");
    }

    [Fact(Timeout = 120000)]
    public async Task LayoutLM_BatchedPackedInput_MatchesPerDocument()
    {
        using var m = new LayoutLM<double>(Arch(), new LayoutLMOptions { HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000 });
        m.SetTrainingMode(false);
        AssertBatchMatchesSingles(m.Predict);
    }

    [Fact(Timeout = 120000)]
    public async Task LiLT_BatchedPackedInput_MatchesPerDocument()
    {
        using var m = new LiLT<double>(Arch(), new LiLTOptions { HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000 });
        m.SetTrainingMode(false);
        AssertBatchMatchesSingles(m.Predict);
    }

    [Fact(Timeout = 120000)]
    public async Task LayoutLMv2_BatchedPackedInput_MatchesPerDocument()
    {
        using var m = new LayoutLMv2<double>(Arch(32), new LayoutLMv2Options
        { ImageSize = 32, HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000, VisualBackboneChannels = 8 });
        m.SetTrainingMode(false);
        AssertBatchMatchesSingles(m.Predict);
    }

    [Fact(Timeout = 120000)]
    public async Task LayoutXLM_BatchedPackedInput_MatchesPerDocument()
    {
        using var m = new LayoutXLM<double>(Arch(32), new LayoutXLMOptions
        { ImageSize = 32, HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000, VisualBackboneChannels = 8 });
        m.SetTrainingMode(false);
        AssertBatchMatchesSingles(m.Predict);
    }

    [Fact(Timeout = 120000)]
    public async Task LayoutLMv3_BatchedPackedInput_MatchesPerDocument()
    {
        using var m = new LayoutLMv3<double>(Arch(32), new LayoutLMv3Options
        { ImageSize = 32, HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000 });
        m.SetTrainingMode(false);
        AssertBatchMatchesSingles(m.Predict);
    }

    // A one-token packed batch [2, 1, 5]: the split token IDs must keep their sequence axis.
    [Fact(Timeout = 120000)]
    public async Task LiLT_BatchedSingleTokenPackedInput_MatchesPerDocument()
    {
        using var m = new LiLT<double>(Arch(), new LiLTOptions { HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000 });
        m.SetTrainingMode(false);
        AssertBatchMatchesSingles(m.Predict, seq: 1);
    }

    // With PackedLayoutRows off, an ordinary [2, 5] token batch is two five-token documents, never packed rows.
    private static void AssertFiveTokenBatchMatchesSingles(Func<Tensor<double>, Tensor<double>> predict)
    {
        double[] first = { 500, 900, 800, 100, 50 };
        double[] second = { 7, 600, 300, 20, 10 };
        using var batch = new Tensor<double>(new[] { 2, 5 }, new Vector<double>(first.Concat(second).ToArray()));
        using var single1 = new Tensor<double>(new[] { 1, 5 }, new Vector<double>(first));
        using var single2 = new Tensor<double>(new[] { 1, 5 }, new Vector<double>(second));
        var ya = predict(single1).ToArray();
        var yb = predict(single2).ToArray();
        var batched = predict(batch);
        Assert.Equal(2, batched.Shape[0]);
        var y = batched.ToArray();
        Assert.Equal(ya.Length + yb.Length, y.Length);
        for (int i = 0; i < ya.Length; i++)
            Assert.True(Math.Abs(ya[i] - y[i]) <= 1e-9, $"doc 0 index {i}: {ya[i]} vs {y[i]}");
        for (int i = 0; i < yb.Length; i++)
            Assert.True(Math.Abs(yb[i] - y[ya.Length + i]) <= 1e-9, $"doc 1 index {i}: {yb[i]} vs {y[ya.Length + i]}");
    }

    [Fact(Timeout = 120000)]
    public async Task LayoutLMv3_PackedRowsOff_FiveTokenBatchIsNotUnpacked()
    {
        using var m = new LayoutLMv3<double>(Arch(32), new LayoutLMv3Options
        { ImageSize = 32, HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000, PackedLayoutRows = false });
        m.SetTrainingMode(false);
        AssertFiveTokenBatchMatchesSingles(m.Predict);
    }

    [Fact(Timeout = 120000)]
    public async Task LayoutLM_PackedRowsOff_FiveTokenBatchIsNotUnpacked()
    {
        using var m = new LayoutLM<double>(Arch(), new LayoutLMOptions
        { HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000, PackedLayoutRows = false });
        m.SetTrainingMode(false);
        AssertFiveTokenBatchMatchesSingles(m.Predict);
    }

    [Fact(Timeout = 120000)]
    public async Task LiLT_PackedRowsOff_FiveTokenBatchIsNotUnpacked()
    {
        using var m = new LiLT<double>(Arch(), new LiLTOptions
        { HiddenDim = 16, NumHeads = 2, NumLayers = 1, VocabSize = 1000, PackedLayoutRows = false });
        m.SetTrainingMode(false);
        AssertFiveTokenBatchMatchesSingles(m.Predict);
    }
    // ---- DocBank: ReLU after every BatchNorm, and EncodeDocument runs the same backbone as Predict ----

    private static Tensor<double> DocBankPage()
    {
        var page = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < page.Length; i++) page.SetFlat(i, 0.5 + 0.5 * Math.Sin(0.37 * i + 0.2));
        return page;
    }

    private static AiDotNet.Document.Analysis.PageSegmentation.DocBank<double> DocBankWithKnownWeights()
    {
        var model = new AiDotNet.Document.Analysis.PageSegmentation.DocBank<double>(Arch(32),
            options: new DocBankOptions { ImageSize = 32, BackboneChannels = 4, HiddenDim = 4, NumClasses = 3 });
        model.SetTrainingMode(false);
        using (var warmUp = DocBankPage()) model.Predict(warmUp);
        int index = 0;
        foreach (var layer in model.Layers)
        {
            index++;
            int n = (int)layer.ParameterCount;
            if (n == 0) continue;
            bool batchNorm = layer is AiDotNet.NeuralNetworks.Layers.BatchNormalizationLayer<double>;
            var v = new double[n];
            for (int i = 0; i < n; i++)
            {
                // BatchNorm vectors are [gamma, beta, running mean, running variance]; the variance stays positive.
                v[i] = batchNorm && i >= 3 * n / 4
                    ? 1 + 0.25 * Math.Sin(0.9 * i + index)
                    : (batchNorm && i < n / 4 ? 1 : 0) + 0.05 * Math.Sin(0.7 * i + 0.1 * index);
            }

            layer.SetParameters(new Vector<double>(v));
        }

        return model;
    }

    // float64 torch 2.16 rebuild of CreateDefaultDocBankLayers with the same weights: ImageNet normalization,
    // conv7x7/2 -> BN -> ReLU -> max_pool2d(3, 2), two x + conv3x3(x) -> BN -> ReLU, conv3x3/2 -> BN -> ReLU,
    // conv3x3 -> BN -> ReLU, conv1x1 (F.conv2d, F.batch_norm(training=False, eps=1e-5), F.relu). DocBank's backbone is a
    // ResNet (He et al. 2016), which puts a ReLU after every BatchNorm; without them the backbone was one affine map.
    private static readonly double[] DocBankTorchLogits =
    {
        -0.03125353244464404, -0.03125353244464404, -0.03125353244464404, -0.03125353244464404,
        0.4357785641095805, 0.6787124538707311, 0.5684168633672376, 0.344498965367676,
        -0.03125353244464404, -0.03125353244464404, -0.03125353244464404, -0.03125353244464404,
        -0.03125353244464404, 0.1846045167653389, 0.32367119327040306, 0.2732545365489397,
        -0.04904681150332458, -0.04904681150332458, -0.04904681150332458, -0.04904681150332458,
        -0.8266787815273796, -1.2742309168026391, -1.0991428370733993, -0.7236479582458978,
        -0.04904681150332458, -0.04904681150332458, -0.04904681150332458, -0.04904681150332458,
        -0.04904681150332458, -0.3428732782806879, -0.6053927730137527, -0.5552774714184209,
        -0.04377260873442143, -0.04377260873442143, -0.04377260873442143, -0.04377260873442143,
        0.9545997246610443, 1.555053075840515, 1.3354048657326787, 0.8517234364563553,
        -0.04377260873442143, -0.04377260873442143, -0.04377260873442143, -0.04377260873442143,
        -0.04377260873442143, 0.29406906461033355, 0.6497058537023531, 0.6056829968788779
    };

    [Fact(Timeout = 120000)]
    public async Task DocBank_Predict_MatchesTorchResNetWithReLUs()
    {
        await Task.Yield();
        using var model = DocBankWithKnownWeights();
        using var page = DocBankPage();
        var y = model.Predict(page);
        Assert.Equal(new[] { 1, 3, 4, 4 }, y.Shape.ToArray());
        for (int i = 0; i < DocBankTorchLogits.Length; i++)
            Assert.True(Math.Abs(y.GetFlat(i) - DocBankTorchLogits[i]) < 1e-12, $"logit {i}: {y.GetFlat(i)} vs torch {DocBankTorchLogits[i]}");
    }

    [Fact(Timeout = 120000)]
    public async Task DocBank_EncodeDocumentAndSegmentationMask_RunTheSameNetworkAsPredict()
    {
        await Task.Yield();
        // EncodeDocument, SegmentPage and GetSegmentationMask went through the base Forward, which reshapes the
        // [C, H, W] maps for a sequence model and threw "Expected input depth 64, but got 1".
        using var model = DocBankWithKnownWeights();
        using var page = DocBankPage();
        var predicted = model.Predict(page);
        var encoded = model.EncodeDocument(page);
        Assert.Equal(predicted.Shape.ToArray(), encoded.Shape.ToArray());
        for (int i = 0; i < predicted.Length; i++)
            Assert.Equal(predicted.GetFlat(i), encoded.GetFlat(i), 14);
        Assert.NotNull(model.GetSegmentationMask(page));
        Assert.NotNull(model.SegmentPage(page));
    }

    // ---- DiT: BEiT encoder layers are residual ----

    [Fact(Timeout = 120000)]
    public async Task DiT_EncoderBlocks_AreResidual()
    {
        await Task.Yield();
        // DiT (Li et al. 2022) is BEiT: pre-norm layers x + Attn(LN(x)), x + MLP(LN(x)) (transformers BeitLayer).
        // With every encoder layer's weights at zero each layer is the identity, so the class logits still read the
        // page. The old stack (MHA -> LN -> Dense -> Dense -> LN, no skip) gave identical logits for every page.
        using var model = new DiT<double>(Arch(32), new DiTOptions { ImageSize = 32, PatchSize = 16, HiddenDim = 8, NumHeads = 2, NumLayers = 2, NumClasses = 3 });
        model.SetTrainingMode(false);
        using var pageA = DocBankPage();
        using var pageB = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < pageB.Length; i++) pageB.SetFlat(i, 0.5 + 0.5 * Math.Cos(0.23 * i + 1.1));
        model.Predict(pageA);
        var p = model.GetParameters();
        for (int i = 0; i < p.Length; i++) p[i] = 0.2 * Math.Sin(0.31 * i + 0.4);
        model.SetParameters(p);

        int head = model.Layers.Count - 1, zeroed = 0;
        for (int i = 0; i < head; i++)
        {
            var layer = model.Layers[i];
            if (layer is AiDotNet.NeuralNetworks.Layers.TransformerEncoderBlock<double>
                or AiDotNet.NeuralNetworks.Layers.MultiHeadAttentionLayer<double>
                or AiDotNet.NeuralNetworks.Layers.DenseLayer<double>)
            {
                layer.SetParameters(new Vector<double>(new double[layer.ParameterCount]));
                zeroed++;
            }
        }

        Assert.True(zeroed > 0);
        var a = model.Predict(pageA);
        var b = model.Predict(pageB);
        double diff = 0;
        for (int i = 0; i < a.Length; i++) diff = Math.Max(diff, Math.Abs(a.GetFlat(i) - b.GetFlat(i)));
        Assert.True(diff > 1e-6, $"DiT with zeroed encoder layers: logits differ by {diff} between two pages.");
        Assert.DoesNotContain(model.Layers, l => l is AiDotNet.NeuralNetworks.Layers.MultiHeadAttentionLayer<double>);
    }

    // ---- TRIE: Multimodal context block couples visual and text nodes (Zhang et al. 2020, Sec. 3.2) ----

    [Fact(Timeout = 120000)]
    public async Task TRIE_PredictMultimodal_TextNodeScoresDependOnDocumentImage()
    {
        await Task.Yield();
        using var model = new AiDotNet.Document.GraphBased.TRIE<double>(
            Arch(32),
            new AiDotNet.Document.Options.TRIEOptions
            {
                ImageSize = 32,
                VisualDim = 16,
                TextDim = 16,
                GraphDim = 16,
                NumEntityTypes = 4,
                MaxEntities = 8
            });
        model.SetTrainingMode(false);
        Assert.Contains(model.Layers, l => l is AiDotNet.NeuralNetworks.Layers.TransformerEncoderBlock<double>);

        int numTextNodes = 4;
        using var textTokens = new Tensor<double>(new[] { numTextNodes, 16 });
        for (int i = 0; i < textTokens.Length; i++)
            textTokens.SetFlat(i, 0.25 * Math.Sin(0.37 * i + 0.2));

        using var pageA = DocBankPage();
        using var pageB = new Tensor<double>(new[] { 1, 3, 32, 32 });
        for (int i = 0; i < pageB.Length; i++)
            pageB.SetFlat(i, 0.5 + 0.5 * Math.Cos(0.23 * i + 1.1));

        var outA = model.PredictMultimodal(textTokens, pageA);
        var outB = model.PredictMultimodal(textTokens, pageB);

        Assert.Equal(2, outA.Rank);
        Assert.Equal(outA.Shape.ToArray(), outB.Shape.ToArray());
        Assert.Equal(4, outA.Shape[1]);
        int totalNodes = outA.Shape[0];
        int visualNodes = totalNodes - numTextNodes;
        Assert.True(visualNodes > 0, $"Expected visual nodes before text nodes, got totalNodes={totalNodes}.");

        // Compare ONLY the trailing text node rows [visualNodes .. totalNodes - 1].
        double maxTextDiff = 0;
        for (int r = visualNodes; r < totalNodes; r++)
        {
            for (int c = 0; c < outA.Shape[1]; c++)
                maxTextDiff = Math.Max(maxTextDiff, Math.Abs(outA[r, c] - outB[r, c]));
        }

        Assert.True(maxTextDiff > 1e-6,
            $"TRIE text node scores must change when the document image changes (got max diff {maxTextDiff}).");
    }

    [Fact(Timeout = 120000)]
    public async Task TRIE_SerializeRoundTrip_ReproducesMultimodalPredictions()
    {
        await Task.Yield();
        var options = new AiDotNet.Document.Options.TRIEOptions
        {
            ImageSize = 32,
            VisualDim = 16,
            TextDim = 16,
            GraphDim = 16,
            NumEntityTypes = 4,
            MaxEntities = 8
        };
        using var model = new AiDotNet.Document.GraphBased.TRIE<double>(Arch(32), options);
        model.SetTrainingMode(false);

        using var textTokens = new Tensor<double>(new[] { 3, 16 });
        for (int i = 0; i < textTokens.Length; i++)
            textTokens.SetFlat(i, 0.3 * Math.Cos(0.19 * i + 0.5));
        using var page = DocBankPage();

        var expected = model.PredictMultimodal(textTokens, page);
        byte[] bytes = model.Serialize();

        using var copy = new AiDotNet.Document.GraphBased.TRIE<double>(Arch(32), options);
        copy.Deserialize(bytes);
        var actual = copy.PredictMultimodal(textTokens, page);

        AssertSame(expected, actual);
    }

    [Fact(Timeout = 120000)]
    public async Task TRIE_SingleModalityAndActivations_WorkForRank1TextAndImage()
    {
        await Task.Yield();
        using var model = new AiDotNet.Document.GraphBased.TRIE<double>(
            Arch(32),
            new AiDotNet.Document.Options.TRIEOptions
            {
                ImageSize = 32,
                VisualDim = 16,
                TextDim = 16,
                GraphDim = 16,
                NumEntityTypes = 4,
                MaxEntities = 8
            });
        model.SetTrainingMode(false);

        using var singleText = new Tensor<double>(new[] { 16 });
        for (int i = 0; i < singleText.Length; i++)
            singleText.SetFlat(i, 0.2 * Math.Sin(0.41 * i));
        using var page = DocBankPage();

        var textOut = model.Predict(singleText);
        Assert.Equal(new[] { 4 }, textOut.Shape.ToArray());

        var imgOut = model.Predict(page);
        Assert.Equal(3, imgOut.Rank);
        Assert.Equal(4, imgOut.Shape[2]);

        // A single text sequence has no batch axis to identify which document it belongs to.
        using var twoPages = new Tensor<double>(new[] { 2, 3, 32, 32 });
        Assert.Throws<ArgumentException>(() => model.PredictMultimodal(singleText, twoPages));

        var acts = model.GetNamedLayerActivations(singleText);
        Assert.NotEmpty(acts);
    }
}
