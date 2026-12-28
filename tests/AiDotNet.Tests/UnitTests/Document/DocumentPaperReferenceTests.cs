using System;
using System.Linq;
using AiDotNet.Document;
using AiDotNet.Document.Analysis.PageSegmentation;
using AiDotNet.Document.Analysis.TableDetection;
using AiDotNet.Document.LayoutAware;
using AiDotNet.Document.OCR.TextDetection;
using AiDotNet.Document.OCR.TextRecognition;
using AiDotNet.Document.VisionLanguage;
using AiDotNet.Document.Options;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;

namespace AiDotNet.Tests.UnitTests.Document;

/// <summary>
/// Document models checked against their papers' reference implementations, with expected values worked out
/// here from the published algorithm or image processor rather than read off the code.
/// </summary>
public sealed class DocumentPaperReferenceTests
{
    public DocumentPaperReferenceTests() => TestModuleInitializer.EnsureInitialized();

    private static PSENet<double> SmallPseNet(int kernels) => new(
        new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 2),
        options: new PSENetOptions { ImageSize = 64, NumKernels = kernels });

    /// <summary>Kernel logits <c>[1, kernels, 8, 8]</c>: +10 where a kernel map is on, -10 elsewhere.</summary>
    private static Tensor<double> KernelLogits(params bool[][,] maps)
    {
        var t = new Tensor<double>(new[] { 1, maps.Length, 8, 8 });
        for (int k = 0; k < maps.Length; k++)
            for (int y = 0; y < 8; y++)
                for (int x = 0; x < 8; x++)
                    t[0, k, y, x] = maps[k][y, x] ? 10.0 : -10.0;
        return t;
    }

    private static bool[,] Map(params (int y, int x)[] on)
    {
        var m = new bool[8, 8];
        foreach (var (y, x) in on) m[y, x] = true;
        return m;
    }

    private static (int y, int x)[] UShape() =>
        Enumerable.Range(1, 6).Select(y => (y, 1))
            .Concat(Enumerable.Range(1, 6).Select(y => (y, 5)))
            .Concat(Enumerable.Range(2, 3).Select(x => (6, x)))
            .ToArray();

    [Fact]
    public void Pse_ConnectedComponentsFollowTheWholeShape()
    {
        // A U-shaped kernel is ONE 4-connected component (15 pixels). A raster pass that only looks up and left,
        // without merging, splits it into two arms of 9 and 6 pixels, both below the 10-pixel minimum.
        using var model = SmallPseNet(2);
        var u = Map(UShape());
        var regions = model.ParsePSENetOutput(KernelLogits(u, u), 0.5);

        var region = Assert.Single(regions);
        Assert.Equal(new[] { 1.0, 1.0, 5.0, 6.0 }, region.BoundingBox.ToArray());
        // The score is the mean complete-map probability over the instance: sigmoid(10) everywhere.
        Assert.Equal(1.0 / (1.0 + Math.Exp(-10.0)), region.Confidence, 12);
    }

    [Fact]
    public void Pse_ExpandsBreadthFirstSoTouchingInstancesSplitTheGap()
    {
        // Two seeds in the smallest kernel, columns 1 and 6 of rows 0-7, and a complete map covering columns 1-6.
        // Breadth-first growth from both seeds at once gives each instance the columns nearer to it (1-3 and
        // 4-6). Growing one raster sweep at a time instead lets the first seed reach further than the second.
        var seeds = Map(Enumerable.Range(0, 8).SelectMany(y => new[] { (y, 1), (y, 6) }).ToArray());
        var text = Map(Enumerable.Range(0, 8).SelectMany(y => Enumerable.Range(1, 6).Select(x => (y, x))).ToArray());
        using var model = SmallPseNet(2);
        var regions = model.ParsePSENetOutput(KernelLogits(seeds, text), 0.5);

        Assert.Equal(2, regions.Count);
        Assert.Equal(new[] { 1.0, 0.0, 3.0, 7.0 }, regions[0].BoundingBox.ToArray());
        Assert.Equal(new[] { 4.0, 0.0, 6.0, 7.0 }, regions[1].BoundingBox.ToArray());
    }

    [Fact]
    public void Pse_EveryLabelledPixelSeedsTheNextKernel()
    {
        // Three nested kernels: the seed row 5, columns 0-4; the middle kernel adds (5, 5); the complete map adds
        // column 4 of rows 0-4. (5, 4) claims (5, 5) in the middle kernel. If it then left the frontier, nothing
        // could reach column 4 above it, the instance stayed at 6 pixels and the 10-pixel minimum dropped it.
        var seed = Enumerable.Range(0, 5).Select(x => (5, x)).ToArray();
        var middle = seed.Append((5, 5)).ToArray();
        var complete = middle.Concat(Enumerable.Range(0, 5).Select(y => (y, 4))).ToArray();
        using var model = SmallPseNet(3);
        var region = Assert.Single(model.ParsePSENetOutput(KernelLogits(Map(seed), Map(middle), Map(complete)), 0.5));
        Assert.Equal(new[] { 0.0, 0.0, 5.0, 5.0 }, region.BoundingBox.ToArray());
    }

    [Fact]
    public void Pse_KeepsAnInstanceOnlyWhenItsMeanTextProbabilityReachesTheThreshold()
    {
        // A 4x4 square instance whose complete-map logit is 10: its mean probability is sigmoid(10) ~ 1, so a
        // threshold of 1.5 rejects it. Comparing the raw logits (10) with the threshold would keep it.
        using var model = SmallPseNet(2);
        var square = Map(Enumerable.Range(2, 4).SelectMany(y => Enumerable.Range(2, 4).Select(x => (y, x))).ToArray());
        Assert.Single(model.ParsePSENetOutput(KernelLogits(square, square), 0.5));
        Assert.Empty(model.ParsePSENetOutput(KernelLogits(square, square), 1.5));
    }

    private static Tensor<double> ConstantPage(int size, double value) =>
        Tensor<double>.CreateDefault(new[] { 3, size, size }, value);

    [Fact]
    public void LayoutLMv3_NormalizesWithHalfMeanAndHalfStd()
    {
        // LayoutLMv3's image processor: (x - 0.5) / 0.5 per channel, so 0.75 maps to 0.5 (ImageNet's
        // statistics would give (0.75 - 0.485) / 0.229 = 1.157 on the red channel).
        using var model = new LayoutLMv3<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 16, outputSize: 4),
            options: new LayoutLMv3Options { NumClasses = 4, ImageSize = 32, PatchSize = 16, MaxSequenceLength = 64, HiddenDim = 64, NumLayers = 2, NumHeads = 4, VocabSize = 100 });
        var processed = model.PreprocessForInspection(ConstantPage(32, 0.75));
        Assert.Equal(3 * 32 * 32, processed.Length);
        Assert.All(processed.ToArray(), v => Assert.Equal(0.5, v, 12));
    }

    [Fact]
    public void DiT_NormalizesWithHalfMeanAndHalfStd()
    {
        // DiT's released image processor (BEiT-style): (x - 0.5) / 0.5 on every channel.
        using var model = new DiT<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4),
            options: new DiTOptions { NumClasses = 4, ImageSize = 32, PatchSize = 16, HiddenDim = 32, NumLayers = 1, NumHeads = 2 });
        var processed = model.PreprocessForInspection(ConstantPage(32, 0.25));
        Assert.Equal(3 * 32 * 32, processed.Length);
        Assert.All(processed.ToArray(), v => Assert.Equal(-0.5, v, 12));
    }

    [Fact]
    public void Udop_NormalizesWithHalfMeanAndHalfStd()
    {
        // UDOP's processor reuses the LayoutLMv3 image processor: (x - 0.5) / 0.5 on every channel.
        using var model = new UDOP<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 64),
            options: new UDOPOptions { ImageSize = 32, PatchSize = 16, MaxSequenceLength = 16, HiddenDim = 32, NumEncoderLayers = 2, NumDecoderLayers = 2, NumHeads = 4, KeyValueDim = 8, FeedForwardDim = 64, VocabSize = 64, RelativeAttentionBuckets = 8, RelativeAttentionMaxDistance = 16, RelativeAttentionMaxDistance2D = 10, Max2DPositions = 64, NumLocationBins = 16, MaxGenerationLength = 8 });
        var processed = model.PreprocessForInspection(ConstantPage(32, 1.0));
        Assert.Equal(3 * 32 * 32, processed.Length);
        Assert.All(processed.ToArray(), v => Assert.Equal(1.0, v, 12));
    }

    [Fact]
    public void Svtr_CtcConfidenceIsTheMeanSoftmaxProbabilityOfTheKeptCharacters()
    {
        // PaddleOCR CTCLabelDecode over the softmax of the head's logits: steps 0-1 both pick 'a' (collapsed to
        // one), step 2 picks 'b'. Averaging the raw logits instead would give (2 + 3) / 2 = 2.5.
        using var model = new SVTR<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 100, outputSize: 3),
            options: new SVTROptions { Charset = "ab" });
        var logits = new Tensor<double>(new[] { 3, 3 }, new Vector<double>(new[] { 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0 }));
        var (text, confidence, perCharacter) = model.CTCDecode(logits);

        double pa = Math.Exp(2) / (Math.Exp(2) + 2), pb = Math.Exp(3) / (Math.Exp(3) + 2);
        Assert.Equal("ab", text);
        Assert.Equal(new[] { pa, pb }, perCharacter, new Tolerance(1e-12));
        Assert.Equal((pa + pb) / 2, confidence, 12);
    }

    [Fact]
    public void Svtr_InHalf_TakesTheGreedyTokenFromTheLogits()
    {
        // Half's softmax of [0, 2^-14, 2^-13] is 0.33325 three times; the first-index tie picked the blank and the
        // 'b' frame was lost.
        using var model = new SVTR<Half>(new NeuralNetworkArchitecture<Half>(
            inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 100, outputSize: 3),
            options: new SVTROptions { Charset = "ab" });
        var logits = new Tensor<Half>(new[] { 1, 3 }, new Vector<Half>(new[] { (Half)0.0, (Half)0.00006103515625, (Half)0.0001220703125 }));
        Assert.Equal("b", model.CTCDecode(logits).text);
    }

    [Fact]
    public void DocBank_RegionConfidenceIsTheMeanSoftmaxProbabilityOfItsClass()
    {
        // The segmentation head emits logits. A 10x10 block whose class-1 logit is 2 (all others 0) among 13
        // classes has probability e^2 / (e^2 + 12) per pixel; averaging the raw logits instead gives 2.
        using var model = new DocBank<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 13),
            options: new DocBankOptions { ImageSize = 64 });
        var logits = new Tensor<double>(new[] { 1, 13, 12, 12 });
        for (int y = 1; y <= 10; y++)
            for (int x = 1; x <= 10; x++)
                logits[0, 1, y, x] = 2.0;
        var result = model.ParseSegmentationOutput(logits, 0.3);

        var region = Assert.Single(result.Regions);
        Assert.Equal(DocumentRegionType.Paragraph, region.RegionType);
        Assert.Equal(new[] { 1.0, 1.0, 10.0, 10.0 }, region.BoundingBox.ToArray());
        Assert.Equal(Math.Exp(2) / (Math.Exp(2) + 12), region.Confidence, 12);
        Assert.Equal(1.0, Enumerable.Range(0, 13).Sum(c => result.ClassProbabilities[0, c, 0, 0]), 12);
    }

    private static TableTransformer<double> SmallTableTransformer() => new(
        new NeuralNetworkArchitecture<double>(inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.Regression, inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 13),
        options: new TableTransformerOptions { ImageSize = 64 });

    /// <summary>One native DETR query: box logits (the inverse sigmoid of cx, cy, w, h) then class logits.</summary>
    private static double[] Query(double cx, double cy, double w, double h, int classes, int label, double logit)
    {
        static double Logit(double p) => Math.Log(p / (1 - p));
        var row = new double[4 + classes];
        row[0] = Logit(cx); row[1] = Logit(cy); row[2] = Logit(w); row[3] = Logit(h);
        row[4 + label] = logit;
        return row;
    }

    private static Tensor<double> Queries(params double[][] rows) =>
        new(new[] { rows.Length, rows[0].Length }, new Vector<double>(rows.SelectMany(r => r).ToArray()));

    [Fact]
    public void TableTransformer_DetectionScoresAreTheSoftmaxWithNoObjectLast()
    {
        // DETR: softmax over [table, no object]; the score is the best class except the trailing no-object.
        // Reading the first logit as background (the old layout) rejects the real table.
        using var model = SmallTableTransformer();
        var output = Queries(Query(0.5, 0.5, 0.6, 0.4, 2, 0, 3.0), Query(0.5, 0.5, 0.6, 0.4, 2, 1, 3.0));
        var table = Assert.Single(model.ParseTableDetections(output, Tensor<double>.CreateDefault(new[] { 3, 100, 100 }, 0.5), 0.5));
        Assert.Equal(Math.Exp(3) / (Math.Exp(3) + 1), table.Confidence, 12);
        Assert.Equal(new[] { 20.0, 30.0, 80.0, 70.0 }, table.BoundingBox.ToArray(), new Tolerance(1e-9));
        Assert.NotNull(table.Image);
    }

    [Fact]
    public void TableTransformer_CellsAreRowColumnIntersectionsWithSoftmaxScores()
    {
        // Two rows, two columns and a column header over the first row, each with its class logit 5 among the
        // 7 structure logits (probability e^5 / (e^5 + 6)), plus a no-object query that must be ignored. The
        // cells are the 2 x 2 intersections; the first row is the header row.
        using var model = SmallTableTransformer();
        const int classes = 7, column = 1, row = 2, header = 3, noObject = 6;
        var output = Queries(
            Query(0.5, 0.75, 0.8, 0.4, classes, row, 5.0),
            Query(0.5, 0.25, 0.8, 0.4, classes, row, 5.0),
            Query(0.75, 0.5, 0.4, 0.8, classes, column, 5.0),
            Query(0.25, 0.5, 0.4, 0.8, classes, column, 5.0),
            Query(0.5, 0.25, 0.8, 0.4, classes, header, 5.0),
            Query(0.5, 0.5, 0.5, 0.5, classes, noObject, 5.0));
        var result = model.ParseStructureOutput(output, Tensor<double>.CreateDefault(new[] { 3, 100, 100 }, 0.5), 0.5);

        double p = Math.Exp(5) / (Math.Exp(5) + 6);
        Assert.Equal(2, result.NumRows);
        Assert.Equal(2, result.NumColumns);
        Assert.Equal(new[] { 0 }, result.HeaderRows);
        Assert.Equal(4, result.Cells.Count);
        var first = result.Cells[0];
        Assert.Equal((0, 0, true), (first.Row, first.Column, first.IsHeader));
        Assert.Equal(new[] { 5.0, 5.0, 45.0, 45.0 }, first.BoundingBox.ToArray(), new Tolerance(1e-9));
        Assert.False(result.Cells[3].IsHeader);
        Assert.Equal(new[] { 55.0, 55.0, 95.0, 95.0 }, result.Cells[3].BoundingBox.ToArray(), new Tolerance(1e-9));
        Assert.All(result.Cells, c => Assert.Equal(p, c.Confidence, 12));
        Assert.Equal(p, result.Confidence, 12);
    }

    [Fact]
    public void TableTransformer_Predict_HasOneRowPerObjectQuery_AcrossImageSizes_BatchAndRoundTrip()
    {
        // DETR (Carion et al. 2020; Smock et al. 2022) decodes NumQueries learned object queries that
        // cross-attend to the encoded feature map, producing one detection per query at any image size.
        foreach (int size in new[] { 64, 128 })
        {
            var arch = new NeuralNetworkArchitecture<double>(
                inputType: InputType.ThreeDimensional,
                taskType: NeuralNetworkTaskType.ObjectDetection,
                inputHeight: size,
                inputWidth: size,
                inputDepth: 3,
                outputSize: 7);
            using var model = new TableTransformer<double>(arch, options: new TableTransformerOptions
            {
                ImageSize = size,
                HiddenDim = 8,
                NumHeads = 2,
                NumEncoderLayers = 1,
                NumDecoderLayers = 1,
                NumQueries = 5
            });
            model.SetTrainingMode(false);
            var page = Tensor<double>.CreateDefault(new[] { 1, 3, size, size }, 0.4);
            var y = model.Predict(page);
            Assert.Equal(3, y.Rank);
            Assert.Equal(1, y.Shape[0]);
            Assert.Equal(model.NumQueries, y.Shape[^2]);
            Assert.Equal(4 + 7, y.Shape[^1]);
        }

        // Batch independence and serialize/deserialize round-trip.
        var batchArch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.ObjectDetection,
            inputHeight: 32,
            inputWidth: 32,
            inputDepth: 3,
            outputSize: 7);
        var opts = new TableTransformerOptions
        {
            ImageSize = 32,
            HiddenDim = 8,
            NumHeads = 2,
            NumEncoderLayers = 1,
            NumDecoderLayers = 1,
            NumQueries = 5
        };
        using var batchModel = new TableTransformer<double>(batchArch, options: opts);
        batchModel.SetTrainingMode(false);

        var pages = new Tensor<double>(new[] { 2, 3, 32, 32 });
        for (int i = 0; i < pages.Length; i++)
        {
            pages.SetFlat(i, ((i * 37) % 100) / 100.0);
        }

        var batched = batchModel.Predict(pages);
        Assert.Equal(new[] { 2, 5, 11 }, batched.Shape.ToArray());

        int perIn = pages.Length / 2;
        int perOut = batched.Length / 2;
        for (int b = 0; b < 2; b++)
        {
            var singlePage = new Tensor<double>(new[] { 1, 3, 32, 32 });
            for (int i = 0; i < perIn; i++)
            {
                singlePage.SetFlat(i, pages.GetFlat(b * perIn + i));
            }

            var single = batchModel.Predict(singlePage);
            Assert.Equal(perOut, single.Length);
            for (int i = 0; i < perOut; i++)
            {
                Assert.Equal(single.GetFlat(i), batched.GetFlat(b * perOut + i), 9);
            }
        }

        var bytes = batchModel.Serialize();
        using var restored = new TableTransformer<double>(batchArch, options: opts);
        restored.Deserialize(bytes);
        restored.SetTrainingMode(false);
        var afterReload = restored.Predict(pages);
        Assert.Equal(batched.Shape.ToArray(), afterReload.Shape.ToArray());
        for (int i = 0; i < batched.Length; i++)
        {
            Assert.Equal(batched.GetFlat(i), afterReload.GetFlat(i), 12);
        }
    }

    [Fact]
    public void DocGcn_ClassifiesEveryNodeBySoftmaxIncludingText()
    {
        // Doc-GCN classifies each node with a softmax over its layout classes; class 0 is Text, a real class
        // (PubLayNet has no background). The old parser reserved four of the four class columns for a box and
        // treated class 0 as background, so it returned nothing.
        using var model = new AiDotNet.Document.GraphBased.DocGCN<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.OneDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputSize: 16, outputSize: 4),
            options: new DocGCNOptions { NodeDim = 16, EdgeDim = 8, GcnLayers = 1, NumClasses = 4, MaxNodes = 16 });
        var logits = new Tensor<double>(new[] { 3, 4 }, new Vector<double>(new[] { 3.0, 0, 0, 0, 0, 3.0, 0, 0, 0.1, 0, 0, 0 }));
        // Each node's normalized box, as the node features carry it; the head has no box columns.
        var nodeBoxes = new Tensor<double>(new[] { 3, 4 }, new Vector<double>(new[] { 0, 0, 0.5, 0.25, 0.5, 0.5, 1, 0.75, 0, 0.75, 1, 1 }));
        var regions = model.ParseLayoutOutput(logits, 0.5, nodeBoxes);

        Assert.Equal(new[] { 0, 1 }, regions.Select(r => r.Index).ToArray());
        Assert.Equal(new[] { LayoutElementType.Text, LayoutElementType.Title }, regions.Select(r => r.ElementType).ToArray());
        Assert.All(regions, r => Assert.Equal(Math.Exp(3) / (Math.Exp(3) + 3), r.Confidence, 12));
        int size = model.ImageSize;
        Assert.Equal(new[] { 0.0, 0.0, 0.5 * size, 0.25 * size }, regions[0].BoundingBox.ToArray());
        Assert.Equal(new[] { 0.5 * size, 0.5 * size, 1.0 * size, 0.75 * size }, regions[1].BoundingBox.ToArray());
        // Without a box head or node boxes there is no geometry, and no grid cell is invented for it.
        Assert.Throws<InvalidOperationException>(() => model.ParseLayoutOutput(logits, 0.5, null));
    }

    [Fact]
    public void DiT_ModelSizeIsTheEnumOfThePublishedVariants()
    {
        // DiT ships Base and Large (Li et al. 2022); the size is an enum, not a free-form string.
        var options = new DiTOptions();
        Assert.Equal(DiTModelSize.Base, options.ModelSize);
        using var model = new DiT<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4),
            options: new DiTOptions { NumClasses = 4, ImageSize = 32, PatchSize = 16, HiddenDim = 32, NumLayers = 1, NumHeads = 2, ModelSize = DiTModelSize.Large });
        Assert.Equal(DiTModelSize.Large, model.ModelSize);
        Assert.Contains("DiT-Large", model.GetModelSummary());
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void Pix2StructAndMatcha_StandardizeEachPageByItsOwnMeanAndStd(bool matcha)
    {
        // The Pix2Struct image processor (MatCha reuses it): (x - mean) / max(std, 1/sqrt(N)) over the page, with
        // torch.std's unbiased std (transformers Pix2StructImageProcessor.normalize). A page alternating 0 and 1 has
        // mean 0.5 and unbiased std 0.5 * sqrt(N / (N - 1)), so it maps to -/+ sqrt((N - 1) / N); ImageNet statistics
        // give (0 - 0.485) / 0.229 on the red channel. A flat page maps to zeros, finite thanks to the std floor.
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 64);
        using AiDotNet.Document.DocumentNeuralNetworkBase<double> model = matcha
            ? new AiDotNet.Document.PixelToSequence.MATCHA<double>(arch, options: new MATCHAOptions { ImageSize = 32, MaxSequenceLength = 8, EncoderDim = 32, DecoderDim = 32, EncoderLayers = 1, DecoderLayers = 1, NumHeads = 2, VocabSize = 64, MaxPatchesPerImage = 4 })
            : new AiDotNet.Document.PixelToSequence.Pix2Struct<double>(arch, options: new Pix2StructOptions { ImageSize = 32, PatchSize = 16, MaxPatches = 4, MaxSequenceLength = 8, HiddenDim = 32, NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, VocabSize = 64 });
        var page = new Tensor<double>(new[] { 3, 32, 32 }, new Vector<double>(Enumerable.Range(0, 3 * 32 * 32).Select(i => (double)(i % 2)).ToArray()));
        var processed = model.PreprocessForInspection(page).ToArray();
        Assert.Equal(page.Length, processed.Length);
        double magnitude = Math.Sqrt((page.Length - 1.0) / page.Length);
        Assert.All(processed.Select((v, i) => (v, i)), p => Assert.Equal(p.i % 2 == 0 ? -magnitude : magnitude, p.v, 12));

        var flat = model.PreprocessForInspection(ConstantPage(32, 0.7)).ToArray();
        Assert.Equal(page.Length, flat.Length);
        Assert.All(flat, v => Assert.Equal(0.0, v, 12));
    }

    [Fact]
    public void Trie_DecodesFieldTextByArgmaxOverTheCharacterLogits()
    {
        // TRIE's text reading emits per-step logits over its character vocabulary (PAD 0, BOS 1, EOS 2, then
        // the characters): the key "Ab" (tokens 35, 62) and value "7" (token 26) each end at EOS. The old
        // parser read one column per character and multiplied it by 255.
        const int vocabulary = 215, types = 4, keySteps = 32, valueSteps = 64;
        const int size = 4, width = 1 + types + ((keySteps + valueSteps) * vocabulary) + 4;
        var head = new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(width);
        using var model = new AiDotNet.Document.GraphBased.TRIE<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: size, inputWidth: size, inputDepth: 3, outputSize: width,
            layers: [new AiDotNet.NeuralNetworks.Layers.FlattenLayer<double>(), head]),
            options: new TRIEOptions { ImageSize = size, VisualDim = 16, TextDim = 16, GraphDim = 16, NumEntityTypes = types, MaxEntities = 8 });
        var page = ConstantPage(size, 0.5);
        model.EncodeDocument(page); // Resolve the head's input width before setting its weights and bias.
        var row = new double[width];
        row[0] = 0.9;
        row[1 + 1] = 2.0; // entity type 1 ("name")
        void Step(int start, int step, int token) => row[start + (step * vocabulary) + token] = 5.0;
        int key = 1 + types, value = key + (keySteps * vocabulary);
        Step(key, 0, 35); Step(key, 1, 62); Step(key, 2, 2); Step(key, 3, 40);
        Step(value, 0, 26); Step(value, 1, 2);
        row[width - 4] = 0.25; row[width - 3] = 0.5; row[width - 2] = 0.75; row[width - 1] = 1.0;
        var parameters = new double[head.ParameterCount];
        row.CopyTo(parameters, parameters.Length - width); // Zero weights and one deterministic row of biases.
        head.UpdateParameters(new Vector<double>(parameters));

        var field = Assert.Single(model.ExtractFormFields(page).Fields);
        Assert.Equal("Ab", field.FieldName);
        Assert.Equal("7", field.FieldValue);
        Assert.Equal("name", field.FieldType);
        Assert.Equal(0.9, field.Confidence, 12);
        Assert.Equal(0.9, field.ConfidenceValue, 12);
        Assert.Equal(new[] { 1.0, 2.0, 3.0, 4.0 }, field.BoundingBox.ToArray());
        Assert.Equal("7", model.ExtractKeyValuePairs(page)["Ab"]);
        Assert.Empty(model.ExtractFormFields(page, 0.95).Fields);
    }

    [Fact]
    public void Trie_RejectsRowsWithoutTheTextReadingLayout_AndLocatesTextRegionsByTheirBox()
    {
        const int vocabulary = 215, types = 4, keySteps = 32, valueSteps = 64;
        using var model = new AiDotNet.Document.GraphBased.TRIE<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: types),
            options: new TRIEOptions { ImageSize = 64, VisualDim = 16, TextDim = 16, GraphDim = 16, NumEntityTypes = types, MaxEntities = 8 });

        // The native head's rows are the entity-type scores alone: no text reading, no box.
        var typeScores = new Tensor<double>(new[] { 2, types }, new Vector<double>(new[] { 0.9, 2.0, 0, 0, 0.8, 0, 2.0, 0 }));
        Assert.Throws<NotSupportedException>(() => model.ParseFormFields(typeScores, 0.5));
        Assert.Throws<NotSupportedException>(() => model.ParseTextRegions(typeScores, 0.5));

        // A full row: confidence 0.9 and the normalized box [0.1, 0.2, 0.5, 0.6] in its last four values.
        int width = 1 + types + ((keySteps + valueSteps) * vocabulary) + 4;
        var row = new double[width];
        row[0] = 0.9;
        row[width - 4] = 0.1; row[width - 3] = 0.2; row[width - 2] = 0.5; row[width - 1] = 0.6;
        var region = Assert.Single(model.ParseTextRegions(new Tensor<double>(new[] { 1, width }, new Vector<double>(row)), 0.5));
        Assert.Equal(new[] { 6.4, 12.8, 32.0, 38.4 }, region.BoundingBox.ToArray(), new Tolerance(1e-12));
        var polygon = Assert.IsAssignableFrom<System.Collections.Generic.IReadOnlyList<Vector<double>>>(region.PolygonPoints);
        Assert.Equal(new[] { 6.4, 12.8, 32.0, 12.8, 32.0, 38.4, 6.4, 38.4 }, polygon.SelectMany(p => p.ToArray()).ToArray(), new Tolerance(1e-12));
    }

    [Fact]
    public void LayoutGraph_ReadingOrderConfidenceIsTheNodeSoftmaxProbability()
    {
        // GLAM classifies each node with a softmax; the confidence is that probability, not a constant 0.9.
        using var model = new AiDotNet.Document.GraphBased.LayoutGraph<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.TwoDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 4, inputWidth: 8, outputSize: 4),
            new LayoutGraphOptions { NodeDim = 8, EdgeDim = 8, GraphLayers = 1, NumClasses = 4, MaxNodes = 8 });
        var logits = new Tensor<double>(new[] { 2, 4 }, new Vector<double>(new[] { 2.0, 0, 0, 0, 0, 0, 0, 1.0 }));
        // Node 0 is the upper line, node 1 the lower one (normalized x1, y1, x2, y2).
        var boxes = new Tensor<double>(new[] { 2, 4 }, new Vector<double>(new[] { 0.1, 0.1, 0.9, 0.2, 0.1, 0.5, 0.9, 0.6 }));
        var order = model.PredictReadingOrder(logits, boxes);

        Assert.Equal(new[] { 0, 1 }, order.Select(e => e.ElementIndex).ToArray());
        Assert.Equal(Math.Exp(2) / (Math.Exp(2) + 3), order[0].Confidence, 12);
        Assert.Equal(Math.E / (Math.E + 3), order[1].Confidence, 12);
    }

    [Fact]
    public void LayoutGraph_PageGraphJoinsNearestNeighboursSymmetricallyAndNormalizes()
    {
        // Three boxes on a line, centres at x = 0.1, 0.2 and 0.9, one neighbour each: 0-1, 1-0 and 2-1. Made
        // symmetric with self-loops the degrees are 2, 3 and 2, so the normalized 0-1 weight is 1/sqrt(2 * 3).
        var boxes = new Tensor<double>(new[] { 3, 4 }, new Vector<double>(new[]
        {
            0.05, 0.4, 0.15, 0.6,
            0.15, 0.4, 0.25, 0.6,
            0.85, 0.4, 0.95, 0.6
        }));
        var a = AiDotNet.Document.GraphBased.LayoutGraph<double>.SpatialAdjacency(AiDotNet.Tensors.Engines.AiDotNetEngine.Current, boxes, 1);
        double s23 = 1 / Math.Sqrt(6);
        var expected = new[] { 0.5, s23, 0, s23, 1.0 / 3, s23, 0, s23, 0.5 };
        Assert.Equal(expected, a.ToArray(), new Tolerance(1e-12));
    }

    [Fact]
    public void DocBank_TokensAreLabelledWithTheTwelveDocBankClassesBySoftmax()
    {
        // DocBank's baselines are LayoutLM token classifiers over its 12 labels (no background class).
        using var model = new DocBank<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.Regression,
            inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 13),
            options: new DocBankOptions
            {
                ImageSize = 64,
                TokenClassifierOptions = new LayoutLMOptions { MaxSequenceLength = 16, HiddenDim = 16, NumLayers = 1, NumHeads = 2, VocabSize = 50 }
            });
        Assert.Equal(12, DocBank<double>.TokenLabels.Count);
        var logits = new double[2 * 12];
        logits[7] = 3.0;       // token 0: Paragraph
        logits[12 + 11] = 3.0; // token 1: Title
        var labels = model.TokenPredictions(new Tensor<double>(new[] { 2, 12 }, new Vector<double>(logits)));

        Assert.Equal(new[] { DocumentRegionType.Paragraph, DocumentRegionType.Title }, labels.Select(l => l.Label).ToArray());
        Assert.All(labels, l => Assert.Equal(Math.Exp(3) / (Math.Exp(3) + 11), l.Confidence, 12));

        var packed = new Tensor<double>(new[] { 3, 5 }, new Vector<double>(new[] { 5.0, 10, 10, 200, 40, 6.0, 210, 10, 400, 40, 7.0, 10, 60, 300, 90 }));
        Assert.Equal(3, model.ClassifyTokens(packed).Count);
    }

    // ---------------------------------------------------------------------------------------------------------
    // Review fixes: index handling and reductions that Half cannot carry, joint span decoding, PSE seed filter.
    // ---------------------------------------------------------------------------------------------------------

    private static AiDotNet.Tensors.Engines.IEngine CpuEngine => AiDotNet.Tensors.Engines.AiDotNetEngine.Current;

    private static Tensor<Half> HalfRow(int length, params (int Index, double Value)[] set)
    {
        var values = Enumerable.Repeat((Half)0.0, length).ToArray();
        foreach (var (index, value) in set) values[index] = (Half)value;
        return new Tensor<Half>(values, new[] { 1, length });
    }

    [Fact]
    public void RowArgMax_ReturnsTheExactVocabularyIdPast2048InHalf()
    {
        // Half holds integers exactly only up to 2048 (spacing 2 above it). An index ramp kept in T maps id 2501 to
        // 2500, so the greedy token came out as a neighbouring id; the arg-max index must stay an int.
        var logits = HalfRow(3000, (2501, 1.0));
        Assert.Equal(new[] { 2501 }, DocumentTensorOps.RowArgMax(CpuEngine, logits));
    }

    [Fact]
    public void Sampling_ReturnsTheExactVocabularyIdPast2048InHalf()
    {
        // All the mass is on token 3001 (every other logit is -30, whose exp underflows to 0 in Half), so any draw
        // must return 3001 with probability 1. Counting "cumulative share below the draw" as a 0/1 sum in Half
        // stops at 2048 and returned token 2048.
        var values = Enumerable.Repeat((Half)(-30.0), 4000).ToArray();
        values[3001] = (Half)0.0;
        var (tokens, probabilities) = DocumentTensorOps.SampleWithProbabilities(
            CpuEngine, new Tensor<Half>(values, new[] { 1, 4000 }), (Half)1.0, 12345);
        Assert.Equal(new[] { 3001 }, tokens);
        Assert.Equal(1.0, (double)probabilities[0], 3);
    }

    [Fact]
    public void GreedyProbability_SumsTheLargeVocabularyPartitionFunctionWithoutStalling()
    {
        // 5000 equal logits: the greedy token's softmax probability is 1/5000. A Half running sum of the 5000 ones
        // stalls at 2048 and reported 1/2048.
        var (tokens, probabilities) = DocumentTensorOps.GreedyWithProbabilities(CpuEngine, HalfRow(5000));
        Assert.Equal(new[] { 0 }, tokens);
        Assert.Equal(1.0 / 5000, (double)probabilities[0], 6);
    }

    [Fact]
    public void PickedSum_GathersTheLabelledEntryPast2048InHalf()
    {
        // sum_t scores[t, labels[t]] with label 2501 in row 0 and 7 in row 1: 1 + 3. Half rounds both the ramp entry
        // 2501 and the label 2501 to 2500, so matching them in T also picked the neighbouring id 2500 (10).
        var values = Enumerable.Repeat((Half)0.0, 2 * 3000).ToArray();
        values[2500] = (Half)10.0;
        values[2501] = (Half)1.0;
        values[2502] = (Half)100.0;
        values[3000 + 7] = (Half)3.0;
        var sum = DocumentTensorOps.PickedSum(CpuEngine, new Tensor<Half>(values, new[] { 2, 3000 }), new[] { 2501, 7 });
        Assert.Equal(4.0, (double)sum, 12);
    }

    [Fact]
    public void Mean_OfManyHalfProbabilitiesIsNotCappedByTheRunningSum()
    {
        // The mean of 3000 ones is 1. A Half running sum stops at 2048, which gave 2048 / 3000 = 0.68: every region
        // or token confidence averaged over more than 2048 values (PSENet, DocBank, decoders) came out too small.
        var values = Enumerable.Repeat((Half)1.0, 3000).ToArray();
        Assert.Equal(1.0, (double)DocumentTensorOps.Mean(CpuEngine, values), 12);
    }

    [Fact]
    public void StandardizePerImage_KeepsItsMomentsExactForALargeHalfPage()
    {
        // A 3 x 64 x 64 page alternating 0.25 and 0.75 has mean 0.5 and std 0.25, so it maps to -1 and +1. Its
        // 12288 values summed in Half stall at 2048, which put the mean at 0.17 and wrecked the output.
        int n = 3 * 64 * 64;
        var page = new Tensor<Half>(Enumerable.Range(0, n).Select(i => (Half)(i % 2 == 0 ? 0.25 : 0.75)).ToArray(), new[] { 1, 3, 64, 64 });
        var processed = DocumentTensorOps.StandardizePerImage(CpuEngine, page).ToArray();
        Assert.Equal(n, processed.Length);
        Assert.All(processed.Select((v, i) => (v, i)), p => Assert.Equal(p.i % 2 == 0 ? -1.0 : 1.0, (double)p.v, 12));
    }

    [Fact]
    public void SpanAnswer_DecodesTheJointBestSpanWithTheProductOfStartAndEndProbabilities()
    {
        // BERT's span decoding: the (s, e) with s <= e < s + 2 maximizing start[s] + end[e]. Start logits
        // 5, 0, 4, 0 and end logits 0, -10, 0, 9: the best pair is (2, 3) with 4 + 9 = 13. Taking the best start
        // (0) first and then the best end after it gives (0, 0) with 5. The confidence is
        // softmax(start)[2] * softmax(end)[3]; row 3's greedy token over the two columns is 1, row 2's is 0 (dropped).
        var output = new Tensor<double>(new[] { 4, 2 }, new Vector<double>(new[] { 5.0, 0, 0, -10, 4, 0, 0, 9 }));
        var (tokens, confidence) = DocumentTensorOps.SpanAnswer(CpuEngine, output, 2, 2, 2);

        double[] start = { 5, 0, 4, 0 }, end = { 0, -10, 0, 9 };
        double pStart = Math.Exp(4) / start.Sum(Math.Exp), pEnd = Math.Exp(9) / end.Sum(Math.Exp);
        Assert.Equal(new[] { 1 }, tokens);
        Assert.Equal(pStart * pEnd, confidence, 12);
    }

    [Fact]
    public void Pse_DropsSeedComponentsSmallerThanTheMinimumKernelArea()
    {
        // The reference pse drops smallest-kernel components below min_kernel_area (5) before expanding. A
        // one-pixel seed in the far corner of an 8 x 8 text region would otherwise grow into an instance of its
        // own and split the page; without it the 12-pixel seed claims the whole region.
        var seeds = Map(Enumerable.Range(0, 2).SelectMany(y => Enumerable.Range(0, 6).Select(x => (y, x))).Append((7, 7)).ToArray());
        var text = Map(Enumerable.Range(0, 8).SelectMany(y => Enumerable.Range(0, 8).Select(x => (y, x))).ToArray());
        using var model = SmallPseNet(2);
        var region = Assert.Single(model.ParsePSENetOutput(KernelLogits(seeds, text), 0.5));
        Assert.Equal(new[] { 0.0, 0.0, 7.0, 7.0 }, region.BoundingBox.ToArray());
    }

    [Fact]
    public void DecodeRows_IsGreedyAtZeroTemperatureAndReportsEachStepsSoftmaxProbability()
    {
        // Step 0 favours token 3 (logit 2 among four), step 1 token 1 (logit 1). Each probability is the softmax.
        var output = new Tensor<double>(new[] { 2, 4 }, new Vector<double>(new[] { 0, 0, 0, 2.0, 0, 1.0, 0, 0 }));
        var (tokens, probabilities) = DocumentTensorOps.DecodeRows(CpuEngine, output, 8, 0.0, 0);
        Assert.Equal(new[] { 3, 1 }, tokens);
        Assert.Equal(new[] { Math.Exp(2) / (Math.Exp(2) + 3), Math.E / (Math.E + 3) }, probabilities, new Tolerance(1e-12));
    }

    [Fact]
    public void DecodeRows_SamplesWhenTheTemperatureIsPositive()
    {
        // Two equal logits: greedy always returns token 0, while sampling at temperature 1 returns token 1 about
        // half the time (never in 64 seeded draws has probability 2^-64), each with probability 1/2.
        var output = new Tensor<double>(new[] { 1, 2 }, new Vector<double>(new[] { 0.0, 0.0 }));
        var draws = Enumerable.Range(0, 64).Select(seed => DocumentTensorOps.DecodeRows(CpuEngine, output, 1, 1.0, seed)).ToList();
        Assert.Contains(draws, d => d.Tokens[0] == 1);
        Assert.All(draws, d => Assert.Equal(0.5, d.Probabilities[0], 12));
    }

    [Fact]
    public void DiT_UseModelSizeAppliesThePublishedVariantDimensions()
    {
        // DiT-Large is ViT-L: hidden size 1024, 24 layers, 16 heads (Li et al. 2022). Setting the size used to be a
        // label only, leaving the Base dimensions in place.
        var large = new DiTOptions().UseModelSize(DiTModelSize.Large);
        Assert.Equal((DiTModelSize.Large, 1024, 24, 16), (large.ModelSize, large.HiddenDim, large.NumLayers, large.NumHeads));
        var baseSize = new DiTOptions().UseModelSize(DiTModelSize.Base);
        Assert.Equal((DiTModelSize.Base, 768, 12, 12), (baseSize.ModelSize, baseSize.HiddenDim, baseSize.NumLayers, baseSize.NumHeads));
    }

    [Fact]
    public void Trie_RefusesWhatItHasNoHeadFor()
    {
        // The network ends in entity-type scores: no text recognition, checkbox, signature or pixel head. An empty
        // list of checkboxes or a map of zeros would claim that the page was checked.
        using var model = new AiDotNet.Document.GraphBased.TRIE<double>(new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 64, inputWidth: 64, inputDepth: 3, outputSize: 4),
            options: new TRIEOptions { ImageSize = 64, VisualDim = 16, TextDim = 16, GraphDim = 16, NumEntityTypes = 4, MaxEntities = 8 });
        var page = ConstantPage(64, 0.5);
        Assert.Throws<NotSupportedException>(() => model.ExtractFormFields(page));
        Assert.Throws<NotSupportedException>(() => model.ExtractKeyValuePairs(page));
        Assert.Throws<NotSupportedException>(() => model.DetectCheckboxes(page));
        Assert.Throws<NotSupportedException>(() => model.DetectSignatures(page));
        Assert.Throws<NotSupportedException>(() => model.GetHeatmap());
        Assert.Throws<NotSupportedException>(() => model.GetProbabilityMap(page));
    }

    private static AiDotNet.Document.DocumentNeuralNetworkBase<double> SmallModel(string name)
    {
        var arch = new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4);
        var tokenizer = AiDotNet.Tokenization.Algorithms.WordPieceTokenizer.BertBaseUncased();
        return name switch
        {
            "Dessurt" => new AiDotNet.Document.PixelToSequence.Dessurt<double>(arch, options: new DessurtOptions { ImageSize = 32, MaxSequenceLength = 8, EncoderDim = 32, DecoderDim = 32, EncoderLayers = 1, DecoderLayers = 1, NumHeads = 2, VocabSize = 64 }),
            "MATCHA" => new AiDotNet.Document.PixelToSequence.MATCHA<double>(arch, options: new MATCHAOptions { ImageSize = 32, MaxSequenceLength = 8, EncoderDim = 32, DecoderDim = 32, EncoderLayers = 1, DecoderLayers = 1, NumHeads = 2, VocabSize = 64, MaxPatchesPerImage = 4 }),
            "Pix2Struct" => new AiDotNet.Document.PixelToSequence.Pix2Struct<double>(arch, tokenizer: tokenizer, options: new Pix2StructOptions { ImageSize = 32, PatchSize = 16, MaxPatches = 4, MaxSequenceLength = 8, HiddenDim = 32, NumEncoderLayers = 1, NumDecoderLayers = 1, NumHeads = 2, VocabSize = 64 }),
            "DocOwl" => new DocOwl<double>(arch, options: new DocOwlOptions { ImageSize = 28, MaxSequenceLength = 8, VisionDim = 32, LanguageDim = 32, VisionLayers = 1, LanguageLayers = 1, NumHeads = 2, VisionNumHeads = 2, VocabSize = 64 }),
            "InfographicVQA" => new InfographicVQA<double>(arch, options: new InfographicVQAOptions { ImageSize = 32, MaxSequenceLength = 8, VisionDim = 32, TextDim = 32, FusionDim = 32, VisionLayers = 1, FusionLayers = 1, NumHeads = 2, VocabSize = 64 }),
            "LayoutLMv2" => new LayoutLMv2<double>(arch, tokenizer: tokenizer, options: new LayoutLMv2Options { ImageSize = 32, MaxSequenceLength = 8, HiddenDim = 64, NumLayers = 1, NumHeads = 2, VocabSize = 64, NumClasses = 4 }),
            "LayoutLMv3" => new LayoutLMv3<double>(arch, tokenizer: tokenizer, options: new LayoutLMv3Options { ImageSize = 32, PatchSize = 16, MaxSequenceLength = 8, HiddenDim = 64, NumLayers = 1, NumHeads = 2, VocabSize = 64, NumClasses = 4 }),
            "LayoutXLM" => new LayoutXLM<double>(arch, tokenizer: tokenizer, options: new LayoutXLMOptions { ImageSize = 32, MaxSequenceLength = 8, HiddenDim = 64, NumLayers = 1, NumHeads = 2, VocabSize = 64, NumClasses = 4 }),
            "LiLT" => new LiLT<double>(arch, tokenizer: tokenizer, options: new LiLTOptions { ImageSize = 32, MaxSequenceLength = 8, HiddenDim = 64, NumLayers = 1, NumHeads = 2, VocabSize = 64, NumClasses = 4 }),
            _ => throw new ArgumentOutOfRangeException(nameof(name), name, null),
        };
    }

    // Writes the second layer lists that files of earlier versions hold.
    private sealed class DessurtWithSecondLists : AiDotNet.Document.PixelToSequence.Dessurt<double>
    {
        private readonly bool _writesLists;

        public DessurtWithSecondLists(NeuralNetworkArchitecture<double> architecture, bool writesLists)
            : base(architecture, options: new DessurtOptions { ImageSize = 32, MaxSequenceLength = 8, EncoderDim = 32, DecoderDim = 32, EncoderLayers = 1, DecoderLayers = 1, NumHeads = 2, VocabSize = 64 })
            => _writesLists = writesLists;

        protected override System.Collections.Generic.IEnumerable<GeneratedAdditionalLayerGroup> GetGeneratedAdditionalLayerGroups()
        {
            foreach (var group in base.GetGeneratedAdditionalLayerGroups()) yield return group;
            if (!_writesLists) yield break;
            var second = new AiDotNet.NeuralNetworks.Layers.DenseLayer<double>(2, (AiDotNet.Interfaces.IActivationFunction<double>)new AiDotNet.ActivationFunctions.IdentityActivation<double>());
            second.Forward(new Tensor<double>(new[] { 1, 3 }));
            foreach (string list in new[] { "_encoderLayersList", "_decoderLayersList" })
                yield return new GeneratedAdditionalLayerGroup(
                    "AiDotNet.Document.PixelToSequence.Dessurt<T>::" + list, () => new AiDotNet.Interfaces.ILayer<double>[] { second }, replace: null);
        }
    }

    // These models build their layers in the first prediction, which then ran in training mode: its answers differed from
    // those of every later prediction and of the loaded model.
    [Theory]
    [InlineData("Dessurt")]
    [InlineData("MATCHA")]
    [InlineData("Pix2Struct")]
    public void TheFirstPrediction_EqualsLaterOnes(string name)
    {
        using var model = SmallModel(name);
        var page = ConstantPage(32, 0.5);
        var first = model.Predict(page).ToArray();
        Assert.Equal(first, model.Predict(page).ToArray());
    }

    [Fact]
    public void Dessurt_LoadsAFileThatHoldsTheUnusedSecondLists()
    {
        NeuralNetworkArchitecture<double> Architecture() => new(
            inputType: InputType.ThreeDimensional, taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: 32, inputWidth: 32, inputDepth: 3, outputSize: 4);
        var page = ConstantPage(32, 0.5);
        using var saved = new DessurtWithSecondLists(Architecture(), writesLists: true);
        var expected = saved.Predict(page).ToArray();
        byte[] file = saved.Serialize();

        using var loaded = new DessurtWithSecondLists(Architecture(), writesLists: false);
        Assert.True(file.Length > loaded.Serialize().Length);
        loaded.Deserialize(file);
        Assert.Equal(expected, loaded.Predict(page).ToArray());
    }

    [Theory]
    [InlineData("Dessurt")]
    [InlineData("MATCHA")]
    [InlineData("Pix2Struct")]
    [InlineData("DocOwl")]
    [InlineData("InfographicVQA")]
    [InlineData("LayoutLMv2")]
    [InlineData("LayoutLMv3")]
    [InlineData("LayoutXLM")]
    [InlineData("LiLT")]
    public void ANetworkThatNeverSeesTheQuestion_RefusesToAnswerIt(string name)
    {
        // These networks have no input for the question. They used to return one answer whatever was asked, most of them
        // spelled from token ids by a made-up table of characters.
        using var model = SmallModel(name);
        var questions = Assert.IsAssignableFrom<AiDotNet.Document.Interfaces.IDocumentQA<double>>(model);
        var page = ConstantPage(32, 0.5);
        Assert.Contains(name, Assert.Throws<NotSupportedException>(() => questions.AnswerQuestion(page, "What is the total?")).Message);
        Assert.Throws<NotSupportedException>(() => questions.AnswerQuestions(page, new[] { "What is the total?" }).ToList());
        Assert.Throws<NotSupportedException>(() => questions.ExtractFields(page, new[] { "total" }));
    }

    [Theory]
    [InlineData("LayoutLMv3")]
    [InlineData("LiLT")]
    [InlineData("DocOwl")]
    public void ANetworkWithoutBoxes_RefusesToLocateRegions(string name)
    {
        // LayoutLMv3 read its last four class scores as a box, LiLT laid its tokens out on a made-up grid, and DocOwl took
        // a vocabulary score for the confidence of a text region.
        using var model = SmallModel(name);
        var detector = Assert.IsAssignableFrom<AiDotNet.Document.Interfaces.ILayoutDetector<double>>(model);
        Assert.Contains(name, Assert.Throws<NotSupportedException>(() => detector.DetectLayout(ConstantPage(32, 0.5))).Message);
    }

    [Fact]
    public void DocOwl_AdvertisesNoLayoutElements()
    {
        using var model = SmallModel("DocOwl");
        var detector = Assert.IsAssignableFrom<AiDotNet.Document.Interfaces.ILayoutDetector<double>>(model);
        Assert.Empty(detector.SupportedElementTypes);
    }

    [Fact]
    public void Pix2Struct_EncodesThePageButCannotParseScreenshots()
    {
        using var model = Assert.IsType<AiDotNet.Document.PixelToSequence.Pix2Struct<double>>(SmallModel("Pix2Struct"));
        var page = ConstantPage(32, 0.5);
        Assert.True(model.EncodeDocument(page).Length > 0);
        Assert.Throws<NotSupportedException>(() => model.ParseScreenshot(page));
        Assert.Throws<NotSupportedException>(() => model.ParseScreenshot(page, "Read the total"));
    }

    [Fact]
    public void Matcha_RefusesToReadTables()
    {
        // It used to report the whole page as one table with a constant confidence of 0.9.
        using var model = Assert.IsType<AiDotNet.Document.PixelToSequence.MATCHA<double>>(SmallModel("MATCHA"));
        var page = ConstantPage(32, 0.5);
        Assert.False(model.SupportsBorderedTables);
        Assert.False(model.SupportsBorderlessTables);
        Assert.False(model.SupportsMergedCells);
        Assert.Throws<NotSupportedException>(() => model.DetectTables(page));
        Assert.Throws<NotSupportedException>(() => model.RecognizeStructure(page));
        Assert.Throws<NotSupportedException>(() => model.ExtractTableContent(page));
        Assert.Throws<NotSupportedException>(() => model.ExportTables(page, TableExportFormat.CSV));
    }

    [Fact]
    public void PseNet_RefusesAMapWithoutAPage()
    {
        using var model = SmallPseNet(2);
        Assert.Throws<NotSupportedException>(() => model.GetHeatmap());
    }

    private sealed class Tolerance : System.Collections.Generic.IEqualityComparer<double>
    {
        private readonly double _epsilon;
        public Tolerance(double epsilon) => _epsilon = epsilon;
        public bool Equals(double x, double y) => Math.Abs(x - y) <= _epsilon;
        public int GetHashCode(double obj) => 0;
    }
}
