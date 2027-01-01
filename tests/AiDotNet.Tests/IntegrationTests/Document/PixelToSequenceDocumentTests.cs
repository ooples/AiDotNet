using AiDotNet.Document;
using AiDotNet.Document.Options;
using AiDotNet.NeuralNetworks.Options;
using AiDotNet.Document.PixelToSequence;
using AiDotNet.Enums;
using AiDotNet.LinearAlgebra;
using AiDotNet.NeuralNetworks;
using AiDotNet.Tensors.Helpers;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.IntegrationTests.Document;

/// <summary>
/// Integration tests for pixel-to-sequence document models.
/// </summary>
/// <remarks>
/// <para>
/// Every model is built at a TEST SCALE: the paper's layer types, encoder/decoder split and patch
/// geometry, with small widths, depths and vocabularies. These tests check construction, the
/// forward contract and metadata; none of them depends on paper-scale capacity.
/// </para>
/// <para>
/// The previous fixtures shrank only the image and kept every other paper default, in double
/// precision: MATCHA at 1536-wide 18+18 layers with a 50,265-token vocabulary is ~1.3 B parameters
/// (~10.7 GB of weights), Dessurt ~0.5 B (~3.9 GB). Their Predict tests pushed the xUnit host to a
/// measured 26.35 GB peak on the Integration D shard, and on the 16 GB GitHub runner the job was
/// killed ("The runner has received a shutdown signal") while MATCHA_Predict was running
/// (Build &amp; SonarCloud run 34561803988, job 103164792718).
/// </para>
/// </remarks>
public class PixelToSequenceDocumentTests
{
    private const int ImageSize = 64;

    // Shared test-scale geometry. Heads divide every width; the vocabulary covers the token range the
    // models' text decoders map to characters (ids up to 214).
    private const int TestWidth = 64;
    private const int TestHeads = 4;
    private const int TestLayers = 2;
    private const int TestVocab = 256;
    private const int TestSequence = 32;

    private static NeuralNetworkArchitecture<double> CreateArchitecture(int imageSize = ImageSize)
    {
        return new NeuralNetworkArchitecture<double>(
            inputType: InputType.ThreeDimensional,
            taskType: NeuralNetworkTaskType.MultiClassClassification,
            inputHeight: imageSize,
            inputWidth: imageSize,
            inputDepth: 3,
            outputSize: 100);
    }

    private static Tensor<double> CreateSmallImage(int size = ImageSize)
    {
        int totalSize = 1 * 3 * size * size;
        var data = new Vector<double>(totalSize);
        for (int i = 0; i < totalSize; i++)
            data[i] = 0.5;
        return new Tensor<double>(new[] { 1, 3, size, size }, data);
    }

    // Swin encoder: exactly four stages (LayerHelper enforces it) with a patch merge between each, so
    // widths run 32/64/128/256 and the 64x64 image's 16x16 patch grid runs 16/8/4/2 - a window of 2
    // tiles every stage. The decoder reads the final 256-wide (embedDim * 8) encoder output.
    private static Donut<double> CreateDonut() => new(
        CreateArchitecture(),
        options: new DonutOptions
        {
            ImageHeight = ImageSize, ImageWidth = ImageSize, MaxGenerationLength = TestSequence,
            EmbedDim = 32, WindowSize = 2, PatchSize = 4, DecoderHiddenDim = TestWidth,
            NumDecoderLayers = TestLayers, DecoderHeads = TestHeads, VocabSize = TestVocab
        },
        depths: new[] { 1, 1, 1, 1 }, numHeads: new[] { 1, 2, 4, 8 });

    private static Nougat<double> CreateNougat() => new(
        CreateArchitecture(),
        options: new NougatOptions
        {
            ImageSize = ImageSize, PatchSize = 16, MaxSequenceLength = TestSequence,
            HiddenDim = TestWidth, NumEncoderLayers = TestLayers, NumDecoderLayers = TestLayers,
            NumHeads = TestHeads, VocabSize = TestVocab
        });

    private static Pix2Struct<double> CreatePix2Struct() => new(
        CreateArchitecture(),
        options: new Pix2StructOptions
        {
            ImageSize = ImageSize, PatchSize = 16, MaxPatches = 64, MaxSequenceLength = TestSequence,
            HiddenDim = TestWidth, NumEncoderLayers = TestLayers, NumDecoderLayers = TestLayers,
            NumHeads = TestHeads, VocabSize = TestVocab
        });

    private static Dessurt<double> CreateDessurt() => new(
        CreateArchitecture(),
        options: new DessurtOptions
        {
            ImageSize = ImageSize, MaxSequenceLength = TestSequence, EncoderDim = TestWidth,
            DecoderDim = TestWidth, EncoderLayers = TestLayers, DecoderLayers = TestLayers,
            NumHeads = TestHeads, VocabSize = TestVocab
        });

    private static MATCHA<double> CreateMatcha() => new(
        CreateArchitecture(),
        options: new MATCHAOptions
        {
            ImageSize = ImageSize, MaxSequenceLength = TestSequence, EncoderDim = TestWidth,
            DecoderDim = TestWidth, EncoderLayers = TestLayers, DecoderLayers = TestLayers,
            NumHeads = TestHeads, VocabSize = TestVocab, MaxPatchesPerImage = 64
        });

    /// <summary>
    /// Asserts the model's full prediction contract: the exact output shape it publishes, not merely
    /// that something non-empty came back.
    /// </summary>
    /// <remarks>
    /// The shape is passed in per model because these five do NOT agree on one: the decoder-headed
    /// models emit [batch, positions, vocab] with their own position count, while Donut's PredictCore
    /// returns the Swin ENCODER output and Dessurt keeps the input's batch axis. A rank
    /// or axis regression in any of them is a real defect, and the previous assertion -- non-empty
    /// shape, positive first dimension -- passed for a degenerate [1] just as happily.
    ///
    /// Both tensors are scoped: CreateSmallImage allocates one and Predict returns another, and
    /// Tensor&lt;T&gt;.Dispose releases pooled or GPU-backed storage. Neither is owned by the model, so
    /// without this the storage sat until GC and lifted the test host's peak -- which is what killed
    /// the Integration D shard on the 16 GB runner in the first place.
    /// </remarks>
    private static void AssertPredictReturnsOutput(
        DocumentNeuralNetworkBase<double> model,
        params int[] expectedShape)
    {
        // The helper is always handed a fresh factory result, so it owns it: the model's layers are
        // disposable and nothing else holds a reference once the assertion returns.
        using var owned = model;
        using var input = CreateSmallImage();
        using var output = owned.Predict(input);
        // Shape is a TensorShape, which only converts to ReadOnlySpan<int> implicitly. That
        // satisfied Assert.Equal's overloads on net10.0 but not on net8.0/net471, so materialize
        // it the way the rest of the suite does.
        Assert.Equal(expectedShape, output.Shape.ToArray());
    }

    #region Donut Tests

    [Fact(Timeout = 120000)]
    public async Task Donut_Predict_UnbatchedPage_ReturnsOneDecoderStep()
    {
        await Task.Yield();
        // An unbatched [C, H, W] page is the generated suite's input. Pins which shape it produces, since the
        // generated scaffold's OutputShape must state the same one.
        using var model = CreateDonut();
        using var batched = CreateSmallImage();
        using var page = batched.Reshape(batched.Shape[1], batched.Shape[2], batched.Shape[3]);
        using var output = model.Predict(page);
        Assert.Equal(new[] { 1, 1, 256 }, output.Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Donut_Predict_ReturnsOutput()
    {
        // Predict runs the encoder and then the decoder's first step from BOS (VisionEncoderDecoderLayer), so the
        // output is [batch, 1, vocab]; [1, 4, 256] was the encoder-only shape before the decoder was wired in.
        AssertPredictReturnsOutput(CreateDonut(), 1, 1, 256);
    }

    [Fact(Timeout = 120000)]
    public async Task Donut_GetModelMetadata_ReturnsValidData()
    {
        using var model = CreateDonut();
        Assert.Equal("Donut", model.GetModelMetadata().Name);
    }

    #endregion

    #region Nougat Tests

    [Fact(Timeout = 120000)]
    public async Task Nougat_Predict_ReturnsOutput()
    {
        AssertPredictReturnsOutput(CreateNougat(), 1, 1, 256);
    }

    [Fact(Timeout = 120000)]
    public async Task Nougat_GetModelMetadata_ReturnsValidData()
    {
        using var model = CreateNougat();
        Assert.Equal("Nougat", model.GetModelMetadata().Name);
    }

    #endregion

    #region Pix2Struct Tests

    [Fact(Timeout = 120000)]
    public async Task Pix2Struct_Predict_ReturnsOutput()
    {
        AssertPredictReturnsOutput(CreatePix2Struct(), 1, 1, 256);
    }

    [Fact(Timeout = 120000)]
    public async Task Pix2Struct_GetModelMetadata_ReturnsValidData()
    {
        using var model = CreatePix2Struct();
        Assert.Equal("Pix2Struct", model.GetModelMetadata().Name);
    }

    /// <summary>
    /// Pix2Struct's variable-resolution input (Lee et al., 2023, section 2.2): the image is rescaled, aspect ratio kept, to
    /// the largest patch grid within MaxPatches - <c>scale = sqrt(MaxPatches * P^2 / (H * W))</c>, rows and columns
    /// <c>clamp(floor(scale * extent / P), 1, MaxPatches)</c> - and not to a fixed square.
    /// </summary>
    [Theory(Timeout = 120000)]
    [InlineData(16, 256, 4, 16, 64)]    // one patch high: 1 x 4
    [InlineData(64, 64, 4, 32, 32)]     // downscaled square: 2 x 2
    [InlineData(32, 32, 64, 128, 128)]  // upscaled square: 8 x 8
    [InlineData(48, 96, 6, 16, 48)]     // 1:2 aspect: 1 x 3
    public async Task Pix2Struct_Preprocessing_RescalesToThePatchBudget(int height, int width, int maxPatches,
        int expectedHeight, int expectedWidth)
    {
        using var model = new Pix2Struct<double>(CreateArchitecture(), options: new Pix2StructOptions
        {
            ImageSize = ImageSize, PatchSize = 16, MaxPatches = maxPatches, MaxSequenceLength = TestSequence,
            HiddenDim = TestWidth, NumEncoderLayers = TestLayers, NumDecoderLayers = TestLayers,
            NumHeads = TestHeads, VocabSize = TestVocab
        });
        // A horizontal ramp: pixel value = column / width, the same in every row and channel.
        var pixels = new double[3 * height * width];
        for (int i = 0; i < pixels.Length; i++) pixels[i] = (double)(i % width) / width;
        var image = new Tensor<double>(new[] { 1, 3, height, width }, new Vector<double>(pixels));

        var preprocess = typeof(Pix2Struct<double>).GetMethod("ApplyDefaultPreprocessing",
            System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        Assert.NotNull(preprocess);
        var output = Assert.IsType<Tensor<double>>(preprocess.Invoke(model, new object[] { image }));

        Assert.Equal(new[] { 1, 3, expectedHeight, expectedWidth }, output.Shape.ToArray());
        // Channel 0, row 0: PyTorch antialiased half-pixel bilinear resampling of the ramp.
        double scale = (double)width / expectedWidth;
        double support = Math.Max(scale, 1.0);
        var resampledRow = new double[expectedWidth];
        for (int x = 0; x < expectedWidth; x++)
        {
            double center = scale * (x + 0.5);
            double weightedSum = 0.0, weightTotal = 0.0;
            for (int j = 0; j < width; j++)
            {
                double w = Math.Max(1.0 - Math.Abs((j + 0.5 - center) / support), 0.0);
                weightedSum += w * ((double)j / width);
                weightTotal += w;
            }
            resampledRow[x] = weightedSum / weightTotal;
        }
        // transformers' Pix2StructImageProcessor standardizes the page FIRST, (x - mean) / max(std, 1 / sqrt(N)) with
        // torch.std's unbiased std over all N = 3 * height * width values, and resizes the standardized page after
        // (extract_flattened_patches). The resampling weights sum to one, so that is the resampled ramp shifted and
        // scaled by the ORIGINAL page's mean and std. Every row and channel holds the same ramp j / width.
        double mean = 0.0;
        for (int j = 0; j < width; j++) mean += (double)j / width;
        mean /= width;
        double squares = 0.0;
        for (int j = 0; j < width; j++)
        {
            double diff = (double)j / width - mean;
            squares += diff * diff;
        }
        double count = 3.0 * height * width;
        double std = Math.Max(Math.Sqrt(squares * 3.0 * height / (count - 1)), 1.0 / Math.Sqrt(count));

        var values = output.ToArray();
        for (int x = 0; x < expectedWidth; x++)
        {
            double expected = (resampledRow[x] - mean) / std;
            Assert.True(Math.Abs(values[x] - expected) < 1e-9, $"column {x}: {values[x]} != {expected}");
        }
    }

    #endregion

    #region Dessurt Tests

    [Fact(Timeout = 120000)]
    public async Task Dessurt_Predict_ReturnsOutput()
    {
        // A batched [1, C, H, W] page keeps its batch axis: the 16x16 PatchEmbeddingLayer emits [B, H/16*W/16, C] tokens (#3009).
        AssertPredictReturnsOutput(CreateDessurt(), 1, 16, 256);
    }

    [Fact(Timeout = 120000)]
    public async Task Dessurt_Train_SmallSquarePage_DoesNotMismatchLayerNormShape()
    {
        await Task.Yield();
        // Regression test: with a 32x32 image and EncoderDim=32, a plain Conv2D left [1, 32, 2, 2] NCHW,
        // causing the following LayerNormalizationLayer (gamma [32]) to fail on the last axis (2).
        using var model = new Dessurt<double>(
            CreateArchitecture(32),
            options: new DessurtOptions
            {
                ImageSize = 32, MaxSequenceLength = 16, EncoderDim = 32,
                DecoderDim = 32, EncoderLayers = 1, DecoderLayers = 1,
                NumHeads = 4, VocabSize = 64
            });
        using var input = CreateSmallImage(32);
        using var output = model.Predict(input);
        Assert.Equal(new[] { 1, 4, 64 }, output.Shape.ToArray());

        using var target = new Tensor<double>(output.Shape.ToArray());
        model.Train(input, target);
        using var after = model.Predict(input);
        Assert.Equal(new[] { 1, 4, 64 }, after.Shape.ToArray());
    }

    [Fact(Timeout = 120000)]
    public async Task Dessurt_GetModelMetadata_ReturnsValidData()
    {
        using var model = CreateDessurt();
        Assert.Equal("Dessurt", model.GetModelMetadata().Name);
    }

    #endregion

    #region MATCHA Tests

    [Fact(Timeout = 120000)]
    public async Task MATCHA_Predict_ReturnsOutput()
    {
        // MatCha uses Pix2Struct's image processor: with MaxPatchesPerImage = 64 the 64 x 64 page is rescaled to the
        // largest grid within the budget, 8 x 8 patches of 16 (128 x 128), so the encoder emits 64 positions.
        AssertPredictReturnsOutput(CreateMatcha(), 1, 64, 256);
    }

    [Fact(Timeout = 120000)]
    public async Task MATCHA_GetModelMetadata_ReturnsValidData()
    {
        using var model = CreateMatcha();
        Assert.Equal("MATCHA", model.GetModelMetadata().Name);
    }

    #endregion

    #region Cross-Model Tests

    [Fact(Timeout = 120000)]
    public async Task AllPixelToSequenceModels_RequiresOCR_IsFalse()
    {
        var models = new DocumentNeuralNetworkBase<double>[]
        {
            CreateDonut(),
            CreateNougat(),
            CreatePix2Struct(),
            CreateDessurt(),
            CreateMatcha(),
        };

        try
        {
            foreach (var model in models)
            {
                // Pixel-to-sequence models process raw pixels, no OCR required
                Assert.False(model.RequiresOCR);
            }
        }
        finally
        {
            // Five paper-architecture models alive at once is the peak this file exists to keep
            // down, so release them even if an assertion throws.
            foreach (var model in models) model.Dispose();
        }
    }

    #endregion
}
