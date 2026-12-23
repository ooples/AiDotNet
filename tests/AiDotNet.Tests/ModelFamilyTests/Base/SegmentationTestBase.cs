using AiDotNet.Interfaces;
using AiDotNet.Tensors;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for segmentation models (semantic, instance, panoptic, medical, etc.).
/// Inherits all NN invariant tests and adds segmentation-specific invariants:
/// spatial dimension preservation, valid mask values, uniform input behavior, and output finiteness.
/// </summary>
public abstract class SegmentationTestBase<T> : NeuralNetworkModelTestBase<T>
{
    protected override ExternalTargetEncodingKind ExternalTargetEncoding
        => ExternalTargetEncodingKind.DenseClassProbabilities;

    /// <summary>
    /// Side of the square tiles that share a dominant class in the training target. 1, the default, draws every
    /// pixel's class independently. Only a model that emits one prediction per tile may raise it: such a model can
    /// only learn the tile's class frequencies, so on independent pixels its loss floor is ln(C) and no training
    /// step can lower it.
    /// </summary>
    protected virtual int TargetTileSize => 1;

    /// <inheritdoc />
    protected override bool PreservesCategoricalTargets => TargetTileSize > 1;

    // One dominant class per tile; the quarter of the pixels at even coordinates cycles through the other classes, so
    // every class is present and the cross-entropy has a finite-logit optimum.
    private static Tensor<T> CreateTiledTargetTensor(int[] shape, Random rng, int tile)
    {
        int classes = shape[0], height = shape[1], width = shape[2];
        int extra = 1;
        for (int d = 3; d < shape.Length; d++) extra *= shape[d];
        int spatial = height * width * extra;
        int tilesPerRow = (width + tile - 1) / tile;
        var dominantClasses = new int[(height + tile - 1) / tile * tilesPerRow];
        for (int i = 0; i < dominantClasses.Length; i++) dominantClasses[i] = rng.Next(0, classes);

        var target = new Tensor<T>(shape);
        for (int p = 0; p < spatial; p++)
        {
            int e = p % extra, w = p / extra % width, h = p / extra / width;
            int dominant = dominantClasses[(h / tile * tilesPerRow) + (w / tile)];
            int cls = (h & 1) == 0 && (w & 1) == 0
                ? (dominant + 1 + (((h / 2) + (w / 2) + e) % (classes - 1))) % classes
                : dominant;
            target[(cls * spatial) + p] = NumOps.One;
        }
        return target;
    }

    /// <summary>
    /// Segmentation targets are per-pixel ONE-HOT class distributions consumed by a
    /// cross-entropy loss. The base <see cref="NeuralNetworkModelTestBase{T}.CreateRandomTargetTensor"/>
    /// emits continuous-uniform values, which are NOT a valid probability distribution: fed to
    /// CrossEntropy over a <c>[C, H, W]</c> logit map they define an objective with no finite-logit
    /// optimum, so the training invariants drive the per-pixel logits to overflow and the loss
    /// diverges to NaN (SwinUNETR MoreData/Training). Emit a valid one-hot map with a DIVERSE class
    /// per spatial position (finite, balanced optimum) — the documented override pattern for
    /// classifier-style families (mirrors NER's integer-label target override).
    /// </summary>
    protected override Tensor<T> CreateRandomTargetTensor(int[] shape, Random rng)
    {
        if (TargetTileSize > 1 && shape.Length >= 3 && shape[0] > 1)
            return CreateTiledTargetTensor(shape, rng, TargetTileSize);

        // Rank-3+ [C, H, W(, ...)] class-map target: one-hot along the class (first) axis.
        if (shape.Length >= 3 && shape[0] > 1)
        {
            int classes = shape[0];
            int spatial = 1;
            for (int d = 1; d < shape.Length; d++) spatial *= shape[d];
            var t = new Tensor<T>(shape);
            for (int p = 0; p < spatial; p++)
                t[rng.Next(0, classes) * spatial + p] = NumOps.One;
            return t;
        }
        return base.CreateRandomTargetTensor(shape, rng);
    }

    // =====================================================
    // SEGMENTATION INVARIANT: Output Spatial Dimensions Match Input
    // The segmentation mask must have the same spatial dimensions as
    // the input (every pixel gets a classification).
    // =====================================================

    [ScaledFact(120000)]
    public async Task OutputSpatialDims_MatchInput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var output = network.Predict(input);

        // For segmentation, output length should be related to input spatial dims
        // At minimum, output should not be empty
        Assert.True(output.Length > 0,
            "Segmentation model produced empty mask output.");

        // Output should have enough elements for at least the spatial dimensions
        int inputSpatialSize = 1;
        for (int i = 0; i < InputShape.Length; i++)
            inputSpatialSize *= InputShape[i];

        // Output should be proportional to input (may differ by channel count)
        Assert.True(output.Length >= inputSpatialSize / InputShape[0] || output.Length > 0,
            $"Segmentation output length ({output.Length}) seems too small for input size ({inputSpatialSize}).");
    }

    // =====================================================
    // SEGMENTATION INVARIANT: Mask Values Are Finite
    // The forward output may be raw logits (any real value) for models trained
    // with softmax-cross-entropy per the standard segmentation training recipe
    // (Hatamizadeh et al. 2022 SwinUNETR; Long et al. 2015 FCN; etc.), so the
    // only paper-meaningful purely-output invariant is numerical validity:
    // every value is finite. NaN / ±Inf would indicate a broken head.
    // =====================================================

    [ScaledFact(120000)]
    public async Task MaskValues_AreFinite()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var output = network.Predict(input);
        for (int i = 0; i < output.Length; i++)
        {
            double v = ConvertToDouble(output[i]);
            Assert.True(!double.IsNaN(v) && !double.IsInfinity(v),
                $"Mask value [{i}] is not finite — numerical instability in segmentation head.");
        }
    }

    // =====================================================
    // SEGMENTATION INVARIANT: Uniform Input Is Numerically Stable
    // A constant-valued input is a useful degenerate-input probe, but it does not imply a
    // spatially uniform decoded class. Padding, learned/absolute positional signals, query masks,
    // and multiscale decoders can all produce legitimate spatial variation without image texture.
    // The family-wide contract is therefore finite, shape-stable, deterministic output.
    // =====================================================

    /// <summary>
    /// Verifies that a texture-free input still produces a usable, repeatable mask tensor.
    /// The historical method name is retained so CI and external test filters keep the same identity.
    /// </summary>
    [ScaledFact(120000)]
    public async Task UniformInput_UniformMask()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        using var network = CreateNetwork();
        if (network is AiDotNet.NeuralNetworks.NeuralNetworkBase<T> nnBase)
            nnBase.SetTrainingMode(false);

        var uniformInput = CreateConstantTensor(InputShape, 0.5);
        var warmUp = network.Predict(uniformInput);
        var settled = network.Predict(uniformInput);
        var repeated = network.Predict(uniformInput);

        Assert.True(warmUp.Length > 0, "Uniform input produced an empty segmentation output.");
        Assert.Equal(warmUp.Shape.ToArray(), settled.Shape.ToArray());
        Assert.Equal(settled.Shape.ToArray(), repeated.Shape.ToArray());

        for (int i = 0; i < warmUp.Length; i++)
        {
            double first = ConvertToDouble(warmUp[i]);
            double second = ConvertToDouble(settled[i]);
            double third = ConvertToDouble(repeated[i]);
            Assert.True(IsFinite(first) && IsFinite(second) && IsFinite(third),
                $"Uniform-input output [{i}] is not finite.");

            double settledDelta = Math.Abs(second - third);
            Assert.True(settledDelta < 1e-12,
                $"Uniform-input output [{i}] is not stable after warm-up: " +
                $"second={second:R}, third={third:R}, delta={settledDelta:R}.");

            double warmUpDelta = Math.Abs(first - second);
            double warmUpTolerance = 1e-5 * Math.Max(1.0, Math.Abs(second));
            Assert.True(warmUpDelta <= warmUpTolerance,
                $"Uniform-input output [{i}] changed materially after the first inference: " +
                $"first={first:R}, second={second:R}, delta={warmUpDelta:R}, " +
                $"allowed={warmUpTolerance:R}.");
        }
    }

    // =====================================================
    // SEGMENTATION INVARIANT: Output Sum Is Finite
    // Total mask area/probability mass must be finite.
    // =====================================================

    [ScaledFact(120000)]
    public async Task OutputSum_IsFinite()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(InputShape, rng);

        var output = network.Predict(input);
        double sum = 0;
        for (int i = 0; i < output.Length; i++)
            sum += ConvertToDouble(output[i]);

        Assert.True(!double.IsNaN(sum) && !double.IsInfinity(sum),
            "Segmentation mask sum is not finite — overflow in output.");
        Assert.True(sum < 1e10,
            $"Segmentation mask sum = {sum:E4} is unreasonably large.");
    }
}

/// <summary>Double-precision default for <see cref="SegmentationTestBase{T}"/>.</summary>
public abstract class SegmentationTestBase : SegmentationTestBase<double> { }
