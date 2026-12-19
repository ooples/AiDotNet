using AiDotNet.ActivationFunctions;
using AiDotNet.ComputerVision.Detection.ObjectDetection.DETR;
using AiDotNet.Enums;
using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>The backbone families the query-based mask transformers are built on.</summary>
internal enum QueryBackboneKind
{
    /// <summary>ResNet with bottleneck blocks (He et al. 2016; torchvision / detectron2 <c>build_resnet_backbone</c>).</summary>
    ResNet,

    /// <summary>Swin Transformer (Liu et al. 2021; detectron2's <c>D2SwinTransformer</c> with per-stage output norms).</summary>
    Swin,
}

/// <summary>
/// The backbone of a query-based mask transformer: four stages at strides 4, 8, 16 and 32 (<c>res2..res5</c>).
/// </summary>
internal sealed class QueryBackboneShape
{
    internal QueryBackboneShape(QueryBackboneKind kind, int[] channels, int[] depths, int[]? heads = null,
        int windowSize = 7, double dropPathRate = 0.0, int inputHeight = 0, int inputWidth = 0)
    {
        if (channels is null || channels.Length != 4) throw new ArgumentException("The backbone has four stages.", nameof(channels));
        if (depths is null || depths.Length != 4) throw new ArgumentException("The backbone has four stage depths.", nameof(depths));
        if (channels.Any(c => c <= 0) || depths.Any(d => d <= 0))
            throw new ArgumentException("Stage widths and depths must be positive.", nameof(channels));
        if (kind == QueryBackboneKind.Swin)
        {
            if (heads is null || heads.Length != 4) throw new ArgumentException("A Swin backbone needs four head counts.", nameof(heads));
            if (inputHeight <= 0 || inputWidth <= 0 || inputHeight % 32 != 0 || inputWidth % 32 != 0)
                throw new ArgumentException("A Swin backbone needs an input size divisible by 32.", nameof(inputHeight));
        }

        Kind = kind;
        Channels = channels.ToArray();
        Depths = depths.ToArray();
        Heads = heads?.ToArray() ?? Array.Empty<int>();
        WindowSize = windowSize;
        DropPathRate = dropPathRate;
        InputHeight = inputHeight;
        InputWidth = inputWidth;
    }

    internal QueryBackboneKind Kind { get; }
    internal int[] Channels { get; }
    internal int[] Depths { get; }
    internal int[] Heads { get; }
    internal int WindowSize { get; }
    internal double DropPathRate { get; }
    internal int InputHeight { get; }
    internal int InputWidth { get; }

    /// <summary>ResNet-50 (depths 3-4-6-3, widths 256-512-1024-2048), the R50 configuration of every model here.</summary>
    internal static QueryBackboneShape ResNet50() => new(QueryBackboneKind.ResNet, [256, 512, 1024, 2048], [3, 4, 6, 3]);

    /// <summary>Swin-B (embed 128, depths 2-2-18-2, heads 4-8-16-32), window 12 as the 384-pretrained checkpoints.</summary>
    internal static QueryBackboneShape SwinBase(int height, int width, double dropPath = 0.3)
        => new(QueryBackboneKind.Swin, [128, 256, 512, 1024], [2, 2, 18, 2], [4, 8, 16, 32], 12, dropPath, height, width);

    /// <summary>Swin-L (embed 192, depths 2-2-18-2, heads 6-12-24-48), window 12 as the 384-pretrained checkpoints.</summary>
    internal static QueryBackboneShape SwinLarge(int height, int width, double dropPath = 0.3)
        => new(QueryBackboneKind.Swin, [192, 384, 768, 1536], [2, 2, 18, 2], [6, 12, 24, 48], 12, dropPath, height, width);
}

/// <summary>Builds and runs a <see cref="QueryBackboneShape"/> held in a model's layer list.</summary>
internal static class QueryBackbone
{
    /// <summary>Creates the backbone's layers, in the order <see cref="Run{T}"/> reads them.</summary>
    internal static IEnumerable<ILayer<T>> CreateLayers<T>(QueryBackboneShape shape, int inputChannels)
    {
        if (shape.Kind == QueryBackboneKind.ResNet)
        {
            foreach (var layer in LayerHelper<T>.CreateResNetBottleneckEncoderLayers(inputChannels, 0, 0, shape.Channels, shape.Depths))
                yield return layer;
            yield break;
        }

        // Swin (D2SwinTransformer): patch embedding (4x4 conv + LN), then per stage its blocks (alternating W-MSA and
        // SW-MSA, drop path rising linearly over all blocks), the stage's output LayerNorm (norm0..norm3) and, except
        // after the last stage, patch merging.
        int total = shape.Depths.Sum(), index = 0;
        int gridH = shape.InputHeight / 4, gridW = shape.InputWidth / 4;
        yield return new SwinPatchEmbeddingLayer<T>(4, shape.Channels[0]);
        for (int stage = 0; stage < 4; stage++)
        {
            int dim = shape.Channels[stage];
            for (int block = 0; block < shape.Depths[stage]; block++)
            {
                int shift = block % 2 == 1 ? shape.WindowSize / 2 : 0;
                double drop = total > 1 ? shape.DropPathRate * index / (total - 1) : 0.0;
                yield return new SwinTransformerBlockLayer<T>(dim, shape.Heads[stage], shape.WindowSize, shift, 4, drop,
                    inputHeight: gridH, inputWidth: gridW);
                index++;
            }

            yield return new LayerNormalizationLayer<T>(dim);
            if (stage < 3)
            {
                yield return new SwinPatchMergingLayer<T>(dim, gridH, gridW);
                gridH /= 2;
                gridW /= 2;
            }
        }
    }

    /// <summary>The number of layers <see cref="CreateLayers{T}"/> creates.</summary>
    internal static int LayerCount(QueryBackboneShape shape)
        => shape.Kind == QueryBackboneKind.ResNet ? 4 + shape.Depths.Sum() : 1 + shape.Depths.Sum() + 4 + 3;

    /// <summary>
    /// Runs the backbone held at <c>layers[start..end)</c> and returns its four stages <c>[B, C, h, w]</c>, finest
    /// first. A ResNet (or any caller-supplied convolutional backbone) is tapped at each resolution's last map; a Swin
    /// backbone's stages are its normalized token maps after each stage, read back to <c>[B, C, h, w]</c>.
    /// </summary>
    internal static List<Tensor<T>> Run<T>(IReadOnlyList<ILayer<T>> layers, int start, int end, QueryBackboneShape? shape, Tensor<T> input)
    {
        if (shape is null || shape.Kind == QueryBackboneKind.ResNet)
        {
            var (_, taps) = FeaturePyramidOps.RunAndTapStages(layers, start, end, input);
            if (taps.Count < 4)
                throw new InvalidOperationException(
                    $"The backbone must produce four [B, C, H, W] stages (strides 4 to 32); it produced {taps.Count}.");
            return taps.Skip(taps.Count - 4).ToList();
        }

        var engine = AiDotNetEngine.Current;
        int b = input.Shape[0];
        int gridH = shape.InputHeight / 4, gridW = shape.InputWidth / 4;
        var stages = new List<Tensor<T>>(4);
        int i = start;
        var x = layers[i++].Forward(input);
        for (int stage = 0; stage < 4; stage++)
        {
            for (int block = 0; block < shape.Depths[stage]; block++) x = layers[i++].Forward(x);
            var normed = KMaXTransformerDecoder.Rows(layers[i++], x);
            int c = shape.Channels[stage];
            stages.Add(engine.Reshape(engine.TensorPermute(normed, new[] { 0, 2, 1 }), new[] { b, c, gridH, gridW }));
            if (stage < 3)
            {
                x = layers[i++].Forward(x);
                gridH /= 2;
                gridW /= 2;
            }
        }

        return stages;
    }

    /// <summary>
    /// Parameter count of a Swin backbone as detectron2's <c>D2SwinTransformer</c> (patch embedding with LayerNorm,
    /// blocks with a <c>(2w - 1)^2</c>-row relative position bias table per head, patch merging, one output LayerNorm
    /// per stage, no classifier).
    /// </summary>
    internal static long SwinParameterCount(int inputChannels, int[] channels, int[] depths, int[] heads, int windowSize)
    {
        long c0 = channels[0];
        long count = inputChannels * c0 * 16 + c0 + 2 * c0;
        long table = (2L * windowSize - 1) * (2L * windowSize - 1);
        for (int stage = 0; stage < 4; stage++)
        {
            long c = channels[stage];
            long block = 2 * c + 3 * c * c + 3 * c + table * heads[stage] + c * c + c + 2 * c + 4 * c * c + 4 * c + 4 * c * c + c;
            count += depths[stage] * block + 2 * c;
            if (stage < 3) count += 2 * 4 * c + 4 * c * 2 * c;
        }

        return count;
    }

    /// <summary>
    /// Parameter count of a ResNet backbone (torchvision's bottleneck ResNet without its classifier; BN affine
    /// parameters counted): the 7x7 stem, then per block 1x1, 3x3 and 1x1 bias-free convolutions with BN, and a 1x1
    /// projection with BN on each stage's first block.
    /// </summary>
    internal static long ResNetParameterCount(int inputChannels, int[] channels, int[] depths)
    {
        long count = (long)inputChannels * 64 * 49 + 2 * 64;
        int inC = 64;
        for (int stage = 0; stage < 4; stage++)
        {
            int outC = channels[stage], width = outC / 4;
            for (int block = 0; block < depths[stage]; block++)
            {
                count += (long)inC * width + 2 * width + 9L * width * width + 2 * width + (long)width * outC + 2 * outC;
                if (block == 0) count += (long)inC * outC + 2 * outC;
                inC = outC;
            }
        }

        return count;
    }
}

/// <summary>
/// Widths of the multi-scale deformable-attention pixel decoder (Mask2Former's <c>MSDeformAttnPixelDecoder</c>,
/// Mask DINO's <c>MaskDINOEncoder</c>).
/// </summary>
internal sealed class DeformablePixelDecoderShape
{
    /// <param name="convDim">Width of the projected levels and the FPN (<c>CONVS_DIM</c>, 256).</param>
    /// <param name="maskDim">Width of the per-pixel mask features (<c>MASK_DIM</c>, 256).</param>
    /// <param name="feedForwardDim">Hidden width of each encoder layer's FFN (1024 in Mask2Former, 2048 in Mask DINO).</param>
    /// <param name="encoderLayers">Deformable encoder layers (<c>TRANSFORMER_ENC_LAYERS</c>, 6).</param>
    /// <param name="heads">Deformable attention heads (8).</param>
    /// <param name="points">Sampling points per head and level (4).</param>
    /// <param name="extraLevels">Extra coarser levels made from <c>res5</c> by stride-2 3x3 convolutions
    /// (<c>TOTAL_NUM_FEATURE_LEVELS - 3</c>: 0 in Mask2Former, 1 in Mask DINO).</param>
    /// <param name="groups">GroupNorm groups (32).</param>
    internal DeformablePixelDecoderShape(int convDim, int maskDim, int feedForwardDim, int encoderLayers, int heads, int points,
        int extraLevels, int groups = 32)
    {
        if (convDim < 1 || maskDim < 1 || feedForwardDim < 1 || encoderLayers < 0 || points < 1 || extraLevels < 0)
            throw new ArgumentException("The pixel decoder widths and counts must be positive.");
        if (heads < 1 || convDim % heads != 0) throw new ArgumentException("The heads must divide the pixel decoder width.", nameof(heads));
        if (groups < 1 || convDim % groups != 0) throw new ArgumentException("The GroupNorm groups must divide the width.", nameof(groups));
        ConvDim = convDim;
        MaskDim = maskDim;
        FeedForwardDim = feedForwardDim;
        EncoderLayers = encoderLayers;
        Heads = heads;
        Points = points;
        ExtraLevels = extraLevels;
        Groups = groups;
    }

    internal int ConvDim { get; }
    internal int MaskDim { get; }
    internal int FeedForwardDim { get; }
    internal int EncoderLayers { get; }
    internal int Heads { get; }
    internal int Points { get; }
    internal int ExtraLevels { get; }
    internal int Groups { get; }

    /// <summary>Backbone stages the deformable encoder reads (<c>res3, res4, res5</c>).</summary>
    internal const int TransformerStages = 3;

    /// <summary>All encoder levels: the three backbone stages and the extra levels.</summary>
    internal int Levels => TransformerStages + ExtraLevels;
}

/// <summary>The pixel decoder's outputs.</summary>
internal sealed class PixelDecoderOutput<T>
{
    internal PixelDecoderOutput(Tensor<T> maskFeatures, IReadOnlyList<Tensor<T>> levels)
    {
        MaskFeatures = maskFeatures;
        Levels = levels;
    }

    /// <summary>Per-pixel mask features <c>[B, maskDim, H / 4, W / 4]</c>.</summary>
    internal Tensor<T> MaskFeatures { get; }

    /// <summary>The encoder's refined levels <c>[B, D, h, w]</c>, coarsest first (the transformer decoder's inputs).</summary>
    internal IReadOnlyList<Tensor<T>> Levels { get; }
}

/// <summary>
/// The multi-scale deformable-attention pixel decoder of Mask2Former (Cheng et al. 2022, Sec. 3.3 and 4; the reference
/// is <c>MSDeformAttnPixelDecoder</c>) and Mask DINO (Li et al. 2023, Sec. 3.3; <c>MaskDINOEncoder</c>), built from
/// standard layers held in the model's layer list.
/// </summary>
/// <remarks>
/// <para>
/// <c>res3..res5</c> (and, for Mask DINO, one extra level made from <c>res5</c> by a stride-2 3x3 convolution) are
/// projected to <c>D</c> channels (1x1 convolution + GroupNorm), ordered coarsest first, flattened and refined by
/// <c>E</c> post-norm deformable encoder layers: <c>X = LN(X + MSDeformAttn(X + P, ref, X))</c>,
/// <c>X = LN(X + W2 ReLU(W1 X))</c>, where <c>P</c> is the 2-D sine encoding plus a learned level embedding and every
/// token's reference point is its own normalized centre on all levels. A one-level FPN then adds the bilinearly
/// upsampled stride-8 output to a 1x1 lateral projection (no bias, GroupNorm) of <c>res2</c> and smooths it with a 3x3
/// convolution (no bias, GroupNorm, ReLU); a 1x1 convolution gives the mask features.
/// </para>
/// </remarks>
internal static class DeformablePixelDecoder
{
    /// <summary>Layers of one deformable encoder layer: offsets, weights, value, output, LN, FFN (2), LN.</summary>
    internal const int EncoderLayerSize = 8;

    /// <summary>All layers of the pixel decoder.</summary>
    internal static int LayerCount(DeformablePixelDecoderShape shape)
        => 2 * shape.Levels + 1 + shape.EncoderLayers * EncoderLayerSize + 1 + 2 + 3;

    /// <summary>Creates the pixel decoder's layers, in the order <see cref="Run{T}"/> reads them.</summary>
    internal static IEnumerable<ILayer<T>> CreateLayers<T>(DeformablePixelDecoderShape shape)
    {
        IActivationFunction<T> identity = new IdentityActivation<T>();
        IActivationFunction<T> relu = new ReLUActivation<T>();
        int d = shape.ConvDim;
        for (int i = 0; i < DeformablePixelDecoderShape.TransformerStages; i++)
        {
            yield return new ConvolutionalLayer<T>(d, 1, 1, 0, identity);                                 // input_proj (res5, res4, res3)
            yield return new GroupNormalizationLayer<T>(shape.Groups, d);
        }

        for (int i = 0; i < shape.ExtraLevels; i++)
        {
            yield return new ConvolutionalLayer<T>(d, 3, 2, 1, identity);                                 // extra level, stride 2
            yield return new GroupNormalizationLayer<T>(shape.Groups, d);
        }

        yield return new DenseLayer<T>(d, biasMode: BiasMode.Never);                                      // level_embed (a table)
        int levels = shape.Levels;
        for (int l = 0; l < shape.EncoderLayers; l++)
        {
            yield return new DenseLayer<T>(shape.Heads * levels * shape.Points * 2);                      // sampling_offsets
            yield return new DenseLayer<T>(shape.Heads * levels * shape.Points);                          // attention_weights
            yield return new DenseLayer<T>(d);                                                            // value_proj
            yield return new DenseLayer<T>(d);                                                            // output_proj
            yield return new LayerNormalizationLayer<T>(d);
            yield return new DenseLayer<T>(shape.FeedForwardDim, relu);
            yield return new DenseLayer<T>(d);
            yield return new LayerNormalizationLayer<T>(d);
        }

        yield return new ConvolutionalLayer<T>(shape.MaskDim, 1, 1, 0, identity);                         // mask_features
        yield return new ConvolutionalLayer<T>(d, 1, 1, 0, identity, biasMode: BiasMode.Never);           // lateral (res2)
        yield return new GroupNormalizationLayer<T>(shape.Groups, d);
        yield return new ConvolutionalLayer<T>(d, 3, 1, 1, identity, biasMode: BiasMode.Never);           // output (res2)
        yield return new GroupNormalizationLayer<T>(shape.Groups, d);
        yield return new ActivationLayer<T>(relu);
    }

    /// <summary>The pixel decoder's parameter count for backbone stage widths <paramref name="stageChannels"/>.</summary>
    internal static long ParameterCount(DeformablePixelDecoderShape shape, int[] stageChannels)
    {
        long d = shape.ConvDim;
        long count = 0;
        for (int i = 1; i < 4; i++) count += stageChannels[i] * d + d + 2 * d;
        for (int i = 0; i < shape.ExtraLevels; i++) count += (i == 0 ? stageChannels[3] : d) * d * 9 + d + 2 * d;
        count += shape.Levels * d;
        long offsets = (long)shape.Heads * shape.Levels * shape.Points * 2, weights = (long)shape.Heads * shape.Levels * shape.Points;
        long layer = d * offsets + offsets + d * weights + weights + 2 * (d * d + d) + 2 * d
                     + d * shape.FeedForwardDim + shape.FeedForwardDim + shape.FeedForwardDim * d + d + 2 * d;
        count += shape.EncoderLayers * layer;
        count += d * shape.MaskDim + shape.MaskDim;
        count += stageChannels[0] * d + 2 * d + 9 * d * d + 2 * d;
        return count;
    }

    /// <summary>
    /// Runs the pixel decoder at <c>layers[start..]</c> on the backbone <paramref name="stages"/> (finest first:
    /// <c>res2..res5</c>).
    /// </summary>
    internal static PixelDecoderOutput<T> Run<T>(IReadOnlyList<ILayer<T>> layers, int start, DeformablePixelDecoderShape shape,
        IReadOnlyList<Tensor<T>> stages)
    {
        if (stages is null || stages.Count != 4) throw new ArgumentException("The pixel decoder reads four backbone stages.", nameof(stages));
        var engine = AiDotNetEngine.Current;
        int d = shape.ConvDim, levelsCount = shape.Levels;
        int b = stages[0].Shape[0];

        // Levels coarsest first: the extra levels (coarsest first), then res5, res4, res3.
        var projected = new Tensor<T>[DeformablePixelDecoderShape.TransformerStages];
        for (int i = 0; i < projected.Length; i++)
        {
            var stage = stages[3 - i];
            projected[i] = layers[start + 2 * i + 1].Forward(layers[start + 2 * i].Forward(stage));
        }

        var extras = new Tensor<T>[shape.ExtraLevels];
        int extraStart = start + 2 * DeformablePixelDecoderShape.TransformerStages;
        for (int i = 0; i < shape.ExtraLevels; i++)
        {
            var source = i == 0 ? stages[3] : extras[i - 1];
            extras[i] = layers[extraStart + 2 * i + 1].Forward(layers[extraStart + 2 * i].Forward(source));
        }

        var levels = Enumerable.Reverse(extras).Concat(projected).ToList();
        int s = extraStart + 2 * shape.ExtraLevels;
        var levelEmbed = layers[s++].Forward(OneHotRows<T>(levelsCount));                                  // [L, D]

        var shapes = new int[levelsCount][];
        var starts = new int[levelsCount];
        var sources = new List<Tensor<T>>(levelsCount);
        var positions = new List<Tensor<T>>(levelsCount);
        int tokens = 0;
        for (int l = 0; l < levelsCount; l++)
        {
            int h = levels[l].Shape[2], w = levels[l].Shape[3];
            shapes[l] = new[] { h, w };
            starts[l] = tokens;
            tokens += h * w;
            sources.Add(engine.TensorPermute(engine.Reshape(levels[l], new[] { b, d, h * w }), new[] { 0, 2, 1 }));
            var position = engine.TensorAdd(
                Mask2FormerTransformerDecoder.SinePositionEmbedding<T>(d, h, w),
                engine.TensorBroadcastTo(engine.TensorSlice(levelEmbed, new[] { l, 0 }, new[] { 1, d }), new[] { h * w, d }));
            positions.Add(position);
        }

        var x = engine.TensorConcatenate(sources.ToArray(), 1);                                           // [B, S, D]
        var pos = engine.TensorBroadcastTo(
            engine.Reshape(engine.TensorConcatenate(positions.ToArray(), 0), new[] { 1, tokens, d }), new[] { b, tokens, d });
        var reference = DeformableAttentionOps.EncoderReferencePoints<T>(shapes, b);

        for (int e = 0; e < shape.EncoderLayers; e++, s += EncoderLayerSize)
        {
            var attended = DeformableAttentionOps.Attend(layers, s, engine.TensorAdd(x, pos), reference, x, shapes, starts,
                shape.Heads, shape.Points);
            x = KMaXTransformerDecoder.Rows(layers[s + 4], engine.TensorAdd(x, attended));
            var ffn = KMaXTransformerDecoder.Rows(layers[s + 6], KMaXTransformerDecoder.Rows(layers[s + 5], x));
            x = KMaXTransformerDecoder.Rows(layers[s + 7], engine.TensorAdd(x, ffn));
        }

        var outputs = new List<Tensor<T>>(levelsCount);
        for (int l = 0; l < levelsCount; l++)
        {
            int h = shapes[l][0], w = shapes[l][1];
            var slice = engine.TensorSlice(x, new[] { 0, starts[l], 0 }, new[] { b, h * w, d });
            outputs.Add(engine.Reshape(engine.TensorPermute(slice, new[] { 0, 2, 1 }), new[] { b, d, h, w }));
        }

        var maskLayer = layers[s];
        var lateral = layers[s + 2].Forward(layers[s + 1].Forward(stages[0]));
        var finest = outputs[levelsCount - 1];
        var upsampled = engine.Interpolate(finest, new[] { lateral.Shape[2], lateral.Shape[3] }, InterpolateMode.Bilinear, false);
        var fpn = layers[s + 5].Forward(layers[s + 4].Forward(layers[s + 3].Forward(engine.TensorAdd(lateral, upsampled))));
        return new PixelDecoderOutput<T>(maskLayer.Forward(fpn), outputs);
    }

    /// <summary>The identity <c>[n, n]</c>: an embedding table read through a bias-free dense layer.</summary>
    internal static Tensor<T> OneHotRows<T>(int n)
    {
        var engine = AiDotNetEngine.Current;
        return engine.TensorOneHot<T>(engine.TensorArange<int>(0, n, 1), n);
    }
}

/// <summary>Multi-scale deformable attention (Zhu et al. 2021) on standard dense layers held in a layer list.</summary>
internal static class DeformableAttentionOps
{
    /// <summary>
    /// Runs <c>MSDeformAttn</c> whose sampling-offset, attention-weight, value and output projections are
    /// <c>layers[start..start + 4)</c>.
    /// </summary>
    /// <param name="query">Queries <c>[B, Q, D]</c> (with their positions added).</param>
    /// <param name="reference">Reference points <c>[B, Q, L, 2 or 4]</c> in [0, 1].</param>
    /// <param name="value">Flattened levels <c>[B, S, D]</c>.</param>
    internal static Tensor<T> Attend<T>(IReadOnlyList<ILayer<T>> layers, int start, Tensor<T> query, Tensor<T> reference,
        Tensor<T> value, int[][] shapes, int[] starts, int heads, int points)
    {
        var engine = AiDotNetEngine.Current;
        int b = query.Shape[0], q = query.Shape[1], d = query.Shape[2], s = value.Shape[1], levels = shapes.Length;
        var offsets = engine.Reshape(KMaXTransformerDecoder.Rows(layers[start], query), new[] { b, q, heads, levels, points, 2 });
        var logits = engine.Reshape(KMaXTransformerDecoder.Rows(layers[start + 1], query), new[] { b, q, heads, levels * points });
        var weights = engine.Reshape(engine.TensorSoftmax(logits, 3), new[] { b, q, heads, levels, points });
        var projected = engine.Reshape(KMaXTransformerDecoder.Rows(layers[start + 2], value), new[] { b, s, heads, d / heads });
        var sampled = MultiScaleDeformableAttention<T>.Sample(projected, offsets, weights, reference, shapes, starts, points);
        return KMaXTransformerDecoder.Rows(layers[start + 3], sampled);
    }

    /// <summary>The deformable encoder's reference points <c>[B, S, L, 2]</c>: each token's normalized (x, y) centre.</summary>
    internal static Tensor<T> EncoderReferencePoints<T>(int[][] shapes, int batch)
    {
        int levels = shapes.Length, tokens = shapes.Sum(shape => shape[0] * shape[1]);
        var table = new double[tokens * levels * 2];
        int t = 0;
        foreach (var shape in shapes)
        {
            for (int y = 0; y < shape[0]; y++)
            {
                for (int x = 0; x < shape[1]; x++, t++)
                {
                    for (int l = 0; l < levels; l++)
                    {
                        table[(t * levels + l) * 2] = (x + 0.5) / shape[1];
                        table[(t * levels + l) * 2 + 1] = (y + 0.5) / shape[0];
                    }
                }
            }
        }

        var reference = new Tensor<double>(new[] { 1, tokens, levels, 2 }, new Vector<double>(table)).Cast<T>();
        return AiDotNetEngine.Current.TensorBroadcastTo(reference, new[] { batch, tokens, levels, 2 });
    }
}

/// <summary>One prediction of a query decoder: class logits <c>[B, N, C]</c> and mask logits <c>[B, N, h * w]</c>.</summary>
internal sealed class MaskQueryPrediction<T>
{
    internal MaskQueryPrediction(Tensor<T> classLogits, Tensor<T> maskLogits, int height, int width)
    {
        ClassLogits = classLogits;
        MaskLogits = maskLogits;
        Height = height;
        Width = width;
    }

    internal Tensor<T> ClassLogits { get; }
    internal Tensor<T> MaskLogits { get; }
    internal int Height { get; }
    internal int Width { get; }
}

/// <summary>Widths of a query-based mask decoder.</summary>
internal sealed class MaskQueryDecoderShape
{
    /// <param name="hiddenDim">Query width (<c>HIDDEN_DIM</c>, 256).</param>
    /// <param name="feedForwardDim">FFN hidden width (<c>DIM_FEEDFORWARD</c>, 2048).</param>
    /// <param name="heads">Attention heads (8).</param>
    /// <param name="layers">Decoder layers (9).</param>
    /// <param name="classOutputs">Class-head outputs: the classes plus void for Mask2Former, the classes for Mask DINO.</param>
    /// <param name="maskDim">Width of the mask embedding (<c>MASK_DIM</c>, the pixel decoder's mask features).</param>
    /// <param name="learnableQueries">Learnable queries (content and position, or content and reference box).</param>
    /// <param name="selectedQueries">Queries selected from the encoder's top proposals (Mask DINO's two-stage).</param>
    /// <param name="points">Deformable cross-attention sampling points (deformable decoder only).</param>
    /// <param name="perLayerBoxHeads">Whether every decoder layer (and the encoder) has its own box head
    /// (Deformable DETR's box refinement) rather than one shared head (Mask DINO).</param>
    internal MaskQueryDecoderShape(int hiddenDim, int feedForwardDim, int heads, int layers, int classOutputs, int maskDim,
        int learnableQueries, int selectedQueries = 0, int points = 4, bool perLayerBoxHeads = false)
    {
        if (hiddenDim < 1 || feedForwardDim < 1 || layers < 1 || classOutputs < 1 || maskDim < 1 || points < 1)
            throw new ArgumentException("The decoder widths and counts must be positive.");
        if (heads < 1 || hiddenDim % heads != 0) throw new ArgumentException("The heads must divide the query width.", nameof(heads));
        if (learnableQueries < 0 || selectedQueries < 0 || learnableQueries + selectedQueries < 1)
            throw new ArgumentException("The decoder needs at least one query.", nameof(learnableQueries));
        HiddenDim = hiddenDim;
        FeedForwardDim = feedForwardDim;
        Heads = heads;
        Layers = layers;
        ClassOutputs = classOutputs;
        MaskDim = maskDim;
        LearnableQueries = learnableQueries;
        SelectedQueries = selectedQueries;
        Points = points;
        PerLayerBoxHeads = perLayerBoxHeads;
    }

    internal int HiddenDim { get; }
    internal int FeedForwardDim { get; }
    internal int Heads { get; }
    internal int Layers { get; }
    internal int ClassOutputs { get; }
    internal int MaskDim { get; }
    internal int LearnableQueries { get; }
    internal int SelectedQueries { get; }
    internal int Points { get; }
    internal bool PerLayerBoxHeads { get; }
    internal int Queries => LearnableQueries + SelectedQueries;
}

/// <summary>
/// Mask2Former's multi-scale masked-attention transformer decoder (Cheng et al. 2022, Sec. 3.2; the reference is
/// <c>MultiScaleMaskedTransformerDecoder</c>) with its <c>K + 1</c> linear class head, built from standard layers.
/// </summary>
/// <remarks>
/// Learnable query features and positions are refined by <c>L</c> post-norm layers, each masked cross-attention to
/// one pixel-decoder level (round robin, coarsest first; the level's sine encoding is added to the keys and its
/// learned level embedding to keys and values), self-attention, then an FFN. The heads (on <c>LN(X)</c>: a linear
/// class head and a 3-layer mask MLP dotted with the mask features) run before the first layer and after every layer;
/// each prediction's mask, bilinearly resized to the next level and thresholded at 0.5, is the next attention mask.
/// <see cref="Mask2FormerTransformerDecoder"/> (ODISE's single-level, text-space variant) shares its attention ops.
/// </remarks>
internal static class MaskedAttentionDecoder
{
    /// <summary>Layers before the decoder layers: query features, query positions, level embedding, decoder norm,
    /// class head, the 3-layer mask MLP.</summary>
    internal const int HeadLayerCount = 8;

    /// <summary>All layers of the decoder.</summary>
    internal static int LayerCount(MaskQueryDecoderShape shape) => HeadLayerCount + shape.Layers * Mask2FormerTransformerDecoder.BlockLayerCount;

    /// <summary>Creates the decoder's layers, in the order <see cref="Run{T}"/> reads them.</summary>
    internal static IEnumerable<ILayer<T>> CreateLayers<T>(MaskQueryDecoderShape shape)
    {
        IActivationFunction<T> relu = new ReLUActivation<T>();
        int d = shape.HiddenDim;
        yield return new DenseLayer<T>(d, biasMode: BiasMode.Never);                                      // query_feat
        yield return new DenseLayer<T>(d, biasMode: BiasMode.Never);                                      // query_embed
        yield return new DenseLayer<T>(d, biasMode: BiasMode.Never);                                      // level_embed
        yield return new LayerNormalizationLayer<T>(d);                                                   // decoder_norm
        yield return new DenseLayer<T>(shape.ClassOutputs);                                               // class_embed
        yield return new DenseLayer<T>(d, relu);                                                          // mask_embed MLP
        yield return new DenseLayer<T>(d, relu);
        yield return new DenseLayer<T>(shape.MaskDim);
        for (int l = 0; l < shape.Layers; l++)
        {
            for (int p = 0; p < 4; p++) yield return new DenseLayer<T>(d);                                // cross-attention Q, K, V, O
            yield return new LayerNormalizationLayer<T>(d);
            for (int p = 0; p < 4; p++) yield return new DenseLayer<T>(d);                                // self-attention Q, K, V, O
            yield return new LayerNormalizationLayer<T>(d);
            yield return new DenseLayer<T>(shape.FeedForwardDim, relu);                                   // FFN
            yield return new DenseLayer<T>(d);
            yield return new LayerNormalizationLayer<T>(d);
        }
    }

    /// <summary>The decoder's parameter count over <paramref name="levels"/> pixel-decoder levels.</summary>
    internal static long ParameterCount(MaskQueryDecoderShape shape, int levels)
    {
        long d = shape.HiddenDim;
        long count = 2L * shape.Queries * d + levels * d + 2 * d + d * shape.ClassOutputs + shape.ClassOutputs
                     + 2 * (d * d + d) + d * shape.MaskDim + shape.MaskDim;
        long layer = 8 * (d * d + d) + 3 * 2 * d + d * shape.FeedForwardDim + shape.FeedForwardDim + shape.FeedForwardDim * d + d;
        return count + shape.Layers * layer;
    }

    /// <summary>
    /// Runs the decoder on the pixel decoder's <paramref name="levels"/> (coarsest first) and mask features.
    /// </summary>
    /// <returns>The prediction of the initial queries, then one per layer (the last is the output).</returns>
    internal static IReadOnlyList<MaskQueryPrediction<T>> Run<T>(IReadOnlyList<ILayer<T>> layers, int start,
        MaskQueryDecoderShape shape, IReadOnlyList<Tensor<T>> levels, Tensor<T> maskFeatures)
    {
        var engine = AiDotNetEngine.Current;
        int b = maskFeatures.Shape[0], d = shape.HiddenDim, n = shape.Queries, levelCount = levels.Count;
        int maskH = maskFeatures.Shape[2], maskW = maskFeatures.Shape[3];
        var pixel = engine.Reshape(maskFeatures, new[] { b, maskFeatures.Shape[1], maskH * maskW });

        var identity = DeformablePixelDecoder.OneHotRows<T>(n);
        var queryShape = new[] { b, n, d };
        var query = engine.TensorBroadcastTo(engine.Reshape(layers[start].Forward(identity), new[] { 1, n, d }), queryShape);
        var queryPosition = engine.TensorBroadcastTo(engine.Reshape(layers[start + 1].Forward(identity), new[] { 1, n, d }), queryShape);
        var levelEmbed = layers[start + 2].Forward(DeformablePixelDecoder.OneHotRows<T>(levelCount));

        var memory = new Tensor<T>[levelCount];
        var memoryKey = new Tensor<T>[levelCount];
        var sizes = new (int H, int W)[levelCount];
        for (int l = 0; l < levelCount; l++)
        {
            int h = levels[l].Shape[2], w = levels[l].Shape[3];
            sizes[l] = (h, w);
            var flat = engine.TensorPermute(engine.Reshape(levels[l], new[] { b, d, h * w }), new[] { 0, 2, 1 });
            memory[l] = engine.TensorAdd(flat, engine.TensorBroadcastTo(
                engine.Reshape(engine.TensorSlice(levelEmbed, new[] { l, 0 }, new[] { 1, d }), new[] { 1, 1, d }), new[] { b, h * w, d }));
            memoryKey[l] = engine.TensorAdd(memory[l], engine.TensorBroadcastTo(
                engine.Reshape(Mask2FormerTransformerDecoder.SinePositionEmbedding<T>(d, h, w), new[] { 1, h * w, d }), new[] { b, h * w, d }));
        }

        var predictions = new List<MaskQueryPrediction<T>>(shape.Layers + 1);
        var prediction = Heads(layers, start, query, pixel, maskH, maskW);
        predictions.Add(prediction);
        for (int i = 0; i < shape.Layers; i++)
        {
            int s = start + HeadLayerCount + i * Mask2FormerTransformerDecoder.BlockLayerCount;
            int level = i % levelCount;
            var blocked = Mask2FormerTransformerDecoder.AttentionMask(
                ResizeMasks(prediction.MaskLogits, maskH, maskW, sizes[level].H, sizes[level].W));

            var positioned = engine.TensorAdd(query, queryPosition);
            var cross = Mask2FormerTransformerDecoder.Attend(KMaXTransformerDecoder.Rows(layers[s], positioned),
                KMaXTransformerDecoder.Rows(layers[s + 1], memoryKey[level]), KMaXTransformerDecoder.Rows(layers[s + 2], memory[level]),
                shape.Heads, blocked);
            query = KMaXTransformerDecoder.Rows(layers[s + 4], engine.TensorAdd(query, KMaXTransformerDecoder.Rows(layers[s + 3], cross)));

            positioned = engine.TensorAdd(query, queryPosition);
            var self = Mask2FormerTransformerDecoder.Attend(KMaXTransformerDecoder.Rows(layers[s + 5], positioned),
                KMaXTransformerDecoder.Rows(layers[s + 6], positioned), KMaXTransformerDecoder.Rows(layers[s + 7], query), shape.Heads, null);
            query = KMaXTransformerDecoder.Rows(layers[s + 9], engine.TensorAdd(query, KMaXTransformerDecoder.Rows(layers[s + 8], self)));

            var ffn = KMaXTransformerDecoder.Rows(layers[s + 11], KMaXTransformerDecoder.Rows(layers[s + 10], query));
            query = KMaXTransformerDecoder.Rows(layers[s + 12], engine.TensorAdd(query, ffn));

            prediction = Heads(layers, start, query, pixel, maskH, maskW);
            predictions.Add(prediction);
        }

        return predictions;
    }

    private static MaskQueryPrediction<T> Heads<T>(IReadOnlyList<ILayer<T>> layers, int start, Tensor<T> query, Tensor<T> pixel,
        int height, int width)
    {
        var normalized = KMaXTransformerDecoder.Rows(layers[start + 3], query);
        return MaskQueryHeads.Predict(layers[start + 4], layers[start + 5], layers[start + 6], layers[start + 7], normalized, pixel, height, width);
    }

    /// <summary>Bilinearly resizes mask logits <c>[B, N, h * w]</c> to <c>[B, N, H * W]</c>.</summary>
    internal static Tensor<T> ResizeMasks<T>(Tensor<T> masks, int h, int w, int height, int width)
    {
        if (h == height && w == width) return masks;
        var engine = AiDotNetEngine.Current;
        int b = masks.Shape[0], n = masks.Shape[1];
        var resized = engine.Interpolate(engine.Reshape(masks, new[] { b, n, h, w }), new[] { height, width }, InterpolateMode.Bilinear, false);
        return engine.Reshape(resized, new[] { b, n, height * width });
    }
}

/// <summary>The class head and the mask MLP shared by the query decoders.</summary>
internal static class MaskQueryHeads
{
    /// <summary>Class logits <c>C(X)</c> and mask logits <c>MLP(X) . F</c> of normalized queries <c>X</c>.</summary>
    internal static MaskQueryPrediction<T> Predict<T>(ILayer<T> classHead, ILayer<T> mask1, ILayer<T> mask2, ILayer<T> mask3,
        Tensor<T> normalized, Tensor<T> pixel, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        var classLogits = KMaXTransformerDecoder.Rows(classHead, normalized);
        var maskEmbed = KMaXTransformerDecoder.Rows(mask3, KMaXTransformerDecoder.Rows(mask2, KMaXTransformerDecoder.Rows(mask1, normalized)));
        return new MaskQueryPrediction<T>(classLogits, engine.TensorMatMul(maskEmbed, pixel), height, width);
    }
}

/// <summary>
/// Mask DINO's decoder (Li et al. 2023, Sec. 3; the reference is <c>MaskDINODecoder</c> over DINO's deformable
/// <c>TransformerDecoder</c>), built from standard layers; with learnable queries added it is MQ-Former's mixed-query
/// decoder, and with per-layer box heads the Deformable-DETR-style decoder UNINEXT builds on.
/// </summary>
/// <remarks>
/// <para>
/// Query selection (two-stage): the flattened encoder levels (finest first) get a proposal per token (its centre and
/// a <c>0.05 * 2^level</c> box; tokens whose proposal leaves (0.01, 0.99) are zeroed), are projected
/// (<c>LN(W X)</c>) and scored by the class head; the top-<c>K</c> tokens by their best class logit give the content
/// queries (detached) and their refined proposal boxes (box head + proposal, detached) the reference boxes. Learnable
/// queries (content and an unsigmoided reference box), when present, are appended.
/// </para>
/// <para>
/// Each of the <c>L</c> layers (post-norm) runs self-attention <c>X = LN(X + SA(X + P, X + P, X))</c>, deformable
/// cross-attention to every level around the reference box <c>X = LN(X + MSDeformAttn(X + P, box, memory))</c> and an
/// FFN, where <c>P = MLP(sine(box))</c>; the box head then refines the reference box,
/// <c>box = sigmoid(B(X) + logit(box))</c> (detached for the next layer). Heads on <c>LN(X)</c> (a linear class head
/// and a 3-layer mask MLP dotted with the mask features) run on the selected queries and after every layer.
/// </para>
/// </remarks>
internal static class DeformableMaskDecoder
{
    /// <summary>Layers of one decoder layer: self-attention Q, K, V, O + LN, deformable cross-attention (4) + LN, FFN + LN.</summary>
    internal const int BlockLayerCount = 13;

    private const int FixedHeadLayers = 9;

    private static int BoxHeads(MaskQueryDecoderShape shape) => shape.PerLayerBoxHeads ? shape.Layers + 1 : 1;

    private static int HeadLayerCount(MaskQueryDecoderShape shape)
        => FixedHeadLayers + 3 * BoxHeads(shape) + (shape.LearnableQueries > 0 ? 2 : 0);

    /// <summary>All layers of the decoder.</summary>
    internal static int LayerCount(MaskQueryDecoderShape shape) => HeadLayerCount(shape) + shape.Layers * BlockLayerCount;

    /// <summary>Creates the decoder's layers, in the order <see cref="Run{T}"/> reads them.</summary>
    internal static IEnumerable<ILayer<T>> CreateLayers<T>(MaskQueryDecoderShape shape, int levels)
    {
        IActivationFunction<T> relu = new ReLUActivation<T>();
        int d = shape.HiddenDim;
        yield return new DenseLayer<T>(d);                                                                // enc_output
        yield return new LayerNormalizationLayer<T>(d);                                                   // enc_output_norm
        yield return new DenseLayer<T>(shape.ClassOutputs);                                               // class_embed
        yield return new DenseLayer<T>(d, relu);                                                          // mask_embed MLP
        yield return new DenseLayer<T>(d, relu);
        yield return new DenseLayer<T>(shape.MaskDim);
        yield return new LayerNormalizationLayer<T>(d);                                                   // decoder_norm
        yield return new DenseLayer<T>(d, relu);                                                          // ref_point_head MLP
        yield return new DenseLayer<T>(d);
        for (int i = 0; i < BoxHeads(shape); i++)
        {
            yield return new DenseLayer<T>(d, relu);                                                      // bbox_embed MLP
            yield return new DenseLayer<T>(d, relu);
            yield return new DenseLayer<T>(4);
        }

        if (shape.LearnableQueries > 0)
        {
            yield return new DenseLayer<T>(d, biasMode: BiasMode.Never);                                  // query_feat
            yield return new DenseLayer<T>(4, biasMode: BiasMode.Never);                                  // query_embed (boxes)
        }

        for (int l = 0; l < shape.Layers; l++)
        {
            for (int p = 0; p < 4; p++) yield return new DenseLayer<T>(d);                                // self-attention Q, K, V, O
            yield return new LayerNormalizationLayer<T>(d);
            yield return new DenseLayer<T>(shape.Heads * levels * shape.Points * 2);                      // sampling_offsets
            yield return new DenseLayer<T>(shape.Heads * levels * shape.Points);                          // attention_weights
            yield return new DenseLayer<T>(d);                                                            // value_proj
            yield return new DenseLayer<T>(d);                                                            // output_proj
            yield return new LayerNormalizationLayer<T>(d);
            yield return new DenseLayer<T>(shape.FeedForwardDim, relu);                                   // FFN
            yield return new DenseLayer<T>(d);
            yield return new LayerNormalizationLayer<T>(d);
        }
    }

    /// <summary>The decoder's parameter count over <paramref name="levels"/> encoder levels.</summary>
    internal static long ParameterCount(MaskQueryDecoderShape shape, int levels)
    {
        long d = shape.HiddenDim;
        long count = d * d + d + 2 * d + d * shape.ClassOutputs + shape.ClassOutputs + 2 * (d * d + d) + d * shape.MaskDim + shape.MaskDim
                     + 2 * d + (2 * d * d + d) + (d * d + d);
        count += BoxHeads(shape) * (2 * (d * d + d) + 4 * d + 4);
        if (shape.LearnableQueries > 0) count += shape.LearnableQueries * (d + 4L);
        long offsets = (long)shape.Heads * levels * shape.Points * 2, weights = (long)shape.Heads * levels * shape.Points;
        long layer = 4 * (d * d + d) + 2 * d + d * offsets + offsets + d * weights + weights + 2 * (d * d + d) + 2 * d
                     + d * shape.FeedForwardDim + shape.FeedForwardDim + shape.FeedForwardDim * d + d + 2 * d;
        return count + shape.Layers * layer;
    }

    /// <summary>
    /// Runs the decoder on the pixel decoder's <paramref name="levels"/> (coarsest first) and mask features.
    /// </summary>
    /// <returns>The prediction of the selected (and learnable) queries, then one per layer (the last is the output).</returns>
    internal static IReadOnlyList<MaskQueryPrediction<T>> Run<T>(IReadOnlyList<ILayer<T>> layers, int start,
        MaskQueryDecoderShape shape, IReadOnlyList<Tensor<T>> levels, Tensor<T> maskFeatures)
    {
        var engine = AiDotNetEngine.Current;
        int b = maskFeatures.Shape[0], d = shape.HiddenDim, levelCount = levels.Count;
        int maskH = maskFeatures.Shape[2], maskW = maskFeatures.Shape[3];
        var pixel = engine.Reshape(maskFeatures, new[] { b, maskFeatures.Shape[1], maskH * maskW });

        // The decoder flattens the levels finest first (MaskDINODecoder reads x[num_levels - 1 - i]).
        var shapes = new int[levelCount][];
        var starts = new int[levelCount];
        var flat = new Tensor<T>[levelCount];
        int tokens = 0;
        for (int i = 0; i < levelCount; i++)
        {
            var level = levels[levelCount - 1 - i];
            int h = level.Shape[2], w = level.Shape[3];
            shapes[i] = new[] { h, w };
            starts[i] = tokens;
            tokens += h * w;
            flat[i] = engine.TensorPermute(engine.Reshape(level, new[] { b, d, h * w }), new[] { 0, 2, 1 });
        }

        var memory = engine.TensorConcatenate(flat, 1);                                                   // [B, S, D]
        var (proposals, valid) = Proposals<T>(shapes, b);
        int boxStart = start + FixedHeadLayers;
        int boxHeads = BoxHeads(shape);
        int encoderBox = shape.PerLayerBoxHeads ? boxHeads - 1 : 0;

        var predictions = new List<MaskQueryPrediction<T>>(shape.Layers + 1);
        var contents = new List<Tensor<T>>(2);
        var boxes = new List<Tensor<T>>(2);
        if (shape.SelectedQueries > 0)
        {
            int k = Math.Min(shape.SelectedQueries, tokens);
            var outputMemory = KMaXTransformerDecoder.Rows(layers[start + 1],
                KMaXTransformerDecoder.Rows(layers[start], engine.TensorMultiply(memory, valid)));
            var classUnselected = KMaXTransformerDecoder.Rows(layers[start + 2], outputMemory);           // [B, S, C]
            var coordUnselected = engine.TensorAdd(Box(layers, boxStart + 3 * encoderBox, outputMemory), proposals);
            var scores = engine.StopGradient(engine.ReduceMax(classUnselected, new[] { 2 }, false));      // [B, S]
            engine.TensorTopK(scores, k, 1, out var indices);
            var selectedContent = new Tensor<T>[b];
            var selectedBoxes = new Tensor<T>[b];
            for (int i = 0; i < b; i++)
            {
                var rows = engine.Reshape(engine.TensorSlice(indices, new[] { i, 0 }, new[] { 1, k }), new[] { k });
                var memoryRow = engine.Reshape(engine.TensorSlice(outputMemory, new[] { i, 0, 0 }, new[] { 1, tokens, d }), new[] { tokens, d });
                var coordRow = engine.Reshape(engine.TensorSlice(coordUnselected, new[] { i, 0, 0 }, new[] { 1, tokens, 4 }), new[] { tokens, 4 });
                selectedContent[i] = engine.Reshape(engine.TensorIndexSelect(memoryRow, rows, 0), new[] { 1, k, d });
                selectedBoxes[i] = engine.Reshape(engine.TensorIndexSelect(engine.StopGradient(coordRow), rows, 0), new[] { 1, k, 4 });
            }

            var content = engine.TensorConcatenate(selectedContent, 0);
            contents.Add(engine.StopGradient(content));
            boxes.Add(engine.TensorConcatenate(selectedBoxes, 0));
        }

        if (shape.LearnableQueries > 0)
        {
            int learnStart = boxStart + 3 * boxHeads;
            var identity = DeformablePixelDecoder.OneHotRows<T>(shape.LearnableQueries);
            var content = engine.TensorBroadcastTo(
                engine.Reshape(layers[learnStart].Forward(identity), new[] { 1, shape.LearnableQueries, d }), new[] { b, shape.LearnableQueries, d });
            var box = engine.TensorBroadcastTo(
                engine.Reshape(layers[learnStart + 1].Forward(identity), new[] { 1, shape.LearnableQueries, 4 }), new[] { b, shape.LearnableQueries, 4 });
            contents.Add(content);
            boxes.Add(box);
        }

        var target = contents.Count == 1 ? contents[0] : engine.TensorConcatenate(contents.ToArray(), 1);
        var reference = engine.TensorSigmoid(boxes.Count == 1 ? boxes[0] : engine.TensorConcatenate(boxes.ToArray(), 1));
        int n = target.Shape[1];
        predictions.Add(Heads(layers, start, target, pixel, maskH, maskW));  // initial_pred on the detached queries

        int blockStart = start + HeadLayerCount(shape);
        for (int l = 0; l < shape.Layers; l++)
        {
            int s = blockStart + l * BlockLayerCount;
            var queryPosition = KMaXTransformerDecoder.Rows(layers[start + 8],
                KMaXTransformerDecoder.Rows(layers[start + 7], BoxSineEmbedding(reference, d / 2)));

            var positioned = engine.TensorAdd(target, queryPosition);
            var self = Mask2FormerTransformerDecoder.Attend(KMaXTransformerDecoder.Rows(layers[s], positioned),
                KMaXTransformerDecoder.Rows(layers[s + 1], positioned), KMaXTransformerDecoder.Rows(layers[s + 2], target), shape.Heads, null);
            target = KMaXTransformerDecoder.Rows(layers[s + 4], engine.TensorAdd(target, KMaXTransformerDecoder.Rows(layers[s + 3], self)));

            var levelReference = engine.TensorBroadcastTo(engine.Reshape(reference, new[] { b, n, 1, 4 }), new[] { b, n, levelCount, 4 });
            var cross = DeformableAttentionOps.Attend(layers, s + 5, engine.TensorAdd(target, queryPosition), levelReference, memory,
                shapes, starts, shape.Heads, shape.Points);
            target = KMaXTransformerDecoder.Rows(layers[s + 9], engine.TensorAdd(target, cross));

            var ffn = KMaXTransformerDecoder.Rows(layers[s + 11], KMaXTransformerDecoder.Rows(layers[s + 10], target));
            target = KMaXTransformerDecoder.Rows(layers[s + 12], engine.TensorAdd(target, ffn));

            int layerBox = shape.PerLayerBoxHeads ? l : 0;
            var refined = engine.TensorSigmoid(engine.TensorAdd(Box(layers, boxStart + 3 * layerBox, target), DetrHeads<T>.InverseSigmoid(reference)));
            reference = engine.StopGradient(refined);
            predictions.Add(Heads(layers, start, target, pixel, maskH, maskW));
        }

        return predictions;
    }

    private static Tensor<T> Box<T>(IReadOnlyList<ILayer<T>> layers, int start, Tensor<T> x)
        => KMaXTransformerDecoder.Rows(layers[start + 2], KMaXTransformerDecoder.Rows(layers[start + 1], KMaXTransformerDecoder.Rows(layers[start], x)));

    private static MaskQueryPrediction<T> Heads<T>(IReadOnlyList<ILayer<T>> layers, int start, Tensor<T> query, Tensor<T> pixel,
        int height, int width)
    {
        var normalized = KMaXTransformerDecoder.Rows(layers[start + 6], query);
        return MaskQueryHeads.Predict(layers[start + 2], layers[start + 3], layers[start + 4], layers[start + 5], normalized, pixel, height, width);
    }

    /// <summary>
    /// DINO's <c>gen_sineembed_for_position</c> of boxes <c>[B, N, 4]</c> (cx, cy, w, h in [0, 1]): each coordinate
    /// scaled by 2 pi is divided by <c>10000^(2 floor(i / 2) / F)</c> for <c>i &lt; F</c>, giving sin on even and cos on
    /// odd channels; the result <c>[B, N, 4F]</c> concatenates y, x, w, h.
    /// </summary>
    internal static Tensor<T> BoxSineEmbedding<T>(Tensor<T> boxes, int features)
    {
        var engine = AiDotNetEngine.Current;
        int b = boxes.Shape[0], n = boxes.Shape[1];
        var inverse = new double[features];
        var even = new double[features];
        var odd = new double[features];
        for (int i = 0; i < features; i++)
        {
            inverse[i] = 2 * Math.PI / Math.Pow(10000, 2.0 * (i / 2) / features);
            even[i] = i % 2 == 0 ? 1 : 0;
            odd[i] = 1 - even[i];
        }

        var shape = new[] { b, n, features };
        var inverseT = engine.TensorBroadcastTo(new Tensor<double>(new[] { 1, 1, features }, new Vector<double>(inverse)).Cast<T>(), shape);
        var evenT = engine.TensorBroadcastTo(new Tensor<double>(new[] { 1, 1, features }, new Vector<double>(even)).Cast<T>(), shape);
        var oddT = engine.TensorBroadcastTo(new Tensor<double>(new[] { 1, 1, features }, new Vector<double>(odd)).Cast<T>(), shape);
        var parts = new Tensor<T>[4];
        int[] order = { 1, 0, 2, 3 };
        for (int p = 0; p < 4; p++)
        {
            var coordinate = engine.TensorBroadcastTo(engine.TensorSlice(boxes, new[] { 0, 0, order[p] }, new[] { b, n, 1 }), shape);
            var phase = engine.TensorMultiply(coordinate, inverseT);
            parts[p] = engine.TensorAdd(engine.TensorMultiply(engine.TensorSin(phase), evenT), engine.TensorMultiply(engine.TensorCos(phase), oddT));
        }

        return engine.TensorConcatenate(parts, 2);
    }

    /// <summary>
    /// <c>gen_encoder_output_proposals</c>: per token the unsigmoided box (centre, <c>0.05 * 2^level</c> size)
    /// <c>[B, S, 4]</c> and the validity mask <c>[B, S, D]</c>-broadcastable <c>[B, S, 1]</c> (1 where every box
    /// coordinate lies in (0.01, 0.99)); invalid proposals are pushed far out (the reference fills infinity).
    /// </summary>
    internal static (Tensor<T> Proposals, Tensor<T> Valid) Proposals<T>(int[][] shapes, int batch)
    {
        int tokens = shapes.Sum(s => s[0] * s[1]);
        var proposals = new double[tokens * 4];
        var valid = new double[tokens];
        int t = 0;
        for (int l = 0; l < shapes.Length; l++)
        {
            int h = shapes[l][0], w = shapes[l][1];
            double size = 0.05 * Math.Pow(2, l);
            for (int y = 0; y < h; y++)
            {
                for (int x = 0; x < w; x++, t++)
                {
                    double[] box = { (x + 0.5) / w, (y + 0.5) / h, size, size };
                    bool ok = box.All(v => v > 0.01 && v < 0.99);
                    valid[t] = ok ? 1 : 0;
                    for (int c = 0; c < 4; c++) proposals[t * 4 + c] = ok ? Math.Log(box[c] / (1 - box[c])) : 1e4;
                }
            }
        }

        var engine = AiDotNetEngine.Current;
        return (engine.TensorBroadcastTo(new Tensor<double>(new[] { 1, tokens, 4 }, new Vector<double>(proposals)).Cast<T>(), new[] { batch, tokens, 4 }),
            new Tensor<double>(new[] { 1, tokens, 1 }, new Vector<double>(valid)).Cast<T>());
    }
}

/// <summary>Which query decoder a <see cref="MaskQueryArchitecture{T}"/> uses.</summary>
internal enum MaskQueryDecoderKind
{
    /// <summary>Mask2Former's masked-attention decoder with a void class (softmax class scores).</summary>
    MaskedAttention,

    /// <summary>Mask DINO's deformable decoder with query selection (sigmoid class scores, no void).</summary>
    Deformable,
}

/// <summary>
/// The shared query-based mask transformer of Mask DINO, MQ-Former, UNINEXT and UniVS: a backbone, the deformable
/// pixel decoder and a query decoder, all held in one model layer list, plus MaskFormer's semantic inference.
/// </summary>
internal sealed class MaskQueryArchitecture<T>
{
    internal MaskQueryArchitecture(QueryBackboneShape backbone, DeformablePixelDecoderShape pixelDecoder,
        MaskQueryDecoderShape decoder, MaskQueryDecoderKind kind, int numClasses)
    {
        Backbone = backbone ?? throw new ArgumentNullException(nameof(backbone));
        PixelDecoder = pixelDecoder ?? throw new ArgumentNullException(nameof(pixelDecoder));
        Decoder = decoder ?? throw new ArgumentNullException(nameof(decoder));
        if (pixelDecoder.ConvDim != decoder.HiddenDim)
            throw new ArgumentException("The pixel decoder width must equal the query width (no decoder input projection).");
        if (pixelDecoder.MaskDim != decoder.MaskDim)
            throw new ArgumentException("The mask features and the mask embedding must have the same width.");
        int expected = kind == MaskQueryDecoderKind.MaskedAttention ? numClasses + 1 : numClasses;
        if (decoder.ClassOutputs != expected) throw new ArgumentException($"The class head must have {expected} outputs.");
        Kind = kind;
        NumClasses = numClasses;
    }

    internal QueryBackboneShape Backbone { get; }
    internal DeformablePixelDecoderShape PixelDecoder { get; }
    internal MaskQueryDecoderShape Decoder { get; }
    internal MaskQueryDecoderKind Kind { get; }
    internal int NumClasses { get; }

    /// <summary>The backbone's layers.</summary>
    internal IEnumerable<ILayer<T>> CreateBackboneLayers(int inputChannels) => QueryBackbone.CreateLayers<T>(Backbone, inputChannels);

    /// <summary>The pixel decoder's and the query decoder's layers, after the backbone.</summary>
    internal IEnumerable<ILayer<T>> CreateHeadLayers()
    {
        foreach (var layer in DeformablePixelDecoder.CreateLayers<T>(PixelDecoder)) yield return layer;
        var decoder = Kind == MaskQueryDecoderKind.MaskedAttention
            ? MaskedAttentionDecoder.CreateLayers<T>(Decoder)
            : DeformableMaskDecoder.CreateLayers<T>(Decoder, PixelDecoder.Levels);
        foreach (var layer in decoder) yield return layer;
    }

    /// <summary>All layers after the backbone.</summary>
    internal int HeadLayerCount => DeformablePixelDecoder.LayerCount(PixelDecoder)
        + (Kind == MaskQueryDecoderKind.MaskedAttention ? MaskedAttentionDecoder.LayerCount(Decoder) : DeformableMaskDecoder.LayerCount(Decoder));

    /// <summary>The whole model's parameter count with this architecture's backbone.</summary>
    internal long ParameterCount(int inputChannels)
    {
        long backbone = Backbone.Kind == QueryBackboneKind.ResNet
            ? QueryBackbone.ResNetParameterCount(inputChannels, Backbone.Channels, Backbone.Depths)
            : QueryBackbone.SwinParameterCount(inputChannels, Backbone.Channels, Backbone.Depths, Backbone.Heads, Backbone.WindowSize);
        return backbone + HeadParameterCount(Backbone.Channels);
    }

    /// <summary>The parameter count of the pixel decoder and the query decoder over backbone widths <paramref name="stageChannels"/>.</summary>
    internal long HeadParameterCount(int[] stageChannels)
        => DeformablePixelDecoder.ParameterCount(PixelDecoder, stageChannels)
           + (Kind == MaskQueryDecoderKind.MaskedAttention
               ? MaskedAttentionDecoder.ParameterCount(Decoder, PixelDecoder.Levels)
               : DeformableMaskDecoder.ParameterCount(Decoder, PixelDecoder.Levels));

    /// <summary>
    /// Runs the backbone <c>layers[0..backboneEnd)</c> (the architecture's own backbone when
    /// <paramref name="ownBackbone"/>, else a caller-supplied convolutional one), the pixel decoder and the decoder.
    /// </summary>
    internal (IReadOnlyList<MaskQueryPrediction<T>> Predictions, PixelDecoderOutput<T> Pixels) Decode(
        IReadOnlyList<ILayer<T>> layers, int backboneEnd, bool ownBackbone, Tensor<T> batched)
    {
        var stages = QueryBackbone.Run(layers, 0, backboneEnd, ownBackbone ? Backbone : null, batched);
        var pixels = DeformablePixelDecoder.Run(layers, backboneEnd, PixelDecoder, stages);
        int decoderStart = backboneEnd + DeformablePixelDecoder.LayerCount(PixelDecoder);
        var predictions = Kind == MaskQueryDecoderKind.MaskedAttention
            ? MaskedAttentionDecoder.Run(layers, decoderStart, Decoder, pixels.Levels, pixels.MaskFeatures)
            : DeformableMaskDecoder.Run(layers, decoderStart, Decoder, pixels.Levels, pixels.MaskFeatures);
        return (predictions, pixels);
    }

    /// <summary>
    /// MaskFormer's semantic inference at the input size, as log scores <c>[B, K, H, W]</c>: the masks are bilinearly
    /// upsampled, then <c>sum_q p_q(c) sigmoid(m_q)</c> with <c>p</c> the softmax without void (Mask2Former) or the
    /// sigmoid class scores (Mask DINO).
    /// </summary>
    internal Tensor<T> SemanticScores(MaskQueryPrediction<T> prediction, int height, int width)
    {
        var engine = AiDotNetEngine.Current;
        int b = prediction.ClassLogits.Shape[0], n = prediction.ClassLogits.Shape[1];
        var classProbabilities = Kind == MaskQueryDecoderKind.MaskedAttention
            ? engine.TensorSlice(engine.TensorSoftmax(prediction.ClassLogits, 2), new[] { 0, 0, 0 }, new[] { b, n, NumClasses })
            : engine.TensorSigmoid(prediction.ClassLogits);
        var masks = MaskedAttentionDecoder.ResizeMasks(prediction.MaskLogits, prediction.Height, prediction.Width, height, width);
        return MaskClassificationOps.SemanticLogScores(classProbabilities, engine.TensorSigmoid(masks), height, width);
    }
}
