using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.NeuralNetworks.Layers;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.LinearAlgebra;

namespace AiDotNet.Document.LayoutAware;

/// <summary>
/// LayoutLMv2/v3's spatial-aware self-attention bias (Xu et al. 2021, Sec. 2.1; Huang et al. 2022): learned 1-D
/// relative-position and 2-D relative-position (x and y) biases, per head, added to every layer's attention scores.
/// </summary>
/// <remarks>
/// As in transformers (<c>has_relative_attention_bias</c>, <c>has_spatial_attention_bias</c>): the 1-D offset
/// <c>p_j - p_i</c> falls into one of 32 buckets (max distance 128) and the 2-D offsets of the boxes' left edges
/// (<c>x0</c>) and bottom edges (<c>y1</c>) into one of 64 (max distance 256), by T5's bidirectional bucketing. Each
/// bucket table is <c>[buckets, heads]</c> (the transpose of transformers' bias-free <c>Linear(buckets, heads)</c>).
/// The bias is computed once per forward and shared by every layer.
/// </remarks>
internal static class LayoutSpatialAttentionBias
{
    public const int Buckets1D = 32;
    public const int MaxDistance1D = 128;
    public const int Buckets2D = 64;
    public const int MaxDistance2D = 256;

    /// <summary>The three bucket tables: 1-D, x and y.</summary>
    public static EmbeddingLayer<T>[] CreateTables<T>(int numHeads) => new[]
    {
        new EmbeddingLayer<T>(Buckets1D, numHeads),
        new EmbeddingLayer<T>(Buckets2D, numHeads),
        new EmbeddingLayer<T>(Buckets2D, numHeads),
    };

    /// <summary>transformers' <c>relative_position_bucket</c> with <c>bidirectional=True</c>.</summary>
    public static int Bucket(int relativePosition, int numBuckets, int maxDistance)
    {
        int half = numBuckets / 2;
        int ret = relativePosition > 0 ? half : 0;
        int n = Math.Abs(relativePosition);
        int maxExact = half / 2;
        if (n < maxExact) return ret + n;
        int large = maxExact + (int)(Math.Log((double)n / maxExact) / Math.Log((double)maxDistance / maxExact) * (half - maxExact));
        return ret + Math.Min(large, half - 1);
    }

    /// <summary>
    /// The bias <c>[batch, heads, seq, seq]</c>: <c>(T1[b(p_j - p_i)] + Tx[b(x_j - x_i)] + Ty[b(y_j - y_i)]) * scale</c>.
    /// <paramref name="positions"/>, <paramref name="x"/> and <paramref name="y"/> are row-major <c>[batch, seq]</c>;
    /// without boxes only the 1-D term applies.
    /// </summary>
    public static Tensor<T> Compute<T>(IEngine engine, EmbeddingLayer<T>[] tables, int batch, int seq, int[] positions,
        int[]? x, int[]? y, double scale)
    {
        var bias = engine.TensorPermute(Lookup(engine, tables[0], batch, seq, positions, Buckets1D, MaxDistance1D), new[] { 0, 3, 1, 2 });
        if (x is not null && y is not null)
        {
            var spatial = engine.TensorAdd(
                Lookup(engine, tables[1], batch, seq, x, Buckets2D, MaxDistance2D),
                Lookup(engine, tables[2], batch, seq, y, Buckets2D, MaxDistance2D));
            bias = engine.TensorAdd(bias, engine.TensorPermute(spatial, new[] { 0, 3, 1, 2 }));
        }

        return scale == 1.0 ? bias : engine.TensorMultiplyScalar(bias, MathHelper.GetNumericOperations<T>().FromDouble(scale));
    }

    private static Tensor<T> Lookup<T>(IEngine engine, EmbeddingLayer<T> table, int batch, int seq, int[] values,
        int numBuckets, int maxDistance)
    {
        var buckets = new int[batch * seq * seq];
        for (int b = 0; b < batch; b++)
            for (int i = 0; i < seq; i++)
                for (int j = 0; j < seq; j++)
                    buckets[(b * seq + i) * seq + j] = Bucket(values[b * seq + j] - values[b * seq + i], numBuckets, maxDistance);
        var looked = table.Forward(new Tensor<int>(buckets, new[] { batch, seq, seq }).Cast<T>());
        // EmbeddingLayer drops a trailing singleton index axis ([batch, 1, 1] looks up as [batch, 1, heads]), so a
        // one-token sequence would lose a dimension before Compute's [0, 3, 1, 2] permutation.
        return looked.Rank == 4 ? looked : engine.Reshape(looked, new[] { batch, seq, seq, looked.Shape[looked.Rank - 1] });
    }

    /// <summary>
    /// The bias <c>[batch, heads, seq, seq]</c> and key-padding mask <c>[batch, seq]</c> (null when nothing is padded)
    /// of LayoutLMv2/v3's joint sequence: <paramref name="textLength"/> text tokens, then
    /// <paramref name="visualLength"/> visual tokens (transformers' <c>final_bbox</c> / <c>final_position_ids</c>). 1-D
    /// positions run 0.. within each modality; text tokens take their rows' left and bottom edges (no 2-D term when the
    /// rows are bare ids), visual tokens their <paramref name="gridH"/> x <paramref name="gridW"/> cell's box.
    /// </summary>
    public static (Tensor<T> Bias, Tensor<T>? KeyMask) ForJointSequence<T>(IEngine engine, EmbeddingLayer<T>[] tables,
        Tensor<T>? textRows, int batch, int textLength, int visualLength, int gridH, int gridW, int padTokenId, double scale)
    {
        int length = textLength + visualLength;
        (int Batch, int Seq, int[] Ids, int[]? Left, int[]? Bottom) rows = textRows is null || textLength == 0
            ? (1, 0, Array.Empty<int>(), null, null)
            : ReadRows(textRows);
        bool haveBoxes = textRows is null || textLength == 0 || rows.Left is not null;
        var (visualLeft, visualBottom) = visualLength > 0 && gridH * gridW == visualLength
            ? VisualBoxes(gridH, gridW)
            : (new int[visualLength], new int[visualLength]);

        var positions = new int[batch * length];
        var left = new int[batch * length];
        var bottom = new int[batch * length];
        var mask = new double[batch * length];
        bool anyPadding = false;
        for (int b = 0; b < batch; b++)
        {
            for (int t = 0; t < textLength; t++)
            {
                int at = b * length + t;
                int source = (b % Math.Max(1, rows.Batch)) * textLength + t;
                positions[at] = t;
                if (rows.Left is not null && rows.Bottom is not null)
                {
                    left[at] = rows.Left[source];
                    bottom[at] = rows.Bottom[source];
                }

                bool real = source >= rows.Ids.Length || rows.Ids[source] != padTokenId;
                mask[at] = real ? 1.0 : 0.0;
                anyPadding |= !real;
            }

            for (int v = 0; v < visualLength; v++)
            {
                int at = b * length + textLength + v;
                positions[at] = v;
                left[at] = visualLeft[v];
                bottom[at] = visualBottom[v];
                mask[at] = 1.0;
            }
        }

        var bias = Compute(engine, tables, batch, length, positions, haveBoxes ? left : null, haveBoxes ? bottom : null, scale);
        var keyMask = anyPadding ? new Tensor<double>(mask, new[] { batch, length }).Cast<T>() : null;
        return (bias, keyMask);
    }

    /// <summary>
    /// Runs a layout model's shared transformer: every encoder layer gets the spatial bias and the key-padding mask;
    /// a decoder layer attends to the sequence that entered the first decoder; any other layer runs as is.
    /// <paramref name="onLayerOutput"/>, when given, sees each layer's output (the activation inspectors record
    /// through it, so they describe the same biased, masked forward as prediction).
    /// </summary>
    public static Tensor<T> RunLayers<T>(IEnumerable<ILayer<T>> layers, Tensor<T> sequence, Tensor<T>? bias, Tensor<T>? keyMask,
        Action<ILayer<T>, Tensor<T>>? onLayerOutput = null)
    {
        Tensor<T>? memory = null;
        foreach (var layer in layers)
        {
            if (layer is TransformerEncoderLayer<T> encoder && bias is not null)
                sequence = encoder.Forward(sequence,
                    keyMask ?? Tensor<T>.CreateDefault([bias.Shape[0], bias.Shape[2]], MathHelper.GetNumericOperations<T>().One), bias);
            else if (layer is TransformerEncoderLayer<T> maskedEncoder && keyMask is not null)
                sequence = maskedEncoder.Forward(sequence, keyMask);
            else if (layer is TransformerDecoderLayer<T> decoder)
            {
                memory ??= sequence;
                sequence = decoder.Forward(sequence, memory);
            }
            else
                sequence = layer.Forward(sequence);
            onLayerOutput?.Invoke(layer, sequence);
        }

        return sequence;
    }

    /// <summary>
    /// The left edges and bottom edges of a <paramref name="gridH"/> x <paramref name="gridW"/> patch grid on the
    /// 0-1000 page, row-major (transformers <c>_calc_visual_bbox</c>: cell edges at <c>1000 * k // n</c>).
    /// </summary>
    public static (int[] Left, int[] Bottom) VisualBoxes(int gridH, int gridW)
    {
        var left = new int[gridH * gridW];
        var bottom = new int[gridH * gridW];
        for (int r = 0; r < gridH; r++)
            for (int c = 0; c < gridW; c++)
            {
                left[r * gridW + c] = 1000 * c / gridW;
                bottom[r * gridW + c] = 1000 * (r + 1) / gridH;
            }

        return (left, bottom);
    }

    /// <summary>
    /// The token ids, left edges and bottom edges of packed rows <c>(id, x0, y0, x1, y1)</c>, <c>[seq, 5]</c> or
    /// <c>[batch, seq, 5]</c>, or of bare ids (no boxes).
    /// </summary>
    public static (int Batch, int Seq, int[] Ids, int[]? Left, int[]? Bottom) ReadRows<T>(Tensor<T> rows)
    {
        bool packed = rows.Rank >= 2 && rows.Shape[rows.Rank - 1] == 5;
        int width = packed ? 5 : 1;
        int tokens = rows.Length / width;
        int seq = packed || (rows.Rank >= 2 && rows.Shape[rows.Rank - 1] == 1) ? rows.Shape[rows.Rank - 2] : rows.Shape[rows.Rank - 1];
        var values = rows.Cast<double>().ToArray();
        var ids = new int[tokens];
        int[]? left = packed ? new int[tokens] : null;
        int[]? bottom = packed ? new int[tokens] : null;
        for (int t = 0; t < tokens; t++)
        {
            ids[t] = (int)values[t * width];
            if (left is not null && bottom is not null)
            {
                left[t] = (int)Math.Round(values[t * width + 1]);
                bottom[t] = (int)Math.Round(values[t * width + 4]);
            }
        }

        return (tokens / seq, seq, ids, left, bottom);
    }
}
