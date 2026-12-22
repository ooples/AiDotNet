using AiDotNet.Helpers;
using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using AiDotNet.Tensors.Helpers;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>The steps the image diffusion transformers share, on <c>[batch, tokens, width]</c> tensors.</summary>
/// <typeparam name="T">The numeric type.</typeparam>
internal sealed class DiffusionTransformerMath<T>
{
    private const double NormEpsilon = 1e-6;
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();

    private readonly int _width;
    private readonly int _heads;
    private readonly Tensor<T> _unitScale;
    private readonly Tensor<T> _zeroShift;

    public DiffusionTransformerMath(int width, int heads)
    {
        _width = width;
        _heads = heads;
        _unitScale = Tensor<T>.CreateDefault([width], NumOps.One);
        _zeroShift = Tensor<T>.CreateDefault([width], NumOps.Zero);
    }

    private static IEngine Engine => AiDotNetEngine.Current;

    /// <summary>Layer normalization without learned weights: the modulation that follows takes their place.</summary>
    public Tensor<T> Normalize(Tensor<T> x) => Engine.LayerNorm(x, _unitScale, _zeroShift, NormEpsilon, out _, out _);

    /// <summary>Part <paramref name="index"/> of a modulation of width-sized parts, as <c>[batch, 1, width]</c>.</summary>
    public Tensor<T> Part(Tensor<T> modulation, int index)
    {
        var part = Engine.TensorNarrow(modulation, modulation.Rank - 1, index * _width, _width);
        // Each sample keeps its own row; only the token axis broadcasts.
        return Engine.Reshape(part, new[] { modulation.Shape[0], 1, _width });
    }

    /// <summary>x (1 + scale) + shift.</summary>
    public Tensor<T> Modulate(Tensor<T> x, Tensor<T> shift, Tensor<T> scale) =>
        Engine.TensorAdd(Engine.TensorMultiply(x, Engine.TensorAddScalar(scale, NumOps.One)), shift);

    /// <summary>x + gate residual.</summary>
    public Tensor<T> AddGated(Tensor<T> x, Tensor<T> residual, Tensor<T> gate) =>
        Engine.TensorAdd(x, Engine.TensorMultiply(residual, gate));

    /// <summary>Splits <c>[batch, tokens, width]</c> into <c>[batch, heads, tokens, width / heads]</c>.</summary>
    public Tensor<T> SplitHeads(Tensor<T> x) => Engine.TensorPermute(
        Engine.Reshape(x, new[] { x.Shape[0], x.Shape[1], _heads, _width / _heads }), new[] { 0, 2, 1, 3 });

    /// <summary>Scaled dot-product attention over split heads, with the heads joined again.</summary>
    public Tensor<T> Attend(Tensor<T> queries, Tensor<T> keys, Tensor<T> values)
    {
        double scale = 1.0 / Math.Sqrt(_width / _heads);
        // The fused kernel never holds the tokens x tokens scores. A traced graph takes the operation it can record.
        var attended = GraphMode.IsActive
            ? Engine.ScaledDotProductAttention(queries, keys, values, mask: null, scale: scale, out _)
            : Engine.FlashAttention<T>(queries, keys, values, scale: scale, isCausal: false, out _, attentionBias: null);
        return Engine.Reshape(Engine.TensorPermute(attended, new[] { 0, 2, 1, 3 }), new[] { queries.Shape[0], queries.Shape[2], _width });
    }

    /// <summary>
    /// Stable Diffusion 3's position embedding of a <paramref name="rows"/> x <paramref name="columns"/> patch grid,
    /// <c>[1, rows columns, width]</c>: the centre of a <paramref name="tableSize"/>-sided table.
    /// </summary>
    /// <remarks>
    /// Table row or column p stands at (p - (table - s) / 2) 256 / S, for an image of S pixels and s patches a side (Esser et
    /// al. 2024, Sec. 5.3.2). Half the channels hold the column and half the row, each as sines, then cosines. This is the
    /// table the Stable Diffusion 3 and 3.5 checkpoints store. diffusers builds another one for a model that is not loaded.
    /// </remarks>
    public Tensor<T> CentredPositions(int rows, int columns, int tableSize, int sampleSize, int patchSize)
    {
        if (rows > tableSize || columns > tableSize)
            throw new ArgumentException(
                $"The image has {rows} x {columns} patches; the network has positions for at most {tableSize} along a side (PositionTableSize).");
        int quarter = _width / 4;
        var rowValues = PositionValues(rows, (tableSize - rows) / 2, tableSize, sampleSize, patchSize, quarter);
        var columnValues = PositionValues(columns, (tableSize - columns) / 2, tableSize, sampleSize, patchSize, quarter);
        var values = new double[rows * columns * _width];
        for (int r = 0; r < rows; r++)
        for (int c = 0; c < columns; c++)
        {
            var token = values.AsSpan((r * columns + c) * _width, _width);
            columnValues.AsSpan(c * 2 * quarter, 2 * quarter).CopyTo(token);
            rowValues.AsSpan(r * 2 * quarter, 2 * quarter).CopyTo(token.Slice(2 * quarter));
        }
        return new Tensor<double>(values, new[] { 1, rows * columns, _width }).Cast<T>();
    }

    /// <summary>One axis of the table from <paramref name="first"/> on: per position its sines, then its cosines.</summary>
    internal static double[] PositionValues(int count, int first, int tableSize, int sampleSize, int patchSize, int quarter)
    {
        const double baseLatentSize = 32; // 256 pixels
        double spacing = baseLatentSize / sampleSize;
        double origin = (tableSize - sampleSize / patchSize) / 2.0;
        var values = new double[count * 2 * quarter];
        for (int p = 0; p < count; p++)
        for (int i = 0; i < quarter; i++)
        {
            double angle = (first + p - origin) * spacing * Math.Pow(10000, -(double)i / quarter);
            values[(p * 2) * quarter + i] = Math.Sin(angle);
            values[(p * 2 + 1) * quarter + i] = Math.Cos(angle);
        }
        return values;
    }
}
