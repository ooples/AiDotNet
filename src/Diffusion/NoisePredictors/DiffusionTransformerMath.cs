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

    /// <summary>Rotates each pair of neighbouring channels of split heads by its token's angles (rotary position embedding).</summary>
    public Tensor<T> Rotate(Tensor<T> heads, (Tensor<T> Cosines, Tensor<T> Sines) angles)
    {
        int batch = heads.Shape[0], count = heads.Shape[1], tokens = heads.Shape[2], width = heads.Shape[3];
        var pairs = Engine.Reshape(heads, new[] { batch, count, tokens, width / 2, 2 });
        var x = Engine.TensorNarrow(pairs, 4, 0, 1);
        var y = Engine.TensorNarrow(pairs, 4, 1, 1);
        var turnedX = Engine.TensorSubtract(Engine.TensorMultiply(x, angles.Cosines), Engine.TensorMultiply(y, angles.Sines));
        var turnedY = Engine.TensorAdd(Engine.TensorMultiply(y, angles.Cosines), Engine.TensorMultiply(x, angles.Sines));
        return Engine.Reshape(Engine.TensorConcatenate<T>(new[] { turnedX, turnedY }, axis: 4), new[] { batch, count, tokens, width });
    }

    /// <summary>
    /// The cosines and sines of <see cref="Rotate"/>, <c>[1, 1, tokens, head width / 2, 1]</c>: first
    /// <paramref name="textTokens"/> tokens at row and column zero, then the patches row by row.
    /// </summary>
    /// <remarks>
    /// The channels are split over three axes: the sequence, where every token is at 0, the row and the column. Channel pair k of
    /// an axis with d channels turns by position theta^(-2k / d) (Su et al. 2021; the axes are FLUX.1's EmbedND). FLUX.2 adds a
    /// fourth axis, a text token's place in the text, which is 0 for a patch. Without it the text does not rotate.
    /// </remarks>
    public static (Tensor<T> Cosines, Tensor<T> Sines) RotaryAngles(int textTokens, int rows, int columns, int[] axes, double theta)
    {
        int pairs = axes.Sum() / 2, tokens = textTokens + rows * columns;
        var cosines = new double[tokens * pairs];
        var sines = new double[tokens * pairs];
        for (int token = 0; token < tokens; token++)
        {
            int patch = token - textTokens;
            int start = token * pairs + axes[0] / 2;
            cosines.AsSpan(token * pairs, axes[0] / 2).Fill(1);
            for (int axis = 1; axis < axes.Length; axis++)
            {
                int position = axis == 3 ? (patch < 0 ? token : 0) : patch < 0 ? 0 : axis == 1 ? patch / columns : patch % columns;
                for (int k = 0; k < axes[axis] / 2; k++)
                {
                    double angle = position * Math.Pow(theta, -2.0 * k / axes[axis]);
                    cosines[start + k] = Math.Cos(angle);
                    sines[start + k] = Math.Sin(angle);
                }
                start += axes[axis] / 2;
            }
        }
        var shape = new[] { 1, 1, tokens, pairs, 1 };
        return (new Tensor<double>(cosines, shape).Cast<T>(), new Tensor<double>(sines, shape).Cast<T>());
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
