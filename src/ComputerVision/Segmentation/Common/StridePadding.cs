using AiDotNet.Tensors.Engines;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>Where <see cref="StridePadding"/> adds the zeros.</summary>
internal enum PadPlacement
{
    /// <summary>On both sides, the odd pixel at the bottom and right.</summary>
    Centered,

    /// <summary>At the bottom and right only.</summary>
    BottomRight,
}

/// <summary>Pads pictures to sides a network with strided layers can halve evenly, and cuts the padding off its output.</summary>
internal static class StridePadding
{
    /// <summary>Pads <c>[batch, channels, height, width]</c> with zeros to multiples of <paramref name="stride"/>. A picture
    /// that needs no padding is returned as it is.</summary>
    internal static Tensor<T> Pad<T>(Tensor<T> picture, int stride, PadPlacement placement)
    {
        int height = picture.Shape[2], width = picture.Shape[3];
        int rows = Padded(height, stride) - height, columns = Padded(width, stride) - width;
        if (rows == 0 && columns == 0) return picture;
        int top = Before(rows, placement), left = Before(columns, placement);
        return AiDotNetEngine.Current.TensorConstantPad(picture, new[] { left, columns - left, top, rows - top },
            MathHelper.GetNumericOperations<T>().Zero);
    }

    /// <summary>Cuts what <see cref="Pad"/> added to a picture of <paramref name="height"/> x <paramref name="width"/> off again.</summary>
    /// <exception cref="InvalidOperationException"><paramref name="padded"/> doesn't have the size of the padded picture.</exception>
    internal static Tensor<T> Crop<T>(Tensor<T> padded, int height, int width, int stride, PadPlacement placement)
    {
        int rows = Padded(height, stride) - height, columns = Padded(width, stride) - width;
        if (padded.Shape[2] != height + rows || padded.Shape[3] != width + columns)
            throw new InvalidOperationException(
                $"The network returned {padded.Shape[2]}x{padded.Shape[3]} for a picture padded to {height + rows}x{width + columns}.");
        var engine = AiDotNetEngine.Current;
        if (rows != 0) padded = engine.TensorNarrow(padded, 2, Before(rows, placement), height);
        if (columns != 0) padded = engine.TensorNarrow(padded, 3, Before(columns, placement), width);
        return padded;
    }

    /// <summary>The next multiple of <paramref name="stride"/>.</summary>
    internal static int Padded(int side, int stride) => (side + stride - 1) / stride * stride;

    private static int Before(int added, PadPlacement placement) => placement == PadPlacement.Centered ? added / 2 : 0;
}
