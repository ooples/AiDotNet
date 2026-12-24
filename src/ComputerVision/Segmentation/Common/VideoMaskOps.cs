using AiDotNet.Interfaces;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Autodiff;

namespace AiDotNet.ComputerVision.Segmentation.Common;

/// <summary>What every <see cref="IVideoMaskPropagation{T}"/> does the same way: checks, splitting and the masks' form.</summary>
internal static class VideoMaskOps
{
    /// <summary>
    /// Runs <paramref name="follow"/>, which gets the frames <c>[1, channels, H, W]</c> and the regions <c>[objects, H, W]</c> as
    /// zeros and ones, and returns each frame's probabilities <c>[objects, H, W]</c>.
    /// </summary>
    internal static Tensor<T> Run<T>(Tensor<T> frames, Tensor<T> mask, int maskFrame, bool anyFrame, string model,
        Func<List<Tensor<T>>, Tensor<T>, IReadOnlyList<Tensor<T>>> follow)
    {
        if (frames is null) throw new ArgumentNullException(nameof(frames));
        if (mask is null) throw new ArgumentNullException(nameof(mask));
        if (frames.Rank != 4 || frames.Shape[0] == 0) throw new ArgumentException("A video is [frames, channels, height, width].", nameof(frames));
        int count = frames.Shape[0], height = frames.Shape[2], width = frames.Shape[3];
        if (mask.Rank is not (2 or 3) || mask.Shape[mask.Rank - 2] != height || mask.Shape[mask.Rank - 1] != width || mask.Length == 0)
            throw new ArgumentException($"A mask is [{height}, {width}] or [objects, {height}, {width}], the size of the frames.", nameof(mask));
        if (maskFrame < 0 || maskFrame >= count)
            throw new ArgumentOutOfRangeException(nameof(maskFrame), maskFrame, $"The video has the frames 0 to {count - 1}.");
        if (maskFrame != 0 && !anyFrame)
            throw new NotSupportedException($"{model} follows a region from the first frame only. SAM2, SAM21, MedSAM2 and EfficientTAM start from any frame.");

        var engine = AiDotNetEngine.Current;
        var half = MathHelper.GetNumericOperations<T>().FromDouble(0.5);
        int objects = mask.Rank == 3 ? mask.Shape[0] : 1;
        using var noGrad = new NoGradScope<T>();
        var regions = engine.TensorGreaterThan(engine.Reshape(mask, new[] { objects, height, width }), half);
        var parts = Enumerable.Range(0, count).Select(i => engine.TensorNarrow(frames, 0, i, 1).Contiguous()).ToList();
        var followed = follow(parts, regions);
        var masks = new Tensor<T>[count];
        for (int i = 0; i < count; i++)
            masks[i] = i == maskFrame ? regions : engine.TensorGreaterThan(engine.Reshape(followed[i], new[] { objects, height, width }), half);
        return engine.Reshape(engine.TensorConcatenate(masks, 0),
            mask.Rank == 3 ? new[] { count, objects, height, width } : new[] { count, height, width });
    }

    /// <summary>The networks of Cutie, XMem and DEVA halve a picture four times, so its sides must be multiples of this.</summary>
    private const int Stride = 16;

    /// <summary>Pads <c>[batch, channels, height, width]</c> with zeros on both sides to multiples of 16, as the official
    /// Cutie and XMem do.</summary>
    internal static Tensor<T> PadToStride<T>(Tensor<T> picture) => StridePadding.Pad(picture, Stride, PadPlacement.Centered);

    /// <summary>Cuts what <see cref="PadToStride"/> added off again, so the result has the size of the original picture.</summary>
    internal static Tensor<T> CropFromStride<T>(Tensor<T> padded, int height, int width)
        => StridePadding.Crop(padded, height, width, Stride, PadPlacement.Centered);

    /// <summary>The next multiple of 16.</summary>
    internal static int Padded(int side) => StridePadding.Padded(side, Stride);

    /// <summary>Follows the regions one at a time and puts each frame's results together.</summary>
    internal static IReadOnlyList<Tensor<T>> EachObject<T>(int frames, Tensor<T> regions, Func<Tensor<T>, IReadOnlyList<Tensor<T>>> follow)
    {
        var engine = AiDotNetEngine.Current;
        int objects = regions.Shape[0], height = regions.Shape[1], width = regions.Shape[2];
        var rows = Enumerable.Range(0, objects)
            .Select(i => follow(engine.Reshape(engine.TensorNarrow(regions, 0, i, 1), new[] { height, width }).Contiguous())).ToArray();
        return Enumerable.Range(0, frames).Select(frame => engine.TensorConcatenate(
            rows.Select(row => engine.Reshape(row[frame], new[] { 1, height, width })).ToArray(), 0)).ToArray();
    }
}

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
