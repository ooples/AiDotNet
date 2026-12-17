namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The height and width of the row-major token map a Swin block or patch merge reads.
/// </summary>
/// <remarks>
/// A token count does not determine a rectangle: 96 tokens are 8 x 12 or 12 x 8, and reading the wrong one makes the
/// windows group tokens that are not neighbours. Swin passes the grid explicitly (transformers
/// <c>input_dimensions</c>); the layers take it as a constructor argument, and without one only a square map (whose
/// side is the square root of the count) is unambiguous.
/// </remarks>
internal static class SwinTokenGrid
{
    /// <summary>Validates a constructor's grid: both sides zero (square inference) or both positive.</summary>
    public static void Validate(int height, int width)
    {
        if (height < 0 || width < 0 || (height == 0) != (width == 0))
            throw new ArgumentException("Give both inputHeight and inputWidth (positive), or neither for a square token map.");
    }

    /// <summary>The (height, width) of <paramref name="tokens"/> tokens.</summary>
    public static (int Height, int Width) Resolve(int tokens, int height, int width, string layer)
    {
        if (height > 0)
        {
            if ((long)height * width != tokens)
                throw new ArgumentException(
                    $"{layer} was built for a {height} x {width} token map ({(long)height * width} tokens) but received {tokens} tokens.");
            return (height, width);
        }

        int side = (int)Math.Round(Math.Sqrt(tokens));
        if ((long)side * side != tokens)
            throw new ArgumentException(
                $"{layer} received {tokens} tokens, which is not a square map; the height and width cannot be read from the " +
                "count alone. Construct the layer with inputHeight and inputWidth.");
        return (side, side);
    }
}
