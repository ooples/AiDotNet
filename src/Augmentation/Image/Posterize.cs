namespace AiDotNet.Augmentation.Image;

/// <summary>
/// Reduces the number of bits per color channel, creating a poster-like effect.
/// </summary>
/// <remarks>
/// <para>Posterization quantizes pixel values to fewer discrete levels, creating flat areas
/// of color. This simulates low-bit-depth imaging and teaches robustness to quantization.</para>
/// <para><b>For Beginners:</b> Reducing from 8 bits (256 levels) to 4 bits (16 levels) per
/// channel makes the image look like a poster with fewer, more distinct colors.</para>
/// </remarks>
/// <typeparam name="T">The numeric type for calculations.</typeparam>
public class Posterize<T> : ImageAugmenterBase<T>
{
    public int MinBitsPerChannel { get; }
    public int MaxBitsPerChannel { get; }

    public Posterize(int minBitsPerChannel = 4, int maxBitsPerChannel = 8, double probability = 0.5)
        : base(probability)
    {
        if (minBitsPerChannel < 1 || minBitsPerChannel > 8)
            throw new ArgumentOutOfRangeException(nameof(minBitsPerChannel), "Must be 1-8.");
        if (maxBitsPerChannel < minBitsPerChannel || maxBitsPerChannel > 8)
            throw new ArgumentOutOfRangeException(nameof(maxBitsPerChannel));
        MinBitsPerChannel = minBitsPerChannel;
        MaxBitsPerChannel = maxBitsPerChannel;
    }

    /// <inheritdoc />
    protected override ImageTensor<T> ApplyAugmentation(ImageTensor<T> data, AugmentationContext<T> context)
    {
        int bits = context.GetRandomInt(MinBitsPerChannel, MaxBitsPerChannel + 1);
        double maxVal = data.IsNormalized ? 1.0 : 255.0;
        var result = data.Clone();

        // PIL ImageOps.posterize (the op AutoAugment, RandAugment and TrivialAugment are defined against):
        // v & ~(2^(8 - bits) - 1) on the 0..255 integer scale, which equals floor(v / step) * step with
        // step = 2^(8 - bits). Normalized images are scaled to 0..255 first and back afterwards; the 1e-9
        // nudge keeps k / 255 * 255 = 127.99999... on byte k.
        double step = 1 << (8 - bits);
        var engine = Engine;
        var bytes = engine.TensorFloor(engine.TensorAddScalar(
            engine.TensorMultiplyScalar(data.ToPlanarTensor(), NumOps.FromDouble(255.0 / maxVal)), NumOps.FromDouble(1e-9)));
        var masked = engine.TensorMultiplyScalar(
            engine.TensorFloor(engine.TensorDivideScalar(bytes, NumOps.FromDouble(step))), NumOps.FromDouble(step));
        result.SetFromPlanarTensor(engine.TensorMultiplyScalar(masked, NumOps.FromDouble(maxVal / 255.0)));

        return result;
    }

    /// <inheritdoc />
    public override IDictionary<string, object> GetParameters()
    {
        var p = base.GetParameters();
        p["min_bits"] = MinBitsPerChannel;
        p["max_bits"] = MaxBitsPerChannel;
        return p;
    }
}
