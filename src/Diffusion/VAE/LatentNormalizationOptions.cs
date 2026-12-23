namespace AiDotNet.Diffusion.VAE;

/// <summary>
/// How a VAE's latents are scaled for the diffusion network, and back for the decoder.
/// </summary>
/// <remarks>
/// <para>
/// To the network: <c>(z - ShiftFactor - mean) / deviation * ScaleFactor</c>. Back to the decoder:
/// <c>z / ScaleFactor * deviation + mean + ShiftFactor</c>. A published diffusion model works only with the values it was
/// trained with (<c>scaling_factor</c>, <c>shift_factor</c>, <c>latents_mean</c> and <c>latents_std</c> in diffusers'
/// <c>vae/config.json</c>), which each model here uses by default.
/// </para>
/// <para><b>For Beginners:</b> A VAE turns an image into a small block of numbers, and a diffusion network learns best when
/// those numbers are centred around 0 with a spread near 1. These settings do the centring. Keep the model's own values
/// unless you train it from the start.</para>
/// </remarks>
/// <example>
/// <code>
/// // Stable Diffusion 3's autoencoder
/// var vae = new StandardVAE&lt;float&gt;(
///     latentChannels: 16,
///     latentNormalization: new LatentNormalizationOptions { ScaleFactor = 1.5305, ShiftFactor = 0.0609 });
/// </code>
/// </example>
public class LatentNormalizationOptions
{
    /// <summary>Initializes a new instance that only applies the VAE's own scale.</summary>
    public LatentNormalizationOptions()
    {
    }

    /// <summary>Initializes a new instance by copying another, arrays included.</summary>
    /// <param name="other">The settings to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public LatentNormalizationOptions(LatentNormalizationOptions other)
    {
        if (other is null) throw new ArgumentNullException(nameof(other));
        ScaleFactor = other.ScaleFactor;
        ShiftFactor = other.ShiftFactor;
        ChannelMeans = (double[]?)other.ChannelMeans?.Clone();
        ChannelStandardDeviations = (double[]?)other.ChannelStandardDeviations?.Clone();
        PatchSize = other.PatchSize;
    }

    /// <summary>Gets or sets the factor the latents are multiplied by (<c>scaling_factor</c>).</summary>
    /// <value>Null, the VAE's own <c>latentScaleFactor</c>.</value>
    public double? ScaleFactor { get; set; }

    /// <summary>Gets or sets the value subtracted from every latent (<c>shift_factor</c>).</summary>
    /// <value>0.</value>
    public double ShiftFactor { get; set; }

    /// <summary>Gets or sets the mean subtracted from each latent channel (<c>latents_mean</c>).</summary>
    /// <value>Null, no means. See <see cref="PatchSize"/> for the length.</value>
    public double[]? ChannelMeans { get; set; }

    /// <summary>Gets or sets the standard deviation each latent channel is divided by (<c>latents_std</c>).</summary>
    /// <value>Null, no division. See <see cref="PatchSize"/> for the length.</value>
    public double[]? ChannelStandardDeviations { get; set; }

    /// <summary>
    /// Gets or sets the side of the square patch whose positions have statistics of their own.
    /// </summary>
    /// <value>
    /// 1: one mean and deviation per channel. FLUX.2 uses 2, so its 32 channels have 128 of each, in the order channel, row
    /// in the patch, column in the patch.
    /// </value>
    public int PatchSize { get; set; } = 1;

    /// <summary>Checks the settings.</summary>
    /// <exception cref="ArgumentOutOfRangeException">
    /// The scale or a deviation is not positive and finite, the shift or a mean is not finite, or the patch size is not positive.
    /// </exception>
    /// <exception cref="ArgumentException">
    /// The number of means or deviations is not a multiple of the patch's positions, or the two differ.
    /// </exception>
    public void Validate()
    {
        static bool Finite(double value) => !double.IsNaN(value) && !double.IsInfinity(value);
        if (ScaleFactor is double scale && !(Finite(scale) && scale > 0.0))
            throw new ArgumentOutOfRangeException(nameof(ScaleFactor), scale, "The scale factor must be positive and finite.");
        if (!Finite(ShiftFactor))
            throw new ArgumentOutOfRangeException(nameof(ShiftFactor), ShiftFactor, "The shift factor must be finite.");
        if (PatchSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(PatchSize), PatchSize, "The patch size must be positive.");
        foreach (double mean in ChannelMeans ?? Array.Empty<double>())
            if (!Finite(mean)) throw new ArgumentOutOfRangeException(nameof(ChannelMeans), mean, "Every mean must be finite.");
        foreach (double deviation in ChannelStandardDeviations ?? Array.Empty<double>())
            if (!(Finite(deviation) && deviation > 0.0))
                throw new ArgumentOutOfRangeException(nameof(ChannelStandardDeviations), deviation, "Every standard deviation must be positive and finite.");
        foreach (var (name, values) in new[] { (nameof(ChannelMeans), ChannelMeans), (nameof(ChannelStandardDeviations), ChannelStandardDeviations) })
            if (values is not null && (values.Length == 0 || values.Length % ((long)PatchSize * PatchSize) != 0))
                throw new ArgumentException($"{name} needs {(long)PatchSize * PatchSize} values per latent channel; got {values.Length} values.", name);
        if (ChannelMeans is not null && ChannelStandardDeviations is not null && ChannelMeans.Length != ChannelStandardDeviations.Length)
            throw new ArgumentException(
                $"There are {ChannelMeans.Length} means but {ChannelStandardDeviations.Length} standard deviations.", nameof(ChannelStandardDeviations));
    }

    /// <summary>Also checks that there are statistics for each of the VAE's channels.</summary>
    internal void Validate(int latentChannels)
    {
        Validate();
        long expected = (long)latentChannels * PatchSize * PatchSize;
        if ((ChannelMeans ?? ChannelStandardDeviations) is { } values && values.Length != expected)
            throw new ArgumentException(
                $"A VAE with {latentChannels} latent channels needs {expected} means and standard deviations; got {values.Length}.",
                nameof(ChannelMeans));
    }

    /// <summary>Whether there is more than a scale.</summary>
    internal bool HasOffsetsOrDeviations => ShiftFactor != 0.0 || ChannelMeans is not null || ChannelStandardDeviations is not null;

    internal void Write(BinaryWriter writer)
    {
        void Values(double[]? values)
        {
            writer.Write(values?.Length ?? -1);
            foreach (double value in values ?? Array.Empty<double>()) writer.Write(value);
        }

        writer.Write(ScaleFactor ?? 1.0);
        writer.Write(ShiftFactor);
        writer.Write(PatchSize);
        Values(ChannelMeans);
        Values(ChannelStandardDeviations);
    }

    internal static LatentNormalizationOptions Read(BinaryReader reader)
    {
        double[]? Values()
        {
            int count = reader.ReadInt32();
            if (count == -1) return null;
            var stream = reader.BaseStream;
            if (count < 0 || (stream.CanSeek && count > (stream.Length - stream.Position) / sizeof(double)))
                throw new InvalidDataException($"The saved latent statistics declare {count} values.");
            var values = new List<double>();
            for (int i = 0; i < count; i++) values.Add(reader.ReadDouble());
            return values.ToArray();
        }

        return new LatentNormalizationOptions
        {
            ScaleFactor = reader.ReadDouble(),
            ShiftFactor = reader.ReadDouble(),
            PatchSize = reader.ReadInt32(),
            ChannelMeans = Values(),
            ChannelStandardDeviations = Values()
        };
    }
}
