using Newtonsoft.Json.Linq;

namespace AiDotNet.NeuralNetworks.Layers;

/// <summary>
/// The rotary inverse-frequency rules shared by every RoPE implementation in the library (the pretrained decoder
/// builders through <see cref="RotaryScaling"/>, and <see cref="AiDotNet.NeuralNetworks.LlamaNetwork{T}"/>), written
/// after Hugging Face transformers' <c>modeling_rope_utils.py</c>.
/// </summary>
/// <remarks>
/// Every rule returns the <c>dim / 2</c> inverse frequencies θ_k for the rotation pairs k = 0 … dim/2 − 1.
/// </remarks>
internal static class RotaryFrequencies
{
    /// <summary>
    /// The unscaled rule <c>1 / (ext_k · base^(2k/dim))</c>; <paramref name="extensionFactors"/> (LongRoPE's short or
    /// long factors) divide each frequency, null for none.
    /// </summary>
    internal static double[] Default(double theta, int dim, double[]? extensionFactors = null)
    {
        int half = dim / 2;
        var frequencies = new double[half];
        for (int k = 0; k < half; k++)
            frequencies[k] = 1.0 / ((extensionFactors?[k] ?? 1.0) * Math.Pow(theta, 2.0 * k / dim));
        return frequencies;
    }

    /// <summary>
    /// The Llama 3 rule (<c>_compute_llama3_parameters</c>): wavelengths longer than <c>original / low</c> are divided by
    /// <paramref name="factor"/>, shorter than <c>original / high</c> are kept, and the band between is interpolated.
    /// </summary>
    /// <remarks>
    /// Transformers builds the default frequencies in float32 even for a float64 model and smooths them in float32;
    /// the same intermediate rounding is kept here so the result is the reference's tensor.
    /// </remarks>
    internal static double[] Llama3(double theta, int dim, double factor, double lowFrequencyFactor,
        double highFrequencyFactor, int originalMaxPositions, double[]? extensionFactors = null)
    {
        int half = dim / 2;
        var frequencies = new double[half];
        float lowWavelength = (float)(originalMaxPositions / lowFrequencyFactor);
        float highWavelength = (float)(originalMaxPositions / highFrequencyFactor);
        for (int k = 0; k < half; k++)
        {
            float power = (float)Math.Pow((float)theta, (float)(2.0 * k / dim));
            float f = 1f / ((float)(extensionFactors?[k] ?? 1.0) * power);
            float wavelength = (float)(2 * Math.PI) / f;
            float scaled = wavelength > lowWavelength ? f / (float)factor : f;
            if (!(wavelength < highWavelength) && !(wavelength > lowWavelength))
            {
                float smooth = (originalMaxPositions / wavelength - (float)lowFrequencyFactor)
                    / (float)(highFrequencyFactor - lowFrequencyFactor);
                scaled = (1f - smooth) * scaled / (float)factor + smooth * scaled;
            }
            frequencies[k] = scaled;
        }
        return frequencies;
    }

    /// <summary>LongRoPE's scale on cos and sin: √(1 + ln(s) / ln(original)) for a context extension s &gt; 1, else 1.</summary>
    internal static double LongRopeAttentionFactor(double scale, int originalMaxPositions)
        => scale <= 1.0 ? 1.0 : Math.Sqrt(1 + Math.Log(scale) / Math.Log(originalMaxPositions));

    /// <summary>YaRN's <c>get_mscale</c>: <c>0.1 · m · ln(s) + 1</c> for s &gt; 1, else 1.</summary>
    internal static double YarnMscale(double scale, double mscale = 1.0)
        => scale <= 1.0 ? 1.0 : 0.1 * mscale * Math.Log(scale) + 1.0;

    /// <summary>
    /// The YaRN rule (<c>_compute_yarn_parameters</c>): a linear ramp over the rotation pairs between the correction
    /// dimensions of <paramref name="betaFast"/> and <paramref name="betaSlow"/> blends extrapolated (unscaled) and
    /// interpolated (divided by <paramref name="factor"/>) frequencies.
    /// </summary>
    internal static double[] Yarn(double theta, int dim, double factor, int originalMaxPositions,
        double betaFast, double betaSlow, bool truncate)
    {
        int half = dim / 2;
        double low = CorrectionDimension(betaFast, dim, theta, originalMaxPositions);
        double high = CorrectionDimension(betaSlow, dim, theta, originalMaxPositions);
        if (truncate)
        {
            low = Math.Floor(low);
            high = Math.Ceiling(high);
        }
        low = Math.Max(low, 0);
        high = Math.Min(high, dim - 1);
        if (low == high) high += 0.001; // transformers' guard against a zero-width ramp

        var frequencies = new double[half];
        for (int k = 0; k < half; k++)
        {
            double posFrequency = Math.Pow(theta, 2.0 * k / dim);
            double extrapolation = 1.0 / posFrequency;
            double interpolation = 1.0 / (factor * posFrequency);
            double ramp = (k - low) / (high - low);
            ramp = ramp < 0 ? 0 : ramp > 1 ? 1 : ramp;
            double extrapolationFactor = 1 - ramp;
            frequencies[k] = interpolation * (1 - extrapolationFactor) + extrapolation * extrapolationFactor;
        }
        return frequencies;
    }

    // find_correction_dim: the pair index whose wavelength completes numRotations turns over the original context.
    private static double CorrectionDimension(double numRotations, int dim, double theta, int originalMaxPositions)
        => dim * Math.Log(originalMaxPositions / (numRotations * 2 * Math.PI)) / (2 * Math.Log(theta));

    /// <summary>
    /// The dynamic-NTK rule (<c>_compute_dynamic_ntk_parameters</c>): past <paramref name="maxPositions"/> the base grows
    /// to <c>base · (factor · L / max − (factor − 1))^(dim / (dim − 2))</c> for the sequence length L.
    /// </summary>
    internal static double[] DynamicNtk(double theta, int dim, double factor, int maxPositions, int sequenceLength)
    {
        int length = sequenceLength > maxPositions ? sequenceLength : maxPositions;
        double scaledBase = theta * Math.Pow(factor * length / maxPositions - (factor - 1), (double)dim / (dim - 2));
        return Default(scaledBase, dim);
    }
}

/// <summary>
/// A Hugging Face <c>rope_scaling</c> (or transformers-5 <c>rope_parameters</c>) block: the rule that rescales the
/// rotary inverse frequencies and the attention factor that multiplies cos and sin, as
/// <c>modeling_rope_utils.py</c> computes them for <c>linear</c>, <c>dynamic</c>, <c>yarn</c>, <c>llama3</c> and
/// <c>longrope</c>.
/// </summary>
/// <remarks>
/// <para>
/// Two rules depend on the sequence length: LongRoPE switches from its short to its long factors once the sequence is
/// longer than the original context, and dynamic NTK grows its base past <c>max_position_embeddings</c>. Both are
/// evaluated for the length the frequencies are requested for (the positions read so far plus the new ones), which is
/// what transformers' <c>dynamic_rope_update</c> does for a fresh model and for a growing decode.
/// </para>
/// </remarks>
internal sealed class RotaryScaling
{
    /// <summary>The layer-metadata key that carries a scaling's <see cref="Serialize"/> text.</summary>
    internal const string MetadataKey = "RotaryScaling";

    private const string MaxPositionsKey = "aidotnet_max_position_embeddings";
    private const string ConfigOriginalMaxPositionsKey = "aidotnet_config_original_max_position_embeddings";

    private readonly JObject _source;
    private readonly double[]? _shortFactors;
    private readonly double[]? _longFactors;

    /// <summary>Reads a <c>rope_scaling</c> block.</summary>
    /// <param name="ropeScaling">The block from <c>config.json</c>.</param>
    /// <param name="maxPositionEmbeddings">The config's <c>max_position_embeddings</c>.</param>
    /// <param name="configOriginalMaxPositionEmbeddings">A top-level <c>original_max_position_embeddings</c> (Phi-3), or
    /// null.</param>
    /// <exception cref="NotSupportedException">The rope type is not one transformers defines for decoders here.</exception>
    /// <exception cref="InvalidDataException">A field the rope type requires is missing or invalid.</exception>
    internal RotaryScaling(JObject ropeScaling, int maxPositionEmbeddings, int? configOriginalMaxPositionEmbeddings)
    {
        if (ropeScaling is null) throw new ArgumentNullException(nameof(ropeScaling));
        _source = (JObject)ropeScaling.DeepClone();
        _source[MaxPositionsKey] = maxPositionEmbeddings;
        if (configOriginalMaxPositionEmbeddings is int configOriginal)
            _source[ConfigOriginalMaxPositionsKey] = configOriginal;

        MaxPositions = maxPositionEmbeddings;
        string rawType = ((string?)ropeScaling["rope_type"] ?? (string?)ropeScaling["type"] ?? string.Empty).Trim().ToLowerInvariant();
        // Phi-3's config renames its legacy "su" (and "yarn" with LongRoPE factors) to "longrope".
        if (rawType == "su" || (rawType == "yarn" && ropeScaling["long_factor"] is JArray)) rawType = "longrope";
        RopeType = rawType;

        if (maxPositionEmbeddings <= 0)
            throw new InvalidDataException("rope_scaling requires a positive max_position_embeddings.");
        int? ropeOriginal = OptionalInt(ropeScaling, "original_max_position_embeddings");
        if (ropeOriginal is int ro && ro <= 0)
            throw new InvalidDataException($"rope_scaling original_max_position_embeddings must be positive (was {ro}).");
        if (configOriginalMaxPositionEmbeddings is int co && co <= 0)
            throw new InvalidDataException($"original_max_position_embeddings must be positive (was {co}).");
        double? factor = OptionalDouble(ropeScaling, "factor");
        if (factor is double f0 && !IsFinitePositive(f0))
            throw new InvalidDataException($"rope_scaling factor must be finite and positive (was {f0}).");
        ExplicitAttentionFactor = OptionalDouble(ropeScaling, "attention_factor");
        if (ExplicitAttentionFactor is double af && !IsFinitePositive(af))
            throw new InvalidDataException($"rope_scaling attention_factor must be finite and positive (was {af}).");

        switch (RopeType)
        {
            case "partial":
                Factor = OptionalDouble(ropeScaling, "partial_rotary_factor") is double share && IsFinitePositive(share) && share <= 1.0
                    ? share
                    : throw new InvalidDataException("partial rope_scaling requires a partial_rotary_factor in (0, 1].");
                OriginalMaxPositions = maxPositionEmbeddings;
                AttentionScaling = 1.0;
                break;

            case "linear":
            case "dynamic":
                Factor = RequireFactor(factor);
                OriginalMaxPositions = maxPositionEmbeddings;
                AttentionScaling = 1.0;
                break;

            case "llama3":
                Factor = RequireFactor(factor);
                LowFrequencyFactor = OptionalDouble(ropeScaling, "low_freq_factor")
                    ?? throw new InvalidDataException("llama3 rope_scaling requires low_freq_factor.");
                HighFrequencyFactor = OptionalDouble(ropeScaling, "high_freq_factor")
                    ?? throw new InvalidDataException("llama3 rope_scaling requires high_freq_factor.");
                OriginalMaxPositions = ropeOriginal
                    ?? throw new InvalidDataException("llama3 rope_scaling requires original_max_position_embeddings.");
                if (!IsFinitePositive(LowFrequencyFactor) || !IsFinitePositive(HighFrequencyFactor))
                    throw new InvalidDataException(
                        $"llama3 rope_scaling low_freq_factor ({LowFrequencyFactor}) and high_freq_factor ({HighFrequencyFactor}) must be finite and positive.");
                if (!(HighFrequencyFactor > LowFrequencyFactor))
                    throw new InvalidDataException(
                        $"llama3 rope_scaling requires high_freq_factor ({HighFrequencyFactor}) > low_freq_factor ({LowFrequencyFactor}).");
                AttentionScaling = 1.0;
                break;

            case "yarn":
            {
                OriginalMaxPositions = ropeOriginal ?? maxPositionEmbeddings;
                // An omitted factor is the ratio of the extended to the original context (DeepSeek-V3's convention).
                Factor = factor ?? (double)maxPositionEmbeddings / OriginalMaxPositions;
                if (!IsFinitePositive(Factor)) throw new InvalidDataException($"yarn rope_scaling factor must be finite and positive (was {Factor}).");
                double? mscale = OptionalDouble(ropeScaling, "mscale");
                double? mscaleAllDim = OptionalDouble(ropeScaling, "mscale_all_dim");
                if ((mscale is double ms && (double.IsNaN(ms) || double.IsInfinity(ms)))
                    || (mscaleAllDim is double msa && (double.IsNaN(msa) || double.IsInfinity(msa))))
                    throw new InvalidDataException("yarn rope_scaling mscale and mscale_all_dim must be finite.");
                // Python's "or": an absent, null or zero beta takes the paper's default.
                double betaFast = OptionalDouble(ropeScaling, "beta_fast") ?? 0;
                double betaSlow = OptionalDouble(ropeScaling, "beta_slow") ?? 0;
                BetaFast = betaFast != 0 ? betaFast : 32;
                BetaSlow = betaSlow != 0 ? betaSlow : 1;
                if (!IsFinitePositive(BetaFast) || !IsFinitePositive(BetaSlow))
                    throw new InvalidDataException($"yarn rope_scaling beta_fast ({BetaFast}) and beta_slow ({BetaSlow}) must be finite and positive.");
                Truncate = (bool?)ropeScaling["truncate"] ?? true;
                AttentionScaling = ExplicitAttentionFactor
                    ?? (mscale is double m && m != 0 && mscaleAllDim is double mAll && mAll != 0
                        ? RotaryFrequencies.YarnMscale(Factor, m) / RotaryFrequencies.YarnMscale(Factor, mAll)
                        : RotaryFrequencies.YarnMscale(Factor));
                break;
            }

            case "longrope":
            {
                _shortFactors = ReadFactors(ropeScaling, "short_factor");
                _longFactors = ReadFactors(ropeScaling, "long_factor");
                OriginalMaxPositions = configOriginalMaxPositionEmbeddings ?? ropeOriginal ?? maxPositionEmbeddings;
                Factor = factor ?? (double)maxPositionEmbeddings / OriginalMaxPositions;
                // The default attention factor divides by ln(original): an original context of 1 has none.
                if (ExplicitAttentionFactor is null && Factor > 1.0 && OriginalMaxPositions <= 1)
                    throw new InvalidDataException(
                        $"longrope rope_scaling needs an original context longer than 1 (was {OriginalMaxPositions}) to derive its attention factor.");
                AttentionScaling = ExplicitAttentionFactor
                    ?? RotaryFrequencies.LongRopeAttentionFactor(Factor, OriginalMaxPositions);
                break;
            }

            default:
                throw new NotSupportedException(
                    $"rope_scaling type '{RopeType}' is not supported (supported: linear, dynamic, yarn, llama3, longrope). " +
                    "Loading it with plain RoPE would silently disagree with the checkpoint.");
        }

        // Everything a frequency table is built from must be usable before any cache is constructed.
        if (OriginalMaxPositions <= 0)
            throw new InvalidDataException($"rope_scaling original context must be positive (was {OriginalMaxPositions}).");
        if (!IsFinitePositive(Factor))
            throw new InvalidDataException($"rope_scaling factor must be finite and positive (was {Factor}).");
        if (!IsFinitePositive(AttentionScaling))
            throw new InvalidDataException($"rope_scaling attention factor must be finite and positive (was {AttentionScaling}).");
    }

    /// <summary>
    /// ChatGLM's rotary encoding: only the first <paramref name="share"/> of each head is rotated, with the frequencies of a
    /// head of that width, and the rest carries no position.
    /// </summary>
    internal static RotaryScaling Partial(double share, int maxPositions) =>
        new(new JObject { ["rope_type"] = "partial", ["partial_rotary_factor"] = share }, maxPositions, null);

    private static bool IsFinitePositive(double value) => !double.IsNaN(value) && !double.IsInfinity(value) && value > 0;

    /// <summary>Restores a scaling from <see cref="Serialize"/>'s text.</summary>
    internal RotaryScaling(string serialized)
        : this(ParseSerialized(serialized, out int maxPositions, out int? configOriginal), maxPositions, configOriginal)
    {
    }

    /// <summary>The normalized rope type: <c>partial</c>, <c>linear</c>, <c>dynamic</c>, <c>yarn</c>, <c>llama3</c> or <c>longrope</c>.</summary>
    internal string RopeType { get; }

    /// <summary>The context-extension factor; for <c>partial</c>, the rotated share of each head.</summary>
    internal double Factor { get; }

    /// <summary>The config's <c>max_position_embeddings</c>.</summary>
    internal int MaxPositions { get; }

    /// <summary>The pretrained context the scaling extends.</summary>
    internal int OriginalMaxPositions { get; }

    /// <summary>Llama 3's <c>low_freq_factor</c>.</summary>
    internal double LowFrequencyFactor { get; }

    /// <summary>Llama 3's <c>high_freq_factor</c>.</summary>
    internal double HighFrequencyFactor { get; }

    /// <summary>YaRN's <c>beta_fast</c>.</summary>
    internal double BetaFast { get; }

    /// <summary>YaRN's <c>beta_slow</c>.</summary>
    internal double BetaSlow { get; }

    /// <summary>YaRN's <c>truncate</c>.</summary>
    internal bool Truncate { get; }

    /// <summary>An <c>attention_factor</c> the config states, or null.</summary>
    internal double? ExplicitAttentionFactor { get; }

    /// <summary>The factor transformers multiplies cos and sin by (<c>attention_scaling</c>).</summary>
    internal double AttentionScaling { get; }

    /// <summary>Whether the frequencies depend on the sequence length (LongRoPE and dynamic NTK).</summary>
    internal bool IsLengthDependent => RopeType == "longrope" || RopeType == "dynamic";

    /// <summary>
    /// The longest sequence whose frequencies equal those of a one-token sequence; <see cref="int.MaxValue"/> when the
    /// frequencies never depend on the length.
    /// </summary>
    internal int ShortRegimeLength => RopeType switch
    {
        "longrope" => OriginalMaxPositions,
        "dynamic" => MaxPositions,
        _ => int.MaxValue,
    };

    /// <summary>
    /// A key that is equal for two sequence lengths exactly when their frequencies are equal: 0 up to
    /// <see cref="ShortRegimeLength"/>; past it 1 for LongRoPE and the length itself for dynamic NTK.
    /// </summary>
    internal int FrequencyRegime(int sequenceLength)
    {
        if (sequenceLength <= ShortRegimeLength) return 0;
        return RopeType == "dynamic" ? sequenceLength : 1;
    }

    /// <summary>The inverse frequencies for a rotary dimension <paramref name="dim"/> over
    /// <paramref name="sequenceLength"/> positions.</summary>
    internal double[] InverseFrequencies(double theta, int dim, int sequenceLength)
    {
        switch (RopeType)
        {
            case "partial":
            {
                int rotated = (int)Math.Round(dim * Factor);
                if (rotated < 2 || rotated % 2 != 0)
                    throw new InvalidDataException($"partial_rotary_factor {Factor} of a head {dim} wide is {rotated}, not a positive even width.");
                // Frequency 0 leaves the remaining pairs unrotated.
                var frequencies = new double[dim / 2];
                RotaryFrequencies.Default(theta, rotated).CopyTo(frequencies, 0);
                return frequencies;
            }
            case "linear":
            {
                var frequencies = RotaryFrequencies.Default(theta, dim);
                for (int k = 0; k < frequencies.Length; k++) frequencies[k] /= Factor;
                return frequencies;
            }
            case "dynamic":
                return RotaryFrequencies.DynamicNtk(theta, dim, Factor, MaxPositions, sequenceLength);
            case "llama3":
                return RotaryFrequencies.Llama3(theta, dim, Factor, LowFrequencyFactor, HighFrequencyFactor, OriginalMaxPositions);
            case "yarn":
                return RotaryFrequencies.Yarn(theta, dim, Factor, OriginalMaxPositions, BetaFast, BetaSlow, Truncate);
            default: // longrope
            {
                var factors = sequenceLength > OriginalMaxPositions ? _longFactors : _shortFactors;
                if (factors is null || factors.Length != dim / 2)
                    throw new InvalidDataException(
                        $"longrope factors have {factors?.Length ?? 0} entries; the rotary dimension {dim} needs {dim / 2}.");
                return RotaryFrequencies.Default(theta, dim, factors);
            }
        }
    }

    /// <summary>The block as text (the config's fields plus the context lengths it was read with), for layer metadata.</summary>
    internal string Serialize() => _source.ToString(Newtonsoft.Json.Formatting.None);

    private static JObject ParseSerialized(string serialized, out int maxPositions, out int? configOriginal)
    {
        if (string.IsNullOrWhiteSpace(serialized))
            throw new ArgumentException("Serialized rope scaling must be non-empty.", nameof(serialized));
        var root = JObject.Parse(serialized);
        maxPositions = OptionalInt(root, MaxPositionsKey)
            ?? throw new InvalidDataException("Serialized rope scaling is missing its max_position_embeddings.");
        configOriginal = OptionalInt(root, ConfigOriginalMaxPositionsKey);
        root.Remove(MaxPositionsKey);
        root.Remove(ConfigOriginalMaxPositionsKey);
        return root;
    }

    private static double RequireFactor(double? factor)
    {
        if (factor is not double f)
            throw new InvalidDataException("rope_scaling requires a factor.");
        if (!IsFinitePositive(f))
            throw new InvalidDataException($"rope_scaling factor must be finite and positive (was {f}).");
        return f;
    }

    private static double[] ReadFactors(JObject ropeScaling, string key)
    {
        if (ropeScaling[key] is not JArray array || array.Count == 0)
            throw new InvalidDataException($"longrope rope_scaling requires a non-empty '{key}' list.");
        var factors = new double[array.Count];
        for (int k = 0; k < factors.Length; k++)
        {
            double value = (double)array[k];
            if (!IsFinitePositive(value))
                throw new InvalidDataException($"longrope '{key}[{k}]' must be finite and positive (was {value}).");
            factors[k] = value;
        }
        return factors;
    }

    private static int? OptionalInt(JObject root, string key)
    {
        var token = root[key];
        if (token is null || token.Type == JTokenType.Null) return null;
        return (int)token;
    }

    private static double? OptionalDouble(JObject root, string key)
    {
        var token = root[key];
        if (token is null || token.Type == JTokenType.Null) return null;
        return (double)token;
    }
}

/// <summary>
/// An attention layer whose RoPE can carry a <see cref="RotaryScaling"/>, so the scaling survives serialization,
/// cloning and the KV-cache rewrites.
/// </summary>
internal interface IRotaryScalingHost
{
    /// <summary>The scaling on the layer's RoPE, or null.</summary>
    RotaryScaling? RotaryScaling { get; }

    /// <summary>Rebuilds the layer's configured RoPE with <paramref name="scaling"/> (null for plain RoPE).</summary>
    void ConfigureRotaryScaling(RotaryScaling? scaling);
}
