using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>
/// Options for <see cref="Flux1Model{T}"/>: the shared diffusion options plus the transformer and the length of the prompt.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults are the published model. Set <see cref="Transformer"/> to build a smaller one or to
/// load trained weights.</para>
/// </remarks>
public class FluxOptions<T> : DiffusionModelOptions<T>
{
    private int? _t5SequenceLength;

    /// <summary>Initializes the options with the model's defaults.</summary>
    public FluxOptions()
    {
        TrainTimesteps = 1000;
        BetaStart = 0.0001;
        BetaEnd = 1.0;
        BetaSchedule = BetaSchedule.Linear;
    }

    /// <summary>
    /// Copies every diffusion option of <paramref name="other"/>, and the FLUX.1 settings when it has them.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public FluxOptions(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        if (other is not FluxOptions<T> options) return;
        T5SequenceLength = options.T5SequenceLength;
        Transformer = options.Transformer is { } transformer ? new FluxTransformerOptions(transformer) : null;
    }

    /// <summary>
    /// The transformer to build. Null, the default, is the published network of the model's variant. The sizes in the shared
    /// predictor options, where set, apply on top.
    /// </summary>
    /// <remarks>It has no effect on a predictor passed to the model's constructor.</remarks>
    public FluxTransformerOptions? Transformer { get; set; }

    /// <summary>
    /// The number of T5 tokens a prompt is padded or cut to. Null, the default, is the variant's: 256 for FLUX.1 [schnell] and
    /// 512 for the others (black-forest-labs/flux, src/flux/cli.py).
    /// </summary>
    /// <remarks>It applies to a <see cref="Conditioning.DualTextConditioner{T}"/>; T5's own option applies outside this model.</remarks>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    public int? T5SequenceLength
    {
        get => _t5SequenceLength;
        set => _t5SequenceLength = value is null or > 0
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "The T5 sequence length must be positive.");
    }

    /// <summary>The conditioner a model uses: a <see cref="Conditioning.DualTextConditioner{T}"/> with its prompt length applied.</summary>
    internal static AiDotNet.Interfaces.IConditioningModule<T>? Apply(
        AiDotNet.Interfaces.IConditioningModule<T>? conditioner, DiffusionModelOptions<T>? options, bool schnell) =>
        conditioner is Conditioning.DualTextConditioner<T> dual
            ? dual.With((options as FluxOptions<T>)?.T5SequenceLength ?? (schnell ? 256 : 512))
            : conditioner;
}
