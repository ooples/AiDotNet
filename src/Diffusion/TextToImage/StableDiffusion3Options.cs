using AiDotNet.Attributes;
using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>
/// Options for <see cref="StableDiffusion3Model{T}"/> and <see cref="StableDiffusion35Model{T}"/>: the shared diffusion
/// options plus the transformer and which text encoders are used.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// The model was trained with each text encoder's output replaced by zeros part of the time (Esser et al. 2024, B.3), so it
/// can run with any subset of the three. The settings apply when the conditioner is a
/// <see cref="Conditioning.TripleTextConditioner{T}"/>; at least one encoder is needed.
/// </para>
/// <para>
/// <b>For Beginners:</b> T5 is by far the largest of the three text encoders. Turning it off saves a lot of memory and mostly
/// costs quality on long prompts and on writing inside the picture.
/// </para>
/// </remarks>
public class StableDiffusion3Options<T> : DiffusionModelOptions<T>
{
    private int _t5SequenceLength = 256;

    /// <summary>Initializes the options with the model's defaults.</summary>
    public StableDiffusion3Options()
    {
        TrainTimesteps = 1000;
        BetaStart = 0.0001;
        BetaEnd = 1.0;
        BetaSchedule = BetaSchedule.Linear;
    }

    /// <summary>
    /// Copies every diffusion option of <paramref name="other"/>, and the text encoder settings when it has them.
    /// </summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public StableDiffusion3Options(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        if (other is not StableDiffusion3Options<T> options) return;
        UseClipL = options.UseClipL;
        UseClipG = options.UseClipG;
        UseT5 = options.UseT5;
        T5SequenceLength = options.T5SequenceLength;
        Transformer = options.Transformer is { } transformer ? new MMDiTOptions(transformer) : null;
    }

    /// <summary>Whether the first text encoder, CLIP ViT-L/14, is used. Default: true.</summary>
    [PaperDefault(true, Source = "Esser et al. 2024, Fig. 2: the caption is encoded by CLIP-L/14, CLIP-G/14 and T5 XXL.")]
    public bool UseClipL { get; set; } = true;

    /// <summary>Whether the second text encoder, OpenCLIP ViT-bigG/14, is used. Default: true.</summary>
    [PaperDefault(true, Source = "Esser et al. 2024, Fig. 2: the caption is encoded by CLIP-L/14, CLIP-G/14 and T5 XXL.")]
    public bool UseClipG { get; set; } = true;

    /// <summary>Whether the third text encoder, T5-XXL, is used. Default: true.</summary>
    [PaperDefault(true, Source = "Esser et al. 2024, Fig. 2: the caption is encoded by CLIP-L/14, CLIP-G/14 and T5 XXL.")]
    public bool UseT5 { get; set; } = true;

    /// <summary>
    /// The number of T5 tokens a prompt is padded or cut to. Default: 256. T5's own option applies outside this model; an
    /// encoder of another type keeps its own length.
    /// </summary>
    /// <exception cref="ArgumentOutOfRangeException">The value is not positive.</exception>
    [PaperDefault(256, Source = "diffusers StableDiffusion3Pipeline.__call__: max_sequence_length = 256")]
    public int T5SequenceLength
    {
        get => _t5SequenceLength;
        set => _t5SequenceLength = value > 0
            ? value
            : throw new ArgumentOutOfRangeException(nameof(value), value, "The T5 sequence length must be positive.");
    }

    /// <summary>
    /// The transformer to build. Null, the default, is the published network of the model's variant. The sizes in the shared
    /// predictor options, where set, apply on top.
    /// </summary>
    /// <remarks>It has no effect on a predictor passed to the model's constructor.</remarks>
    public MMDiTOptions? Transformer { get; set; }

    /// <summary>The conditioner a model uses: a <see cref="Conditioning.TripleTextConditioner{T}"/> with these settings applied.</summary>
    internal AiDotNet.Interfaces.IConditioningModule<T>? Apply(AiDotNet.Interfaces.IConditioningModule<T>? conditioner) =>
        conditioner is Conditioning.TripleTextConditioner<T> triple ? triple.With(UseClipL, UseClipG, UseT5, T5SequenceLength) : conditioner;
}
