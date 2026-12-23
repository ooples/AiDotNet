using AiDotNet.Diffusion.NoisePredictors;
using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.Diffusion.TextToImage;

/// <summary>Options for <see cref="Flux2Model{T}"/>: the shared diffusion options plus the transformer.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> The defaults are the published model. Set <see cref="Transformer"/> to build a smaller one or to
/// load trained weights.</para>
/// </remarks>
public class Flux2Options<T> : DiffusionModelOptions<T>
{
    /// <summary>Initializes the options with the model's defaults.</summary>
    public Flux2Options()
    {
        TrainTimesteps = 1000;
        BetaStart = 0.0001;
        BetaEnd = 1.0;
        BetaSchedule = BetaSchedule.Linear;
    }

    /// <summary>Copies every diffusion option of <paramref name="other"/>, and the transformer when it has one.</summary>
    /// <param name="other">The options to copy.</param>
    /// <exception cref="ArgumentNullException"><paramref name="other"/> is null.</exception>
    public Flux2Options(DiffusionModelOptions<T> other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        Transformer = (other as Flux2Options<T>)?.Transformer is { } transformer ? new Flux2TransformerOptions(transformer) : null;
    }

    /// <summary>
    /// The transformer to build. Null, the default, is the published network of the model's variant. The sizes in the shared
    /// predictor options, where set, apply on top.
    /// </summary>
    /// <remarks>It has no effect on a predictor passed to the model's constructor.</remarks>
    public Flux2TransformerOptions? Transformer { get; set; }
}
