using AiDotNet.Attributes;
using AiDotNet.Enums;
using AiDotNet.Interfaces;

namespace AiDotNet.Diffusion.NoisePredictors;

/// <summary>The transformer of FLUX.2 (Black Forest Labs), which predicts the flow of an image latent.</summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Like FLUX.1's it runs joint blocks, in which text and image have weights of their own, and then single-stream blocks over
/// both. It differs in that no layer has a bias, all joint blocks share one modulation per stream and all single-stream blocks
/// one more, the feed-forward networks are gated (SwiGLU), the words are turned by their place in the text, and there is no
/// pooled text. <see cref="Flux2TransformerOptions"/> sets every size.
/// </para>
/// <para>
/// <b>For Beginners:</b> The network lets the words and the picture talk to each other, first in two lanes and then in one. It
/// gets a noisy picture and answers in which direction the clean one lies.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// var predictor = new Flux2TransformerPredictor&lt;float&gt;(new Flux2TransformerOptions(Flux2Variant.Klein4B));
/// var noisyLatent = Tensor&lt;float&gt;.CreateRandom(new[] { 1, 32, 32, 32 });
/// var predicted = predictor.PredictNoise(noisyLatent, timestep: 500);
/// </code>
/// </example>
[ModelDomain(ModelDomain.Generative)]
[ModelCategory(ModelCategory.Diffusion)]
[ModelCategory(ModelCategory.Transformer)]
[ModelTask(ModelTask.Denoising)]
[ModelTask(ModelTask.TextToImage)]
[ModelComplexity(ModelComplexity.VeryHigh)]
[ModelInput(typeof(Tensor<>), typeof(Tensor<>))]
[ResearchPaper("FLUX.2", "https://github.com/black-forest-labs/flux2")]
public class Flux2TransformerPredictor<T> : MMDiTNoisePredictor<T>
{
    // Read when the predictor is copied.
    private readonly Flux2TransformerOptions _options;

    /// <summary>Initializes the network of <paramref name="options"/>.</summary>
    /// <param name="options">The network to build; copied, so later changes have no effect.</param>
    /// <param name="lossFunction">The training loss. Null uses the mean squared error.</param>
    /// <param name="seed">Seed of the random numbers. Null uses the options' seed.</param>
    /// <exception cref="ArgumentNullException"><paramref name="options"/> is null.</exception>
    /// <exception cref="ArgumentException">The options do not describe a network.</exception>
    /// <exception cref="InvalidDataException">The published weights lack a tensor of this network, hold another shape, or hold
    /// a tensor this network has no place for.</exception>
    public Flux2TransformerPredictor(Flux2TransformerOptions options, ILossFunction<T>? lossFunction = null, int? seed = null)
        : base((options ?? throw new ArgumentNullException(nameof(options))).Network(), options.Design(), lossFunction, seed)
    {
        _options = new Flux2TransformerOptions(options);
    }

    /// <summary>Predicts the noise with a guidance scale in place of <see cref="Flux2TransformerOptions.GuidanceScale"/>.</summary>
    /// <param name="noisySample">The noisy latent, <c>[batch, channels, height, width]</c>.</param>
    /// <param name="timestep">The timestep.</param>
    /// <param name="conditioning">The text states, <c>[batch, tokens, ContextDimension]</c>.</param>
    /// <param name="guidanceScale">The scale the network embeds.</param>
    /// <returns>The prediction, shaped like the latent.</returns>
    /// <exception cref="InvalidOperationException">The network reads no guidance scale.</exception>
    /// <exception cref="ArgumentOutOfRangeException"><paramref name="guidanceScale"/> is not a finite number.</exception>
    public Tensor<T> PredictNoise(Tensor<T> noisySample, int timestep, Tensor<T> conditioning, double guidanceScale)
    {
        if (double.IsNaN(guidanceScale) || double.IsInfinity(guidanceScale))
            throw new ArgumentOutOfRangeException(nameof(guidanceScale), guidanceScale, "The guidance scale must be finite.");
        using var guidance = BeginGuidance(guidanceScale) ?? throw new InvalidOperationException(
            "This network reads no guidance scale (Flux2TransformerOptions.UseGuidanceEmbedding is false).");
        return PredictNoise(noisySample, timestep, conditioning);
    }
}
