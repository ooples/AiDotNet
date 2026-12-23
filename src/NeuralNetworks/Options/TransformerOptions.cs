using AiDotNet.Enums;
using AiDotNet.Models.Options;

namespace AiDotNet.NeuralNetworks.Options;

/// <summary>
/// Configuration options for the Transformer neural network.
/// </summary>
/// <remarks>
/// <para>
/// The sizes are in the <see cref="TransformerArchitecture{T}"/>; these options choose the variant. For the layout of the
/// original paper set <see cref="NormPlacement"/> to <see cref="TransformerNormPlacement.PostNorm"/>. For the layout of
/// PyTorch's <c>nn.Transformer</c> also set <see cref="UseFinalNorm"/> and <see cref="UseAttentionBias"/> to true.
/// </para>
/// <para>
/// With encoder and decoder layers and a task that turns one sequence into another (translation, sequence to sequence, speech
/// recognition, time-series forecasting) the model is an encoder-decoder. It trains on pairs of a source and a target
/// sequence, and writes the target step by step when it predicts.
/// </para>
/// </remarks>
public class TransformerOptions : NeuralNetworkOptions
{
    /// <summary>Creates options with their defaults.</summary>
    public TransformerOptions()
    {
    }

    /// <summary>Copies <paramref name="other"/>.</summary>
    /// <param name="other">The options to copy.</param>
    public TransformerOptions(TransformerOptions other) : base(other)
    {
        NormPlacement = other.NormPlacement;
        UseFinalNorm = other.UseFinalNorm;
        UseAttentionBias = other.UseAttentionBias;
        FeedForwardActivation = other.FeedForwardActivation;
        LayerNormEpsilon = other.LayerNormEpsilon;
        ShareEmbeddings = other.ShareEmbeddings;
        TieOutputWeights = other.TieOutputWeights;
        PadTokenId = other.PadTokenId;
        DecoderStartTokenId = other.DecoderStartTokenId;
        EndTokenId = other.EndTokenId;
        MaxTargetLength = other.MaxTargetLength;
        MaxGradNorm = other.MaxGradNorm;
    }

    /// <summary>
    /// Where the layer normalizations sit: before each sublayer (the default, which trains without a long warm-up), or after
    /// each residual sum, as in the original paper.
    /// </summary>
    public TransformerNormPlacement NormPlacement { get; set; } = TransformerNormPlacement.PreNorm;

    /// <summary>
    /// Whether each stack ends with a layer normalization. Null, the default, adds one with
    /// <see cref="TransformerNormPlacement.PreNorm"/>, whose output is otherwise not normalized, and none with
    /// <see cref="TransformerNormPlacement.PostNorm"/>. PyTorch's <c>nn.Transformer</c> always has them.
    /// </summary>
    public bool? UseFinalNorm { get; set; }

    /// <summary>
    /// Whether the query and value projections have a bias, as in PyTorch. A key bias would have no effect: it cancels in
    /// the softmax.
    /// </summary>
    public bool UseAttentionBias { get; set; }

    /// <summary>The activation between the two feed-forward layers.</summary>
    public ActivationFunction FeedForwardActivation { get; set; } = ActivationFunction.ReLU;

    /// <summary>The variance epsilon of the layer normalizations.</summary>
    public double LayerNormEpsilon { get; set; } = 1e-5;

    /// <summary>
    /// Whether an encoder-decoder embeds source and target tokens with one table, as in the original paper. Null, the default,
    /// shares it when both vocabularies have the same size.
    /// </summary>
    public bool? ShareEmbeddings { get; set; }

    /// <summary>
    /// Whether the output layer is the token embedding itself, as in the original paper: the target embedding of an
    /// encoder-decoder, or the only one of a language model. Null, the default, ties it for an encoder-decoder that writes
    /// tokens and not for the other models.
    /// </summary>
    public bool? TieOutputWeights { get; set; }

    /// <summary>
    /// The token that fills up shorter sequences of a batch. An encoder-decoder does not attend to it and leaves it out of the
    /// loss. Null, the default, treats every token as real.
    /// </summary>
    public int? PadTokenId { get; set; }

    /// <summary>The token an encoder-decoder starts every target with. It is not part of the training targets.</summary>
    public int DecoderStartTokenId { get; set; }

    /// <summary>
    /// The token that ends a target. Training targets should end with it. Null, the default, always writes
    /// <see cref="MaxTargetLength"/> tokens.
    /// </summary>
    public int? EndTokenId { get; set; }

    /// <summary>
    /// The most steps an encoder-decoder writes when it predicts; null, the default, stands for the architecture's maximum
    /// sequence length.
    /// </summary>
    public int? MaxTargetLength { get; set; }

    /// <summary>The norm the gradients of a step are scaled down to when they exceed it. 0, the default, never scales them.</summary>
    /// <remarks>
    /// The official training setup of the original Transformer does not clip; the learning rate's warmup keeps the first steps
    /// small. An optimizer of your own can clip as well: the smaller norm wins.
    /// </remarks>
    public double MaxGradNorm { get; set; }

    internal bool HasFinalNorm => UseFinalNorm ?? NormPlacement == TransformerNormPlacement.PreNorm;

    /// <summary>Refuses values that are invalid or that a model of this architecture would not use.</summary>
    internal void Validate<T>(TransformerArchitecture<T> architecture)
    {
        if (!Enum.IsDefined(typeof(TransformerNormPlacement), NormPlacement))
            throw Invalid(nameof(NormPlacement), $"has the unknown value {NormPlacement}");
        if (!(LayerNormEpsilon > 0) || double.IsInfinity(LayerNormEpsilon))
            throw Invalid(nameof(LayerNormEpsilon), "must be positive and finite");

        if (!(MaxGradNorm >= 0) || double.IsInfinity(MaxGradNorm))
            throw Invalid(nameof(MaxGradNorm), "must be 0 (no clipping) or a positive, finite norm");

        var defaults = new TransformerOptions();
        if (architecture.Layers is { Count: > 0 })
        {
            void Unused(string name, bool changed)
            {
                if (changed) throw Invalid(name, "has no effect on custom layers");
            }
            Unused(nameof(NormPlacement), NormPlacement != defaults.NormPlacement);
            Unused(nameof(UseFinalNorm), UseFinalNorm is not null);
            Unused(nameof(UseAttentionBias), UseAttentionBias);
            Unused(nameof(FeedForwardActivation), FeedForwardActivation != defaults.FeedForwardActivation);
            Unused(nameof(LayerNormEpsilon), LayerNormEpsilon != defaults.LayerNormEpsilon);
            Unused(nameof(TieOutputWeights), TieOutputWeights is not null);
        }

        if (architecture.Temperature != 1.0)
        {
            if (!(architecture.Temperature > 0) || double.IsInfinity(architecture.Temperature))
                throw new ArgumentException($"The architecture's Temperature must be positive and finite; got {architecture.Temperature}.", nameof(architecture));
            if (architecture.Layers is { Count: > 0 } || !architecture.WritesDistribution)
                throw new ArgumentException(
                    "The architecture's Temperature only applies to default layers that end in a softmax over classes or tokens.", nameof(architecture));
        }

        if (!architecture.IsEncoderDecoder)
        {
            void OnlyPairs(string name, bool set)
            {
                if (set) throw Invalid(name, "only applies to an encoder-decoder: encoder and decoder layers with a task that turns one sequence into another");
            }
            OnlyPairs(nameof(ShareEmbeddings), ShareEmbeddings is not null);
            OnlyPairs(nameof(PadTokenId), PadTokenId is not null);
            OnlyPairs(nameof(DecoderStartTokenId), DecoderStartTokenId != defaults.DecoderStartTokenId);
            OnlyPairs(nameof(EndTokenId), EndTokenId is not null);
            OnlyPairs(nameof(MaxTargetLength), MaxTargetLength is not null);
            if (TieOutputWeights == true && architecture.VocabularySize != architecture.OutputSize)
                throw Invalid(nameof(TieOutputWeights), $"needs one vocabulary, but it has {architecture.VocabularySize} tokens and the output {architecture.OutputSize}");
            return;
        }

        if (MaxTargetLength <= 0) throw Invalid(nameof(MaxTargetLength), "must be positive");
        if (!architecture.WritesTokens)
        {
            void OnlyTokens(string name, bool set)
            {
                if (set) throw Invalid(name, "only applies to a model that writes tokens");
            }
            OnlyTokens(nameof(ShareEmbeddings), ShareEmbeddings == true);
            OnlyTokens(nameof(TieOutputWeights), TieOutputWeights == true);
            OnlyTokens(nameof(PadTokenId), PadTokenId is not null);
            OnlyTokens(nameof(DecoderStartTokenId), DecoderStartTokenId != defaults.DecoderStartTokenId);
            OnlyTokens(nameof(EndTokenId), EndTokenId is not null);
            return;
        }
        if (ShareEmbeddings == true && architecture.VocabularySize != architecture.OutputSize)
            throw Invalid(nameof(ShareEmbeddings), $"needs vocabularies of one size, but the source has {architecture.VocabularySize} tokens and the target {architecture.OutputSize}");
        foreach (var (name, id) in new[] { (nameof(PadTokenId), PadTokenId), (nameof(DecoderStartTokenId), DecoderStartTokenId), (nameof(EndTokenId), EndTokenId) })
        {
            if (id is { } token && (token < 0 || token >= architecture.OutputSize))
                throw Invalid(name, $"is {token}, but the target vocabulary has {architecture.OutputSize} tokens");
        }
        if (PadTokenId is { } pad && pad == EndTokenId)
            throw Invalid(nameof(PadTokenId), "is also the end token, so the model could not learn when to stop");
    }

    private static ArgumentException Invalid(string name, string problem) => new($"{nameof(TransformerOptions)}: {name} {problem}.", "options");
}
