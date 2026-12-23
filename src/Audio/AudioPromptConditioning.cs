using AiDotNet.Diffusion.Conditioning;
using AiDotNet.Tensors.Engines;
using AiDotNet.Interfaces;

namespace AiDotNet.Audio;

/// <summary>
/// Turns a text prompt into a model's prompt-conditioning vector through a real text encoder (#3057).
/// </summary>
/// <remarks>
/// <para>
/// The prompt is tokenized by the conditioner's own tokenizer, run through its encoder, and pooled with the
/// conditioner's own pooling (CLIP's end-of-text token, mean pooling for T5, the last token for decoder LMs). Padding
/// is not encoded, so the pooling covers the prompt's tokens only. The pooled width must equal the model's prompt width: the check runs when the model is built and again on every call.
/// </para>
/// <para>
/// There is no fallback. Without a conditioner a prompt-conditioned call throws, naming the encoder the model's
/// reference implementation uses, because a made-up embedding would carry none of the prompt's meaning.
/// </para>
/// </remarks>
internal static class AudioPromptConditioning
{
    /// <summary>The width of the conditioner's pooled output.</summary>
    internal static int PooledWidth<T>(IConditioningModule<T> conditioner) =>
        conditioner is TextConditioningBase<T> text ? text.PooledEmbeddingDimension : conditioner.EmbeddingDimension;

    /// <summary>
    /// Checks a conditioner passed to a model's constructor: its pooled width must equal the model's prompt width.
    /// </summary>
    internal static void Validate<T>(IConditioningModule<T>? conditioner, int promptWidth, string widthSetting, string model)
    {
        if (conditioner is null) return;
        // A composite conditioner encodes the prompt with one encoder and pools with another (DualTextConditioner: T5
        // then CLIP; TripleTextConditioner: all three, then both CLIPs). Even when the widths agree (CLIP ViT-L/14 and T5-Base are
        // both 768 wide) the pooled vector would be CLIP's projection of T5's last state, which is neither encoder's
        // prompt embedding, and no width check can tell. A conditioner outside TextConditioningBase is refused too: only
        // TextConditioningBase can tokenize a prompt without its padding (TokenizeContent), and IConditioningModule's
        // Tokenize pads to the maximum length with no attention mask, so pooling would read padding.
        if (conditioner is not TextConditioningBase<T>)
        {
            throw new ArgumentException(
                $"{model} needs a single text encoder (a TextConditioningBase such as CLIPTextConditioner or " +
                $"T5TextConditioner), but was given {conditioner.GetType().Name}. A DualTextConditioner or " +
                "TripleTextConditioner encodes with several encoders and pools with CLIP, so its pooled embedding belongs to " +
                "none of them; pass the single text encoder you intend instead.",
                nameof(conditioner));
        }

        if (conditioner.ConditioningType != ConditioningType.Text)
        {
            throw new ArgumentException(
                $"{model} needs a text conditioner for its prompt, but the one given encodes {conditioner.ConditioningType}.",
                nameof(conditioner));
        }

        int width = PooledWidth(conditioner);
        if (width != promptWidth)
        {
            throw new ArgumentException(
                $"{model}'s text conditioner produces {width}-wide embeddings, but {widthSetting} is {promptWidth}. " +
                $"Set {widthSetting} to {width}, or use a conditioner of width {promptWidth}.",
                nameof(conditioner));
        }
    }

    /// <summary>
    /// Encodes <paramref name="prompt"/> into a <c>[promptWidth]</c> vector.
    /// </summary>
    /// <param name="engine">The engine for the reshape.</param>
    /// <param name="conditioner">The model's text conditioner, or null when none was configured.</param>
    /// <param name="prompt">The prompt.</param>
    /// <param name="promptWidth">The model's prompt width.</param>
    /// <param name="model">The model's name, for errors.</param>
    /// <param name="reference">The text encoder the model's reference implementation uses, for the missing-encoder error.</param>
    internal static Tensor<T> Encode<T>(IEngine engine, IConditioningModule<T>? conditioner, string prompt, int promptWidth,
        string model, string reference)
    {
        if (prompt is null) throw new ArgumentNullException(nameof(prompt));
        if (conditioner is null)
        {
            throw new InvalidOperationException(
                $"{model} has no text conditioner, so it cannot encode a prompt. Pass one to the constructor " +
                $"(textConditioner); the reference implementation uses {reference}.");
        }

        // Only the prompt's real tokens are encoded, which is what masking the padding computes: last-token pooling
        // then reads the last prompt token instead of padding, and mean pooling averages the prompt tokens only.
        if (conditioner is not TextConditioningBase<T> text)
        {
            throw new InvalidOperationException(
                $"{model}'s conditioner {conditioner.GetType().Name} is not a single text encoder (TextConditioningBase), " +
                "so the prompt cannot be tokenized without its padding.");
        }

        var tokenIds = text.TokenizeContent(prompt) ?? text.Tokenize(prompt);
        var hidden = conditioner.EncodeText(tokenIds);
        if (hidden.Shape.Length == 2)
        {
            hidden = engine.Reshape(hidden, new[] { 1, hidden.Shape[0], hidden.Shape[1] });
        }

        var pooled = conditioner.GetPooledEmbedding(hidden);
        if (pooled.Length != promptWidth)
        {
            throw new InvalidOperationException(
                $"{model}'s text conditioner returned a {pooled.Length}-element pooled embedding; the prompt width is {promptWidth}.");
        }

        return engine.Reshape(pooled, new[] { promptWidth });
    }
}
