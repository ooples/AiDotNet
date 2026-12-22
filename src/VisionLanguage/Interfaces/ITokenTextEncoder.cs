namespace AiDotNet.VisionLanguage.Interfaces;

/// <summary>
/// A text encoder that returns one feature vector per token together with the attention mask, rather than one pooled
/// embedding per text.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
/// <remarks>
/// <para>
/// Grounding and referring models (UNINEXT, GLIP) fuse every token of a prompt with the image and score objects against
/// individual tokens, so they need the encoder's per-token hidden states and which of them are real tokens rather than
/// padding. A model that receives an <see cref="ITextEncoder{T}"/> that also implements this interface uses the token
/// features; otherwise it falls back to the pooled embedding.
/// </para>
/// <para>
/// <b>For Beginners:</b> A sentence is split into tokens (word pieces). This interface gives you a vector for each token
/// instead of one vector for the whole sentence, plus a mask that is 1 for real tokens and 0 for padding.
/// </para>
/// </remarks>
/// <example>
/// <code>
/// using AiDotNet.VisionLanguage.Encoders;
/// using AiDotNet.VisionLanguage.Interfaces;
///
/// ITokenTextEncoder&lt;float&gt; encoder = new BertTextEncoder&lt;float&gt;(new BertTextEncoderOptions());
/// var (tokens, mask) = encoder.EncodeTokens("the man in the red shirt");
/// // tokens: [MaxLength, Hidden]; mask: [MaxLength], 1 for [CLS], the words and [SEP], 0 for padding.
/// </code>
/// </example>
public interface ITokenTextEncoder<T>
{
    /// <summary>
    /// Encodes a text into per-token features and its attention mask.
    /// </summary>
    /// <param name="text">The text to encode.</param>
    /// <returns>The token features <c>[L, D]</c> and the attention mask <c>[L]</c> (1 for a real token, 0 for
    /// padding). The tokens are laid out as BERT's: the classification token first, the text's tokens, the separator
    /// token, then padding; models read the classification token and the words by position.</returns>
    (Tensor<T> tokens, Tensor<T> mask) EncodeTokens(string text);
}
