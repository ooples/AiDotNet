using AiDotNet.Validation;

namespace AiDotNet.Tokenization.Algorithms;

/// <summary>
/// A token a tokenizer repository adds to a SentencePiece model, with the id the repository assigns it (an entry of a
/// <c>tokenizer_config.json</c>'s <c>added_tokens_decoder</c>).
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Some repositories add whole-word tokens (task markers, sentinels) after the learned
/// pieces. Each has a fixed number the pretrained model was trained with, so it is kept exactly.</para>
/// </remarks>
/// <example>
/// <code>
/// var marker = new SentencePieceAddedToken("&lt;task_a&gt;", 32100, special: true);
/// </code>
/// </example>
public sealed class SentencePieceAddedToken
{
    /// <summary>Creates an added token.</summary>
    /// <param name="content">The token's text.</param>
    /// <param name="id">The id the repository assigns it.</param>
    /// <param name="special">Whether it is a special token (removed when decoding with <c>skipSpecialTokens</c>).</param>
    public SentencePieceAddedToken(string content, int id, bool special)
    {
        Guard.NotNull(content);
        Content = content;
        Id = id;
        Special = special;
    }

    /// <summary>Gets the token's text.</summary>
    public string Content { get; }

    /// <summary>Gets the id the repository assigns the token.</summary>
    public int Id { get; }

    /// <summary>Gets whether the token is special.</summary>
    public bool Special { get; }
}
