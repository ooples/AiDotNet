using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Tokenization;

/// <summary>
/// Stands in for the tokenizer of a model that was built without one. The model still works on token ids; the first
/// use of text throws and says how to pass a tokenizer.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> A language model only understands the numbers its own tokenizer produces. Any other
/// numbering gives results that look normal and mean nothing, so this type stops with an explanation instead.
/// </para>
/// </remarks>
internal sealed class MissingTokenizer : ITokenizer
{
    private readonly string _message;

    /// <param name="pretrainedName">The Hugging Face name of a tokenizer that fits, or null when there is none.</param>
    public MissingTokenizer(string? pretrainedName)
    {
        string source = pretrainedName is null
            ? "one trained on your own text, for example with WordPieceTokenizer.Train(...)"
            : $"the one your weights were trained with, for example AutoTokenizer.FromPretrained(\"{pretrainedName}\")";
        _message = "This model has no tokenizer, so it cannot read or write text. Pass a tokenizer to the model's " +
                   $"constructor or options: {source}. Token ids still work without one.";
    }

    private InvalidOperationException Missing() => new(_message);

    /// <inheritdoc/>
    public IVocabulary Vocabulary => throw Missing();

    /// <inheritdoc/>
    public SpecialTokens SpecialTokens => throw Missing();

    /// <inheritdoc/>
    public int VocabularySize => throw Missing();

    /// <inheritdoc/>
    public TokenizationResult Encode(string text, EncodingOptions? options = null) => throw Missing();

    /// <inheritdoc/>
    public List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null) => throw Missing();

    /// <inheritdoc/>
    public string Decode(List<int> tokenIds, bool skipSpecialTokens = true) => throw Missing();

    /// <inheritdoc/>
    public List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true) => throw Missing();

    /// <inheritdoc/>
    public List<string> Tokenize(string text) => throw Missing();

    /// <inheritdoc/>
    public List<int> ConvertTokensToIds(List<string> tokens) => throw Missing();

    /// <inheritdoc/>
    public List<string> ConvertIdsToTokens(List<int> ids) => throw Missing();
}
