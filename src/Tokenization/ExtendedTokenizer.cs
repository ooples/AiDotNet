using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.Tokenization;

/// <summary>
/// A tokenizer with a model's own tokens after its vocabulary, as Hugging Face's <c>add_tokens(…, special_tokens=True)</c>
/// adds them: each is found in text before the tokenizer sees the rest, and decodes to its text.
/// </summary>
internal sealed class ExtendedTokenizer : ITokenizer
{
    private readonly IReadOnlyList<string> _own;
    private readonly Dictionary<string, int> _ids;
    private readonly int _firstId;

    // The added tokens' first characters and their lengths, longest first: some models add tens of thousands of them.
    private readonly HashSet<char> _firstCharacters;
    private readonly int[] _lengths;

    /// <param name="inner">The tokenizer.</param>
    /// <param name="own">The added tokens, in the order of their ids.</param>
    /// <param name="firstId">The first added token's id; the tokenizer's own ids are below it.</param>
    public ExtendedTokenizer(ITokenizer inner, IReadOnlyList<string> own, int firstId)
    {
        if (own.Count == 0 || own.Any(string.IsNullOrEmpty) || own.Distinct().Count() != own.Count)
            throw new ArgumentException("The added tokens must be different, non-empty texts.", nameof(own));
        if (inner.VocabularySize > firstId)
            throw new InvalidOperationException($"The tokenizer has {inner.VocabularySize} tokens, but the model reads {firstId} besides its own.");
        Inner = inner;
        _own = own;
        _firstId = firstId;
        _firstCharacters = new HashSet<char>(own.Select(token => token[0]));
        _lengths = own.Select(token => token.Length).Distinct().OrderByDescending(length => length).ToArray();
        _ids = own.Select((token, i) => (token, i)).ToDictionary(e => e.token, e => firstId + e.i);
        var all = inner.Vocabulary.TokenToId.ToDictionary(e => e.Key, e => e.Value);
        foreach (var entry in _ids) all[entry.Key] = entry.Value;
        Vocabulary = new Vocabulary.Vocabulary(all, inner.SpecialTokens.UnkToken);
    }

    /// <summary>The tokenizer without the added tokens.</summary>
    public ITokenizer Inner { get; }

    public IVocabulary Vocabulary { get; }

    public SpecialTokens SpecialTokens => Inner.SpecialTokens;

    public int VocabularySize => _firstId + _own.Count;

    public TokenizationResult Encode(string text, EncodingOptions? options = null)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        var pieces = Pieces(text);
        if (pieces.All(piece => !_ids.ContainsKey(piece))) return Inner.Encode(text, options);
        if (options is { AddSpecialTokens: true } or null)
            throw new NotSupportedException("Text with a model's own tokens is encoded without the tokenizer's special tokens: set AddSpecialTokens to false.");
        if (options.Padding || options.Truncation || options.ReturnOffsets)
            throw new NotSupportedException("Text with a model's own tokens is encoded without padding, truncation and offsets.");
        var ids = new List<int>();
        foreach (var piece in pieces)
            if (_ids.TryGetValue(piece, out int id)) ids.Add(id);
            else ids.AddRange(Inner.Encode(piece, options).TokenIds);
        return new TokenizationResult { TokenIds = ids, Tokens = ConvertIdsToTokens(ids), AttentionMask = Enumerable.Repeat(1, ids.Count).ToList() };
    }

    // The text cut at the added tokens; at one place the longest token counts.
    private List<string> Pieces(string text)
    {
        var pieces = new List<string>();
        int start = 0;
        for (int at = 0; at < text.Length;)
        {
            string? found = _firstCharacters.Contains(text[at])
                ? _lengths.Where(length => at + length <= text.Length).Select(length => text.Substring(at, length)).FirstOrDefault(_ids.ContainsKey)
                : null;
            if (found is null)
            {
                at++;
                continue;
            }
            if (at > start) pieces.Add(text.Substring(start, at - start));
            pieces.Add(found);
            start = at += found.Length;
        }
        if (start < text.Length) pieces.Add(text.Substring(start));
        return pieces;
    }

    public List<TokenizationResult> EncodeBatch(List<string> texts, EncodingOptions? options = null) => texts.Select(text => Encode(text, options)).ToList();

    public string Decode(List<int> tokenIds, bool skipSpecialTokens = true)
    {
        var text = new System.Text.StringBuilder();
        var run = new List<int>();
        void End()
        {
            if (run.Count > 0) text.Append(Inner.Decode(run, skipSpecialTokens));
            run = new List<int>();
        }
        foreach (int id in tokenIds)
        {
            if (id < _firstId || id >= VocabularySize)
            {
                run.Add(id);
                continue;
            }
            End();
            text.Append(_own[id - _firstId]);
        }
        End();
        return text.ToString();
    }

    public List<string> DecodeBatch(List<List<int>> tokenIdsBatch, bool skipSpecialTokens = true) =>
        tokenIdsBatch.Select(ids => Decode(ids, skipSpecialTokens)).ToList();

    public List<string> Tokenize(string text) =>
        Pieces(text).SelectMany(piece => _ids.ContainsKey(piece) ? new List<string> { piece } : Inner.Tokenize(piece)).ToList();

    public List<int> ConvertTokensToIds(List<string> tokens) =>
        tokens.Select(token => _ids.TryGetValue(token, out int id) ? id : Inner.ConvertTokensToIds(new List<string> { token })[0]).ToList();

    public List<string> ConvertIdsToTokens(List<int> ids) =>
        ids.Select(id => id >= _firstId && id < VocabularySize ? _own[id - _firstId] : Inner.ConvertIdsToTokens(new List<int> { id })[0]).ToList();
}
