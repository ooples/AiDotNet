using System;
using System.Collections.Generic;
using System.Linq;
using AiDotNet.Tokenization.Core;
using AiDotNet.Tokenization.Models;
using AiDotNet.Validation;

namespace AiDotNet.Tokenization.Algorithms;

/// <summary>
/// An <see cref="Interfaces.ITokenizer"/> over a pretrained SentencePiece <c>.model</c> (such as T5's
/// <c>spiece.model</c>), segmenting exactly as the reference library does and numbering the pieces with the model's own
/// ids, so a pretrained encoder reads the ids it was trained on.
/// </summary>
/// <remarks>
/// <para>
/// This is the tokenizer a Hugging Face repository describes with a SentencePiece model and a
/// <c>tokenizer_config.json</c> but no <c>tokenizer.json</c> -- the "slow" tokenizer of T5, T5 v1.1 and mT5. It adds
/// only an optional beginning- and end-of-sequence token, so families that wrap the text in <c>[CLS]</c>/<c>[SEP]</c>
/// (ALBERT, XLNet) need their own formatting.
/// Special strings (end-of-sequence, padding, unknown, the additional special tokens and T5's sentinels) in the text map
/// straight to their ids; the text between them is segmented on its own, as the Hugging Face slow tokenizer splits it.
/// </para>
/// <para>
/// T5's sentinels <c>&lt;extra_id_N&gt;</c> are not pieces of the model: they follow it, numbered downward, so with
/// 32,000 pieces and 100 extra ids <c>&lt;extra_id_0&gt;</c> is 32099 and <c>&lt;extra_id_99&gt;</c> is 32000.
/// </para>
/// <para><b>For Beginners:</b> A SentencePiece model is a learned list of word pieces with scores. This class splits text
/// into the best-scoring sequence of those pieces and turns them into the numbers a model expects.</para>
/// </remarks>
/// <example>
/// <code>
/// var model = new SentencePieceModel(File.ReadAllBytes("spiece.model"));
/// var tokenizer = new SentencePieceModelTokenizer(model, SpecialTokens.T5(), extraIds: 100, appendEos: true);
/// var ids = tokenizer.Encode("A cat sitting on a couch").TokenIds;
/// </code>
/// </example>
public class SentencePieceModelTokenizer : TokenizerBase
{
    private readonly SentencePieceModel _model;
    private readonly bool _prependBos;
    private readonly bool _appendEos;
    private readonly string[] _specialStrings;
    private readonly HashSet<string> _specialStringSet;

    /// <summary>
    /// Creates a tokenizer over <paramref name="model"/>.
    /// </summary>
    /// <param name="model">The SentencePiece model.</param>
    /// <param name="specialTokens">The special token strings. Empty strings mark tokens the model does not use.</param>
    /// <param name="extraIds">The number of T5-style <c>&lt;extra_id_N&gt;</c> sentinels numbered after the pieces.</param>
    /// <param name="prependBos">Whether an encoding with special tokens starts with the beginning-of-sequence token.</param>
    /// <param name="appendEos">Whether an encoding with special tokens ends with the end-of-sequence token (T5 does).</param>
    /// <param name="addedTokens">
    /// Added tokens with the ids their repository assigns (a <c>tokenizer_config.json</c>'s
    /// <c>added_tokens_decoder</c>). Each keeps its id and is matched as a whole string; the special ones are removed
    /// when decoding with <c>skipSpecialTokens</c>. Special strings with no id here are numbered after the model.
    /// </param>
    public SentencePieceModelTokenizer(
        SentencePieceModel model,
        SpecialTokens specialTokens,
        int extraIds = 0,
        bool prependBos = false,
        bool appendEos = false,
        IReadOnlyList<SentencePieceAddedToken>? addedTokens = null)
        : base(
            BuildVocabulary(model, specialTokens, extraIds, addedTokens),
            WithGeneratedSpecialTokens(specialTokens, extraIds, addedTokens))
    {
        Guard.NotNull(model);
        _model = model;
        ExtraIds = extraIds;
        FirstFreeId = Vocabulary.TokenToId.Values.Max() + 1;
        VocabularyFingerprint = TokenizerState.Fingerprint(Vocabulary, FirstFreeId);
        InitialSpecialTokens = new SpecialTokens
        {
            UnkToken = specialTokens.UnkToken, PadToken = specialTokens.PadToken, ClsToken = specialTokens.ClsToken,
            SepToken = specialTokens.SepToken, MaskToken = specialTokens.MaskToken, BosToken = specialTokens.BosToken,
            EosToken = specialTokens.EosToken, AdditionalSpecialTokens = new List<string>(specialTokens.AdditionalSpecialTokens),
        };
        AddedTokens = addedTokens?.ToArray() ?? Array.Empty<SentencePieceAddedToken>();
        _prependBos = prependBos;
        _appendEos = appendEos;
        // Longest first, so a special string that is a prefix of another is not matched in its place.
        _specialStrings = SpecialTokens.GetAllSpecialTokens()
            .Concat((addedTokens ?? Array.Empty<SentencePieceAddedToken>()).Select(t => t.Content))
            .Where(s => s.Length > 0)
            .Distinct(StringComparer.Ordinal)
            .OrderByDescending(s => s.Length)
            .ToArray();
        _specialStringSet = new HashSet<string>(_specialStrings, StringComparer.Ordinal);
    }

    /// <summary>Gets the SentencePiece model this tokenizer segments with.</summary>
    public SentencePieceModel Model => _model;

    // What a saved model records besides the SentencePiece model.
    internal int ExtraIds { get; }
    internal int FirstFreeId { get; }
    internal ulong VocabularyFingerprint { get; }
    internal SpecialTokens InitialSpecialTokens { get; }
    internal IReadOnlyList<SentencePieceAddedToken> AddedTokens { get; }
    internal bool PrependBos => _prependBos;
    internal bool AppendEos => _appendEos;

    /// <inheritdoc />
    public override List<string> Tokenize(string text)
    {
        Guard.NotNull(text);
        var tokens = new List<string>();
        int position = 0;
        for (int i = 0; i < text.Length; i++)
        {
            string? special = SpecialAt(text, i);
            if (special is null) continue;
            AddPieces(tokens, text.Substring(position, i - position));
            tokens.Add(special);
            position = i + special.Length;
            i = position - 1;
        }
        AddPieces(tokens, text.Substring(position));
        return tokens;
    }

    /// <inheritdoc />
    protected override int SpecialTokensAddedCount =>
        (_prependBos && !string.IsNullOrEmpty(SpecialTokens.BosToken) ? 1 : 0)
        + (_appendEos && !string.IsNullOrEmpty(SpecialTokens.EosToken) ? 1 : 0);

    /// <inheritdoc />
    /// <remarks>An empty prompt still encodes to its special tokens, as the Hugging Face tokenizer gives T5's
    /// unconditional input <c>&lt;/s&gt;</c>.</remarks>
    protected override bool EncodesEmptyText => SpecialTokensAddedCount > 0;

    /// <inheritdoc />
    protected override List<string> AddSpecialTokensToSequence(List<string> tokens)
    {
        var result = new List<string>(tokens.Count + 2);
        if (_prependBos && !string.IsNullOrEmpty(SpecialTokens.BosToken))
            result.Add(SpecialTokens.BosToken);
        result.AddRange(tokens);
        // As the Hugging Face T5 tokenizer: the end-of-sequence token is appended unless the text already ends with it.
        if (_appendEos && !string.IsNullOrEmpty(SpecialTokens.EosToken)
            && (result.Count == 0 || result[result.Count - 1] != SpecialTokens.EosToken))
            result.Add(SpecialTokens.EosToken);
        return result;
    }

    /// <inheritdoc />
    protected override string CleanupTokens(List<string> tokens)
    {
        // Runs of model pieces decode through the model (which reads "▁" as a space and drops the dummy prefix);
        // special strings that were kept are written as they are.
        var text = new System.Text.StringBuilder();
        var run = new List<int>();
        foreach (var token in tokens)
        {
            int id = Vocabulary.GetTokenId(token);
            // A special or added string is written as it is, even when the model holds it as a control piece (which
            // the model's own decoder drops).
            if (!_specialStringSet.Contains(token) && id >= 0 && id < _model.Count)
            {
                run.Add(id);
                continue;
            }
            text.Append(_model.Decode(run));
            run.Clear();
            text.Append(token);
        }
        text.Append(_model.Decode(run));
        return text.ToString();
    }

    private void AddPieces(List<string> tokens, string text)
    {
        if (text.Length == 0) return;
        foreach (var (piece, id) in _model.EncodePieces(text))
            tokens.Add(id == _model.UnknownId ? _model.IdToPiece(id) : piece);
    }

    private string? SpecialAt(string text, int start)
    {
        foreach (var special in _specialStrings)
        {
            if (string.CompareOrdinal(text, start, special, 0, special.Length) == 0)
                return special;
        }
        return null;
    }

    private static string Sentinel(int index) => "<extra_id_" + index.ToString(System.Globalization.CultureInfo.InvariantCulture) + ">";

    // The sentinels and the special added tokens join the special tokens, so decoding with skipSpecialTokens removes
    // them. A copy, so the caller's SpecialTokens is not changed.
    private static SpecialTokens WithGeneratedSpecialTokens(
        SpecialTokens specialTokens, int extraIds, IReadOnlyList<SentencePieceAddedToken>? addedTokens)
    {
        Guard.NotNull(specialTokens);
        if (extraIds < 0) throw new ArgumentOutOfRangeException(nameof(extraIds), "The number of extra ids cannot be negative.");
        var additional = new List<string>(specialTokens.AdditionalSpecialTokens);
        var known = new HashSet<string>(specialTokens.GetAllSpecialTokens(), StringComparer.Ordinal);
        var generated = Enumerable.Range(0, extraIds).Select(Sentinel)
            .Concat((addedTokens ?? Array.Empty<SentencePieceAddedToken>()).Where(t => t.Special).Select(t => t.Content));
        foreach (var token in generated)
        {
            if (token.Length > 0 && known.Add(token)) additional.Add(token);
        }

        return new SpecialTokens
        {
            UnkToken = specialTokens.UnkToken,
            PadToken = specialTokens.PadToken,
            ClsToken = specialTokens.ClsToken,
            SepToken = specialTokens.SepToken,
            MaskToken = specialTokens.MaskToken,
            BosToken = specialTokens.BosToken,
            EosToken = specialTokens.EosToken,
            AdditionalSpecialTokens = additional
        };
    }

    private static global::AiDotNet.Tokenization.Vocabulary.Vocabulary BuildVocabulary(
        SentencePieceModel model, SpecialTokens specialTokens, int extraIds, IReadOnlyList<SentencePieceAddedToken>? addedTokens)
    {
        Guard.NotNull(model);
        Guard.NotNull(specialTokens);
        if (extraIds < 0) throw new ArgumentOutOfRangeException(nameof(extraIds), "The number of extra ids cannot be negative.");

        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        var tokenAt = new Dictionary<int, string>();
        void Assign(string token, int id)
        {
            // One string per id: a token given an id another string holds replaces it there, as an added token
            // overrides the piece it is numbered over.
            if (ids.TryGetValue(token, out int previousId)) tokenAt.Remove(previousId);
            if (tokenAt.TryGetValue(id, out var previous)) ids.Remove(previous);
            ids[token] = id;
            tokenAt[id] = token;
        }

        for (int id = 0; id < model.Count; id++)
        {
            string piece = model.IdToPiece(id);
            if (!ids.ContainsKey(piece)) Assign(piece, id);
        }

        for (int n = 0; n < extraIds; n++)
            Assign(Sentinel(n), model.Count + extraIds - 1 - n);

        // Added tokens keep the ids their repository gives them.
        if (addedTokens is not null)
        {
            foreach (var added in addedTokens)
            {
                Guard.NotNull(added);
                if (added.Content.Length == 0) continue;
                if (added.Id < 0)
                    throw new ArgumentOutOfRangeException(nameof(addedTokens), $"Added token '{added.Content}' has negative id {added.Id}.");
                Assign(added.Content, added.Id);
            }
        }

        // Special strings with no id of their own (an added mask or separator) are numbered after every assigned id.
        int next = Math.Max(model.Count + extraIds, tokenAt.Count == 0 ? 0 : tokenAt.Keys.Max() + 1);
        foreach (var special in specialTokens.GetAllSpecialTokens())
        {
            if (special.Length > 0 && !ids.ContainsKey(special))
                Assign(special, next++);
        }

        string unk = specialTokens.UnkToken.Length > 0 ? specialTokens.UnkToken : model.IdToPiece(model.UnknownId);
        return new global::AiDotNet.Tokenization.Vocabulary.Vocabulary(ids, unk);
    }
}
