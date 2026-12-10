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
/// <c>tokenizer_config.json</c> but no <c>tokenizer.json</c> -- the "slow" tokenizer of T5, T5 v1.1, ALBERT and others.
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

    /// <summary>
    /// Creates a tokenizer over <paramref name="model"/>.
    /// </summary>
    /// <param name="model">The SentencePiece model.</param>
    /// <param name="specialTokens">The special token strings. Empty strings mark tokens the model does not use.</param>
    /// <param name="extraIds">The number of T5-style <c>&lt;extra_id_N&gt;</c> sentinels numbered after the pieces.</param>
    /// <param name="prependBos">Whether an encoding with special tokens starts with the beginning-of-sequence token.</param>
    /// <param name="appendEos">Whether an encoding with special tokens ends with the end-of-sequence token (T5 does).</param>
    public SentencePieceModelTokenizer(
        SentencePieceModel model,
        SpecialTokens specialTokens,
        int extraIds = 0,
        bool prependBos = false,
        bool appendEos = false)
        : base(BuildVocabulary(model, specialTokens, extraIds), specialTokens)
    {
        Guard.NotNull(model);
        _model = model;
        _prependBos = prependBos;
        _appendEos = appendEos;
        // Longest first, so a special string that is a prefix of another is not matched in its place.
        _specialStrings = specialTokens.GetAllSpecialTokens()
            .Concat(Enumerable.Range(0, extraIds).Select(Sentinel))
            .Where(s => s.Length > 0)
            .Distinct(StringComparer.Ordinal)
            .OrderByDescending(s => s.Length)
            .ToArray();
    }

    /// <summary>Gets the SentencePiece model this tokenizer segments with.</summary>
    public SentencePieceModel Model => _model;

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
            if (id >= 0 && id < _model.Count)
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

    private static global::AiDotNet.Tokenization.Vocabulary.Vocabulary BuildVocabulary(SentencePieceModel model, SpecialTokens specialTokens, int extraIds)
    {
        Guard.NotNull(model);
        Guard.NotNull(specialTokens);
        if (extraIds < 0) throw new ArgumentOutOfRangeException(nameof(extraIds), "The number of extra ids cannot be negative.");

        var ids = new Dictionary<string, int>(StringComparer.Ordinal);
        for (int id = 0; id < model.Count; id++)
        {
            string piece = model.IdToPiece(id);
            if (!ids.ContainsKey(piece)) ids[piece] = id;
        }

        int next = model.Count;
        for (int n = 0; n < extraIds; n++)
            ids[Sentinel(n)] = model.Count + extraIds - 1 - n;
        next += extraIds;

        // Special strings the model does not define (an added mask or separator) are numbered after it.
        foreach (var special in specialTokens.GetAllSpecialTokens())
        {
            if (special.Length > 0 && !ids.ContainsKey(special))
                ids[special] = next++;
        }

        string unk = specialTokens.UnkToken.Length > 0 ? specialTokens.UnkToken : model.IdToPiece(model.UnknownId);
        return new global::AiDotNet.Tokenization.Vocabulary.Vocabulary(ids, unk);
    }
}
