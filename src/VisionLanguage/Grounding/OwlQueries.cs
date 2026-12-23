using System.Text;
using AiDotNet.Tokenization.Interfaces;
using AiDotNet.Tokenization.Models;

namespace AiDotNet.VisionLanguage.Grounding;

/// <summary>Turns phrases into what OWL's text encoder reads, as the official preprocessing does.</summary>
internal sealed class OwlQueries
{
    private readonly ITokenizer _tokenizer;
    private readonly int _length;
    private readonly int _start;
    private readonly int _end;

    public OwlQueries(ITokenizer tokenizer, int vocabularySize, int length)
    {
        if (length < 3) throw new ArgumentOutOfRangeException(nameof(length), length, "A query needs room for a start token, a word and an end token.");
        if (tokenizer.VocabularySize > vocabularySize)
            throw new ArgumentException($"The tokenizer has {tokenizer.VocabularySize} tokens, but the network embeds VocabSize = {vocabularySize}.", nameof(tokenizer));
        _tokenizer = tokenizer;
        _length = length;
        int Special(string token)
        {
            if (string.IsNullOrEmpty(token) || !tokenizer.Vocabulary.ContainsToken(token))
                throw new ArgumentException("CLIP's text encoder needs a tokenizer with a start and an end token.", nameof(tokenizer));
            return tokenizer.Vocabulary.GetTokenId(token);
        }
        _start = Special(tokenizer.SpecialTokens.BosToken);
        _end = Special(tokenizer.SpecialTokens.EosToken);
    }

    /// <summary>
    /// The official label form: lower case, only a-z, 0-9, dashes and single spaces. Empty when nothing is left.
    /// </summary>
    public static string Canonical(string phrase)
    {
        var text = new StringBuilder(phrase.Length);
        foreach (char given in phrase.ToLowerInvariant())
        {
            char c = given is (>= 'a' and <= 'z') or (>= '0' and <= '9') or '-' ? given : ' ';
            if (c is ' ' or '-' && text.Length > 0 && text[text.Length - 1] == c) continue;
            text.Append(c);
        }
        return text.ToString().Trim();
    }

    /// <summary>The distinct phrases of a period-separated caption, in canonical form.</summary>
    public static List<string> Phrases(string caption)
    {
        if (caption is null) throw new ArgumentNullException(nameof(caption));
        var phrases = Distinct(caption.Split('.'));
        if (phrases.Count == 0) throw new ArgumentException("The caption names nothing: write phrases in English letters, such as \"cat . remote control .\".", nameof(caption));
        return phrases;
    }

    public static List<string> Distinct(IEnumerable<string> phrases)
    {
        var seen = new HashSet<string>(StringComparer.Ordinal);
        return phrases.Select(Canonical).Where(p => p.Length > 0 && seen.Add(p)).ToList();
    }

    /// <summary><paramref name="phrase"/> written into a template.</summary>
    public static string Prompt(string template, string phrase) => Canonical(template.Replace("{}", phrase));

    /// <summary>The token ids <c>[Q, S]</c> of the texts, start and end token included and zeros after, and the row of each
    /// end token.</summary>
    public (double[] Ids, double[] Ends) Encode(IReadOnlyList<string> texts)
    {
        var ids = new double[texts.Count * _length];
        var ends = new double[texts.Count];
        var options = new EncodingOptions { AddSpecialTokens = false };
        for (int q = 0; q < texts.Count; q++)
        {
            var tokens = _tokenizer.Encode(texts[q], options).TokenIds;
            int kept = Math.Min(tokens.Count, _length - 2), row = q * _length;
            ids[row] = _start;
            for (int i = 0; i < kept; i++) ids[row + 1 + i] = tokens[i];
            ids[row + 1 + kept] = _end;
            ends[q] = row + 1 + kept;
        }
        return (ids, ends);
    }

    public Tensor<T> Ids<T>(double[] ids) => new Tensor<double>(ids, new[] { ids.Length / _length, _length }).Cast<T>();
}
