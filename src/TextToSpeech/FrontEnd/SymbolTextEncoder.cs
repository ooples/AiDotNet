using System.Collections.Concurrent;
using System.Diagnostics;
using System.Text.RegularExpressions;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>Turns text into the ids of a model's symbol table. A symbol outside the table is left out, as the official
/// implementations do, and reported once.</summary>
internal sealed class SymbolTextEncoder
{
    // "text {HH AH0 L OW1} text": ARPAbet in braces.
    private static readonly Regex Braces = new(@"^(.*?)\{(.+?)\}(.*)$", RegexOptions.CultureInvariant | RegexOptions.Singleline);
    private static readonly ConcurrentDictionary<(string Model, string Symbol), bool> Reported = new();

    private readonly string _model;
    private readonly Dictionary<string, int> _ids = new(StringComparer.Ordinal);

    /// <param name="model">The model's name, for messages.</param>
    /// <param name="symbols">The table; a symbol listed twice reads as its later id.</param>
    internal SymbolTextEncoder(string model, IReadOnlyList<string> symbols)
    {
        _model = model;
        for (int i = 0; i < symbols.Count; i++) _ids[symbols[i]] = i;
    }

    /// <summary>The symbols of <paramref name="tokens"/>, one id each; a symbol outside the table gives
    /// <paramref name="unknown"/>, or nothing when that is null.</summary>
    internal List<int> Encode(IEnumerable<string> tokens, int? unknown = null)
    {
        var result = new List<int>();
        foreach (string token in tokens)
        {
            if (_ids.TryGetValue(token, out int id))
            {
                result.Add(id);
                continue;
            }
            if (unknown is int unknownId) result.Add(unknownId);
            ReportUnknown(token, unknown);
        }
        return result;
    }

    private void ReportUnknown(string token, int? unknown)
    {
        if (Reported.TryAdd((_model, token), true))
            Trace.TraceWarning($"{_model}'s symbol table does not have '{token}': the model "
                + (unknown is null ? "does not read it." : "reads it as its unknown symbol.") + " This is reported once per symbol.");
    }

    /// <summary>ForwardTacotron filters invalid phones before it collapses internal spaces and trims both ends.</summary>
    internal string FilterCharacters(string text) => string.Concat(ChineseText.Codepoints(text).Where(symbol =>
    {
        if (_ids.ContainsKey(symbol)) return true;
        ReportUnknown(symbol, null);
        return false;
    }));

    /// <summary>The characters of <paramref name="text"/>, one id each.</summary>
    internal List<int> EncodeCharacters(string text) => Encode(ChineseText.Codepoints(text));

    /// <summary><c>text_to_sequence</c> of keithito/tacotron and, with <paramref name="useDictionary"/>, of Glow-TTS: the
    /// cleaned characters, ARPAbet in braces, and dictionary words as ARPAbet.</summary>
    /// <remarks>As in Glow-TTS, the dictionary reads the text after the last braces only, and a word with punctuation on it
    /// is spelled.</remarks>
    internal List<int> EncodeTacotronText(string text, TextCleaner cleaner, bool useDictionary, bool endMark = false)
    {
        // The padding and end symbols are not text.
        IEnumerable<string> Letters(string s) => ChineseText.Codepoints(s).Where(c => c != "_" && c != "~");
        IEnumerable<string> Phones(IEnumerable<string> phones) => phones.Select(p => "@" + p);
        var tokens = new List<string>();
        while (Braces.Match(text) is { Success: true } match)
        {
            tokens.AddRange(Letters(EnglishTextCleaner.Clean(match.Groups[1].Value, cleaner, endMark)));
            tokens.AddRange(Phones(match.Groups[2].Value.Split(new[] { ' ' }, StringSplitOptions.RemoveEmptyEntries)));
            text = match.Groups[3].Value;
        }
        if (text.Length > 0)
        {
            string clean = EnglishTextCleaner.Clean(text, cleaner, endMark);
            if (!useDictionary) tokens.AddRange(Letters(clean));
            else
                foreach (string word in clean.Split(' '))
                {
                    tokens.AddRange(CmuPronouncingDictionary.LookupTacotron(word.ToLowerInvariant()) is { } phones ? Phones(phones) : Letters(word));
                    tokens.Add(" ");
                }
        }
        if (useDictionary && tokens.Count > 0 && tokens[tokens.Count - 1] == " ") tokens.RemoveAt(tokens.Count - 1);
        return Encode(tokens);
    }

    /// <summary><paramref name="blank"/> between and around the ids (the official <c>intersperse</c>).</summary>
    internal static List<int> Intersperse(IReadOnlyList<int> ids, int blank)
    {
        if (ids.Count == 0) return new List<int>();
        var result = new List<int>(2 * ids.Count + 1) { blank };
        foreach (int id in ids)
        {
            result.Add(id);
            result.Add(blank);
        }
        return result;
    }

    /// <summary>The phonemes the user's phonemizer gives for <paramref name="text"/>.</summary>
    /// <exception cref="InvalidOperationException">No phonemizer is set.</exception>
    internal static string Phonemize(string model, Func<string, string>? phonemizer, string text)
    {
        if (phonemizer is null)
            throw new InvalidOperationException($"{model} reads phonemes, not letters, and its options have no TextPhonemizer. Set "
                + "TextPhonemizer to a function that turns text into the phonemes the model was trained on, for example one that "
                + "calls a phonemizer installed on this computer. It is not saved with a model: set it again after loading one. "
                + "Phoneme ids can also go straight to Predict.");
        return phonemizer(text) ?? throw new InvalidOperationException($"The TextPhonemizer of {model} returned null.");
    }

    /// <summary>Checks that a table the user supplies fits the text embedding.</summary>
    /// <param name="blank">Whether the model adds a blank symbol after the table.</param>
    /// <param name="exact">Whether the embedding may not have more rows than that.</param>
    internal static void Validate(string options, string[]? symbols, int vocabSize, bool blank = false, bool exact = true)
    {
        if (symbols is null) return;
        if (symbols.Length == 0) throw new ArgumentException($"{options}.TextSymbols is empty.", nameof(symbols));
        int rows = symbols.Length + (blank ? 1 : 0);
        if (exact ? vocabSize != rows : vocabSize < rows)
            throw new ArgumentException(Mismatch(options, symbols.Length, vocabSize, blank), nameof(symbols));
    }

    internal static string Mismatch(string options, int symbols, int vocabSize, bool blank)
        => $"{options}.VocabSize is {vocabSize}, but the symbol table has {symbols} symbols{(blank ? " and a blank" : "")}. Set VocabSize to "
            + $"{symbols + (blank ? 1 : 0)}, or set TextSymbols to the table this model was trained with. A model trained by an "
            + "older release on raw character codes has no such table and must be trained again to read text.";
}
