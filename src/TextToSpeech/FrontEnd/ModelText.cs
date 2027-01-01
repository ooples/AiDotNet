using System.Text;
using System.Text.RegularExpressions;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>A model's symbol table with the options it comes from.</summary>
/// <param name="Model">The model's name, for messages.</param>
/// <param name="Symbols">The table: the options' <c>TextSymbols</c>, or the official one.</param>
/// <param name="VocabSize">The rows of the text embedding.</param>
/// <param name="Blank">Whether a blank symbol follows the table.</param>
/// <param name="Maximum">The longest text, in symbols, without blanks and end symbol.</param>
internal sealed record TextTable(string Model, string[] Symbols, int VocabSize, int Maximum, bool Blank = false)
{
    /// <summary>The encoder over the table.</summary>
    /// <exception cref="InvalidOperationException">The embedding does not have one row per symbol.</exception>
    internal SymbolTextEncoder Encoder(bool exact = true)
    {
        int rows = Symbols.Length + (Blank ? 1 : 0);
        if (exact ? VocabSize != rows : VocabSize < rows)
            throw new InvalidOperationException(SymbolTextEncoder.Mismatch(Model + "Options", Symbols.Length, VocabSize, Blank));
        return new SymbolTextEncoder(Model, Symbols);
    }
}

/// <summary>Text to token ids, as each model's official implementation reads it.</summary>
internal static class ModelText
{
    private static readonly Regex Brackets = new(@"[\[\]\(\)\{\}]", RegexOptions.CultureInvariant);

    /// <summary>The Tacotron family's characters. <paramref name="end"/> appends the table's "~";
    /// <paramref name="endMark"/> is Deep Voice 3's final punctuation mark.</summary>
    internal static List<int> Tacotron(TextTable table, string text, TextCleaner cleaner, bool dictionary, bool end = false, bool endMark = false)
    {
        var ids = Cut(table.Encoder().EncodeTacotronText(text, cleaner, dictionary, endMark), table.Maximum);
        // Preserve an empty encoding for PreprocessText to reject. EOS and blanks
        // describe a sequence and cannot supply its missing content.
        if (ids.Count == 0) return ids;
        int endId = Array.IndexOf(table.Symbols, "~");
        if (end && endId >= 0) ids.Add(endId);
        return table.Blank ? SymbolTextEncoder.Intersperse(ids, table.Symbols.Length) : ids;
    }

    /// <summary>janvainer/speedyspeech's <c>TextProcessor</c>: g2p_en's phones of the lower-case text.</summary>
    internal static List<int> SpeedySpeech(TextTable table, string text)
        => Cut(table.Encoder().Encode(G2pEn.Default.Sentence(text.ToLowerInvariant()), Unknown(table, "<unk>")), table.Maximum);

    /// <summary>NATSpeech's English phones with word boundaries (PortaSpeech, ProDiff).</summary>
    internal static List<int> NatSpeech(TextTable table, string text)
        => Cut(table.Encoder().Encode(NatSpeechFrontEnd.EnglishPhonesOf(text), Unknown(table, "<UNK>")), table.Maximum);

    /// <summary>VITS's and Matcha-TTS's <c>english_cleaners2</c>: the phonemizer reads the text in ASCII and lower case with
    /// abbreviations expanded. Matcha-TTS also removes brackets. YourTTS keeps accents.</summary>
    internal static List<int> Vits(TextTable table, string text, Func<string, string>? phonemizer, bool removeBrackets = false, bool preserveAccents = false)
    {
        string input = preserveAccents ? text : EnglishTextCleaner.ToAscii(text);
        string phonemes = SymbolTextEncoder.Phonemize(table.Model, phonemizer,
            EnglishTextCleaner.ExpandAbbreviations(input.ToLowerInvariant()));
        if (removeBrackets) phonemes = Brackets.Replace(phonemes, "");
        return Cut(table.Encoder().EncodeCharacters(EnglishTextCleaner.CollapseWhiteSpace(phonemes)), table.Maximum);
    }

    /// <summary>ForwardTacotron's cleaner: numbers and abbreviations in words, then the phonemes the table has.</summary>
    internal static List<int> ForwardTacotron(TextTable table, string text, Func<string, string>? phonemizer)
    {
        string phonemes = SymbolTextEncoder.Phonemize(table.Model, phonemizer,
            EnglishTextCleaner.ExpandAbbreviations(G2pEnNumbers.Normalize(EnglishTextCleaner.ToAscii(text))));
        var encoder = table.Encoder();
        string known = encoder.FilterCharacters(phonemes);
        return Cut(encoder.EncodeCharacters(EnglishTextCleaner.CollapseWhiteSpace(known).Trim()), table.Maximum);
    }

    /// <summary>piper-phonemize's ids: one per code point of the decomposed phonemes. The embedding may have more rows than
    /// the table, as Piper's 256 do.</summary>
    internal static List<int> Piper(TextTable table, string text, Func<string, string>? phonemizer)
        => Cut(table.Encoder(exact: false).EncodeCharacters(
            SymbolTextEncoder.Phonemize(table.Model, phonemizer, text).Normalize(NormalizationForm.FormD)), table.Maximum);

    /// <summary>F5-TTS reads unknown symbols as the table's space (id 0 for the published table), or skips them if absent.</summary>
    internal static List<int> Pinyin(TextTable table, string text)
        => Cut(table.Encoder().Encode(PinyinCharacters.Convert(text), Unknown(table, " ")), table.Maximum);

    /// <summary>The characters of the text as it is, for a model without a published table.</summary>
    internal static List<int> Characters(string model, string[]? symbols, int vocabSize, int maximum, string text)
    {
        if (symbols is null)
            throw new InvalidOperationException($"No symbol table was published for {model}. Set TextSymbols in its options to the "
                + "symbols it is trained on, in the order of their ids, and VocabSize to their number. Token ids can also go straight to Predict.");
        return Cut(new TextTable(model, symbols, vocabSize, maximum).Encoder().EncodeCharacters(text), maximum);
    }

    /// <summary>Whether the last text read on this thread was cut to the model's limit; null when the front end does not say.</summary>
    [ThreadStatic]
    internal static bool? LastWasCut;

    private static List<int> Cut(List<int> ids, int maximum)
    {
        LastWasCut = ids.Count > maximum;
        return ids.Count <= maximum ? ids : ids.GetRange(0, maximum);
    }

    private static int? Unknown(TextTable table, string symbol)
        => Array.IndexOf(table.Symbols, symbol) is int id and >= 0 ? id : null;
}
