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
        int endId = Array.IndexOf(table.Symbols, "~");
        if (end && endId >= 0) ids.Add(endId);
        return table.Blank ? SymbolTextEncoder.Intersperse(ids, table.Symbols.Length) : ids;
    }

    /// <summary>janvainer/speedyspeech's <c>TextProcessor</c>: g2p_en's phones of the lower-case text.</summary>
    internal static List<int> SpeedySpeech(TextTable table, string text)
        => Cut(table.Encoder().Encode(G2pEn.Default.Word(text.ToLowerInvariant()), Unknown(table, "<unk>")), table.Maximum);

    /// <summary>NATSpeech's English phones with word boundaries (PortaSpeech, ProDiff).</summary>
    internal static List<int> NatSpeech(TextTable table, string text)
        => Cut(table.Encoder().Encode(NatSpeechFrontEnd.EnglishPhonesOf(text), Unknown(table, "<UNK>")), table.Maximum);

    /// <summary>VITS's and Matcha-TTS's <c>english_cleaners2</c>: the phonemizer reads the text in ASCII and lower case with
    /// abbreviations expanded. Matcha-TTS also removes brackets; a multilingual model keeps the accents.</summary>
    internal static List<int> Vits(TextTable table, string text, Func<string, string>? phonemizer, bool removeBrackets = false,
        bool keepAccents = false)
    {
        string phonemes = SymbolTextEncoder.Phonemize(table.Model, phonemizer,
            EnglishTextCleaner.ExpandAbbreviations((keepAccents ? text : EnglishTextCleaner.ToAscii(text)).ToLowerInvariant()));
        if (removeBrackets) phonemes = Brackets.Replace(phonemes, "");
        return Cut(table.Encoder().EncodeCharacters(EnglishTextCleaner.CollapseWhiteSpace(phonemes)), table.Maximum);
    }

    /// <summary>ForwardTacotron's cleaner: numbers and abbreviations in words, then the phonemes the table has.</summary>
    internal static List<int> ForwardTacotron(TextTable table, string text, Func<string, string>? phonemizer)
    {
        var encoder = table.Encoder();
        // The official cleaner drops the other characters before it merges and trims the spaces they leave behind.
        string phonemes = encoder.KnownCharacters(SymbolTextEncoder.Phonemize(table.Model, phonemizer,
            EnglishTextCleaner.ExpandAbbreviations(G2pEnNumbers.Normalize(EnglishTextCleaner.ToAscii(text)))));
        return Cut(encoder.EncodeCharacters(EnglishTextCleaner.CollapseWhiteSpace(phonemes).Trim()), table.Maximum);
    }

    /// <summary>piper-phonemize's ids: one per code point of the decomposed phonemes. The embedding may have more rows than
    /// the table, as Piper's 256 do.</summary>
    internal static List<int> Piper(TextTable table, string text, Func<string, string>? phonemizer)
        => Cut(table.Encoder(exact: false).EncodeCharacters(
            SymbolTextEncoder.Phonemize(table.Model, phonemizer, text).Normalize(NormalizationForm.FormD)), table.Maximum);

    /// <summary>F5-TTS's characters and pinyin; an unknown one reads as the table's space (id 0 in the published table), or is
    /// left out when the table has none.</summary>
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

    // Checked here, before blanks and an end symbol make a text without a single known symbol look like one that has some.
    private static List<int> Cut(List<int> ids, int maximum)
    {
        if (ids.Count == 0)
            throw new ArgumentException("The text has no symbol that the model's symbol table contains.", "text");
        return ids.Count <= maximum ? ids : ids.GetRange(0, maximum);
    }

    private static int? Unknown(TextTable table, string symbol)
        => Array.IndexOf(table.Symbols, symbol) is int id and >= 0 ? id : null;
}
