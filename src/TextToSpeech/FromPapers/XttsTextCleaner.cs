using System.Collections.Concurrent;
using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.TextToSpeech.FrontEnd;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>
/// Prepares text for the tokenizer of XTTS (Casanova et al. 2024, arXiv 2406.04904): writes out abbreviations, numbers,
/// money and symbols as words, puts everything in lower case, and joins runs of white space.
/// </summary>
/// <remarks>
/// <para>The paper prescribes one step: Korean, Japanese and Chinese are romanized before tokenization (Sec. 2). It doesn't
/// describe any other cleaning, so the wording here follows Unicode CLDR and the spelling rules of each language, and the
/// remarks of <see cref="XttsTextRules"/> and <see cref="XttsNumberReader"/> name the choices that are ours.</para>
/// <para>Romanized text is plain ASCII: Korean by the Revised Romanization, Japanese by Hepburn with long vowels written as
/// in kana (toukyou), Chinese as pinyin with tone digits (see <see cref="XttsPinyin"/>).</para>
/// <para>Instances keep no state between calls and can be shared between threads.</para>
/// </remarks>
internal sealed class XttsTextCleaner
{
    private static readonly string[] Codes =
        { "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh", "hu", "ko", "ja", "hi" };

    private readonly ConcurrentDictionary<string, Lazy<Pipeline>> _pipelines = new(StringComparer.Ordinal);
    private readonly AsciiFolding _folding = new();
    private readonly Lazy<JapaneseReadings> _readings = new(() => new JapaneseReadings(), isThreadSafe: true);
    private readonly HepburnRomanizer _hepburn = new(LongVowels.AsWritten);

    /// <summary>The languages with rules, as lower-case ISO 639-1 codes.</summary>
    internal IReadOnlyCollection<string> Languages => Codes;

    /// <summary>Prepares a text in the given language.</summary>
    /// <param name="text">The text as written.</param>
    /// <param name="language">One of <see cref="Languages"/>.</param>
    /// <exception cref="ArgumentNullException">The text or the language is null.</exception>
    /// <exception cref="ArgumentException">There are no rules for the language.</exception>
    internal string Clean(string text, string language)
    {
        if (text is null) throw new ArgumentNullException(nameof(text));
        if (language is null) throw new ArgumentNullException(nameof(language));
        if (Array.IndexOf(Codes, language) < 0)
            throw new ArgumentException($"No text rules for the language '{language}'. Supported: {string.Join(", ", Codes)}.", nameof(language));

        string words = _pipelines.GetOrAdd(language, code => new Lazy<Pipeline>(() => new Pipeline(code), isThreadSafe: true)).Value.Run(text);
        words = language switch
        {
            "ko" => _folding.Convert(words),
            "zh" => new XttsPinyin(_folding).Convert(words),
            "ja" => Romaji(words),
            _ => words,
        };
        return Whitespace.Replace(Lower(words, language), " ").Trim().Normalize(NormalizationForm.FormC);
    }

    private static readonly Regex Whitespace = new(@"\s+", RegexOptions.CultureInvariant);

    // Turkish has two letters i; their lower-case forms don't depend on the machine's culture here.
    private static string Lower(string text, string language) =>
        (language == "tr" ? text.Replace('I', 'ı').Replace('İ', 'i') : text).ToLowerInvariant();

    /// <summary>Words separated by spaces; the particles は and へ as they are spoken, wa and e.</summary>
    private string Romaji(string text)
    {
        var output = new StringBuilder();
        foreach (var (orig, _, hira) in _readings.Value.Convert(text))
        {
            string kana = orig switch { "は" => "わ", "へ" => "え", _ => hira };
            string latin = _folding.Convert(_hepburn.Convert(kana));
            if (latin.Length > 0 && char.IsLetterOrDigit(latin[0])) output.Append(' ');
            output.Append(latin);
        }
        return SpaceAfterOpening.Replace(output.ToString(), "$1");
    }

    private static readonly Regex SpaceAfterOpening = new(@"([(\[]) +", RegexOptions.CultureInvariant);

    /// <summary>The steps of one language, in order.</summary>
    private sealed class Pipeline
    {
        private readonly XttsTextRules _rules;
        private readonly XttsNumberReader _numbers;

        internal Pipeline(string language)
        {
            _rules = new XttsTextRules(language);
            _numbers = new XttsNumberReader(_rules);
        }

        internal string Run(string text) =>
            _rules.ReplaceSymbols(_numbers.Convert(_rules.ExpandAbbreviations(XttsTextRules.Unify(text))));
    }
}
