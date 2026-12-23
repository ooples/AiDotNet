using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.Tokenization.Algorithms;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// IndexTTS's text normalizer (the release's <c>indextts/utils/front.py</c> <c>TextNormalizer</c>, as it runs on Linux):
/// Chinese (or digit-only, e-mail or pinyin-toned) text normalized by WeTextProcessing's Chinese grammars with person
/// names and toned pinyin protected, English text by its English grammars; English "'s" contractions expanded first, and
/// punctuation folded to a small set.
/// </summary>
/// <remarks>Pronunciation annotations <c>&lt;字|读音&gt;</c> are not available in this version and throw a
/// <see cref="NotSupportedException"/>; toned pinyin such as <c>xuan4</c> works.</remarks>
internal sealed class IndexTtsTextNormalizer
{
    private static readonly RegexOptions Options = RegexOptions.CultureInvariant;
    private static readonly Regex Han = new("[一-鿿]", Options);
    private static readonly Regex Latin = new("[a-zA-Z]", Options);
    private static readonly Regex Email = new("^[a-zA-Z0-9]+@[a-zA-Z0-9]+\\.[a-zA-Z]+$", Options);

    /// <summary>pinyin + tone digit 1–5, e.g. xuan4, jve2, shang5 (not beta1 or voice2).</summary>
    internal static readonly Regex PinyinTone = new(
        "(?<![a-z])((?:[bpmfdtnlgkhjqxzcsryw]|[zcs]h)?(?:[aeiouüv]|[ae]i|u[aio]|ao|ou|i[aue]|[uüv]e|[uvü]ang?|uai|[aeiuv]n|[aeio]ng|ia[no]|i[ao]ng)|ng|er)([1-5])",
        Options | RegexOptions.IgnoreCase);

    private static readonly Regex Name = new("[一-鿿]+(?:[-·—][一-鿿]+){1,2}", Options | RegexOptions.IgnoreCase);
    private static readonly Regex Contraction = new("(what|where|who|which|how|t?here|it|s?he|that|this)'s", Options | RegexOptions.IgnoreCase);
    private static readonly Regex JqxU = new("([jqx])[uü](n|e|an)*(\\d)", Options | RegexOptions.IgnoreCase);

    // char_rep_map, in its insertion order (the alternation tries the keys in that order at each position).
    private static readonly (string From, string To)[] CharMap =
    {
        ("：", ","), ("；", ","), (";", ","), ("，", ","), ("。", "."), ("！", "!"), ("？", "?"), ("\n", " "), ("·", "-"), ("、", ","),
        ("...", "…"), (",,,", "…"), ("，，，", "…"), ("……", "…"), ("“", "'"), ("”", "'"), ("\"", "'"), ("‘", "'"), ("’", "'"),
        ("（", "'"), ("）", "'"), ("(", "'"), (")", "'"), ("《", "'"), ("》", "'"), ("【", "'"), ("】", "'"), ("[", "'"), ("]", "'"),
        ("—", "-"), ("～", "-"), ("~", "-"), ("「", "'"), ("」", "'"), (":", ","),
    };

    private static readonly Regex EnglishFold = Alternation(CharMap);
    private static readonly Regex ChineseFold = Alternation(new[] { (From: "$", To: ".") }.Concat(CharMap).ToArray());
    private static readonly Dictionary<string, string> EnglishMap = CharMap.ToDictionary(p => p.From, p => p.To, StringComparer.Ordinal);
    private static readonly Dictionary<string, string> ChineseMap = new[] { (From: "$", To: ".") }.Concat(CharMap).ToDictionary(p => p.From, p => p.To, StringComparer.Ordinal);

    private readonly WeTextNormalizer _chinese, _english;

    public IndexTtsTextNormalizer()
    {
        _chinese = WeTextNormalizer.IndexTtsChinese;
        _english = WeTextNormalizer.English;
    }

    private static Regex Alternation(IEnumerable<(string From, string To)> map) =>
        new(string.Join("|", map.Select(p => Regex.Escape(p.From))), Options);

    /// <summary><c>use_chinese</c>: Chinese characters, no Latin letters, an e-mail address, or toned pinyin.</summary>
    public static bool UseChinese(string text)
    {
        if (Han.IsMatch(text) || !Latin.IsMatch(text) || Email.IsMatch(text)) return true;
        return PinyinTone.IsMatch(text);
    }

    /// <summary><c>normalize</c>.</summary>
    public string Normalize(string text)
    {
        if (HasAnnotation(text))
            throw UnavailableTextStep.Error("Reading IndexTTS pronunciation annotations (<word|reading>)",
                "Write Chinese readings as toned pinyin, such as xuan4, and other readings as plain words.");
        string result;
        if (UseChinese(text))
        {
            text = Contraction.Replace(text, "$1 is");
            var (replaced, pinyin) = SavePlaceholders(PythonRstrip(text), PinyinTone, "pinyin");
            (replaced, var names) = SavePlaceholders(replaced, Name, "n");
            try
            {
                result = _chinese.Normalize(replaced);
            }
            catch (InvalidOperationException)
            {
                result = "";
            }
            result = Restore(result, names, "n", n => n);
            result = Restore(result, pinyin, "pinyin", CorrectPinyin);
            result = ChineseFold.Replace(result, m => ChineseMap[m.Value]);
        }
        else
        {
            text = Contraction.Replace(text, "$1 is");
            try
            {
                result = _english.Normalize(text);
            }
            catch (InvalidOperationException)
            {
                result = text;
            }
            result = EnglishFold.Replace(result, m => EnglishMap[m.Value]);
        }
        return result;
    }

    // "<", then text, "|", text and ">", all on one line.
    private static bool HasAnnotation(string text)
    {
        foreach (string line in text.Split('\n'))
        {
            int open = line.IndexOf('<');
            int bar = open < 0 ? -1 : line.IndexOf('|', open);
            if (bar >= 0 && line.IndexOf('>', bar) >= 0) return true;
        }
        return false;
    }

    private static string PythonRstrip(string s)
    {
        int end = s.Length;
        while (end > 0 && PythonText.IsSpace(s[end - 1])) end--;
        return s.Substring(0, end);
    }

    /// <summary>Distinct matches (first occurrence order) replaced by <c>&lt;{tag}_a&gt;</c>, <c>&lt;{tag}_b&gt;</c>, ….</summary>
    private static (string Text, List<string> Saved) SavePlaceholders(string text, Regex pattern, string tag)
    {
        var saved = pattern.Matches(text).Cast<Match>().Select(m => m.Value).Distinct().ToList();
        for (int i = 0; i < saved.Count; i++) text = text.Replace(saved[i], $"<{tag}_{(char)('a' + i)}>");
        return (text, saved);
    }

    private static string Restore(string text, List<string> saved, string tag, Func<string, string> map)
    {
        for (int i = 0; i < saved.Count; i++) text = text.Replace($"<{tag}_{(char)('a' + i)}>", map(saved[i]));
        return text;
    }

    /// <summary><c>correct_pinyin</c>: after j, q and x, u/ü become v and the syllable is upper-cased.</summary>
    internal static string CorrectPinyin(string pinyin)
    {
        if ("jqxJQX".IndexOf(pinyin[0]) < 0) return pinyin;
        return JqxU.Replace(pinyin, "${1}v${2}${3}").ToUpperInvariant();
    }
}

/// <summary>
/// IndexTTS's text tokenizer (the release's <c>TextTokenizer</c>): normalization, then <c>tokenize_by_CJK_char</c> (CJK
/// characters spaced apart, everything upper-cased), then the BPE model; and the split of a token sequence into segments
/// at sentence punctuation, commas or hyphens and a maximum length, with short neighbours merged.
/// </summary>
internal sealed class IndexTtsTokenizer
{
    private static readonly Regex Cjk = new(
        "([ᄀ-ᇿ⺀-꓏ꡀ-힯豈-﫿︰-﹏･-ￜ]|[\ud840-\ud87f][\udc00-\udfff])",
        RegexOptions.CultureInvariant);

    private static readonly string[] SentenceMarks = { ".", "!", "?", "▁.", "▁?", "▁..." };

    public IndexTtsTokenizer(SentencePieceModel model, IndexTtsTextNormalizer? normalizer)
    {
        Model = model ?? throw new ArgumentNullException(nameof(model));
        Normalizer = normalizer;
    }

    public SentencePieceModel Model { get; }
    public IndexTtsTextNormalizer? Normalizer { get; }

    /// <summary><c>tokenize_by_CJK_char</c>.</summary>
    internal static string SplitCjk(string line)
    {
        var parts = Cjk.Split(PythonText.Strip(line));
        return string.Join(" ", parts.Select(PythonText.Strip).Where(w => w.Length > 0).Select(w => w.ToUpperInvariant()));
    }

    /// <summary><c>tokenize</c>: the BPE pieces of a text.</summary>
    public List<string> Tokenize(string text)
    {
        if (text.Length == 0) return new List<string>();
        if (PythonText.Strip(text).Length != 1)
        {
            if (Normalizer is not null) text = Normalizer.Normalize(text);
            text = SplitCjk(text);
        }
        return Model.EncodePieces(text).Select(p => p.Piece).ToList();
    }

    public int[] ToIds(IEnumerable<string> pieces) => pieces.Select(Model.PieceToId).ToArray();

    /// <summary>The token sequence in segments (<c>split_sentences</c>).</summary>
    public static List<List<string>> SplitSegments(IReadOnlyList<string> tokens, int maxTokens = 120) =>
        SplitByToken(tokens, SentenceMarks, maxTokens);

    /// <summary>The split of index-tts v1.5.0 (<c>split_sentences_by_token</c>): a segment ends at a split token; one that
    /// outgrows the limit is cut at its commas, else at its hyphens, else by length; neighbours that fit together are
    /// merged.</summary>
    internal static List<List<string>> SplitByToken(IReadOnlyList<string> tokens, IReadOnlyCollection<string> splitTokens, int maxTokens)
    {
        var segments = new List<List<string>>();
        var current = new List<string>();
        int length = 0;
        bool splitsCommas = splitTokens.Contains(",") || splitTokens.Contains("▁,");
        for (int i = 0; i < tokens.Count; i++)
        {
            current.Add(tokens[i]);
            length++;
            if (length <= maxTokens)
            {
                if (length <= 2 || !splitTokens.Contains(tokens[i])) continue;
                // The release appends a following quote to this segment; its "i += 1" does not skip it in a
                // Python for loop, so the quote also starts the next segment.
                if (i < tokens.Count - 1 && tokens[i + 1] is ("'" or "▁'")) current.Add(tokens[i + 1]);
                segments.Add(current);
            }
            else if (!splitsCommas && (current.Contains(",") || current.Contains("▁,")))
            {
                segments.AddRange(SplitByToken(current, new[] { ",", "▁," }, maxTokens));
            }
            else if (!splitTokens.Contains("-") && current.Contains("-"))
            {
                segments.AddRange(SplitByToken(current, new[] { "-" }, maxTokens));
            }
            else
            {
                for (int j = 0; j < current.Count; j += maxTokens)
                    segments.Add(current.GetRange(j, Math.Min(maxTokens, current.Count - j)));
            }
            current = new List<string>();
            length = 0;
        }
        if (length > 0) segments.Add(current);

        var merged = new List<List<string>>();
        foreach (var segment in segments)
        {
            if (merged.Count > 0 && merged[^1].Count + segment.Count <= maxTokens) merged[^1].AddRange(segment);
            else merged.Add(segment);
        }
        return merged;
    }
}
