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
    private static readonly Regex Annotation = new(@"<[^<>|\r\n]+\|[^<>|\r\n]+>", Options);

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
        if (Annotation.IsMatch(text))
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
        if (maxTokens <= 0) throw new ArgumentOutOfRangeException(nameof(maxTokens));

        var segments = new List<List<string>>();
        var current = new List<string>();
        for (int i = 0; i < tokens.Count; i++)
        {
            current.Add(tokens[i]);
            if (current.Count <= maxTokens)
            {
                if (current.Count <= 2 || !splitTokens.Contains(tokens[i])) continue;
                AppendFollowingQuote(tokens, i, current);
                segments.Add(current);
            }
            else
            {
                // The buffer is exactly one piece over the limit. A real cut leaves a suffix that
                // already fits. Try each delimiter once, even when both occur only at the edges.
                var parts = CutOverflow(current, commas: true) ?? CutOverflow(current, commas: false);
                if (parts is null)
                {
                    segments.Add(current.GetRange(0, maxTokens));
                    segments.Add(new List<string> { current[maxTokens] });
                }
                else segments.AddRange(Merge(parts, maxTokens));
            }
            current = new List<string>();
        }
        if (current.Count > 0) segments.Add(current);
        return Merge(segments, maxTokens);
    }

    private static List<List<string>>? CutOverflow(List<string> tokens, bool commas)
    {
        int start = 0;
        List<List<string>>? parts = null;
        // As in the sentence pass, ignore delimiters in the first two positions of each part.
        // A delimiter at the overflow position itself cannot shorten the buffer.
        for (int i = 2; i < tokens.Count - 1; i++)
        {
            if (commas ? tokens[i] is not ("," or "▁,") : tokens[i] != "-") continue;
            var part = tokens.GetRange(start, i - start + 1);
            AppendFollowingQuote(tokens, i, part);
            (parts ??= new List<List<string>>()).Add(part);
            start = i + 1;
            i += 2;
        }
        parts?.Add(tokens.GetRange(start, tokens.Count - start));
        return parts;
    }

    private static void AppendFollowingQuote(IReadOnlyList<string> tokens, int i, List<string> segment)
    {
        // The release appends a following quote to this segment but does not skip it in its
        // Python for loop, so the quote also starts the next segment.
        if (i < tokens.Count - 1 && tokens[i + 1] is ("'" or "▁'")) segment.Add(tokens[i + 1]);
    }

    private static List<List<string>> Merge(List<List<string>> segments, int maxTokens)
    {
        var merged = new List<List<string>>();
        foreach (var segment in segments)
        {
            if (merged.Count > 0 && merged[^1].Count + segment.Count <= maxTokens) merged[^1].AddRange(segment);
            else merged.Add(segment);
        }
        return merged;
    }
}
