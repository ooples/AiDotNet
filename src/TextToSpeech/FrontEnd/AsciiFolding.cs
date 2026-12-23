using System.Collections.Concurrent;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Text;
using AiDotNet.Helpers;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// Spells any Unicode text in ASCII: accents are dropped, other scripts romanized and symbols written out.
/// </summary>
/// <remarks>
/// <para>The spellings come from Unicode's data (<c>tools/reference-data/ascii_folding_resources.py</c>): CLDR's
/// transliteration rules and character fallbacks, the character database's decompositions and Unihan's Mandarin readings,
/// which kanji get too. Kana follow the Hepburn system and Hangul syllables the letter values of the Revised Romanization
/// of Korean. Romanization is by letter: a few scripts' contextual rules (Thai tones, Khmer registers) are not applied.</para>
/// <para>A character that none of these covers (most emoji, box drawing, some historic scripts) is replaced by the text
/// given to the constructor, nothing by default, and named once per instance in a warning through <see cref="Trace"/>.</para>
/// </remarks>
internal sealed class AsciiFolding(string replacement = "")
{
    private static readonly Lazy<Table> Shared = new(() => new Table(), isThreadSafe: true);
    private static readonly HepburnRomanizer Romanizer = new(LongVowels.Unmarked);

    private static readonly string[] Initials = { "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "", "j", "jj", "ch", "k", "t", "p", "h" };
    private static readonly string[] Vowels = { "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae", "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i" };
    private static readonly string[] Finals = { "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l", "l", "l", "p", "l", "m", "p", "p", "t", "t", "ng", "t", "t", "k", "t", "p", "t" };

    private readonly ConcurrentDictionary<int, bool> _reported = new();

    /// <summary>The text in ASCII.</summary>
    internal string Convert(string text)
    {
        int plain = 0;
        while (plain < text.Length && text[plain] < 128) plain++;
        if (plain == text.Length) return text;
        text = Compose(text);
        plain = 0;
        while (plain < text.Length && text[plain] < 128) plain++;
        var table = Shared.Value;
        var output = new StringBuilder(text.Length + 16);
        output.Append(text, 0, plain);
        string inherent = "", waiting = "", han = "";   // a consonant's own vowel, a vowel written too early, the last Han syllable
        bool afterHan = false, nasal = false;
        List<string>? uncovered = null;

        void Append(string value)
        {
            if (value.Length == 0) return;
            output.Append(inherent);
            inherent = "";
            if (nasal) output.Append(value[0] is 'p' or 'b' or 'm' || !char.IsLetter(value[0]) ? 'm' : 'n');
            nasal = false;
            // Han syllables stand apart from what is around them.
            if (afterHan && char.IsLetterOrDigit(value[0])) output.Append(' ');
            afterHan = false;
            output.Append(value);
        }

        void Release()
        {
            if (waiting.Length == 0) return;
            string value = waiting;
            waiting = "";
            Append(value);
        }

        for (int i = plain; i < text.Length;)
        {
            char c = text[i];
            if (c < 128)
            {
                Release();
                Append(c.ToString());
                i++;
                continue;
            }
            if (Kana.IsKana(c))
            {
                int end = i + 1;
                // Words in katakana stand apart from the hiragana around them.
                bool hiragana = c <= 'ゟ';
                while (end < text.Length && Kana.IsKana(text[end]) && (text[end] == 'ー' || text[end] <= 'ゟ' == hiragana)) end++;
                Release();
                if (i > 0 && Kana.IsKana(text[i - 1])) Append(" ");
                Append(Romanizer.Convert(text.Substring(i, end - i)));
                i = end;
                continue;
            }
            if (c is >= '\uac00' and <= '\ud7a3')
            {
                int index = c - 0xac00;
                Release();
                Append(Initials[index / 588] + Vowels[index % 588 / 28] + Finals[index % 28]);
                i++;
                continue;
            }
            if (i + 1 < text.Length && table.Pairs.TryGetValue((c, text[i + 1]), out string? pair))
            {
                Release();
                Append(pair);
                i += 2;
                continue;
            }
            if (i + 1 < text.Length && table.ConsonantPairs.TryGetValue((c, text[i + 1]), out pair))
            {
                Append(pair);
                Release();
                inherent = "a";
                i += 2;
                continue;
            }
            int code = char.IsSurrogatePair(text, i) ? char.ConvertToUtf32(text, i) : c;
            i += code > 0xffff ? 2 : 1;
            var (kind, value) = table[code];
            if (c == '々' && han.Length > 0) (kind, value) = ('H', han);
            switch (kind)
            {
                case '=':
                    // A vowel written first is read after its consonant.
                    if (value.Length == 0) break;
                    if (!char.IsLetter(value[0])) Release();
                    Append(value);
                    Release();
                    break;
                case 'N':
                    output.Append(inherent);
                    inherent = "";
                    nasal = true;
                    break;
                case 'S':
                    string kept = inherent;
                    inherent = "";
                    Append(value);
                    inherent = kept;
                    break;
                case 'C':
                case 'O':
                    Append(value);
                    if (waiting.Length > 0) Release();
                    else inherent = kind == 'C' ? "a" : "o";
                    break;
                case 'V':
                    inherent = "";
                    Append(value);
                    break;
                case 'P':
                    Release();
                    waiting = value;
                    break;
                case 'H':
                    Release();
                    output.Append(inherent);
                    inherent = "";
                    if (output.Length > 0 && char.IsLetterOrDigit(output[output.Length - 1])) output.Append(' ');
                    output.Append(value);
                    han = value;
                    afterHan = true;
                    break;
                default:
                    Release();
                    Append(replacement);
                    if (_reported.TryAdd(code, true)) (uncovered ??= new List<string>()).Add($"U+{code:X4}");
                    break;
            }
        }
        Release();
        output.Append(inherent);
        if (nasal) output.Append('m');
        if (uncovered is not null)
            Trace.TraceWarning($"No ASCII spelling is known for {string.Join(", ", uncovered)}; replaced by \"{replacement}\". Each character is reported once.");
        return output.ToString();
    }

    /// <summary>The composed form of the text, with U+FFFD for unpaired surrogates, which can't be normalized.</summary>
    private static string Compose(string text)
    {
        StringBuilder? repaired = null;
        for (int i = 0; i < text.Length; i++)
        {
            if (!char.IsSurrogate(text[i])) continue;
            if (char.IsSurrogatePair(text, i)) i++;
            else (repaired ??= new StringBuilder(text))[i] = '\ufffd';
        }
        string valid = repaired?.ToString() ?? text;
        try
        {
            return valid.Normalize(NormalizationForm.FormC);
        }
        catch (ArgumentException)
        {
            // Some platforms refuse text with noncharacters such as U+FFFF; it is then converted as it is.
            return valid;
        }
    }

    private sealed class Table
    {
        private readonly (char Kind, string Value)[]?[] _pages = new (char, string)[]?[0x1100];

        internal Dictionary<(char, char), string> Pairs { get; } = new();
        internal Dictionary<(char, char), string> ConsonantPairs { get; } = new();

        internal Table()
        {
            using var stream = EmbeddedData.Open("AiDotNet.TextToSpeech.FrontEnd.ascii_folding.txt.gz")
                ?? throw new InvalidDataException("The embedded resource ascii_folding.txt.gz is missing.");
            using var gzip = new GZipStream(stream, CompressionMode.Decompress);
            using var reader = new StreamReader(gzip, Encoding.UTF8);
            var values = new Dictionary<string, string>(StringComparer.Ordinal);   // one string for equal spellings
            while (reader.ReadLine() is { } line)
            {
                if (line.Length == 0 || line[0] == ';') continue;
                string[] fields = line.Split('\t');
                int code = int.Parse(fields[0].Substring(1), NumberStyles.HexNumber, CultureInfo.InvariantCulture);
                if (line[0] is '2' or '3')
                {
                    var pairs = line[0] == '2' ? Pairs : ConsonantPairs;
                    for (int i = 1; i + 1 < fields.Length; i += 2) pairs[((char)code, fields[i][0])] = fields[i + 1];
                    continue;
                }
                for (int i = 1; i < fields.Length; i++, code++)
                {
                    string value = fields[i].Replace("\\n", "\n");
                    if (!values.TryGetValue(value, out string? shared)) values[value] = shared = value;
                    (_pages[code >> 8] ??= new (char, string)[256])[code & 255] = (line[0], shared);
                }
            }
        }

        internal (char Kind, string Value) this[int code] => _pages[code >> 8] is { } page ? page[code & 255] : ('\0', "");
    }
}
