using System.IO;
using System.IO.Compression;
using System.Text;
using AiDotNet.Helpers;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// Reads Japanese text in kana: <see cref="MeCab"/> cuts it into the words of UniDic by context, and each word has its
/// dictionary reading.
/// </summary>
/// <remarks>
/// The readings are UniDic's "kana" feature (<c>tools/reference-data/unidic_readings_resources.py</c>), the spelling in
/// kana rather than the sound: the particles は, へ and を stay as written and long vowels are spelled out (トウキョウ).
/// A kanji outside the dictionary's words is read as a word of its own, and stays as it is when it has none.
/// </remarks>
internal sealed class JapaneseReadings
{
    private static readonly Lazy<Table> Shared = new(() => new Table(), isThreadSafe: true);

    // UniDic prefers the formal readings of these words; everyday speech has the others.
    private static readonly Dictionary<string, (string Formal, string Usual)> Everyday = new(StringComparer.Ordinal)
    {
        ["私"] = ("ワタクシ", "ワタシ"),
        ["日本"] = ("ニッポン", "ニホン"),
    };

    /// <summary>
    /// Cuts a text into words with their readings. The originals joined give the text, white space included.
    /// </summary>
    internal List<(string Orig, string Kana, string Hira)> Convert(string text)
    {
        var segments = new List<(string, string, string)>();
        int at = 0;
        foreach (var (surface, token) in text.Length == 0 ? Array.Empty<(string, int)>() : MeCab.UnidicLite.ParseCutlet(text))
        {
            if (surface.Length == 0) continue;
            int found = text.IndexOf(surface, at, StringComparison.Ordinal);
            if (found < 0) continue;
            if (found > at) Add(segments, text.Substring(at, found - at), -1);
            Add(segments, surface, token);
            at = found + surface.Length;
        }
        if (at < text.Length) Add(segments, text.Substring(at), -1);
        return segments;
    }

    /// <summary>The whole text with its kanji and hiragana in katakana.</summary>
    internal string ToKatakana(string text) => string.Concat(Convert(text).Select(s => s.Kana));

    private static void Add(List<(string, string, string)> segments, string surface, int token)
    {
        string kana = Reading(surface, token);
        segments.Add((surface, kana, Kana.ToHiragana(kana)));
    }

    private static string Reading(string surface, int token)
    {
        string? reading = token >= 0 ? Shared.Value.Reading(token, surface) : null;
        if (reading is not null)
            return Everyday.TryGetValue(surface, out var choice) && reading == choice.Formal ? choice.Usual : reading;
        if (!surface.Any(IsKanji)) return Kana.ToKatakana(surface);
        if (surface.Length == 1) return surface;
        // An unknown word: its characters one by one.
        var output = new StringBuilder();
        foreach (char c in surface)
        {
            string single = c.ToString();
            var words = IsKanji(c) ? MeCab.UnidicLite.ParseCutlet(single) : Array.Empty<(string, int)>();
            output.Append(words.Count == 1 ? Reading(single, words[0].Token) : Kana.ToKatakana(single));
        }
        return output.ToString();
    }

    private static bool IsKanji(char c) => c is >= '\u4e00' and <= '\u9fff' or >= '\u3400' and <= '\u4dbf' or '々' or '〆' or '〇';

    /// <summary>The readings by token, kept as UTF-8 bytes: a string for each of 756,264 words would take ten times the memory.</summary>
    private sealed class Table
    {
        private readonly byte[] _bytes;
        private readonly int[] _starts;

        internal Table()
        {
            using var stream = EmbeddedData.Open("AiDotNet.TextToSpeech.FrontEnd.unidic_readings.gz")
                ?? throw new InvalidDataException("The embedded resource unidic_readings.gz is missing.");
            using var gzip = new GZipStream(stream, CompressionMode.Decompress);
            using var buffer = new MemoryStream(7 << 20);
            gzip.CopyTo(buffer);
            _bytes = buffer.ToArray();
            int start = 0;
            // The licence text ends with an empty line.
            while (_bytes[start] != '\n' || _bytes[start + 1] != '\n') start++;
            start += 2;
            var starts = new List<int>(760000);
            while (start < _bytes.Length)
            {
                starts.Add(start);
                start = Array.IndexOf(_bytes, (byte)'\n', start) + 1;
            }
            starts.Add(_bytes.Length);
            _starts = starts.ToArray();
        }

        /// <summary>The reading of a token with the given surface, or null when the dictionary has none.</summary>
        internal string? Reading(int token, string surface)
        {
            int start = _starts[token], length = _starts[token + 1] - start - 1;
            string plain = Kana.ToKatakana(surface);
            if (length == 0) return plain;
            if (_bytes[start] == '*') return null;
            int kept = _bytes[start] - 'A';
            return Encoding.UTF8.GetString(_bytes, start + 1, length - 1) + plain.Substring(plain.Length - kept);
        }
    }
}
