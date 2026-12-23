using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.Helpers;
using AiDotNet.TextToSpeech.FrontEnd;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Romanizes Chinese as pinyin with the tone as a digit after each syllable: ni3 hao3.</summary>
/// <remarks>
/// <para>XTTS romanizes Chinese before tokenization (arXiv 2406.04904, Sec. 2). The paper doesn't say how it writes tones, nor that
/// it drops them, so they are kept: they tell words apart. Digits 1 to 4, 0 for the neutral tone and v for ü are our choice of notation;
/// it keeps the text in ASCII.</para>
/// <para>The readings are Unihan's kMandarin, one for each character. Ours: a character with several readings always gets that one
/// (银行 is read yin2 xing2), and tones that change next to each other in speech are written unchanged.</para>
/// </remarks>
internal sealed class XttsPinyin(AsciiFolding folding)
{
    private static readonly Lazy<Dictionary<string, string>> Syllables = new(Load, isThreadSafe: true);
    private static readonly Regex SpaceBeforeMark = new(@" +(?=[.,!?;:)\]""'])", RegexOptions.CultureInvariant);

    internal string Convert(string text)
    {
        var output = new StringBuilder(text.Length * 4);
        var other = new StringBuilder();
        for (int i = 0; i < text.Length; i++)
        {
            string character = i + 1 < text.Length && char.IsSurrogatePair(text, i) ? text.Substring(i++, 2) : text[i].ToString();
            // 〇, the zero of years, has no Unihan entry.
            if (character == "〇") character = "零";
            if (!Syllables.Value.TryGetValue(character, out string? syllable)) { other.Append(character); continue; }
            Flush();
            output.Append(' ').Append(syllable).Append(' ');
        }
        Flush();
        return SpaceBeforeMark.Replace(output.ToString(), "");

        void Flush()
        {
            if (other.Length > 0) output.Append(folding.Convert(other.ToString()));
            other.Clear();
        }
    }

    private static Dictionary<string, string> Load()
    {
        using var stream = EmbeddedData.Open("AiDotNet.TextToSpeech.FrontEnd.mandarin_syllables.txt.gz")
            ?? throw new InvalidDataException("The embedded resource mandarin_syllables.txt.gz is missing.");
        using var gzip = new GZipStream(stream, CompressionMode.Decompress);
        using var reader = new StreamReader(gzip, Encoding.UTF8);
        var syllables = new Dictionary<string, string>(StringComparer.Ordinal);
        while (reader.ReadLine() is { } line)
        {
            if (line.Length == 0 || line[0] == ';') continue;
            int tab = line.IndexOf('\t');
            string syllable = line.Substring(0, tab);
            for (int i = tab + 1; i < line.Length; i++)
            {
                int length = char.IsSurrogatePair(line, i) ? 2 : 1;
                syllables[line.Substring(i, length)] = syllable;
                i += length - 1;
            }
        }
        return syllables;
    }
}
