using System.Text;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>F5-TTS's reading of a text (SWivid/F5-TTS <c>convert_char_to_pinyin</c>, MIT): Latin text by character, Chinese
/// words by jieba in pinyin with tone numbers and tone sandhi, a space before each syllable.</summary>
internal static class PinyinCharacters
{
    private static readonly Lazy<string[]> SymbolTable = new(() => ChineseText.ReadLines("f5tts_pinyin_vocabulary.txt.gz").ToArray(), isThreadSafe: true);

    /// <summary>The released models' 2545 symbols (<c>data/Emilia_ZH_EN_pinyin/vocab.txt</c>); id 0 is the space.</summary>
    internal static string[] Symbols => SymbolTable.Value;

    internal static List<string> Convert(string text)
    {
        var result = new List<string>();
        text = text.Replace(';', ',').Replace('\u201C', '"').Replace('\u201D', '"').Replace('\u2018', '\'').Replace('\u2019', '\'');
        foreach (string segment in Jieba.Default.Cut(text))
        {
            var characters = ChineseText.Codepoints(segment);
            int bytes = Encoding.UTF8.GetByteCount(segment);
            if (bytes == characters.Count)
            {
                if (result.Count > 0 && bytes > 1 && result[result.Count - 1] is not (" " or ":" or "'" or "\"")) result.Add(" ");
                result.AddRange(characters);
            }
            else if (bytes == 3 * characters.Count)
            {
                var readings = PypinyinReader.Tone3Sandhi.Read(segment).ToList();
                for (int i = 0; i < characters.Count; i++)
                {
                    if (IsChinese(characters[i])) result.Add(" ");
                    // Punctuation between Chinese characters comes back as one run, so a word can have fewer readings than characters.
                    if (i < readings.Count) result.Add(readings[i]);
                }
            }
            else
            {
                foreach (string c in characters)
                {
                    if (IsChinese(c))
                    {
                        result.Add(" ");
                        result.AddRange(PypinyinReader.Tone3Sandhi.Read(c));
                    }
                    else result.Add(c);
                }
            }
        }
        return result;
    }

    private static bool IsChinese(string c) => c.Length == 1 && c[0] is >= '\u3100' and <= '\u9fff';
}
