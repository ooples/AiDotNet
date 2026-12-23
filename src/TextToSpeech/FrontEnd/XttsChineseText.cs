using System.Text.RegularExpressions;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>Coqui XTTS's zh_num2words.TextNorm followed by full pypinyin TONE3 transliteration.</summary>
internal static class XttsChineseText
{
    private const string Punctuation = "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃《》「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏·〈〉-!\"#$%&'()*+,-./:;<=>?@[\\]^_\x60{|}~";

    internal static string Normalize(string text)
    {
        string numbers = ChineseNswNormalizer.Normalize(text);
        var normalized = new string(numbers.Select(c => Punctuation.IndexOf(c) >= 0 ? ',' : c).ToArray());
        // The release reads these two as words; the other symbols it knows are commas by now.
        foreach (char c in normalized)
            if (c is '£' or '°')
                throw UnavailableTextStep.Error($"Reading the symbol U+{(int)c:X4} aloud in Chinese", "Write the symbol as a word.");
        normalized = Regex.Replace(normalized, @"\s+", " ").Trim();
        return Regex.Replace(string.Concat(PypinyinReader.XttsTone3.Read(normalized)), @"\s+", " ");
    }
}
