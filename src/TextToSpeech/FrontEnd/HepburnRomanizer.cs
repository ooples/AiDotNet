using System.Text;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>How <see cref="HepburnRomanizer"/> writes long vowels.</summary>
internal enum LongVowels
{
    /// <summary>With a macron: tōkyō.</summary>
    Macron,

    /// <summary>Like short vowels, as in place names in English text: tokyo.</summary>
    Unmarked,

    /// <summary>Letter by letter as the kana are written: toukyou; a length mark doubles the vowel.</summary>
    AsWritten,
}

/// <summary>
/// Romanizes kana by the modified Hepburn system (ANSI Z39.11-1972; the kana chart of the Japanese cabinet notice on
/// romanization is the same but for loanword syllables): shi, chi, tsu, fu, ji, zu; っ doubles the next consonant (tch
/// before ch); ん is n, with an apostrophe before a vowel or y; ou, oo and uu are long vowels, ei and ii are not marked.
/// </summary>
internal sealed class HepburnRomanizer(LongVowels longVowels = LongVowels.Macron)
{
    private static readonly Dictionary<string, string> Syllables = Build();

    private static Dictionary<string, string> Build()
    {
        var table = new Dictionary<string, string>(StringComparer.Ordinal);
        void Row(string kana, string romaji)
        {
            string[] sounds = romaji.Split(' ');
            for (int i = 0; i < sounds.Length; i++) table[kana.Substring(i, 1)] = sounds[i];
        }
        Row("アイウエオ", "a i u e o");
        Row("カキクケコ", "ka ki ku ke ko");
        Row("ガギグゲゴ", "ga gi gu ge go");
        Row("サシスセソ", "sa shi su se so");
        Row("ザジズゼゾ", "za ji zu ze zo");
        Row("タチツテト", "ta chi tsu te to");
        Row("ダヂヅデド", "da ji zu de do");
        Row("ナニヌネノ", "na ni nu ne no");
        Row("ハヒフヘホ", "ha hi fu he ho");
        Row("バビブベボ", "ba bi bu be bo");
        Row("パピプペポ", "pa pi pu pe po");
        Row("マミムメモ", "ma mi mu me mo");
        Row("ヤユヨラリルレロ", "ya yu yo ra ri ru re ro");
        Row("ワヰヱヲヴヷヸヹヺ", "wa i e o vu va vi ve vo");
        Row("ァィゥェォャュョヮヵヶ", "a i u e o ya yu yo wa ka ke");
        // Palatalized syllables: the i of the row gives way to y, or to nothing after sh, ch and j.
        foreach (char c in "キギニヒビピミリシチジヂ")
        {
            string stem = table[c.ToString()];
            stem = stem.Substring(0, stem.Length - 1);
            string glide = stem is "sh" or "ch" or "j" ? "" : "y";
            table[c + "ャ"] = stem + glide + "a";
            table[c + "ュ"] = stem + glide + "u";
            table[c + "ョ"] = stem + glide + "o";
            if (glide.Length == 0) table[c + "ェ"] = stem + "e";
            else table[c + "ェ"] = stem + "ye";
        }
        // Loanword syllables: the consonant with the small vowel.
        void Loan(string first, string consonant, string small)
        {
            foreach (char v in small) table[first + v] = consonant + table[v.ToString()];
        }
        Loan("フ", "f", "ァィェォ");
        Loan("ヴ", "v", "ァィェォ");
        Loan("ウ", "w", "ィェォ");
        Loan("ツ", "ts", "ァィェォ");
        Loan("ク", "kw", "ァィェォ");
        Loan("グ", "gw", "ァィェォ");
        Loan("テ", "t", "ィ");
        Loan("デ", "d", "ィ");
        Loan("ト", "t", "ゥ");
        Loan("ド", "d", "ゥ");
        Loan("ス", "s", "ィ");
        Loan("ズ", "z", "ィ");
        table["クヮ"] = "kwa";
        table["グヮ"] = "gwa";
        table["イェ"] = "ye";
        table["テュ"] = "tyu";
        table["デュ"] = "dyu";
        table["フュ"] = "fyu";
        table["ヴュ"] = "vyu";
        return table;
    }

    /// <summary>Romanizes the kana in a text; everything else stays.</summary>
    internal string Convert(string text)
    {
        string kana = Repeat(Kana.ToKatakana(text));
        var output = new StringBuilder();
        bool geminate = false, nasal = false;
        for (int i = 0; i < kana.Length;)
        {
            char c = kana[i];
            if (c == 'ッ')
            {
                geminate = true;
                i++;
                continue;
            }
            if (c == 'ン')
            {
                output.Append('n');
                nasal = true;
                geminate = false;
                i++;
                continue;
            }
            if (c == 'ー')
            {
                Lengthen(output);
                i++;
                continue;
            }
            int length = 2;
            if (i + 1 >= kana.Length || !Syllables.TryGetValue(kana.Substring(i, 2), out string? sound))
            {
                length = 1;
                if (!Syllables.TryGetValue(c.ToString(), out sound))
                {
                    output.Append(c);
                    geminate = nasal = false;
                    i++;
                    continue;
                }
            }
            if (geminate && IsConsonant(sound[0])) output.Append(sound.StartsWith("ch", StringComparison.Ordinal) ? 't' : sound[0]);
            if (nasal && (!IsConsonant(sound[0]) || sound[0] == 'y')) output.Append('\'');
            geminate = nasal = false;
            i += length;
            // う after o or u, and お after o, only lengthen the vowel before them.
            char last = output.Length > 0 ? output[output.Length - 1] : '\0';
            if (longVowels != LongVowels.AsWritten && length == 1 && ((c == 'ウ' && last is 'o' or 'u') || (c == 'オ' && last == 'o'))) Lengthen(output);
            else output.Append(sound);
        }
        return output.ToString();
    }

    /// <summary>Writes out the marks that repeat the kana before them, plain (ヽ) or voiced (ヾ).</summary>
    private static string Repeat(string kana)
    {
        if (kana.IndexOf('ヽ') < 0 && kana.IndexOf('ヾ') < 0) return kana;
        var output = new StringBuilder(kana.Length);
        foreach (char c in kana)
        {
            char last = output.Length > 0 ? output[output.Length - 1] : '\0';
            if (c is not ('ヽ' or 'ヾ')) output.Append(c);
            else if (last == '\0') continue;
            // Each voiced kana follows its plain one in Unicode.
            else output.Append(c == 'ヾ' && "カキクケコサシスセソタチツテトハヒフヘホ".IndexOf(last) >= 0 ? (char)(last + 1) : last);
        }
        return output.ToString();
    }

    private static bool IsConsonant(char c) => c is not ('a' or 'i' or 'u' or 'e' or 'o');

    private void Lengthen(StringBuilder output)
    {
        if (output.Length == 0) return;
        int at = "aiueo".IndexOf(output[output.Length - 1]);
        if (at < 0 || longVowels == LongVowels.Unmarked) return;
        if (longVowels == LongVowels.AsWritten) output.Append("aiueo"[at]);
        else output[output.Length - 1] = "āīūēō"[at];
    }
}

/// <summary>The two kana scripts as each other.</summary>
internal static class Kana
{
    private const int Offset = 'ァ' - 'ぁ';

    internal static bool IsKana(char c) => c is >= 'ぁ' and <= 'ゖ' or >= 'ァ' and <= 'ヺ' or 'ー' or 'ゝ' or 'ゞ' or 'ヽ' or 'ヾ';

    internal static string ToKatakana(string text) => Shift(text, 'ぁ', 'ゖ', 'ゝ', 'ゞ', Offset);

    internal static string ToHiragana(string text) => Shift(text, 'ァ', 'ヶ', 'ヽ', 'ヾ', -Offset);

    private static string Shift(string text, char first, char last, char mark1, char mark2, int offset)
    {
        var output = new StringBuilder(text.Length);
        foreach (char c in text)
            output.Append((c >= first && c <= last) || c == mark1 || c == mark2 ? (char)(c + offset) : c);
        return output.ToString();
    }
}
