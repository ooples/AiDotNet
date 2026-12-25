using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.TextToSpeech.FrontEnd;
using AiDotNet.TextToSpeech.VoiceCloning;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// MeloTTS's Japanese front end against MeloTTS's own japanese.py (tools/reference-data/melo_japanese_reference.py):
/// normalized text, bert-base-japanese-v3 word pieces, phones, tones and phones per piece of sentences; kata2phoneme; and
/// the error for text with numbers, kanji or hiragana, whose reading as katakana is not available.
/// </summary>
public class MeloJapaneseFrontEndTests
{
    private static JsonElement Load()
    {
        const string name = "melo_japanese_reference.json";
        string relative = Path.Combine("TextToSpeech", "ReferenceData", name);
        string copied = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(copied)) return JsonDocument.Parse(File.ReadAllText(copied)).RootElement;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static string Join(JsonElement array) => string.Join(" ", array.EnumerateArray().Select(v => v.ToString()));

    // Digits, hiragana or kanji after NFKC.
    private static bool NeedsReading(string text) => text.Normalize(System.Text.NormalizationForm.FormKC)
        .Any(c => c is >= '0' and <= '9' or >= '\u3040' and <= '\u309F' or >= '\u3400' and <= '\u4DBF' or >= '\u4E00' and <= '\u9FFF');

    [Fact(Timeout = 300000)]
    public async Task Sentences_MatchMeloTTS()
    {
        await Task.Yield();
        var frontEnd = MeloJapaneseFrontEnd.Default;
        foreach (var s in Load().GetProperty("sentences").EnumerateArray())
        {
            string text = s.GetProperty("text").GetString()!;
            string normalized = s.GetProperty("normalized").GetString() ?? "";
            if (NeedsReading(text)) Assert.Throws<NotSupportedException>(() => frontEnd.Normalize(text));
            else Assert.Equal(normalized, frontEnd.Normalize(text));
            Assert.Equal(Join(s.GetProperty("pieces")), string.Join(" ", frontEnd.WordPieces(normalized)));
            if (s.TryGetProperty("fails", out _))
            {
                Assert.Throws<ArgumentException>(() => frontEnd.G2P(normalized));
                continue;
            }
            var (phones, tones, perPiece) = frontEnd.G2P(normalized);
            Assert.True(Join(s.GetProperty("phones")) == string.Join(" ", phones),
                $"{text}: phones\n expected {Join(s.GetProperty("phones"))}\n actual   {string.Join(" ", phones)}");
            Assert.Equal(Join(s.GetProperty("tones")), string.Join(" ", tones));
            Assert.Equal(Join(s.GetProperty("word2ph")), string.Join(" ", perPiece));
        }
    }

    [Fact]
    public void ConsecutiveLongVowels_RequireAPrecedingLetter()
    {
        var frontEnd = MeloJapaneseFrontEnd.Default;
        Assert.Equal("アーー", frontEnd.Normalize("アーー"));
        // The released phoneme fixture gives a long-vowel mark no separate phone.
        Assert.Equal(new[] { "a" }, frontEnd.KatakanaToPhonemes("アーー"));
        Assert.Throws<NotSupportedException>(() => frontEnd.Normalize("ーア"));
    }

    [Fact]
    public void Chatterbox_PreservesSupplementaryKana_ButRequiresAReadingForKanji()
    {
        const string kana = "ア\U0001B150\U0001B152\U0001B164\U0001B167";
        Assert.Equal(kana, ChatterboxMultilingualText.Hiragana(kana));
        var error = Assert.Throws<NotSupportedException>(() => ChatterboxMultilingualText.Hiragana(kana + "\U00020000"));
        Assert.Contains("U+20000", error.Message);
    }

    [Fact(Timeout = 300000)]
    public async Task KatakanaMatchesTheReference_AndOtherTextIsRefused()
    {
        await Task.Yield();
        var reference = Load();
        var mismatches = new List<string>();
        foreach (var k in reference.GetProperty("kakasi").EnumerateArray())
        {
            string text = k.GetProperty("text").GetString() ?? "";
            if (NeedsReading(text)) Assert.Throws<NotSupportedException>(() => MeloJapaneseFrontEnd.Default.Normalize(text));
        }
        foreach (var n in reference.GetProperty("numbers").EnumerateArray())
            Assert.Throws<NotSupportedException>(() => MeloJapaneseFrontEnd.ConvertNumbers(n.GetProperty("text").GetString() ?? ""));
        Assert.Equal("ラーメントコーヒー", MeloJapaneseFrontEnd.Default.Normalize("ラーメントコーヒー"));
        var error = Assert.Throws<NotSupportedException>(() => MeloJapaneseFrontEnd.Default.Normalize("日本"));
        Assert.Contains("katakana", error.Message);
        foreach (var k in reference.GetProperty("katakana").EnumerateArray())
        {
            string text = k.GetProperty("text").GetString()!, expected = Join(k.GetProperty("phonemes"));
            string actual = string.Join(" ", MeloJapaneseFrontEnd.Default.KatakanaToPhonemes(text));
            if (expected != actual) mismatches.Add($"kata2phoneme {text}: {expected} vs {actual}");
        }
        Assert.True(mismatches.Count == 0, string.Join(Environment.NewLine, mismatches));
    }
}
