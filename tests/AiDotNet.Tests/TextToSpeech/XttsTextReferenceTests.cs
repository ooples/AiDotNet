using System.Text.Json;
using AiDotNet.TextToSpeech.VoiceCloning;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

public sealed class XttsTextReferenceTests
{
    [Fact]
    public void Hindi_MatchesTheReleasedBasicCleanerWithoutInventingNumberExpansions()
    {
        Assert.Contains("hi", XTTSv2Options.ReleasedLanguages);
        using var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "TextToSpeech", "ReferenceData", "xtts_hindi_reference.json")));
        foreach (var item in reference.RootElement.GetProperty("cases").EnumerateArray())
            Assert.Equal(item.GetProperty("expected").GetString(), XTTSv2<double>.NormalizeText(
                item.GetProperty("text").GetString()!, "hi"));
    }

    [Fact]
    public void NumberBoundaries_NeedTheUnavailableCleaner()
    {
        using var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "TextToSpeech", "ReferenceData", "xtts_number_boundaries.json")));
        foreach (var item in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string language = item.GetProperty("language").GetString() ?? "", text = item.GetProperty("text").GetString() ?? "";
            var error = Assert.Throws<NotSupportedException>(() => XTTSv2<double>.NormalizeText(text, language));
            Assert.Contains("SynthesizeTokens", error.Message);
        }
    }

    [Fact]
    public void KoreanAcademicRomanization_MatchesEveryConsonantBoundaryAndEveryHangulSyllable()
    {
        using var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "TextToSpeech", "ReferenceData", "hangul_academic_reference.json")));
        foreach (var item in reference.RootElement.GetProperty("cases").EnumerateArray())
            Assert.Equal(item.GetProperty("expected").GetString(), AiDotNet.TextToSpeech.FrontEnd.HangulAcademicRomanizer.Romanize(
                item.GetProperty("text").GetString()!));
    }

    [Fact]
    public void LanguagesWithReleasedCleanerRules_GiveAClearError()
    {
        using var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "TextToSpeech", "ReferenceData", "xtts_latin_reference.json")));
        foreach (string language in reference.RootElement.GetProperty("cases").EnumerateArray()
            .Select(item => item.GetProperty("language").GetString() ?? "").Append("en").Distinct())
        {
            var error = Assert.Throws<NotSupportedException>(() => XTTSv2<double>.NormalizeText("hello", language));
            Assert.Contains("SynthesizeTokens", error.Message);
        }
    }

    [Fact]
    public void Chinese_MatchesCoquiNumberNormalizationAndFullToneThreeSyllables()
    {
        using var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "TextToSpeech", "ReferenceData", "xtts_chinese_reference.json")));
        foreach (var item in reference.RootElement.GetProperty("cases").EnumerateArray())
        {
            string text = item.GetProperty("text").GetString() ?? "";
            if (text.Contains('£') || text.Contains('°')) Assert.Throws<NotSupportedException>(() => XTTSv2<double>.NormalizeText(text, "zh-cn"));
            else Assert.Equal(item.GetProperty("expected").GetString(), XTTSv2<double>.NormalizeText(text, "zh-cn"));
        }
        var error = Assert.Throws<NotSupportedException>(() => XTTSv2<double>.NormalizeText("今天20°", "zh-cn"));
        Assert.Contains("symbol", error.Message);
    }

    [Fact]
    public void Japanese_MatchesUpstreamCutletOverUnidicLite()
    {
        using var reference = JsonDocument.Parse(File.ReadAllText(Path.Combine(AppContext.BaseDirectory,
            "TextToSpeech", "ReferenceData", "xtts_cutlet_reference.json")));
        foreach (var item in reference.RootElement.GetProperty("cases").EnumerateArray())
            Assert.Equal(item.GetProperty("expected").GetString(), XTTSv2<double>.NormalizeText(item.GetProperty("text").GetString()!, "ja"));
    }

}
