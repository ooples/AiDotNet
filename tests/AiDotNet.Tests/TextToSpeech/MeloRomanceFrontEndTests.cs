using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using System.Threading.Tasks;
using AiDotNet.TextToSpeech.FrontEnd;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>
/// MeloTTS's Spanish and French front ends against MeloTTS's own spanish.py and french.py over gruut 2.2.3
/// (tools/reference-data/melo_romance_reference.py): normalized text, word pieces, phones, tones and phones per piece of
/// sentences; and the phonemizer on single words (numbers, years, currency, compact dates, liaison, punctuation), a
/// spread of eSpeak lexicon words and unknown words the CRF guesses. Reading numbers, dates and amounts aloud is not
/// available. The affected examples must throw <see cref="NotSupportedException"/> at the phoneme stage.
/// </summary>
public class MeloRomanceFrontEndTests
{
    private static JsonElement Load()
    {
        const string name = "melo_romance_reference.json";
        string relative = Path.Combine("TextToSpeech", "ReferenceData", name);
        string copied = Path.Combine(AppContext.BaseDirectory, relative);
        if (File.Exists(copied)) return JsonDocument.Parse(File.ReadAllText(copied)).RootElement;
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir is not null && !File.Exists(Path.Combine(dir.FullName, "tests", "AiDotNet.Tests", relative))) dir = dir.Parent;
        string path = Path.Combine(dir?.FullName ?? throw new FileNotFoundException(name), "tests", "AiDotNet.Tests", relative);
        return JsonDocument.Parse(File.ReadAllText(path)).RootElement;
    }

    private static string Join(JsonElement array) => string.Join(" ", array.EnumerateArray().Select(v => v.ToString()));

    private static MeloRomanceFrontEnd FrontEnd(string lang) =>
        lang == "es" ? MeloSpanishFrontEnd.Default : MeloFrenchFrontEnd.Default;

    // These reference sentences need number readings only at the phoneme stage.
    private static readonly HashSet<string> SentencesWithNumbers = new(StringComparer.Ordinal)
    {
        "En nuestros tiempos estos dos pueblos ilustres empiezan a curarse, gracias sólo a la sana y vigorosa higiene de 1789.",
        "El niño comió 21 manzanas y 1000000 de uvas en 2024.",
        "La señora Pérez llegó el 12mayo2020 con €5 y £3; costó 100 euros.",
        "Hay 3 gatos, 15 perros y 99 pájaros en el año 1999.",
        "Él tenía 1e5 razones y ¥100.",
        "Les enfants sont allés à l'école en 1789 avec 21 amis.",
        "M. Dupont et Mme Martin habitent au no. 81 de l'avenue.",
        "Il y a 121121 étoiles et 2000 planètes, etc.",
        "Nous avons vu 1 chat, 80 chiens et 71 oiseaux le 12mai2020.",
        "Ils ont payé €5, £3 et 100 dollars.",
    };

    // Explicit fixture cases only. Mixed words like abc123 and invalid dates like
    // 29feb2019 retain their ordinary pronunciations, even though they contain digits.
    private static bool NeedsNumberReading(string lang, string word) => word switch
    {
        "1789" or "1" or "21" or "2000" or "1e5" or "€5" or "£3" or "¥100" or "$7" or "1000000" or "1000001" => true,
        "100000" or "2e3" or "₹12" or "€nan1" or "12mayo2020" or "1ene2020" or "2020mayo12" or
            "999999999" or "123456789012" or "0" or "00" or "007" or "15" or "1999" or "3000" or "2999" or "1001" => lang == "es",
        "71" or "80" or "81" or "91" or "99" or "100" or "101" or "121121" or "12mai2020" or
            "1janv2020" or "200" or "300" or "1980" or "11" or "17" => lang == "fr",
        _ => false
    };

    [Theory(Timeout = 300000)]
    [InlineData("es")]
    [InlineData("fr")]
    public async Task Sentences_MatchMeloTTS(string lang)
    {
        await Task.Yield();
        var frontEnd = FrontEnd(lang);
        foreach (var s in Load().GetProperty(lang).GetProperty("sentences").EnumerateArray())
        {
            string text = s.GetProperty("text").GetString()!;
            string normalized = frontEnd.Normalize(text);
            Assert.Equal(s.GetProperty("normalized").GetString(), normalized);
            Assert.Equal(Join(s.GetProperty("pieces")), string.Join(" ", frontEnd.WordPieces(normalized)));
            if (SentencesWithNumbers.Contains(text))
            {
                var error = Assert.Throws<NotSupportedException>(() => frontEnd.G2P(normalized));
                Assert.Contains("as words", error.Message);
                continue;
            }

            var (phones, tones, perPiece) = frontEnd.G2P(normalized);
            Assert.True(Join(s.GetProperty("phones")) == string.Join(" ", phones),
                $"{text}: phones\n expected {Join(s.GetProperty("phones"))}\n actual   {string.Join(" ", phones)}");
            Assert.Equal(Join(s.GetProperty("tones")), string.Join(" ", tones));
            Assert.Equal(Join(s.GetProperty("word2ph")), string.Join(" ", perPiece));
        }
    }

    [Theory(Timeout = 600000)]
    [InlineData("es", "words")]
    [InlineData("es", "dictionary")]
    [InlineData("es", "unknown")]
    [InlineData("fr", "words")]
    [InlineData("fr", "dictionary")]
    [InlineData("fr", "unknown")]
    public async Task Words_MatchGruut(string lang, string set)
    {
        await Task.Yield();
        var frontEnd = FrontEnd(lang);
        var mismatches = new List<string>();
        foreach (var w in Load().GetProperty(lang).GetProperty(set).EnumerateArray())
        {
            string word = w.GetProperty("word").GetString()!;
            if (NeedsNumberReading(lang, word))
            {
                var error = Assert.Throws<NotSupportedException>(() => frontEnd.WordToIpa(word));
                Assert.Contains("as words", error.Message);
                continue;
            }

            string expected = w.GetProperty("ipa").GetString()!;
            string actual = frontEnd.WordToIpa(word);
            if (expected != actual) mismatches.Add($"{word}: {expected} vs {actual}");
        }
        Assert.True(mismatches.Count == 0, string.Join(Environment.NewLine, mismatches));
    }

    [Theory]
    [InlineData("es", "25")]
    [InlineData("es", "1999")]
    [InlineData("es", "3,5")]
    [InlineData("es", "€20")]
    [InlineData("fr", "25")]
    [InlineData("fr", "1999")]
    [InlineData("fr", "3,5")]
    [InlineData("fr", "€20")]
    public void NumbersAndAmounts_GiveAClearError(string lang, string word)
    {
        var error = Assert.Throws<NotSupportedException>(() => FrontEnd(lang).WordToIpa(word));
        Assert.Contains("as words", error.Message);
    }
}
