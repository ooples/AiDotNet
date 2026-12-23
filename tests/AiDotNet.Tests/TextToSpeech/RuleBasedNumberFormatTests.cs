using System.IO.Compression;
using System.Numerics;
using System.Text;
using AiDotNet.TextToSpeech.FrontEnd;
using Xunit;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>The rule interpreter against the results Unicode CLDR publishes for its own rules, for every locale.</summary>
public sealed class RuleBasedNumberFormatTests
{
    private static readonly Dictionary<string, List<string[]>> Published = Read();

    private static Dictionary<string, List<string[]>> Read()
    {
        var all = new Dictionary<string, List<string[]>>(StringComparer.Ordinal);
        using var file = File.OpenRead(Path.Combine(AppContext.BaseDirectory, "TextToSpeech", "ReferenceData", "cldr_rbnf_reference.txt.gz"));
        using var gzip = new GZipStream(file, CompressionMode.Decompress);
        using var reader = new StreamReader(gzip, Encoding.UTF8);
        var rows = new List<string[]>();
        while (reader.ReadLine() is { } line)
        {
            if (line.Length == 0 || line[0] == ';') continue;
            if (line[0] == '@') all[line.Substring(1)] = rows = new List<string[]>();
            else rows.Add(line.Split(new[] { ';' }, 4));
        }
        return all;
    }

    public static TheoryData<string> Locales()
    {
        var data = new TheoryData<string>();
        foreach (string locale in Published.Keys) data.Add(locale);
        return data;
    }

    [Theory]
    [MemberData(nameof(Locales))]
    public void MatchesThePublishedResults(string locale)
    {
        var format = new RuleBasedNumberFormat(locale);
        var differences = new List<string>();
        foreach (string[] row in Published[locale])
        {
            string? actual;
            if (row[2] == "Infinity") actual = format.FormatSpecial(double.PositiveInfinity, row[1]);
            else if (row[2] == "NaN") actual = format.FormatSpecial(double.NaN, row[1]);
            else
            {
                Assert.True(DecimalNumber.TryParse(row[2], out var number), row[2]);
                actual = format.Format(number, row[1]);
            }
            if (actual != row[3]) differences.Add($"{row[1]} {row[2]}: '{actual}', published '{row[3]}'");
        }
        Assert.True(differences.Count == 0, $"{differences.Count} of {Published[locale].Count}:\n" + string.Join("\n", differences.Take(10)));
    }

    [Fact]
    public void EveryShippedLocaleHasPublishedResults() =>
        Assert.Empty(NumberFormatData.Shared.Locales.Where(l => l != "root" && !Published.ContainsKey(l))
            // These two have no rules of their own beyond their parent's (English, Norwegian).
            .Except(new[] { "en_001", "nb" }));

    [Theory]
    [InlineData("pt-BR", "pt")]
    [InlineData("pt-PT", "pt_PT")]
    [InlineData("zh_Hant_TW", "zh_Hant")]
    public void LocalesFallBackToTheirParents(string asked, string served) => Assert.Equal(served, new RuleBasedNumberFormat(asked).Locale);

    [Fact]
    public void UnknownLanguagesAndRuleSetsAreRefused()
    {
        Assert.Throws<NotSupportedException>(() => new RuleBasedNumberFormat("xx"));
        Assert.Throws<ArgumentException>(() => new RuleBasedNumberFormat("en").Format(BigInteger.One, "%spellout-ordinal-feminine"));
    }
}
