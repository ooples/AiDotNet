using System.Collections.Concurrent;
using System.IO.Compression;
using System.Text;

namespace AiDotNet.TimeSeries;

/// <summary>
/// The national holidays of 250 countries, from the Python package <c>holidays</c>, which prophet reads too
/// (Data/country-holidays.txt.gz, written by scripts/reference-fixtures/country_holidays.py).
/// </summary>
internal static class CountryHolidayCalendar
{
    internal const string ResourceName = "AiDotNet.TimeSeries.Data.country-holidays.txt.gz";

    // Days since 1970-01-01 to OLE Automation days.
    internal const double EpochDay = 25569.0;

    private static readonly ConcurrentDictionary<string, IReadOnlyDictionary<string, double[]>> Read = new(StringComparer.Ordinal);

    /// <summary>The holidays of a country: every name with its days (OLE Automation days), in order.</summary>
    /// <exception cref="ArgumentException">The country is not among those covered.</exception>
    internal static IReadOnlyDictionary<string, double[]> For(string country) => Read.GetOrAdd(country, code =>
    {
        foreach (string[] block in Blocks())
        {
            if (Array.IndexOf(block[0].Substring(1).Split(' '), code) < 0) continue;
            var table = new Dictionary<string, double[]>(StringComparer.Ordinal);
            for (int i = 1; i < block.Length; i++)
            {
                int tab = block[i].IndexOf('\t');
                double day = EpochDay;
                table[block[i].Substring(0, tab)] = Array.ConvertAll(
                    block[i].Substring(tab + 1).Split(' '),
                    step => day += int.Parse(step, System.Globalization.CultureInfo.InvariantCulture));
            }

            return table;
        }

        throw new ArgumentException(
            $"There is no holiday calendar for the country '{code}'. Give a two- or three-letter code in capitals, such as \"US\" or \"DEU\".",
            nameof(country));
    });

    /// <summary>The first day covered and the day after the last (OLE Automation days).</summary>
    internal static (double From, double Before) Coverage { get; } = ReadCoverage();

    private static (double From, double Before) ReadCoverage()
    {
        using StreamReader reader = Open();
        int[] years = Array.ConvertAll(
            (reader.ReadLine() ?? "").Split(' '), year => int.Parse(year, System.Globalization.CultureInfo.InvariantCulture));
        return (new DateTime(years[0], 1, 1).ToOADate(), new DateTime(years[1] + 1, 1, 1).ToOADate());
    }

    private static IEnumerable<string[]> Blocks()
    {
        using StreamReader reader = Open();
        reader.ReadLine();
        var block = new List<string>();
        while (reader.ReadLine() is { } line)
        {
            if (line.StartsWith("=", StringComparison.Ordinal) && block.Count > 0)
            {
                yield return block.ToArray();
                block.Clear();
            }

            block.Add(line);
        }

        if (block.Count > 0) yield return block.ToArray();
    }

    private static StreamReader Open()
    {
        Stream stream = typeof(CountryHolidayCalendar).Assembly.GetManifestResourceStream(ResourceName)
            ?? throw new InvalidOperationException($"The holiday data ({ResourceName}) is missing from the assembly.");
        return new StreamReader(new GZipStream(stream, CompressionMode.Decompress), Encoding.UTF8);
    }
}
