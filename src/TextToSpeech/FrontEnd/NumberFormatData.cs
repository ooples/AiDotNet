using System.Collections.Concurrent;
using System.IO;
using System.IO.Compression;
using System.Text;
using AiDotNet.Helpers;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// The rule-based number formats and plural rules of Unicode CLDR 49, as text by locale
/// (<c>tools/reference-data/cldr_number_resources.py</c> writes the file; the Unicode licence notice opens it).
/// </summary>
internal sealed class NumberFormatData
{
    private static readonly Lazy<NumberFormatData> Loaded = new(() => new NumberFormatData(), isThreadSafe: true);

    private readonly Dictionary<string, Locale> _locales = new(StringComparer.Ordinal);
    private readonly Dictionary<(string Kind, string Locale), PluralRules> _plurals = new();

    private readonly ConcurrentDictionary<string, RuleBasedNumberFormat> _formats = new(StringComparer.Ordinal);

    private NumberFormatData()
    {
        using var stream = EmbeddedData.Open("AiDotNet.TextToSpeech.FrontEnd.cldr_numbers.txt.gz")
            ?? throw new InvalidDataException("The embedded resource cldr_numbers.txt.gz is missing.");
        using var gzip = new GZipStream(stream, CompressionMode.Decompress);
        using var reader = new StreamReader(gzip, Encoding.UTF8);
        var conditions = new Dictionary<(string, string), List<(string, string)>>();
        Locale? locale = null;
        List<string>? rules = null;
        bool notice = true;
        while (reader.ReadLine() is { } line)
        {
            if (line.Length == 0 || (notice && line[0] != '@')) continue;
            notice = false;
            if (line[0] == '@')
            {
                string[] fields = line.Substring(1).Split('\t');
                locale = new Locale(fields[1], fields[2], fields[3],
                    int.Parse(fields[4], NumberStyles.HexNumber, CultureInfo.InvariantCulture));
                _locales[fields[0]] = locale;
            }
            else if (line[0] == '#' && locale is not null)
            {
                rules = line == "#SpelloutRules" ? locale.Spellout : locale.Ordinal;
            }
            else if (line[0] == '!')
            {
                string[] fields = line.Substring(1).Split('\t');
                foreach (string name in fields[1].Split(' '))
                {
                    if (!conditions.TryGetValue((fields[0], name), out var list)) conditions[(fields[0], name)] = list = new();
                    list.Add((fields[2], fields[3]));
                }
            }
            else
            {
                rules?.Add(line);
            }
        }
        foreach (var entry in conditions) _plurals[entry.Key] = new PluralRules(entry.Value);
    }

    /// <summary>The data, read once on first use.</summary>
    internal static NumberFormatData Shared => Loaded.Value;

    /// <summary>The locales with rules of their own.</summary>
    internal IReadOnlyCollection<string> Locales => _locales.Keys;

    /// <summary>
    /// The locale whose data serves <paramref name="name"/> (<c>pt-BR</c> is served by <c>pt</c>), or null when CLDR has
    /// no rules for the language.
    /// </summary>
    internal string? Resolve(string name)
    {
        name = name.Replace('-', '_');
        while (true)
        {
            if (name != "root" && _locales.ContainsKey(name)) return name;
            int cut = name.LastIndexOf('_');
            if (cut < 0) return null;
            name = name.Substring(0, cut);
        }
    }

    /// <summary>The parsed rules of a locale, kept after the first use.</summary>
    internal RuleBasedNumberFormat Format(string locale) => _formats.GetOrAdd(locale, name => new RuleBasedNumberFormat(name));

    /// <summary>The rule lines, separators and spell-out source of a locale <see cref="Resolve"/> returned.</summary>
    internal Locale this[string name] => _locales[name];

    /// <summary>The locale's plural rules; a locale without an entry uses its language's, then "other" alone.</summary>
    internal PluralRules Plurals(string kind, string locale)
    {
        if (_plurals.TryGetValue((kind, locale), out var rules)) return rules;
        int cut = locale.IndexOf('_');
        if (cut > 0 && _plurals.TryGetValue((kind, locale.Substring(0, cut)), out rules)) return rules;
        return PluralRules.OtherOnly;
    }

    /// <summary>One locale's records.</summary>
    internal sealed class Locale(string source, string decimalSeparator, string groupSeparator, int zero)
    {
        /// <summary>The locale the spell-out rules are inherited from (itself when it has its own).</summary>
        internal string Source { get; } = source;
        internal string DecimalSeparator { get; } = decimalSeparator;
        internal string GroupSeparator { get; } = groupSeparator;

        /// <summary>The code point of the locale's digit zero; the other digits follow it.</summary>
        internal int Zero { get; } = zero;
        internal List<string> Spellout { get; } = new();
        internal List<string> Ordinal { get; } = new();
    }
}
