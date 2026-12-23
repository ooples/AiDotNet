using System.Numerics;
using System.Text;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// Numbers in words: cardinals, decimals, ordinals, years and amounts of money, in every language Unicode CLDR has
/// spell-out rules for.
/// </summary>
/// <remarks>
/// <para>The words come from CLDR's rules through <see cref="RuleBasedNumberFormat"/>. Arabic cardinals and ordinals use
/// rules of this library instead (<see cref="NumberWordsArabic"/>), because CLDR's don't inflect 3 to 19 for gender.</para>
/// <para>CLDR marks places to break long words with soft hyphens and zero-width spaces; they are removed here. A cardinal
/// above the largest power a language's rules name is read digit by digit; other forms throw
/// <see cref="OverflowException"/> there. An instance has no changing state and may be shared between threads.</para>
/// </remarks>
internal sealed class NumberWords
{
    private readonly RuleBasedNumberFormat _format;
    private readonly string _language;
    private readonly string _cardinal;
    private readonly string? _ordinal;
    private readonly string _year;

    /// <summary>Creates the converter of a language.</summary>
    /// <param name="language">A language or locale, for example <c>fr</c>, <c>pt-PT</c> or <c>es_419</c>.</param>
    /// <param name="verbose">
    /// Prefers the fuller of two readings where CLDR has both: English "one hundred and one", Hungarian "egyszáz".
    /// </param>
    /// <exception cref="NotSupportedException">CLDR has no spell-out rules for the language.</exception>
    internal NumberWords(string language, bool verbose = false)
    {
        _format = NumberFormatData.Shared.Format(language);
        _language = _format.Locale.Split('_')[0];
        string suffix = verbose ? "-verbose" : "";
        _cardinal = First("%spellout-cardinal" + suffix, "%spellout-numbering" + suffix, "%spellout-numbering", "%spellout-cardinal")
            ?? throw new NotSupportedException($"Unicode CLDR has no spell-out rules for the language '{language}'.");
        // Counting without a noun is what %spellout-numbering is for; the cardinal sets agree with a noun.
        if (!verbose) _cardinal = First("%spellout-numbering") ?? _cardinal;
        // Korean has five ordinal sets: the counting one ("첫 번째") is the everyday form.
        _ordinal = First("%spellout-ordinal" + suffix, "%spellout-ordinal", "%spellout-ordinal-masculine", "%spellout-ordinal-sinokorean-count")
            ?? _format.RuleSets.FirstOrDefault(s => s.StartsWith("%spellout-ordinal", StringComparison.Ordinal));
        _year = First("%spellout-numbering-year") ?? _cardinal;
    }

    /// <summary>The languages and locales with number rules.</summary>
    internal static IReadOnlyCollection<string> Languages => NumberFormatData.Shared.Locales;

    /// <summary>The forms CLDR has for the language, for example <c>cardinal-feminine</c> or <c>ordinal-plural-dative</c>.</summary>
    internal IReadOnlyList<string> Forms => _format.RuleSets.Where(s => s.StartsWith(Prefix, StringComparison.Ordinal))
        .Select(s => s.Substring(Prefix.Length)).ToList();

    private const string Prefix = "%spellout-";

    /// <summary>A whole number in words, counted without a noun.</summary>
    internal string ToCardinal(BigInteger value) => Cardinal(new DecimalNumber(value), _cardinal);

    /// <summary>A decimal number in words, with the shortest digits that identify the value.</summary>
    /// <exception cref="OverflowException">The value is infinite or not a number.</exception>
    internal string ToCardinal(double value) => Cardinal(new DecimalNumber(value), _cardinal);

    /// <summary>A number in one of the language's <see cref="Forms"/>.</summary>
    internal string ToForm(BigInteger value, string form) => Spell(new DecimalNumber(value), Prefix + form);

    /// <summary>An ordinal in words: masculine singular, or the language's base form.</summary>
    /// <exception cref="NotSupportedException">CLDR has no spelled ordinals for the language.</exception>
    /// <exception cref="OverflowException">The number is above the largest one the rules name.</exception>
    internal string ToOrdinal(BigInteger value)
    {
        if (_language == "ar" && NumberWordsArabic.TryOrdinal(value, out string arabic)) return arabic;
        if (_ordinal is null) throw new NotSupportedException($"Unicode CLDR has no spelled ordinals for the language '{_format.Locale}'.");
        return Spell(new DecimalNumber(value), _ordinal);
    }

    /// <summary>A year in words, the way the language reads years ("nineteen ninety-nine", "neunzehnhundertneunundneunzig").</summary>
    internal string ToYear(BigInteger value) =>
        // The Japanese year set writes digit by digit (一九九九); it is read as a cardinal.
        _language is "ar" or "ja" ? ToCardinal(value) : Spell(new DecimalNumber(value), _year);

    /// <summary>An amount in dollars (USD), euros (EUR) or pounds (GBP).</summary>
    /// <param name="value">The amount, rounded to hundredths with halves to the even digit.</param>
    /// <param name="currency">The ISO 4217 code.</param>
    /// <param name="separator">Written directly after the main unit; a space and the minor unit follow, also when it is zero.</param>
    /// <exception cref="NotSupportedException">No unit names for the currency and language: pass them to the other overload.</exception>
    /// <exception cref="OverflowException">The amount isn't finite or is above the largest number the rules name.</exception>
    internal string ToCurrency(double value, string currency, string separator) =>
        ToCurrency(value, CurrencyUnits.Find(_language, currency), separator);

    /// <summary>An amount in units with the given names.</summary>
    internal string ToCurrency(double value, CurrencyUnits units, string separator)
    {
        var amount = new DecimalNumber(value).Round(units.Digits);
        var output = new StringBuilder();
        if (amount.IsNegative && !amount.Unscaled.IsZero) output.Append(MinusWord()).Append(Joint);
        output.Append(Counted(amount.Whole, units.Main));
        if (units.Minor is null) return output.ToString();
        string digits = amount.Fraction.PadRight(units.Digits, '0');
        var minor = digits.Length == 0 ? BigInteger.Zero : BigInteger.Parse(digits, CultureInfo.InvariantCulture);
        return output.Append(separator).Append(Joint).Append(Counted(minor, units.Minor)).ToString();
    }

    /// <summary>
    /// A number as written in a text: digits with an optional sign, comma group separators and a decimal point, in ASCII
    /// or full-width characters. Digits after the point are kept as written.
    /// </summary>
    /// <exception cref="FormatException">The text isn't such a number.</exception>
    internal string Convert(string number) => DecimalNumber.TryParse(number, out var value)
        ? Cardinal(value, _cardinal) : throw new FormatException($"Not a decimal number: '{number}'.");

    private string Joint => _language is "ja" or "zh" or "yue" ? "" : " ";

    private string? First(params string[] names) => names.FirstOrDefault(n => _format.RuleSets.Contains(n));

    private string Cardinal(DecimalNumber value, string ruleSet)
    {
        if (_language == "ar") return NumberWordsArabic.Cardinal(value, feminine: false);
        if (_format.TrySpell(value, ruleSet, out string words)) return Clean(words);
        // Above the named powers: the digits one by one, then the fraction as the rules read it.
        var output = new StringBuilder();
        if (value.IsNegative) output.Append(MinusWord()).Append(Joint);
        foreach (char digit in value.Whole.ToString(CultureInfo.InvariantCulture))
        {
            if (output.Length > 0) output.Append(Joint);
            output.Append(Spell(new DecimalNumber(new BigInteger(digit - '0')), ruleSet));
        }
        if (value.Fraction.Length > 0)
        {
            // The reading of 0.xyz without its zero.
            string zero = Spell(new DecimalNumber(BigInteger.Zero), ruleSet), fraction = Spell(value.FractionOnly, ruleSet);
            output.Append(fraction.StartsWith(zero, StringComparison.Ordinal) ? fraction.Substring(zero.Length) : Joint + fraction);
        }
        return output.ToString();
    }

    private string Spell(DecimalNumber value, string ruleSet) => _format.TrySpell(value, ruleSet, out string words)
        ? Clean(words)
        : throw new OverflowException($"The number rules of '{_format.Locale}' have no words for {value.Whole}.");

    /// <summary>The language's word for the minus sign: what the rules write before the one of "minus one".</summary>
    private string MinusWord()
    {
        if (_language == "ar") return NumberWordsArabic.Minus;
        string minus = ToCardinal(BigInteger.MinusOne), one = ToCardinal(BigInteger.One);
        int at = minus.LastIndexOf(one, StringComparison.Ordinal);
        return at > 0 ? minus.Substring(0, at).Trim() : minus;
    }

    /// <summary>A number with a noun, in the noun's gender and the plural form the number asks for.</summary>
    private string Counted(BigInteger count, CurrencyUnit unit)
    {
        string category = NumberFormatData.Shared.Plurals("cardinal", _format.Locale).Select(count);
        string noun = unit.Form(category);
        if (_language == "ar")
        {
            // One follows its noun, two is the noun's dual, and a dual power before a noun loses its nūn (مائتا دولار).
            string arabic = NumberWordsArabic.Cardinal(new DecimalNumber(count), unit.Gender == "feminine");
            if (category == "one") return noun + " " + arabic;
            if (category == "two") return noun;
            if ((count % 100).IsZero && arabic.EndsWith("ان", StringComparison.Ordinal)) arabic = arabic.Substring(0, arabic.Length - 1);
            return arabic + " " + noun;
        }
        string ruleSet = First("%spellout-cardinal-" + unit.Gender, "%spellout-cardinal-masculine", "%spellout-cardinal") ?? _cardinal;
        string words = Spell(new DecimalNumber(count), ruleSet);
        if (_language == "hu" && words.EndsWith("kettő", StringComparison.Ordinal))
            words = words.Substring(0, words.Length - "kettő".Length) + "két";   // the form of two before a noun
        // Romance languages link a round number of millions to the noun ("un million d'euros").
        if (unit.AfterMillions is { } linked && count >= 1000000 && (count % 1000000).IsZero) return words + " " + linked;
        return words + Joint + noun;
    }

    private string Clean(string words)
    {
        words = words.Replace("\u00ad", "").Replace("\u200b", "").Trim();
        while (words.Contains("  ")) words = words.Replace("  ", " ");
        // CLDR writes the zero as 〇 and the Japanese point as ・; these are the words that are read.
        return _language switch
        {
            "ja" => words.Replace('・', '点').Replace("〇", "ゼロ"),
            "zh" or "yue" => words.Replace('〇', '零'),
            _ => words,
        };
    }
}
