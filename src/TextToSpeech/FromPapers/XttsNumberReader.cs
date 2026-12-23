using System.Globalization;
using System.Numerics;
using System.Text;
using System.Text.RegularExpressions;
using AiDotNet.TextToSpeech.FrontEnd;

namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>Writes the numbers of a text as words: money, percentages, temperatures, ordinals, years and plain numbers.</summary>
/// <remarks>
/// <para>The words, their gender and case forms and the plural classes come from Unicode CLDR through <see cref="NumberWords"/>.
/// Ordinals in figures are recognized as each spelling authority writes them: 1st; 1.º and 1.er (RAE); 1er, 1re, 2e (OQLF);
/// 1e, 2de (Taalunie); 15. and 15'inci (TDK); 5-й, 5-го (наращение); a full stop in German, Polish, Czech and Hungarian.</para>
/// <para>Ours, because no public rule decides them:</para>
/// <list type="bullet">
/// <item>A full stop after a number makes it an ordinal only before a month name or a lower-case word, since it may also end the sentence.</item>
/// <item>Where the comma is the decimal sign, one full stop inside a number still reads as a decimal sign unless exactly three digits
/// follow it (3.5 but 1.234); three digits make it a group sign.</item>
/// <item>Money: the minor unit is read only if it isn't zero, and alone if the main amount is zero; an amount with more than two
/// decimals, or with a word like million, is read as a decimal number.</item>
/// <item>Numbers with a leading zero are read digit by digit; times, dates and versions (12:30, 1.2.2024) part by part.</item>
/// <item>English, German and Dutch read 1100 to 1999 as years, unless grouped or followed by a unit.</item>
/// <item>German 1 is "ein" before a capitalized word; Korean uses native numbers before common counters up to 99; Chinese 2 is 两
/// before common measure words.</item>
/// </list>
/// </remarks>
internal sealed class XttsNumberReader
{
    private const string Whole = "whole", Fraction = "fraction";
    // Above this, amounts are read digit by digit, and a double would lose digits.
    private static readonly BigInteger LargestAmount = BigInteger.Pow(10, 15);

    private readonly XttsTextRules _rules;
    private readonly NumberWords _words;
    private readonly PluralRules _plurals;
    private readonly string _minus;
    private readonly string _space;
    private readonly Regex _groupSigns;
    private readonly List<(Regex Pattern, Func<Match, string> Read)> _steps = new();

    internal XttsNumberReader(XttsTextRules rules)
    {
        _rules = rules;
        _words = new NumberWords(rules.Language);
        _plurals = NumberFormatData.Shared.Plurals("cardinal", rules.Language);
        _space = rules.Unspaced ? "" : " ";
        string one = _words.ToCardinal(BigInteger.One), minusOne = _words.ToCardinal(BigInteger.MinusOne);
        _minus = minusOne.EndsWith(one, StringComparison.Ordinal) ? minusOne.Substring(0, minusOne.Length - one.Length).Trim() : minusOne;
        _groupSigns = new Regex("[" + Regex.Escape(rules.Groups) + "]", RegexOptions.CultureInvariant);
        AddSteps();
    }

    internal string Convert(string text)
    {
        foreach (var (pattern, read) in _steps)
        {
            string source = text;
            text = pattern.Replace(source, match => Spaced(source, match, read(match)));
        }
        return text;
    }

    /// <summary>Puts a space between the words of a number and a letter next to it (mp3).</summary>
    private string Spaced(string source, Match match, string words)
    {
        if (_rules.Unspaced || _rules.Language == "ko") return words;
        int end = match.Index + match.Length;
        if (match.Index > 0 && char.IsLetterOrDigit(source[match.Index - 1])) words = " " + words;
        if (end < source.Length && char.IsLetterOrDigit(source[end])) words += " ";
        return words;
    }

    private void Step(string pattern, Func<Match, string> read, bool ignoreCase = false) =>
        _steps.Add((new Regex(pattern, RegexOptions.CultureInvariant | (ignoreCase ? RegexOptions.IgnoreCase : RegexOptions.None)), read));

    private void AddSteps()
    {
        string language = _rules.Language;
        string signs = "[" + Regex.Escape(_rules.Groups) + "]", point = Regex.Escape(_rules.Decimal.ToString());
        string grouped = $@"[0-9]{{1,3}}(?<sign>{signs})[0-9]{{3}}(?:\k<sign>[0-9]{{3}})*(?!\k<sign>?[0-9])";
        // India groups two digits above the thousands: 12,34,567.
        if (language == "hi") grouped = "(?:" + grouped + "|[0-9]{1,2}(?:,[0-9]{2})+,[0-9]{3}(?![0-9]))";
        string foreignPoint = _rules.Decimal == ',' ? @"|\.(?<fraction>[0-9]{1,2}|[0-9]{4,})(?!\.?[0-9])" : "";
        const string notInside = @"(?<![0-9]|[0-9][.,:])";
        string integer = $"(?:(?<whole>{grouped})|(?<whole>[0-9]+))";
        string number = $@"{notInside}(?:(?<whole>{grouped})(?:{point}(?<fraction>[0-9]+))?|(?<whole>[0-9]+)(?:{point}(?<fraction>[0-9]+)(?!{point}[0-9]){foreignPoint})?)(?![0-9])";
        // A hyphen is a minus sign at the start of a word; between words or numbers it joins them.
        const string minus = @"(?:(?<![\p{L}\p{M}\p{N})\]\-.])(?<minus>-))?";
        string signed = minus + number;

        AddCurrencySteps(signed, minus, number);

        Step(signed + "[ \u202f]?%", ReadPercent);
        if (language == "tr") Step(minus + "%[ \u202f]?" + number, ReadPercent);

        Step(signed + "[ \u202f]?°(?:[ \u202f]?(?<scale>[CF])(?![\\p{L}]))?", ReadDegrees);

        foreach (var (words, gender) in _rules.Scales)
            Step(signed + "(?=[ \u202f]?(?:" + words + ")" + (language is "ko" or "zh" or "ja" ? ")" : @"(?![\p{L}\p{M}]))"),
                match => Sign(match) + BeforeScale(match, gender), ignoreCase: true);

        AddOrdinalSteps(integer);
        AddYearSteps();
        AddCounterSteps();

        // Dates, times and versions, part by part; 1.234.567 is one number where the full stop groups digits.
        string notGrouped = _rules.Decimal == ',' ? @"(?![0-9]{1,3}(?:\.[0-9]{3})+(?!\.?[0-9]))" : "";
        Step($@"(?<![0-9]){notGrouped}[0-9]+(?:\.[0-9]+){{2,}}(?![0-9])|" + @"(?<![0-9:])[0-9]{1,2}(?::[0-9]{2}){1,2}(?![0-9:])",
            match => string.Join(_space, match.Value.Split('.', ':').Select(ReadInteger)));
        Step(signed, match => Sign(match) + Plain(match));
        // What is left: digits next to signs that form no number.
        Step("[0-9]+", match => ReadInteger(match.Value));
    }

    // ---- Money ----

    private void AddCurrencySteps(string signed, string minus, string number)
    {
        const string letter = @"\p{L}\p{M}";
        bool unspaced = _rules.Unspaced || _rules.Language == "ko";
        var ordered = _rules.Currencies.Keys.OrderByDescending(s => s.Length).ToList();
        string before = string.Join("|", ordered.Select(s => (unspaced ? "" : $"(?<![{letter}])") + Regex.Escape(s)));
        string after = string.Join("|", ordered.Select(s => Regex.Escape(s) + (char.IsLetter(s[s.Length - 1]) ? $"(?![{letter}0-9])" : "(?![0-9])")));
        string scales = string.Join("|", _rules.Scales.Select(s => s.Words));
        string scale = $"(?:[ \u202f]?(?<scale>(?i:{scales}))" + (unspaced ? ")?" : $"(?![{letter}]))?");

        // A sign directly before a number belongs to it; with a space between them only if no number stands before the sign.
        Step($"{minus}(?<![0-9])(?:(?<currency>{before})(?=-?[0-9])|(?<![0-9][ \u202f]?)(?<currency>{before})[ \u202f](?=-?[0-9]))(?<minus>-)?{number}{scale}", ReadMoney);
        Step($"{signed}{scale}[ \u202f]?(?<currency>{after})", ReadMoney);
    }

    private string ReadMoney(Match match)
    {
        CurrencyUnits units = _rules.Currencies[match.Groups["currency"].Value];
        var (whole, fraction) = Parts(match);
        string sign = Sign(match);
        if (match.Groups["scale"].Success)
        {
            string scale = match.Groups["scale"].Value;
            string gender = _rules.Scales.First(s => Regex.IsMatch(scale, "^(?:" + s.Words + ")$", RegexOptions.IgnoreCase | RegexOptions.CultureInvariant)).Gender;
            string gap = _rules.Unspaced || _rules.Language == "ko" ? "" : " ";
            return sign + BeforeScale(match, gender) + gap + scale + _space + (units.Main.AfterMillions ?? units.Main.Form("other"));
        }
        bool noFraction = fraction.Trim('0').Length == 0;
        if (noFraction) return sign + Count(whole, units.Main);
        if (units.Minor is not { } minor || fraction.Length > units.Digits || whole > LargestAmount)
            return sign + Decimal(whole, fraction) + _space + units.Main.Form(_plurals.Select(whole, fraction));
        int cents = int.Parse(fraction.PadRight(units.Digits, '0'), CultureInfo.InvariantCulture);
        if (whole.IsZero) return sign + Count(cents, minor);
        double amount = double.Parse($"{whole}.{fraction}", CultureInfo.InvariantCulture);
        return sign + _words.ToCurrency(amount, units, _rules.CurrencyJoint);
    }

    /// <summary>A whole number with a unit, in the unit's gender and the plural form the number asks for.</summary>
    private string Count(BigInteger number, CurrencyUnit unit) => number > LargestAmount
        ? _words.ToCardinal(number) + _space + unit.Form(_plurals.Select(number))
        : _words.ToCurrency((double)number, new CurrencyUnits(unit, null), "");

    // ---- Percentages and temperatures ----

    private string ReadPercent(Match match)
    {
        var (whole, fraction) = Parts(match);
        if (_rules.Percent is { } unit) return Sign(match) + Measure(whole, fraction, unit);
        return Sign(match) + Join(_rules.PercentBefore, Decimal(whole, fraction), _rules.PercentAfter);
    }

    private string ReadDegrees(Match match)
    {
        var (whole, fraction) = Parts(match);
        var (before, after) = match.Groups["scale"].Value switch
        {
            "C" => _rules.Celsius,
            "F" => _rules.Fahrenheit,
            _ => ("", ""),
        };
        string degrees = Measure(whole, fraction, _rules.Degree);
        // Turkish and Hungarian put the scale before the degree word: santigrat derece, Celsius-fok.
        if (after.Length > 0 && _rules.Language is "tr" or "hu")
        {
            string word = _rules.Degree.Form("other");
            degrees = degrees.Substring(0, degrees.Length - word.Length) + after + (_rules.Language == "hu" ? "-" : " ") + word;
            after = "";
        }
        return Join(before, Sign(match) + degrees, after);
    }

    private string Measure(BigInteger whole, string fraction, CurrencyUnit unit) => fraction.Length == 0
        ? Count(whole, unit)
        : Decimal(whole, fraction) + _space + unit.Form(_plurals.Select(whole, fraction));

    private string Join(string before, string number, string after) =>
        (before.Length > 0 ? before + _space : "") + number + (after.Length > 0 ? _space + after : "");

    private string BeforeScale(Match match, string gender)
    {
        var (whole, fraction) = Parts(match);
        return fraction.Length > 0 ? Decimal(whole, fraction) : Gendered(whole, gender);
    }

    // ---- Ordinals ----

    private void AddOrdinalSteps(string integer)
    {
        const string start = "(?<![0-9.,:])", end = @"(?![\p{L}\p{M}\p{N}])";
        void Suffix(string suffix, params string[] forms) =>
            Step(start + integer + suffix + end, match => Ordinal(Parts(match).Whole, forms), ignoreCase: true);
        switch (_rules.Language)
        {
            case "en":
                Suffix("(?:st|nd|rd|th)");
                break;
            case "es":
                Suffix(@"\.?er", "ordinal-masculine-adjective", "ordinal-masculine");
                Suffix(@"(?:\.?º|\.o)", "ordinal-masculine");
                Suffix(@"(?:\.?ª|\.a)", "ordinal-feminine");
                Suffix(@"\.os", "ordinal-masculine-plural");
                Suffix(@"\.as", "ordinal-feminine-plural");
                break;
            case "fr":
                Step(start + "2(?:de|nde)" + end, _ => "seconde");
                Step(start + "2(?:d|nd)" + end, _ => "second");
                Suffix("(?:re|ère)", "ordinal-feminine");
                Suffix("(?:er|e|è|ème|ième)", "ordinal-masculine");
                Suffix("(?:ers|es|èmes)", "ordinal-masculine-plural", "ordinal-masculine");
                Suffix("res", "ordinal-feminine-plural", "ordinal-feminine");
                break;
            case "pt" or "it":
                Suffix(@"\.?º", "ordinal-masculine");
                Suffix(@"\.?ª", "ordinal-feminine");
                break;
            case "nl":
                Suffix("(?:ste|de|e)");
                break;
            case "tr":
                Suffix("'(?:inci|ıncı|uncu|üncü|nci|ncı|ncu|ncü)");
                DotOrdinals();
                break;
            case "ru":
                Step(start + integer + "-е" + end, match =>
                {
                    BigInteger value = Parts(match).Whole;
                    // 1990-е: decades are plural.
                    return Ordinal(value, value >= 10 && (value % 10).IsZero ? "ordinal-plural" : "ordinal-neuter");
                });
                Suffix("-й", "ordinal-masculine");
                Suffix("-я", "ordinal-feminine");
                Suffix("-го", "ordinal-masculine-genitive");
                Suffix("-му", "ordinal-masculine-dative");
                Suffix("-м", "ordinal-masculine-locative", "ordinal-masculine-prepositional");
                Suffix("-х", "ordinal-plural-genitive");
                Suffix("-ю", "ordinal-feminine-accusative");
                Suffix("-ми", "ordinal-plural-ablative", "ordinal-plural-instrumental");
                BeforeMonth(@"[0-9]{1,2}", "ordinal-masculine-genitive");
                // "в 1999 г." has been written out as "в 1999 года"; after в the year stands in the prepositional case.
                Step(@"(?<=(?<!\p{L})[вВ] )(?<whole>[0-9]{4}) (?:года|году)(?!\p{L})", match =>
                    Ordinal(Parts(match).Whole, "ordinal-masculine-locative", "ordinal-masculine-prepositional") + " году");
                BeforeWord("[0-9]{4}", "года", "ordinal-masculine-genitive");
                BeforeWord("[0-9]{4}", "году", "ordinal-masculine-dative");
                BeforeWord("[0-9]{4}", "год", "ordinal-masculine");
                break;
            case "pl":
                BeforeMonth(@"[0-9]{1,2}\.?", "ordinal-masculine-genitive");
                Step(@"(?<=(?<!\p{L})[wW] )(?<whole>[0-9]{4})(?= roku(?!\p{L}))", match => Ordinal(Parts(match).Whole, "ordinal-masculine-locative"));
                BeforeWord("[0-9]{4}", "roku", "ordinal-masculine-genitive");
                DotOrdinals("ordinal-masculine");
                break;
            case "cs":
                BeforeMonth(@"[0-9]{1,2}\.", "ordinal-masculine-genitive");
                DotOrdinals("ordinal-masculine");
                break;
            case "de":
                // The weak ending after an article or a preposition with one; the strong one in a date that stands alone.
                Step(@"(?<=(?<!\p{L})(?:am|vom|zum|beim|im|dem|den|des|zur|seit|bis) )(?<whole>[0-9]{1,3})\.(?=[ \u202f]?\p{L})",
                    match => Ordinal(Parts(match).Whole, "ordinal-n"), ignoreCase: true);
                Step(@"(?<=(?<!\p{L})(?:der|die|das) )(?<whole>[0-9]{1,3})\.(?=[ \u202f]?\p{L})", match => Ordinal(Parts(match).Whole), ignoreCase: true);
                BeforeMonth(@"[0-9]{1,2}\.", "ordinal-r", "ordinal");
                DotOrdinals();
                break;
            case "hu":
                // 2014. február 28.: the year is a cardinal, the day an ordinal.
                Step($@"{start}(?<whole>[0-9]{{4}})\.(?=[ \u202f](?:{_rules.Months}))", match => _words.ToCardinal(Parts(match).Whole), ignoreCase: true);
                // At the end of the text the day's full stop also ends the sentence, so it stays.
                Step($@"(?<=(?:{_rules.Months})[ \u202f])(?<whole>[0-9]{{1,2}})(?:\.(?!\s*$)|(?=\.))", match => Ordinal(Parts(match).Whole), ignoreCase: true);
                DotOrdinals();
                break;
            case "ko":
                Step(start + "(?<whole>[0-9]{1,2})[ \u202f]?번째", match =>
                    (match.Groups[Whole].Value == "1" ? "첫" : _words.ToForm(Parts(match).Whole, "cardinal-native-attributive")) + " 번째");
                break;
            case "hi":
                Suffix("(?:ला|रा|था|ठा|वां|वाँ)", "ordinal-masculine");
                Suffix("(?:ले|रे|थे|ठे|वें)", "ordinal-masculine-oblique", "ordinal-masculine");
                Suffix("(?:ली|री|थी|ठी|वीं)", "ordinal-feminine");
                break;
        }

        void DotOrdinals(params string[] forms) =>
            Step($@"{start}(?<whole>[0-9]{{1,3}})\.(?=[ \u202f]\p{{Ll}})", match => Ordinal(Parts(match).Whole, forms));
        void BeforeMonth(string day, params string[] forms) => BeforeWord(day, _rules.Months, forms);
        void BeforeWord(string value, string words, params string[] forms) =>
            Step($@"{start}(?<whole>{value})(?=[ \u202f](?:{words})(?!\p{{L}}))", match => Ordinal(Parts(match).Whole, forms), ignoreCase: true);
    }

    /// <summary>The ordinal in the first of the forms the language has, or its base form.</summary>
    private string Ordinal(BigInteger value, params string[] forms)
    {
        string? form = forms.FirstOrDefault(f => _words.Forms.Contains(f));
        try
        {
            return form is null ? _words.ToOrdinal(value) : _words.ToForm(value, form);
        }
        catch (OverflowException)
        {
            return _words.ToCardinal(value);
        }
    }

    // ---- Years and counted things ----

    private void AddYearSteps()
    {
        if (_rules.Language is "en" or "de" or "nl")
            Step(@"(?<![0-9.,:\-])(?<whole>1[1-9][0-9]{2})(?![0-9]|[.,:][0-9])", match => _words.ToYear(Parts(match).Whole));
        // A Chinese year is read digit by digit.
        if (_rules.Language == "zh")
            Step("(?<![0-9.,])(?<whole>[0-9]{4})(?=年)", match => string.Concat(match.Value.Select(c => _words.ToCardinal(new BigInteger(c - '0')))));
    }

    private void AddCounterSteps()
    {
        switch (_rules.Language)
        {
            case "ko":
                Step("(?<![0-9.,:])(?<whole>[1-9][0-9]?)(?=[ \u202f]?(?:개(?!월)|명|살|시|마리|잔|병|권|장|벌))",
                    match => _words.ToForm(Parts(match).Whole, "cardinal-native-attributive"));
                break;
            case "zh":
                Step("(?<![0-9.,:])2(?=个|位|只|天|次|岁|块|条|张|本|件|名|杯|元)", _ => "两");
                break;
            case "de":
                Step(@"(?<![0-9.,:\-])1(?=[ \u202f]\p{Lu}\p{Ll})", _ => "ein");
                break;
        }
    }

    // ---- Plain numbers ----

    private string Plain(Match match)
    {
        var (whole, fraction) = Parts(match);
        string digits = match.Groups[Whole].Value;
        return fraction.Length == 0 ? ReadInteger(_groupSigns.Replace(digits, "")) : Decimal(whole, fraction);
    }

    private string ReadInteger(string digits) => digits.Length > 1 && digits[0] == '0'
        ? string.Join(_space, digits.Select(c => _words.ToCardinal(new BigInteger(c - '0'))))
        : _words.ToCardinal(BigInteger.Parse(digits, CultureInfo.InvariantCulture));

    private string Decimal(BigInteger whole, string fraction) =>
        fraction.Length == 0 ? _words.ToCardinal(whole) : _words.Convert(whole.ToString(CultureInfo.InvariantCulture) + "." + fraction);

    private string Gendered(BigInteger whole, string gender)
    {
        string form = "cardinal-" + gender;
        return whole <= LargestAmount && _words.Forms.Contains(form) ? _words.ToForm(whole, form) : _words.ToCardinal(whole);
    }

    private string Sign(Match match) => match.Groups["minus"].Success ? _minus + _space : "";

    private (BigInteger Whole, string Fraction) Parts(Match match) =>
        (BigInteger.Parse(_groupSigns.Replace(match.Groups[Whole].Value, "").TrimEnd('.'), CultureInfo.InvariantCulture), match.Groups[Fraction].Value);
}
