using System.Globalization;
using System.Numerics;
using System.Text;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// Writes numbers by the rule sets of Unicode CLDR's rule-based number formats: an interpreter of the rule syntax of
/// Unicode Technical Standard 35 (part 3) and the ICU documentation of rule-based formatting.
/// </summary>
/// <remarks>
/// A rule set is a list of rules with ascending base values. The rule with the largest base value not above the number
/// applies; <c>&lt;&lt;</c> in it writes the number divided by the rule's divisor (the largest power of its radix not
/// above the base value), <c>&gt;&gt;</c> the remainder and <c>=%set=</c> the number itself by another set. Values are
/// exact: a whole part of any size and the decimal digits after the separator.
/// </remarks>
internal sealed class RuleBasedNumberFormat
{
    private readonly Dictionary<string, RuleSet> _sets = new(StringComparer.Ordinal);
    private readonly PluralRules _cardinal;
    private readonly PluralRules _ordinal;
    private readonly string _decimalSeparator;
    private readonly string _groupSeparator;
    private readonly int _zero;

    /// <summary>Reads the rules of a CLDR locale, for example <c>fr</c> or <c>pt_PT</c>.</summary>
    /// <exception cref="NotSupportedException">CLDR has no number rules for the language.</exception>
    internal RuleBasedNumberFormat(string locale)
    {
        var data = NumberFormatData.Shared;
        string name = data.Resolve(locale)
            ?? throw new NotSupportedException($"Unicode CLDR has no number rules for the language '{locale}'.");
        Locale = name;
        var entry = data[name];
        _decimalSeparator = entry.DecimalSeparator;
        _groupSeparator = entry.GroupSeparator;
        _zero = entry.Zero;
        _cardinal = data.Plurals("cardinal", name);
        _ordinal = data.Plurals("ordinal", name);
        // The two groups have separate private sets of the same names, so each is linked on its own.
        AddGroup(data[entry.Source].Spellout);
        AddGroup(entry.Ordinal);
    }

    /// <summary>The CLDR locale the rules come from.</summary>
    internal string Locale { get; }

    /// <summary>The public rule sets, for example <c>%spellout-cardinal-feminine</c>.</summary>
    internal IReadOnlyCollection<string> RuleSets => _sets.Keys;

    /// <summary>Writes a whole number by a rule set.</summary>
    internal string Format(BigInteger value, string ruleSet) => Format(new DecimalNumber(value), ruleSet);

    /// <summary>Writes a decimal number by a rule set.</summary>
    internal string Format(DecimalNumber value, string ruleSet)
    {
        var output = new StringBuilder();
        Set(ruleSet).Format(value, output, new Context());
        return output.ToString();
    }

    /// <summary>
    /// Writes a number in words; false when the rules reach a digit pattern (they do above the largest named power).
    /// </summary>
    internal bool TrySpell(DecimalNumber value, string ruleSet, out string words)
    {
        var context = new Context();
        var output = new StringBuilder();
        Set(ruleSet).Format(value, output, context);
        words = output.ToString();
        return !context.UsedDigits;
    }

    /// <summary>Writes infinity or "not a number"; null when the rule set has no word for it.</summary>
    internal string? FormatSpecial(double value, string ruleSet)
    {
        var set = Set(ruleSet);
        string? word = double.IsNaN(value) ? set.NotANumber : set.Infinity;
        // A set that only points at another one for its numbers takes the word from there.
        return word ?? (set.Delegate is { } other ? FormatSpecial(value, other) : null);
    }

    private RuleSet Set(string name) => _sets.TryGetValue(name, out var set)
        ? set : throw new ArgumentException($"The locale '{Locale}' has no rule set '{name}'.", nameof(name));

    private void AddGroup(List<string> lines)
    {
        var group = new Dictionary<string, RuleSet>(StringComparer.Ordinal);
        RuleSet? current = null;
        foreach (string line in lines)
        {
            if (line[0] == '%' && line[line.Length - 1] == ':')
            {
                string name = line.Substring(0, line.Length - 1);
                current = group[name] = new RuleSet(this, group);
            }
            else
            {
                current?.Add(line.Substring(0, line[line.Length - 1] == ';' ? line.Length - 1 : line.Length));
            }
        }
        foreach (var set in group.Values) set.MarkFractionSets();
        foreach (var entry in group)
            if (!entry.Key.StartsWith("%%", StringComparison.Ordinal)) _sets[entry.Key] = entry.Value;
    }

    private sealed class Context
    {
        internal bool UsedDigits;
        internal int Depth;
    }

    /// <summary>The kind of value a substitution writes.</summary>
    private enum Part { Same, Whole, Fraction, Quotient, Remainder, Magnitude, Numerator }

    /// <summary>A piece of a rule's body: literal text, a substitution or a choice by plural category.</summary>
    private abstract class Piece { }

    private sealed class Literal(string text) : Piece
    {
        internal string Text { get; } = text;
    }

    private sealed class PluralChoice(bool ordinal) : Piece
    {
        internal bool IsOrdinal { get; } = ordinal;
        internal Dictionary<string, string> Forms { get; } = new(StringComparer.Ordinal);
    }

    /// <summary>One <c>&lt;…&lt;</c>, <c>&gt;…&gt;</c> or <c>=…=</c> of a rule.</summary>
    private sealed class Substitution : Piece
    {
        internal Part Part;
        internal string Target = "";    // a rule set's name, a digit pattern, or "" for the rule's own set
        internal bool Preceding;        // >>>: written by the rule before this one; digits of a fraction without spaces
        internal bool LeadingZeros;     // <%set<<: a numerator with its leading zeros
        internal bool IsPattern => Target.Length > 0 && Target[0] != '%';
    }

    private enum Kind { Normal, Negative, Improper, Proper, Default }

    private sealed class Rule
    {
        internal Kind Kind;
        internal BigInteger Base;
        internal BigInteger Radix = 10;
        internal int Exponent;
        internal readonly List<Piece> Pieces = new();
        internal IEnumerable<Substitution> Substitutions => Pieces.OfType<Substitution>();
        internal Rule? Previous;

        internal BigInteger Divisor => BigInteger.Pow(Radix, Exponent);
    }

    private sealed class RuleSet(RuleBasedNumberFormat owner, Dictionary<string, RuleSet> group)
    {
        private readonly List<Rule> _rules = new();
        private Rule? _negative, _improper, _proper, _default;
        private char _improperSeparator;
        private BigInteger _next = BigInteger.Zero;
        private bool _isFractionSet;

        internal string? Infinity { get; private set; }
        internal string? NotANumber { get; private set; }

        /// <summary>The set the first rule hands every number to, if it does.</summary>
        internal string? Delegate => _rules.Count > 0 && _rules[0].Pieces.Count == 1
            && _rules[0].Pieces[0] is Substitution { Part: Part.Same, IsPattern: false } only ? only.Target : null;

        /// <summary>Reads one rule line without its final semicolon.</summary>
        internal void Add(string line)
        {
            var rule = new Rule { Base = _next };
            string body = line;
            int colon = line.IndexOf(':');
            if (colon > 0)
            {
                string head = line.Substring(0, colon);
                char first = head[0], last = head[head.Length - 1];
                bool isDescriptor = true;
                if (head == "Inf" || head == "NaN")
                {
                    string word = Unquote(line.Substring(colon + 1).TrimStart());
                    if (head == "Inf") Infinity = word; else NotANumber = word;
                    return;
                }
                if (head == "-x") rule.Kind = Kind.Negative;
                else if (head.Length == 3 && last == 'x') rule.Kind = first == '0' ? Kind.Proper : Kind.Improper;
                else if (head.Length == 3 && first == 'x') rule.Kind = Kind.Default;
                else if (first >= '0' && first <= '9') ReadBase(rule, head);
                else isDescriptor = false;
                if (isDescriptor) body = line.Substring(colon + 1).TrimStart();
                if (rule.Kind is Kind.Improper or Kind.Proper && !KeepSeparator(rule.Kind, head[1])) return;
            }
            Split(rule, body);
        }

        private static void ReadBase(Rule rule, string head)
        {
            int lowered = 0;
            while (head[head.Length - 1] == '>') { lowered++; head = head.Substring(0, head.Length - 1); }
            int slash = head.IndexOf('/');
            string value = (slash < 0 ? head : head.Substring(0, slash)).Replace(",", "").Replace(".", "").Trim();
            rule.Base = BigInteger.Parse(value, CultureInfo.InvariantCulture);
            if (slash >= 0) rule.Radix = BigInteger.Parse(head.Substring(slash + 1).Trim(), CultureInfo.InvariantCulture);
            SetExponent(rule);
            rule.Exponent = Math.Max(0, rule.Exponent - lowered);
        }

        private static void SetExponent(Rule rule)
        {
            rule.Exponent = 0;
            if (rule.Radix <= 1 || rule.Base < 1) return;
            for (var power = rule.Radix; power <= rule.Base; power *= rule.Radix) rule.Exponent++;
        }

        /// <summary>Of an <c>x.x</c> and an <c>x,x</c> rule, the one with the locale's separator stays.</summary>
        private bool KeepSeparator(Kind kind, char separator)
        {
            if (kind != Kind.Improper || _improper is null) { if (kind == Kind.Improper) _improperSeparator = separator; return true; }
            if (_improperSeparator.ToString() == owner._decimalSeparator) return false;
            if (separator.ToString() != owner._decimalSeparator) return false;
            _improperSeparator = separator;
            return true;
        }

        /// <summary>
        /// A bracketed part is left out for multiples of the divisor (what follows a <c>|</c> in it is written instead), so
        /// such a rule stands for two: one for the base value itself and one for the numbers after it.
        /// </summary>
        private void Split(Rule rule, string body)
        {
            int open = body.IndexOf('['), close = open < 0 ? -1 : body.IndexOf(']', open);
            if (close < 0)
            {
                Store(rule, body);
                return;
            }
            string before = body.Substring(0, open), after = body.Substring(close + 1);
            string inside = body.Substring(open + 1, close - open - 1), instead = "";
            int bar = inside.IndexOf('|');
            if (bar >= 0) { instead = inside.Substring(bar + 1); inside = inside.Substring(0, bar); }
            bool divides = rule.Kind == Kind.Normal ? rule.Base > 0 && (rule.Base % rule.Divisor).IsZero : rule.Kind is Kind.Improper or Kind.Default;
            if (divides)
            {
                var without = new Rule { Kind = rule.Kind, Base = rule.Base, Radix = rule.Radix, Exponent = rule.Exponent };
                if (rule.Kind == Kind.Improper) without.Kind = Kind.Proper;
                else if (rule.Kind == Kind.Default) { without.Kind = Kind.Default; rule.Kind = Kind.Improper; }
                else rule.Base += 1;
                Store(without, before + instead + after);
            }
            Store(rule, before + inside + after);
        }

        private void Store(Rule rule, string body)
        {
            rule.Previous = _rules.Count > 0 ? _rules[_rules.Count - 1] : null;
            Parse(rule, body);
            switch (rule.Kind)
            {
                case Kind.Negative: _negative = rule; break;
                case Kind.Improper: _improper = rule; break;
                case Kind.Proper: _proper = rule; break;
                case Kind.Default: _default = rule; break;
                default:
                    _rules.Add(rule);
                    _next = rule.Base + 1;
                    break;
            }
        }

        private static string Unquote(string text) => text.Length > 0 && text[0] == '\'' ? text.Substring(1) : text;

        private static void Parse(Rule rule, string body)
        {
            body = Unquote(body);
            int i = 0, start = 0, substitutions = 0;
            while (i < body.Length)
            {
                char c = body[i], following = i + 1 < body.Length ? body[i + 1] : '\0';
                Piece? piece = null;
                int end = i;
                if (c == '$' && following == '(')
                {
                    int close = body.IndexOf(")$", i, StringComparison.Ordinal);
                    if (close < 0) throw new FormatException($"Unclosed plural choice in the number rule: {body}");
                    piece = ReadPlurals(body.Substring(i + 2, close - i - 2));
                    end = close + 2;
                }
                else if (c is '<' or '>' or '=' && (following == c || following is '%' or '#' or '0') && substitutions < 2)
                {
                    int close = body.IndexOf(c, i + 1);
                    if (close > 0)
                    {
                        var substitution = new Substitution { Part = PartOf(rule.Kind, c), Target = body.Substring(i + 1, close - i - 1) };
                        bool tripled = close + 1 < body.Length && body[close + 1] == c;
                        if (tripled && c == '>' && close == i + 1) { substitution.Preceding = true; close++; }
                        else if (tripled && c == '<') { substitution.LeadingZeros = true; close++; }
                        substitutions++;
                        piece = substitution;
                        end = close + 1;
                    }
                }
                if (piece is null) { i++; continue; }
                if (i > start) rule.Pieces.Add(new Literal(body.Substring(start, i - start)));
                rule.Pieces.Add(piece);
                i = start = end;
            }
            if (body.Length > start) rule.Pieces.Add(new Literal(body.Substring(start)));
        }

        private static Part PartOf(Kind kind, char mark) => mark switch
        {
            '=' => Part.Same,
            '<' => kind == Kind.Normal ? Part.Quotient : Part.Whole,
            _ => kind switch { Kind.Normal => Part.Remainder, Kind.Negative => Part.Magnitude, _ => Part.Fraction },
        };

        /// <summary>Reads <c>cardinal,one{…}other{…}</c>.</summary>
        private static PluralChoice ReadPlurals(string text)
        {
            int comma = text.IndexOf(',');
            var choice = new PluralChoice(text.Substring(0, comma) == "ordinal");
            for (int i = comma + 1; i < text.Length;)
            {
                int open = text.IndexOf('{', i);
                if (open < 0) break;
                int close = text.IndexOf('}', open);
                choice.Forms[text.Substring(i, open - i).Trim()] = text.Substring(open + 1, close - open - 1);
                i = close + 1;
            }
            return choice;
        }

        /// <summary>Sets that write the fraction of a decimal rule list denominators, not magnitudes.</summary>
        internal void MarkFractionSets()
        {
            foreach (var rule in new[] { _improper, _proper, _default })
            {
                if (rule is null) continue;
                foreach (var s in rule.Substitutions)
                    if (s.Part == Part.Fraction && s.Target.Length > 0 && !s.IsPattern && group.TryGetValue(s.Target, out var set) && set != this)
                        set.BecomeFractionSet();
            }
        }

        private void BecomeFractionSet()
        {
            if (_isFractionSet) return;
            _isFractionSet = true;
            foreach (var rule in _rules)
                foreach (var s in rule.Substitutions)
                    if (s.Part == Part.Quotient) s.Part = Part.Numerator;
        }

        internal void Format(DecimalNumber value, StringBuilder output, Context context)
        {
            if (++context.Depth > 200) throw new InvalidOperationException("The number rules refer to each other without end.");
            Apply(Find(value), value, output, context);
            context.Depth--;
        }

        private Rule Find(DecimalNumber value)
        {
            if (_isFractionSet && value.Fraction.Length > 0) return FindFraction(value);
            if (value.IsNegative)
            {
                if (_negative is not null) return _negative;
                value = value.Magnitude;
            }
            if (value.Fraction.Length > 0)
            {
                if (value.Whole.IsZero && _proper is not null) return _proper;
                if (_improper is not null) return _improper;
            }
            if (_default is not null) return _default;
            var whole = value.Rounded;
            int low = 0, high = _rules.Count;
            while (low < high)
            {
                int middle = (low + high) / 2;
                if (_rules[middle].Base <= whole) low = middle + 1; else high = middle;
            }
            if (low == 0) throw new InvalidOperationException("The rule set has no rule for the number.");
            var rule = _rules[low - 1];
            // For a multiple of the divisor, a rule that writes a remainder gives way to the one before it, unless its own
            // base value is such a multiple.
            if (low > 1 && rule.Substitutions.Any(s => s.Part == Part.Remainder)
                && (whole % rule.Divisor).IsZero && !(rule.Base % rule.Divisor).IsZero) rule = _rules[low - 2];
            return rule;
        }

        /// <summary>The rule whose denominator expresses the fraction best; of two with the same, the second is for plural numerators.</summary>
        private Rule FindFraction(DecimalNumber value)
        {
            int best = 0;
            BigInteger bestError = -1, bestBase = 1;
            BigInteger numerator = value.Unscaled, scale = value.Scale;
            for (int i = 0; i < _rules.Count; i++)
            {
                var denominator = _rules[i].Base;
                if (denominator.IsZero) continue;
                // |numerator/scale - round(numerator*denominator/scale)/denominator|, compared without division.
                var remainder = numerator * denominator % scale;
                var error = BigInteger.Min(remainder, scale - remainder);
                if (bestError < 0 || error * bestBase < bestError * denominator) { best = i; bestError = error; bestBase = denominator; }
                if (error.IsZero) break;
            }
            if (best + 1 < _rules.Count && _rules[best + 1].Base == _rules[best].Base)
            {
                var twice = 2 * numerator * _rules[best].Base;
                if (twice < scale || twice >= 4 * scale) best++;
            }
            return _rules[best];
        }

        private void Apply(Rule rule, DecimalNumber value, StringBuilder output, Context context)
        {
            foreach (var piece in rule.Pieces)
            {
                switch (piece)
                {
                    case Literal literal: output.Append(literal.Text); break;
                    case PluralChoice choice: output.Append(Choose(choice, rule, value)); break;
                    case Substitution substitution: Write(rule, substitution, value, output, context); break;
                }
            }
        }

        /// <summary>The form for the rule's quotient; for a number below one, for the numerator over the rule's divisor.</summary>
        private string Choose(PluralChoice choice, Rule rule, DecimalNumber value)
        {
            value = value.Magnitude;
            var count = value.Whole.IsZero && value.Fraction.Length > 0
                ? value.Times(rule.Divisor)
                : BigInteger.Divide(value.Whole, rule.Divisor);
            string category = (choice.IsOrdinal ? owner._ordinal : owner._cardinal).Select(count);
            return choice.Forms.TryGetValue(category, out string? form) || choice.Forms.TryGetValue("other", out form) ? form : "";
        }

        private void Write(Rule rule, Substitution s, DecimalNumber value, StringBuilder output, Context context)
        {
            var part = s.Part switch
            {
                Part.Magnitude => value.Magnitude,
                Part.Whole => new DecimalNumber(value.Whole),
                Part.Fraction => value.FractionOnly,
                Part.Quotient => new DecimalNumber(BigInteger.Divide(value.Rounded, rule.Divisor)),
                Part.Remainder => new DecimalNumber(BigInteger.Remainder(value.Rounded, rule.Divisor)),
                Part.Numerator => new DecimalNumber(value.Times(rule.Base)),
                _ => value,
            };
            if (s.IsPattern)
            {
                context.UsedDigits = true;
                output.Append(owner.WritePattern(part, s.Target));
                return;
            }
            var set = this;
            if (s.Target.Length > 0 && !group.TryGetValue(s.Target, out set)) set = owner.Set(s.Target);
            if (s.Part == Part.Fraction && set == this)
            {
                WriteDigits(part.Fraction, spaced: !s.Preceding, output, context);
                return;
            }
            if (s.Part == Part.Numerator && s.LeadingZeros)
            {
                for (var shifted = 10 * part.Whole; !part.Whole.IsZero && shifted < rule.Base; shifted *= 10)
                {
                    set.Format(new DecimalNumber(BigInteger.Zero), output, context);
                    output.Append(' ');
                }
            }
            if (s.Preceding && s.Part == Part.Remainder && rule.Previous is not null) Apply(rule.Previous, part, output, context);
            else set.Format(part, output, context);
        }

        /// <summary>Reads the digits of a fraction one by one.</summary>
        private void WriteDigits(string digits, bool spaced, StringBuilder output, Context context)
        {
            for (int i = 0; i < digits.Length; i++)
            {
                if (i > 0 && spaced) output.Append(' ');
                Format(new DecimalNumber(new BigInteger(digits[i] - '0')), output, context);
            }
        }
    }

    /// <summary>Writes a number in the locale's digits by a pattern such as <c>#,##0.#</c>, rounding halves to the even digit.</summary>
    private string WritePattern(DecimalNumber value, string pattern)
    {
        int point = pattern.IndexOf('.');
        string whole = point < 0 ? pattern : pattern.Substring(0, point), fraction = point < 0 ? "" : pattern.Substring(point + 1);
        value = value.Round(fraction.Length);
        string digits = BigInteger.Abs(value.Whole).ToString(CultureInfo.InvariantCulture);
        int lastComma = whole.LastIndexOf(','), firstComma = lastComma < 0 ? -1 : whole.LastIndexOf(',', Math.Max(lastComma - 1, 0));
        var output = new StringBuilder(digits);
        if (lastComma >= 0)
        {
            int primary = whole.Length - lastComma - 1;
            int secondary = firstComma >= 0 && firstComma < lastComma ? lastComma - firstComma - 1 : primary;
            for (int at = digits.Length - primary; at > 0; at -= secondary) output.Insert(at, _groupSeparator);
        }
        if (value.IsNegative) output.Insert(0, '-');
        int least = fraction.Count(c => c == '0');
        string kept = value.Fraction.TrimEnd('0').PadRight(least, '0');
        if (kept.Length > 0 || (point >= 0 && fraction.Length == 0)) output.Append(_decimalSeparator).Append(kept);
        if (_zero == '0') return output.ToString();
        return string.Concat(output.ToString().Select(c => c >= '0' && c <= '9' ? char.ConvertFromUtf32(_zero + c - '0') : c.ToString()));
    }
}
