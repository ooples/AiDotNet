using System.Globalization;
using System.Numerics;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>
/// A language's plural categories as Unicode Technical Standard 35 (part 3, "Language Plural Rules") defines them:
/// conditions over the operands n, i, v, w, f, t and e of a number.
/// </summary>
internal sealed class PluralRules
{
    /// <summary>The rules of a language that doesn't distinguish number.</summary>
    internal static readonly PluralRules OtherOnly = new(Array.Empty<(string, string)>());

    private readonly List<(string Category, Relation[][] AnyOfAll)> _rules = new();

    internal PluralRules(IEnumerable<(string Category, string Condition)> rules)
    {
        foreach (var (category, condition) in rules)
        {
            _rules.Add((category, condition.Split(new[] { " or " }, StringSplitOptions.None)
                .Select(all => all.Split(new[] { " and " }, StringSplitOptions.None).Select(r => new Relation(r)).ToArray())
                .ToArray()));
        }
    }

    /// <summary>The category of a whole number.</summary>
    internal string Select(BigInteger value) => Select(BigInteger.Abs(value), "");

    /// <summary>The category of a number given as its whole part and the digits written after the separator.</summary>
    internal string Select(BigInteger whole, string fraction)
    {
        foreach (var (category, anyOfAll) in _rules)
            if (anyOfAll.Any(all => all.All(r => r.Holds(whole, fraction)))) return category;
        return "other";
    }

    /// <summary>One comparison: an operand, optionally reduced by a modulus, against a list of values and ranges.</summary>
    private sealed class Relation
    {
        private readonly char _operand;
        private readonly int _modulus;
        private readonly bool _equal;
        private readonly (BigInteger Low, BigInteger High)[] _ranges;

        internal Relation(string text)
        {
            int at = text.IndexOf('=');
            if (at < 0) throw new FormatException($"Unsupported plural condition: {text}");
            _equal = text[at - 1] != '!';
            string left = text.Substring(0, _equal ? at : at - 1).Trim();
            _operand = left[0];
            int percent = left.IndexOf('%');
            _modulus = percent < 0 ? 0 : int.Parse(left.Substring(percent + 1).Trim(), CultureInfo.InvariantCulture);
            _ranges = text.Substring(at + 1).Split(',').Select(part =>
            {
                string[] ends = part.Trim().Split(new[] { ".." }, StringSplitOptions.None);
                var low = BigInteger.Parse(ends[0], CultureInfo.InvariantCulture);
                return (low, ends.Length == 1 ? low : BigInteger.Parse(ends[1], CultureInfo.InvariantCulture));
            }).ToArray();
        }

        internal bool Holds(BigInteger whole, string fraction)
        {
            string trimmed = fraction.TrimEnd('0');
            BigInteger value;
            switch (_operand)
            {
                case 'n':
                    if (trimmed.Length > 0) return !_equal;   // a fraction equals none of the listed whole numbers
                    value = whole;
                    break;
                case 'i': value = whole; break;
                case 'v': value = fraction.Length; break;
                case 'w': value = trimmed.Length; break;
                case 'f': value = Digits(fraction); break;
                case 't': value = Digits(trimmed); break;
                case 'e':
                case 'c': value = 0; break;                   // no compact notation here
                default: throw new FormatException($"Unknown plural operand: {_operand}");
            }
            if (_modulus > 0) value %= _modulus;
            return _ranges.Any(r => value >= r.Low && value <= r.High) == _equal;
        }

        private static BigInteger Digits(string digits) =>
            digits.Length == 0 ? BigInteger.Zero : BigInteger.Parse(digits, CultureInfo.InvariantCulture);
    }
}
