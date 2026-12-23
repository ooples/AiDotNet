using System.Globalization;
using System.Numerics;

namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>A decimal number without rounding: its sign, whole part and the digits written after the separator.</summary>
internal readonly struct DecimalNumber
{
    private readonly string? _fraction;

    internal DecimalNumber(BigInteger value) : this(value.Sign < 0, BigInteger.Abs(value), "") { }

    internal DecimalNumber(bool negative, BigInteger whole, string fraction)
    {
        IsNegative = negative;
        Whole = whole;
        _fraction = fraction;
    }

    /// <summary>The shortest decimal number that reads back as <paramref name="value"/>.</summary>
    /// <exception cref="OverflowException">The value is infinite or not a number.</exception>
    internal DecimalNumber(double value)
    {
        if (double.IsNaN(value) || double.IsInfinity(value)) throw new OverflowException("The value is not a finite number.");
        // .NET Framework's "R" can miss the shortest form; 15 digits are tried first there and here alike.
        string text = value.ToString("E14", CultureInfo.InvariantCulture);
        if (double.Parse(text, CultureInfo.InvariantCulture) != value) text = value.ToString("E15", CultureInfo.InvariantCulture);
        if (double.Parse(text, CultureInfo.InvariantCulture) != value) text = value.ToString("E16", CultureInfo.InvariantCulture);
        int e = text.IndexOf('E');
        int exponent = int.Parse(text.Substring(e + 1), NumberStyles.AllowLeadingSign, CultureInfo.InvariantCulture);
        string digits = text.Substring(0, e).Replace("-", "").Replace(".", "").TrimEnd('0');
        int whole = exponent + 1;
        if (whole <= 0) { digits = new string('0', 1 - whole) + digits; whole = 1; }
        if (digits.Length < whole) digits = digits.PadRight(whole, '0');
        IsNegative = value < 0;
        Whole = BigInteger.Parse(digits.Substring(0, whole), CultureInfo.InvariantCulture);
        _fraction = digits.Substring(whole);
    }

    internal bool IsNegative { get; }

    /// <summary>The whole part, without the sign.</summary>
    internal BigInteger Whole { get; }

    /// <summary>The digits after the separator, as written.</summary>
    internal string Fraction => _fraction ?? "";

    internal DecimalNumber Magnitude => new(false, Whole, Fraction);
    internal DecimalNumber FractionOnly => new(false, BigInteger.Zero, Fraction);

    /// <summary>Ten to the number of fraction digits.</summary>
    internal BigInteger Scale => BigInteger.Pow(10, Fraction.Length);

    /// <summary>The magnitude times <see cref="Scale"/>.</summary>
    internal BigInteger Unscaled => Whole * Scale + (Fraction.Length == 0 ? BigInteger.Zero : BigInteger.Parse(Fraction, CultureInfo.InvariantCulture));

    /// <summary>The magnitude rounded to a whole number, halves up.</summary>
    internal BigInteger Rounded => Fraction.Length > 0 && Fraction[0] >= '5' ? Whole + 1 : Whole;

    /// <summary>The magnitude times a whole number, rounded to a whole number with halves up.</summary>
    internal BigInteger Times(BigInteger factor) => (2 * Unscaled * factor + Scale) / (2 * Scale);

    /// <summary>The number with at most the given fraction digits, halves rounded to the even digit.</summary>
    internal DecimalNumber Round(int digits)
    {
        if (Fraction.Length <= digits) return this;
        var unit = BigInteger.Pow(10, Fraction.Length - digits);
        var quotient = BigInteger.DivRem(Unscaled, unit, out var rest);
        int half = (2 * rest).CompareTo(unit);
        if (half > 0 || (half == 0 && !quotient.IsEven)) quotient += 1;
        var scale = BigInteger.Pow(10, digits);
        var whole = BigInteger.DivRem(quotient, scale, out var fraction);
        return new DecimalNumber(IsNegative, whole, digits == 0 ? "" : fraction.ToString(CultureInfo.InvariantCulture).PadLeft(digits, '0'));
    }

    /// <summary>
    /// Reads digits with an optional sign, comma group separators and a decimal point, in ASCII or full-width characters.
    /// </summary>
    internal static bool TryParse(string text, out DecimalNumber number)
    {
        number = default;
        text = text.Trim().Normalize(System.Text.NormalizationForm.FormKC).Replace(",", "").Replace('\u2212', '-');
        bool negative = text.StartsWith("-", StringComparison.Ordinal);
        if (negative || text.StartsWith("+", StringComparison.Ordinal)) text = text.Substring(1);
        int point = text.IndexOf('.');
        string whole = point < 0 ? text : text.Substring(0, point), fraction = point < 0 ? "" : text.Substring(point + 1);
        if (whole.Length + fraction.Length == 0 || !(whole + fraction).All(c => c >= '0' && c <= '9')) return false;
        number = new DecimalNumber(negative, whole.Length == 0 ? BigInteger.Zero : BigInteger.Parse(whole, CultureInfo.InvariantCulture), fraction);
        return true;
    }
}
