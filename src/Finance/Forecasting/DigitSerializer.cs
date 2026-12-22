using System.Globalization;

namespace AiDotNet.Finance.Forecasting;

/// <summary>
/// Writes a series as digit tokens and reads them back, as the serializer of Gruver et al. (2023) does: a fixed number of
/// decimals without a decimal point, no leading zeros, a minus sign for negative values and a separator after each value.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> With two decimals, 0.123, 1.23, 12.3 becomes the text "1 2 , 1 2 3 , 1 2 3 0 ,".</para>
/// </remarks>
internal sealed class DigitSerializer
{
    /// <summary>Tokens 0 to 9 are the digits.</summary>
    public const int Separator = 10;
    public const int Minus = 11;
    public const int Missing = 12;
    public const int TokenCount = 13;

    /// <summary>The published serializer covers values below 10^7.</summary>
    private const int IntegerDigits = 7;

    /// <summary>More decimals than this would not fit a double next to seven integer digits.</summary>
    public const int MaxDecimalPlaces = 8;

    private readonly double _unitsPerOne;

    public DigitSerializer(int decimalPlaces)
    {
        if (decimalPlaces < 0 || decimalPlaces > MaxDecimalPlaces)
            throw new ArgumentOutOfRangeException(
                nameof(decimalPlaces), decimalPlaces, $"The number of decimal places must be between 0 and {MaxDecimalPlaces}.");
        _unitsPerOne = Math.Pow(10, decimalPlaces);
        MaxDigits = IntegerDigits + decimalPlaces;
    }

    /// <summary>The most digits one value has.</summary>
    public int MaxDigits { get; }

    /// <summary>
    /// The published scaling, fitted on the history: a shift of 0.3 ranges below the minimum, then a division that brings
    /// the 0.95 quantile to 1. Missing values are ignored.
    /// </summary>
    public static (double Shift, double Scale) FitScaler(IEnumerable<double> history)
    {
        double[] sorted = history.Where(value => !double.IsNaN(value)).OrderBy(value => value).ToArray();
        if (sorted.Length == 0) return (0, 1);
        double shift = sorted[0] - 0.3 * (sorted[sorted.Length - 1] - sorted[0]);
        double position = 0.95 * (sorted.Length - 1);
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, sorted.Length - 1);
        double scale = sorted[lower] + (position - lower) * (sorted[upper] - sorted[lower]) - shift;
        return (shift, scale == 0 ? 1 : scale);
    }

    /// <summary>Appends the tokens of one scaled value and its separator.</summary>
    public void Write(double value, List<int> tokens)
    {
        if (double.IsNaN(value))
        {
            tokens.Add(Missing);
        }
        else
        {
            // The small addition keeps a decimal that binary rounding put just below its own digit.
            double units = Math.Min(Math.Floor(Math.Abs(value) * _unitsPerOne + 1e-9), Math.Pow(10, MaxDigits) - 1);
            if (value < 0) tokens.Add(Minus);
            foreach (char digit in ((long)units).ToString(CultureInfo.InvariantCulture)) tokens.Add(digit - '0');
        }

        tokens.Add(Separator);
    }

    /// <summary>The value of a written number: the middle of the interval its digits stand for.</summary>
    public double Read(long units, bool negative) => (negative ? -1 : 1) * (units + 0.5) / _unitsPerOne;
}
