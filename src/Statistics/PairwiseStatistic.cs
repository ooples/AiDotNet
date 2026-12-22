namespace AiDotNet.Statistics;

/// <summary>
/// A statistic that compares every pair of rows, so its cost grows with the square of their number.
/// </summary>
/// <typeparam name="T">The numeric type of the statistic.</typeparam>
/// <remarks>
/// It is computed when it is first read. A save must not turn into minutes of work, so it stores the value only when it
/// is known or quick to compute, and otherwise records that it is missing. Reading it from a loaded result then throws
/// instead of returning a number that nobody calculated.
/// </remarks>
internal sealed class PairwiseStatistic<T>
{
    // About four million pairs, a few milliseconds.
    private const int QuickRows = 2000;

    private T _value;
    private (Vector<T> Actual, Vector<T> Predicted)? _pending;
    private readonly bool _notInFile;

    private PairwiseStatistic(T value, (Vector<T> Actual, Vector<T> Predicted)? pending, bool notInFile)
    {
        _value = value;
        _pending = pending;
        _notInFile = notInFile;
    }

    private static T Zero => MathHelper.GetNumericOperations<T>().Zero;

    internal static PairwiseStatistic<T> Known(T value) => new(value, null, notInFile: false);

    internal static PairwiseStatistic<T> Pending(Vector<T> actual, Vector<T> predicted)
        => new(Zero, (actual, predicted), notInFile: false);

    internal static PairwiseStatistic<T> NotInFile() => new(Zero, null, notInFile: true);

    /// <summary>Whether a file written now holds no value.</summary>
    internal bool IsLeftOutOfFile => _notInFile || _pending is { } rows && rows.Actual.Length > QuickRows;

    /// <summary>The value, computed on the first read.</summary>
    /// <exception cref="InvalidOperationException">The file the result was loaded from does not hold it.</exception>
    internal T Read(string name, Func<Vector<T>, Vector<T>, T> compute)
    {
        if (_notInFile)
        {
            throw new InvalidOperationException(
                $"{name} was not calculated before this result was saved. Its cost grows with the square of the number " +
                $"of rows, so a save does not calculate it for more than {QuickRows} rows. Read {name} once before " +
                "saving to keep it in the file.");
        }

        if (_pending is { } rows)
        {
            _value = compute(rows.Actual, rows.Predicted);
            _pending = null;
        }

        return _value;
    }

    /// <summary>The value for a file, or null when the file leaves it out.</summary>
    internal object? ToStore(Func<Vector<T>, Vector<T>, T> compute)
        => IsLeftOutOfFile ? null : Read(string.Empty, compute);

    /// <summary>The value a file held. JSON numbers arrive as double or long, and NaN and infinities as text.</summary>
    internal static PairwiseStatistic<T> FromStore(object? value) => value is null
        ? Known(Zero)
        : Known(MathHelper.GetNumericOperations<T>().FromDouble(
            Convert.ToDouble(value, System.Globalization.CultureInfo.InvariantCulture)));
}
