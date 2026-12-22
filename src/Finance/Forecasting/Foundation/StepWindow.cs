namespace AiDotNet.Finance.Forecasting.Foundation;

/// <summary>
/// Which positions a forecaster that decodes one step at a time reads at each step, when it can read only so many.
/// </summary>
/// <remarks>
/// While the sequence fits, a step reads one new position and the cache supplies the rest. When it no longer fits, the oldest
/// positions are dropped and the shortened window is read again, because every state that read them is out of date. Dropping
/// one at a time does that at every step; dropping <c>stride</c> at once does it at one step in <c>stride</c>.
/// </remarks>
internal sealed class StepWindow
{
    private readonly int _limit;
    private readonly int _stride;
    private bool _started;

    /// <param name="limit">The most positions the model reads.</param>
    /// <param name="stride">The positions dropped at once when the limit is passed, from 1 to limit - 1.</param>
    public StepWindow(int limit, int stride)
    {
        if (limit <= 0) throw new ArgumentOutOfRangeException(nameof(limit));
        // A limit of one position leaves nothing but a stride of one.
        if (stride < 1 || (stride >= limit && stride > 1)) throw new ArgumentOutOfRangeException(nameof(stride));
        _limit = limit;
        _stride = stride;
    }

    /// <summary>The first position the current step reads.</summary>
    public int Start { get; private set; }

    /// <summary>Whether the current step reads the positions of the step before and one more.</summary>
    public bool Continues { get; private set; }

    /// <summary>Whether the next step will continue the current one, so that a cache is worth filling.</summary>
    public bool NextContinues { get; private set; }

    /// <summary>Moves to the step that reads a sequence of <paramref name="length"/> positions, one more than the last step.</summary>
    public void Advance(int length)
    {
        if (!_started)
        {
            Start = Math.Max(0, length - _limit);
            Continues = false;
            _started = true;
        }
        else
        {
            Continues = length - Start <= _limit;
            if (!Continues) Start = length - (_limit - _stride + 1);
        }

        NextContinues = length + 1 - Start <= _limit;
    }
}
