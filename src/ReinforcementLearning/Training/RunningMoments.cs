namespace AiDotNet.ReinforcementLearning.Training;

/// <summary>The running mean and variance of a stream of vectors (Welford's method).</summary>
internal sealed class RunningMoments
{
    private Vector<double> _mean = new(0);
    private Vector<double> _squares = new(0);

    internal long Count { get; private set; }

    internal Vector<double> Mean => _mean;

    /// <summary>The standard deviation of every element; 1 before two values are known.</summary>
    internal Vector<double> Deviation(double epsilon)
    {
        var engine = AiDotNetEngine.Current;
        return Count < 2
            ? Vector<double>.CreateDefault(_mean.Length, 1.0)
            : engine.Sqrt(engine.Add(engine.Divide(_squares, (double)Count), Vector<double>.CreateDefault(_mean.Length, epsilon)));
    }

    internal void Add(Vector<double> value)
    {
        if (Count == 0)
        {
            _mean = new Vector<double>(value.Length);
            _squares = new Vector<double>(value.Length);
        }

        if (value.Length != _mean.Length)
            throw new ArgumentException($"Expected {_mean.Length} values, got {value.Length}.", nameof(value));

        var engine = AiDotNetEngine.Current;
        Count++;
        var before = engine.Subtract(value, _mean);
        _mean = engine.Add(_mean, engine.Divide(before, (double)Count));
        _squares = engine.Add(_squares, engine.Multiply(before, engine.Subtract(value, _mean)));
    }

    internal void Write(BinaryWriter writer)
    {
        writer.Write(Count);
        writer.Write(_mean.Length);
        foreach (double value in _mean.Concat(_squares)) writer.Write(value);
    }

    /// <summary>Reads what <see cref="Write"/> wrote for vectors of at most <paramref name="maxLength"/> elements.</summary>
    internal void Read(BinaryReader reader, int maxLength)
    {
        long count = reader.ReadInt64();
        int length = reader.ReadInt32();
        if (count < 0 || length < 0 || length > maxLength)
            throw new InvalidDataException("The saved normalization statistics do not fit this environment.");
        _mean = new Vector<double>(Enumerable.Range(0, length).Select(_ => reader.ReadDouble()));
        _squares = new Vector<double>(Enumerable.Range(0, length).Select(_ => reader.ReadDouble()));
        Count = count;
    }
}
