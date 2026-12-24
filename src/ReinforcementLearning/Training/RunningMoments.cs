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

    /// <summary>Takes over the values of <paramref name="other"/>.</summary>
    internal void CopyFrom(RunningMoments other)
    {
        _mean = other._mean;
        _squares = other._squares;
        Count = other.Count;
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

/// <summary>
/// How a training run scaled what the agent learned from. The agent saves it with its state, so that later training goes
/// on with the same scaling. Predictions use the <see cref="ObservationNormalizer{T}"/> of the trained result instead.
/// </summary>
/// <param name="Observations">The statistics of the observations; empty unless they are normalized.</param>
/// <param name="Returns">The statistics of the discounted return; empty unless rewards are normalized.</param>
/// <param name="NormalizesObservations">Whether observations are scaled by their running statistics.</param>
/// <param name="ObservationLimits">The limits observations are divided by, or null.</param>
/// <param name="NormalizesRewards">Whether rewards are divided by the running deviation of the return.</param>
/// <param name="RewardScale">The factor of every reward.</param>
internal sealed record TrainingScaling(
    RunningMoments Observations, RunningMoments Returns, bool NormalizesObservations, double[]? ObservationLimits,
    bool NormalizesRewards, double RewardScale)
{
    internal bool ScalesObservations => NormalizesObservations || ObservationLimits is not null;

    internal bool ScalesRewards => NormalizesRewards || RewardScale != 1.0;

    internal byte[] ToBytes()
    {
        using var stream = new MemoryStream();
        using var writer = new BinaryWriter(stream);
        Observations.Write(writer);
        Returns.Write(writer);
        writer.Write(NormalizesObservations);
        writer.Write(NormalizesRewards);
        writer.Write(RewardScale);
        writer.Write(ObservationLimits?.Length ?? 0);
        foreach (double limit in ObservationLimits ?? []) writer.Write(limit);
        writer.Flush();
        return stream.ToArray();
    }

    internal static TrainingScaling FromBytes(byte[] bytes)
    {
        using var reader = new BinaryReader(new MemoryStream(bytes, writable: false));
        int most = bytes.Length / sizeof(double);
        var observations = new RunningMoments();
        var returns = new RunningMoments();
        observations.Read(reader, most);
        returns.Read(reader, 1);
        bool normalizesObservations = reader.ReadBoolean(), normalizesRewards = reader.ReadBoolean();
        double rewardScale = reader.ReadDouble();
        int count = reader.ReadInt32();
        if (count < 0 || count > most) throw new InvalidDataException("The saved scaling of the training run is damaged.");
        var limits = Enumerable.Range(0, count).Select(_ => reader.ReadDouble()).ToArray();
        return new TrainingScaling(
            observations, returns, normalizesObservations, count > 0 ? limits : null, normalizesRewards, rewardScale);
    }
}
