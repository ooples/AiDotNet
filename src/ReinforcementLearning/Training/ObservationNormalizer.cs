using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using AiDotNet.Models.Options;
using AiDotNet.Preprocessing;
using AiDotNet.ReinforcementLearning.Agents;
using AiDotNet.Tensors.Engines;
using AiDotNet.Tensors.Engines.Compilation;
using Newtonsoft.Json;

namespace AiDotNet.ReinforcementLearning.Training;

/// <summary>
/// Scales observations to mean 0 and variance 1, or divides them by fixed limits, and clips them to [-10, 10]. During
/// training the statistics follow the observations; afterwards they are fixed, and the trained model applies them to its inputs.
/// </summary>
/// <typeparam name="T">The numeric type used for calculations.</typeparam>
internal sealed class ObservationNormalizer<T> : TransformerBase<T, Vector<T>, Vector<T>>
{
    private const double Limit = 10.0;
    private const double Epsilon = 1e-8;

    [JsonProperty]
    private double[] _mean = Array.Empty<double>();
    [JsonProperty]
    private double[] _deviation = Array.Empty<double>();

    /// <inheritdoc/>
    public override bool SupportsInverseTransform => false;

    /// <summary>Takes over the current statistics.</summary>
    internal void Follow(RunningMoments moments)
    {
        _mean = moments.Mean.ToArray();
        _deviation = moments.Deviation(Epsilon).ToArray();
        IsFitted = true;
    }

    /// <summary>A scaling that divides every value by its limit and never changes.</summary>
    internal static ObservationNormalizer<T> DividingBy(double[] limits) => new()
    {
        _mean = new double[limits.Length],
        _deviation = (double[])limits.Clone(),
        IsFitted = true,
    };

    /// <summary>One observation has no spread, so fitting on it only centers.</summary>
    protected override void FitCore(Vector<T> data)
    {
        var moments = new RunningMoments();
        moments.Add(data.AsTensor().Cast<double>().ToVector());
        Follow(moments);
    }

    /// <inheritdoc/>
    protected override Vector<T> TransformCore(Vector<T> data)
    {
        int n = _mean.Length;
        if (data.Length != n)
            throw new ArgumentException($"Expected an observation of {n} values, got {data.Length}.", nameof(data));

        if (Engine is CpuEngine && !GraphMode.IsActive)
        {
            if (typeof(T) == typeof(double))
            {
                var result = new Vector<T>(n);
                ref double src = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(data.AsSpan()));
                ref double dst = ref Unsafe.As<T, double>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double[] mean = _mean;
                double[] dev = _deviation;
                for (int i = 0; i < n; i++)
                {
                    double v = (Unsafe.Add(ref src, i) - mean[i]) / dev[i];
                    if (v < -Limit) v = -Limit;
                    else if (v > Limit) v = Limit;
                    Unsafe.Add(ref dst, i) = v;
                }
                return result;
            }

            if (typeof(T) == typeof(float))
            {
                var result = new Vector<T>(n);
                ref float src = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(data.AsSpan()));
                ref float dst = ref Unsafe.As<T, float>(ref MemoryMarshal.GetReference(result.AsWritableSpan()));
                double[] mean = _mean;
                double[] dev = _deviation;
                for (int i = 0; i < n; i++)
                {
                    double v = (Unsafe.Add(ref src, i) - mean[i]) / dev[i];
                    if (v < -Limit) v = -Limit;
                    else if (v > Limit) v = Limit;
                    Unsafe.Add(ref dst, i) = (float)v;
                }
                return result;
            }
        }

        var scaled = Engine.Divide(
            Engine.Subtract(data.AsTensor().Cast<double>().ToVector(), new Vector<double>(_mean)), new Vector<double>(_deviation));
        return Engine.Clamp(scaled, -Limit, Limit).AsTensor().Cast<T>().ToVector();
    }
}

/// <summary>
/// The encrypted payload of an agent that consumes normalized observations. Older files hold only
/// agent bytes. The pipeline and constructor settings must be restored before making predictions.
/// </summary>
internal static class NormalizedAgentArtifact<T>
{
    private const ulong Marker = 0x314D524F4E4C5241; // ARLNORM1

    internal static byte[] Pack(IModelSerializer model, byte[] agent, string pipeline)
    {
        using var output = new MemoryStream();
        using var writer = new BinaryWriter(output);
        writer.Write(Marker);
        writer.Write(pipeline);
        // Parameter topology alone cannot reconstruct a custom observation width or hidden layers.
        writer.Write(model is OffPolicyAgentBase<T> offPolicy
            ? JsonConvert.SerializeObject(offPolicy.GetOptions(), Settings())
            : string.Empty);
        writer.Write(agent);
        writer.Flush();
        return output.ToArray();
    }

    internal static IModelSerializer? Unpack(Type type, ref byte[] bytes, out string? pipeline)
    {
        pipeline = null;
        if (bytes.Length < sizeof(ulong)) return null;
        using var stream = new MemoryStream(bytes, writable: false);
        using var reader = new BinaryReader(stream);
        if (reader.ReadUInt64() != Marker) return null;
        pipeline = reader.ReadString();
        string json = reader.ReadString();
        bytes = reader.ReadBytes(checked((int)(stream.Length - stream.Position)));
        if (pipeline.Length == 0 || bytes.Length == 0) throw new InvalidDataException("Incomplete normalized agent artifact.");
        if (json.Length == 0) return null;

        // Select the options type from the authenticated agent identity. Other (including externally
        // registered) models continue to use their registered constructor.
        TOptions Read<TOptions>() where TOptions : class
            => JsonConvert.DeserializeObject<TOptions>(json, Settings())
                ?? throw new InvalidDataException("The saved agent options are missing.");
        if (type.IsConstructedGenericType) type = type.GetGenericTypeDefinition();
        if (type == typeof(Agents.DQN.DQNAgent<>)) return new Agents.DQN.DQNAgent<T>(Read<DQNOptions<T>>());
        if (type == typeof(Agents.DoubleDQN.DoubleDQNAgent<>)) return new Agents.DoubleDQN.DoubleDQNAgent<T>(Read<DoubleDQNOptions<T>>());
        if (type == typeof(Agents.DuelingDQN.DuelingDQNAgent<>)) return new Agents.DuelingDQN.DuelingDQNAgent<T>(Read<DuelingDQNOptions<T>>());
        if (type == typeof(Agents.Rainbow.RainbowDQNAgent<>)) return new Agents.Rainbow.RainbowDQNAgent<T>(Read<RainbowDQNOptions<T>>());
        if (type == typeof(Agents.DDPG.DDPGAgent<>)) return new Agents.DDPG.DDPGAgent<T>(Read<DDPGOptions<T>>());
        if (type == typeof(Agents.TD3.TD3Agent<>)) return new Agents.TD3.TD3Agent<T>(Read<TD3Options<T>>());
        if (type == typeof(Agents.SAC.SACAgent<>)) return new Agents.SAC.SACAgent<T>(Read<SACOptions<T>>());
        if (type == typeof(Agents.IQL.IQLAgent<>)) return new Agents.IQL.IQLAgent<T>(Read<IQLOptions<T>>());
        if (type == typeof(Agents.CQL.CQLAgent<>)) return new Agents.CQL.CQLAgent<T>(Read<CQLOptions<T>>());
        return null;
    }

    private static JsonSerializerSettings Settings()
    {
        var settings = PreprocessingPipeline<T, Vector<T>, Vector<T>>.PersistenceSettings();
        // The constructor already sets a default architecture. Replace lists instead of appending.
        settings.ObjectCreationHandling = ObjectCreationHandling.Replace;
        return settings;
    }
}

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
        int n = value.Length;
        if (Count == 0)
        {
            _mean = new Vector<double>(n);
            _squares = new Vector<double>(n);
        }

        if (n != _mean.Length)
            throw new ArgumentException($"Expected {_mean.Length} values, got {n}.", nameof(value));

        Count++;
        double invCount = 1.0 / Count;
        var valSpan = value.AsSpan();
        var meanSpan = _mean.AsWritableSpan();
        var sqSpan = _squares.AsWritableSpan();
        for (int i = 0; i < n; i++)
        {
            double x = valSpan[i];
            double before = x - meanSpan[i];
            double newMean = meanSpan[i] + before * invCount;
            meanSpan[i] = newMean;
            sqSpan[i] += before * (x - newMean);
        }
    }

    /// <summary>Takes over the values of <paramref name="other"/>.</summary>
    internal void CopyFrom(RunningMoments other)
    {
        _mean = other._mean.Clone();
        _squares = other._squares.Clone();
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
