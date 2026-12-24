using AiDotNet.Models.Options;
using AiDotNet.Preprocessing;
using AiDotNet.ReinforcementLearning.Agents;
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
        if (data.Length != _mean.Length)
            throw new ArgumentException($"Expected an observation of {_mean.Length} values, got {data.Length}.", nameof(data));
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
