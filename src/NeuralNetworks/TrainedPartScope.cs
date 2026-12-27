namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Scopes when a network is written without the layers it shares with its published weights, or read back from such a file.
/// It applies to one network, so that a network inside it is written and read in full.
/// </summary>
internal static class TrainedPartScope
{
    [ThreadStatic] private static State? t_state;

    /// <summary>The layers <paramref name="network"/> is being written without, or null for an ordinary write.</summary>
    internal static HashSet<int>? OmittedFrom(object network)
        => t_state is { Omitted: { } omitted } state && ReferenceEquals(state.Network, network) ? omitted : null;

    /// <summary>Whether this thread reads a file without its published weights.</summary>
    internal static bool IsReading => t_state is { Published: not null };

    /// <summary>What <paramref name="network"/> is being completed with, or null for an ordinary read.</summary>
    internal static State? ReadingInto(object network)
        => t_state is { Published: not null } state && ReferenceEquals(state.Network, network) ? state : null;

    internal static Scope Write(object network, HashSet<int> omitted) => Enter(new State(network, omitted, null, []));

    /// <param name="network">The network that reads.</param>
    /// <param name="published">The <c>PublishedNetwork</c> it is a copy of.</param>
    /// <param name="layers">The layers of the copy, which hold the published values.</param>
    internal static Scope Read(object network, object published, object[] layers) => Enter(new State(network, null, published, layers));

    private static Scope Enter(State state)
    {
        var scope = new Scope(t_state);
        t_state = state;
        return scope;
    }

    internal sealed class State
    {
        internal State(object network, HashSet<int>? omitted, object? published, object[] layers)
        {
            Network = network;
            Omitted = omitted;
            Published = published;
            Layers = layers;
        }

        internal object Network { get; }
        internal HashSet<int>? Omitted { get; }
        internal object? Published { get; }
        internal object[] Layers { get; }
    }

    internal readonly struct Scope : IDisposable
    {
        private readonly State? _previous;

        internal Scope(State? previous) => _previous = previous;

        public void Dispose() => t_state = _previous;
    }
}
