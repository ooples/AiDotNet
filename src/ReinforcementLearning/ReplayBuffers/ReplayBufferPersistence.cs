using AiDotNet.Models;

namespace AiDotNet.ReinforcementLearning.ReplayBuffers;

/// <summary>
/// Saves the contents, cursor and random state of an agent's replay buffer with the agent, so that a clone or a
/// reloaded agent continues training on the same experience.
/// </summary>
internal static class ReplayBufferPersistence
{
    // Per row: state, action, next state, then reward, done, truncated, steps, priority and the legal-action marks.
    private const int Scalars = 5;

    /// <summary>
    /// Declares the buffer <paramref name="buffer"/> returns. A buffer of a type the library does not own keeps its
    /// contents to itself and is not saved.
    /// </summary>
    internal static void Declare<T>(
        ModelStateRegistry<T> state, string name, Func<IReplayBuffer<T, Vector<T>, Vector<T>>?> buffer)
    {
        IReplayBufferState<T, Vector<T>, Vector<T>>? Owned() => buffer() as IReplayBufferState<T, Vector<T>, Vector<T>>;

        int[] layout = [];
        state.Declare($"{name}.layout", () => Owned() is { } owned ? Layout(owned) : null, value => layout = value ?? []);
        state.Declare(
            $"{name}.rows",
            () => Owned() is { Entries.Count: > 0 } owned ? Pack(owned.Entries, Layout(owned)) : null,
            value =>
            {
                if (Owned() is { } owned) owned.Restore(Unpack(value, layout), layout.Length > 0 ? layout[0] : 0);
            });
        state.DeclareRandom($"{name}.random", () => Owned()?.Random);
    }

    private static int[] Layout<T>(IReplayBufferState<T, Vector<T>, Vector<T>> owned)
    {
        if (owned.Entries.Count == 0) return [owned.Cursor, 0, 0, 0];
        var first = owned.Entries[0];
        return
        [
            owned.Cursor, first.State.Length, first.Action.Length,
            owned.Entries.Max(entry => entry.NextLegalActions?.Length ?? 0),
        ];
    }

    private static Tensor<T> Pack<T>(IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, int[] layout)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int states = layout[1], actions = layout[2], legal = layout[3];
        int width = 2 * states + actions + Scalars + 2 * legal;
        var rows = new Tensor<T>([entries.Count, width]);
        var target = rows.AsWritableSpan();
        for (int i = 0; i < entries.Count; i++)
        {
            var entry = entries[i];
            if (entry.State.Length != states || entry.NextState.Length != states || entry.Action.Length != actions)
                throw new InvalidOperationException("Every stored experience must have the same state and action sizes to be saved.");
            var row = target.Slice(i * width, width);
            entry.State.AsSpan().CopyTo(row);
            entry.Action.AsSpan().CopyTo(row.Slice(states));
            entry.NextState.AsSpan().CopyTo(row.Slice(states + actions));
            var rest = row.Slice(2 * states + actions);
            rest[0] = entry.Reward;
            rest[1] = entry.Done ? ops.One : ops.Zero;
            rest[2] = entry.Truncated ? ops.One : ops.Zero;
            rest[3] = ops.FromDouble(entry.Steps);
            rest[4] = ops.FromDouble(entry.Priority);
            if (entry.NextLegalActions is not { } mask) continue;
            for (int a = 0; a < mask.Length; a++)
            {
                rest[Scalars + a] = mask[a] ? ops.One : ops.Zero;
                rest[Scalars + legal + a] = ops.One;
            }
        }

        return rows;
    }

    private static List<Experience<T, Vector<T>, Vector<T>>> Unpack<T>(Tensor<T>? rows, int[] layout)
    {
        var entries = new List<Experience<T, Vector<T>, Vector<T>>>();
        if (rows is null || layout.Length != 4 || layout[1] == 0) return entries;
        var ops = MathHelper.GetNumericOperations<T>();
        int states = layout[1], actions = layout[2], legal = layout[3];
        int width = 2 * states + actions + Scalars + 2 * legal;
        if (rows.Rank != 2 || rows.Shape[1] != width)
            throw new InvalidDataException($"The saved replay buffer has rows of {rows.Length} values in total; {width} per row were expected.");
        var flat = rows.ToVector();
        for (int i = 0; i < rows.Shape[0]; i++)
        {
            int at = i * width, rest = at + 2 * states + actions;
            int marks = Enumerable.Range(0, legal).Count(a => ops.Equals(flat[rest + Scalars + legal + a], ops.One));
            entries.Add(new Experience<T, Vector<T>, Vector<T>>(
                flat.GetSubVector(at, states), flat.GetSubVector(at + states, actions), flat[rest],
                flat.GetSubVector(at + states + actions, states), ops.Equals(flat[rest + 1], ops.One))
            {
                Truncated = ops.Equals(flat[rest + 2], ops.One),
                Steps = (int)ops.ToDouble(flat[rest + 3]),
                Priority = ops.ToDouble(flat[rest + 4]),
                NextLegalActions = marks == 0
                    ? null
                    : Enumerable.Range(0, marks).Select(a => ops.Equals(flat[rest + Scalars + a], ops.One)).ToArray(),
            });
        }

        return entries;
    }
}
