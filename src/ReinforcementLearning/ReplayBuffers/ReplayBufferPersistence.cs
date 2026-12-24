using AiDotNet.Models;

namespace AiDotNet.ReinforcementLearning.ReplayBuffers;

/// <summary>
/// Saves the contents, cursor and random state of an agent's replay buffer with the agent, so that a clone or a
/// reloaded agent continues training on the same experience.
/// </summary>
internal static class ReplayBufferPersistence
{
    // Model-typed rows contain only state, action, next state, reward, done, truncated and legal-action marks.
    private const int Scalars = 3;
    private const int Uniform = 0, WithReplacement = 1, Prioritized = 2;

    /// <summary>
    /// Declares the buffer <paramref name="buffer"/> returns. A buffer of a type the library does not own keeps its
    /// contents to itself and is not saved.
    /// </summary>
    internal static void Declare<T>(
        ModelStateRegistry<T> state, string name, Func<IReplayBuffer<T, Vector<T>, Vector<T>>?> buffer,
        Action<IReplayBuffer<T, Vector<T>, Vector<T>>>? replace = null, int? seed = null, bool saveEntries = true)
    {
        IReplayBufferState<T, Vector<T>, Vector<T>>? Owned() => buffer() as IReplayBufferState<T, Vector<T>, Vector<T>>;

        int[] layout = [];
        int[]? steps = null;
        double[]? priorities = null;
        state.Declare($"{name}.layout", () => Owned() is { } owned ? Layout(owned, saveEntries) : null, value =>
        {
            layout = value ?? [];
            steps = null;
            priorities = null;
        });
        state.Declare($"{name}.steps",
            () => saveEntries ? Owned()?.Entries.Select(entry => entry.Steps).ToArray() : null,
            value => steps = value);
        double[]? annotations = null;
        state.Declare($"{name}.annotations", () => saveEntries && Owned() is { } owned ? Annotations(owned.Entries) : null,
            value => annotations = value);
        state.Declare($"{name}.priorities", () => Owned() is { } owned ? Priorities(owned, saveEntries) : null,
            value => priorities = value);
        state.Declare(
            $"{name}.rows",
            () => saveEntries && Owned() is { Entries.Count: > 0 } owned ? Pack(owned.Entries, Layout(owned, true)) : null,
            value =>
            {
                if (layout.Length == 0) return; // Custom buffer, managed by its caller.
                if (layout.Length == 4)
                {
                    // Earlier checkpoints stored steps and priorities in two extra tensor columns.
                    Owned()?.Restore(Unpack(value, layout, null, null, null), layout[0]);
                    return;
                }
                if (layout.Length != 6 || layout[4] <= 0 || layout[0] < 0 || layout[0] >= layout[4]
                    || layout[5] is < Uniform or > Prioritized || priorities is not { Length: >= 2 })
                    throw new InvalidDataException("Invalid saved replay configuration.");
                var entries = Unpack(value, layout, steps, priorities, annotations);
                if (entries.Count > layout[4]) throw new InvalidDataException("Saved replay exceeds its capacity.");
                if (replace is null)
                {
                    if (buffer()?.Capacity != layout[4] || Owned() is not { } target)
                        throw new InvalidDataException("The saved replay configuration does not match this agent.");
                    if (target is PrioritizedReplayBuffer<T> prioritized && layout[5] == Prioritized)
                    {
                        prioritized.SetAlpha(priorities[0]);
                        prioritized.Restore(entries, layout[0], priorities[1]);
                    }
                    else if (target is UniformReplayBuffer<T, Vector<T>, Vector<T>> uniform
                        && layout[5] == (uniform.SampleWithReplacement ? WithReplacement : Uniform))
                        target.Restore(entries, layout[0]);
                    else
                        throw new InvalidDataException("The saved replay type does not match this agent.");
                }
                else if (layout[5] == Prioritized)
                {
                    var restored = new PrioritizedReplayBuffer<T>(layout[4], seed, priorities[0]);
                    restored.Restore(entries, layout[0], priorities[1]);
                    replace(restored);
                }
                else
                {
                    var restored = new UniformReplayBuffer<T, Vector<T>, Vector<T>>(layout[4], seed, layout[5] == WithReplacement);
                    ((IReplayBufferState<T, Vector<T>, Vector<T>>)restored).Restore(entries, layout[0]);
                    replace(restored);
                }
                steps = null;
                priorities = null;
                annotations = null;
            });
        state.DeclareRandom($"{name}.random", () => Owned()?.Random);
    }

    /// <summary>Saves the transitions of <paramref name="entries"/>, which are not in a replay buffer yet.</summary>
    internal static void Declare<T>(ModelStateRegistry<T> state, string name, List<Experience<T, Vector<T>, Vector<T>>> entries)
    {
        int[] layout = [];
        int[]? steps = null;
        state.Declare($"{name}.layout", () => Layout(entries, 0, entries.Count, Uniform), value =>
        {
            layout = value ?? [];
            steps = null;
        });
        state.Declare($"{name}.steps", () => entries.Select(entry => entry.Steps).ToArray(), value => steps = value);
        double[]? annotations = null;
        state.Declare($"{name}.annotations", () => Annotations(entries), value => annotations = value);
        state.Declare(
            $"{name}.rows",
            () => entries.Count > 0 ? Pack(entries, Layout(entries, 0, entries.Count, Uniform)) : null,
            value =>
            {
                if (layout.Length != 6) throw new InvalidDataException("Invalid saved transitions.");
                // They have no priority of their own until they enter the buffer.
                var priorities = Enumerable.Repeat(1.0, (steps?.Length ?? 0) + 2).ToArray();
                var restored = Unpack(value, layout, steps, priorities, annotations);
                entries.Clear();
                entries.AddRange(restored);
            });
    }

    private static int[] Layout<T>(IReplayBufferState<T, Vector<T>, Vector<T>> owned, bool saveEntries)
    {
        int capacity = ((IReplayBuffer<T, Vector<T>, Vector<T>>)owned).Capacity;
        int kind = owned switch
        {
            PrioritizedReplayBuffer<T> => Prioritized,
            UniformReplayBuffer<T, Vector<T>, Vector<T>> { SampleWithReplacement: true } => WithReplacement,
            _ => Uniform,
        };
        return saveEntries ? Layout(owned.Entries, owned.Cursor, capacity, kind) : [0, 0, 0, 0, capacity, kind];
    }

    private static int[] Layout<T>(IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, int cursor, int capacity, int kind)
        => entries.Count == 0
            ? [0, 0, 0, 0, capacity, kind]
            :
            [
                cursor, entries[0].State.Length, entries[0].Action.Length,
                entries.Max(entry => entry.NextLegalActions?.Length ?? 0), capacity, kind,
            ];

    private static double[] Priorities<T>(IReplayBufferState<T, Vector<T>, Vector<T>> owned, bool saveEntries)
    {
        var prioritized = owned as PrioritizedReplayBuffer<T>;
        int count = saveEntries ? owned.Entries.Count : 0;
        var values = new double[count + 2];
        values[0] = prioritized?.Alpha ?? 0.0;
        values[1] = prioritized?.MaximumPriority ?? 1.0;
        for (int i = 0; i < count; i++) values[i + 2] = owned.Entries[i].Priority;
        return values;
    }

    // For every row a mark that it has an annotation, followed by its numbers; null when no row has one.
    private static double[]? Annotations<T>(IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries)
    {
        int length = entries.Count == 0 ? 0 : entries.Max(entry => entry.Annotation?.Length ?? 0);
        return length == 0
            ? null
            : entries.SelectMany(entry => entry.Annotation is { } own ? own.Prepend(1.0) : new double[length + 1]).ToArray();
    }

    private static Tensor<T> Pack<T>(IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, int[] layout)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int states = layout[1], actions = layout[2], legal = layout[3];
        int width = 2 * states + actions + Scalars + 2 * legal;
        var rows = new Tensor<T>([entries.Count, width]);
        var target = rows.AsWritableSpan();
        T one = ops.One, zero = ops.Zero;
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
            rest[1] = entry.Done ? one : zero;
            rest[2] = entry.Truncated ? one : zero;
            if (entry.NextLegalActions is not { } mask) continue;
            for (int a = 0; a < mask.Length; a++)
            {
                rest[Scalars + a] = mask[a] ? one : zero;
                rest[Scalars + legal + a] = one;
            }
        }

        return rows;
    }

    private static List<Experience<T, Vector<T>, Vector<T>>> Unpack<T>(
        Tensor<T>? rows, int[] layout, int[]? steps, double[]? priorities, double[]? annotations)
    {
        var entries = new List<Experience<T, Vector<T>, Vector<T>>>();
        bool legacy = layout.Length == 4;
        if (rows is null)
        {
            if (layout[1] != 0 || steps is { Length: > 0 } || priorities is { Length: > 2 })
                throw new InvalidDataException("Saved replay rows are missing.");
            return entries;
        }
        int states = layout[1], actions = layout[2], legal = layout[3];
        int scalars = legacy ? 5 : Scalars;
        long width = 2L * states + actions + scalars + 2L * legal;
        if (states <= 0 || actions <= 0 || legal < 0 || rows.Rank != 2 || rows.Shape[1] != width)
            throw new InvalidDataException($"The saved replay buffer has rows of {rows.Length} values in total; {width} per row were expected.");
        if (!legacy && (steps?.Length != rows.Shape[0] || priorities?.Length != rows.Shape[0] + 2))
            throw new InvalidDataException("Saved replay metadata does not match the number of rows.");
        // A mark that the row has an annotation, followed by its numbers.
        int noted = annotations is null ? 0 : annotations.Length / rows.Shape[0];
        if (annotations is not null && (noted < 2 || annotations.Length != (long)noted * rows.Shape[0]))
            throw new InvalidDataException("The saved annotations do not match the number of rows.");
        var flat = rows.ToVector();
        T[] values = flat.ToArray();
        double[] numbers = rows.Cast<double>().ToVector().ToArray();
        for (int i = 0; i < rows.Shape[0]; i++)
        {
            int at = i * (int)width, rest = at + 2 * states + actions;
            int marks = Enumerable.Range(0, legal).Count(a => numbers[rest + scalars + legal + a] != 0.0);
            int span = legacy ? (int)numbers[rest + 3] : steps![i];
            if (span <= 0) throw new InvalidDataException("A saved transition has no steps.");
            entries.Add(new Experience<T, Vector<T>, Vector<T>>(
                flat.GetSubVector(at, states), flat.GetSubVector(at + states, actions), values[rest],
                flat.GetSubVector(at + states + actions, states), numbers[rest + 1] != 0.0)
            {
                Truncated = numbers[rest + 2] != 0.0,
                Steps = span,
                Annotation = annotations is not null && annotations[i * noted] != 0.0
                    ? annotations.Skip(i * noted + 1).Take(noted - 1).ToArray()
                    : null,
                Priority = legacy ? numbers[rest + 4] : priorities![i + 2],
                NextLegalActions = marks == 0
                    ? null
                    : Enumerable.Range(0, marks).Select(a => numbers[rest + scalars + a] != 0.0).ToArray(),
            });
        }

        return entries;
    }
}

/// <summary>What a replay buffer exposes so that an agent can save its contents and continue from them.</summary>
internal interface IReplayBufferState<T, TState, TAction>
{
    /// <summary>The slot the next experience overwrites once the buffer is full.</summary>
    int Cursor { get; }

    /// <summary>The stored experiences in slot order.</summary>
    IReadOnlyList<Experience<T, TState, TAction>> Entries { get; }

    /// <summary>The random source the buffer samples with.</summary>
    Random Random { get; }

    /// <summary>Replaces the contents with <paramref name="entries"/>, given in slot order.</summary>
    void Restore(IEnumerable<Experience<T, TState, TAction>> entries, int cursor);
}
