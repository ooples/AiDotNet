using AiDotNet.Models;

namespace AiDotNet.ReinforcementLearning.ReplayBuffers;

/// <summary>
/// Saves the contents, cursor and random state of an agent's replay buffer with the agent, so that a clone or a
/// reloaded agent continues training on the same experience.
/// </summary>
internal static class ReplayBufferPersistence
{
    // Per row: state, action, next state, then reward, done, truncated, steps, priority, the legal-action marks and the annotation.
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
        // A file without the stored experience must not leave the reader's own in place.
        state.ResetWhenAbsent($"{name}.rows", () => Owned()?.Restore([], 0));
        state.DeclareRandom($"{name}.random", () => Owned()?.Random);
    }

    /// <summary>Saves the transitions of <paramref name="entries"/>, which are not in a replay buffer yet.</summary>
    internal static void Declare<T>(ModelStateRegistry<T> state, string name, List<Experience<T, Vector<T>, Vector<T>>> entries)
    {
        int[] layout = [];
        state.Declare($"{name}.layout", () => Layout(entries, 0), value => layout = value ?? []);
        state.Declare(
            $"{name}.rows",
            () => entries.Count > 0 ? Pack(entries, Layout(entries, 0)) : null,
            value =>
            {
                entries.Clear();
                entries.AddRange(Unpack(value, layout));
            });
    }

    private static int[] Layout<T>(IReplayBufferState<T, Vector<T>, Vector<T>> owned) => Layout(owned.Entries, owned.Cursor);

    private static int[] Layout<T>(IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, int cursor)
        => entries.Count == 0
            ? [cursor, 0, 0, 0, 0]
            :
            [
                cursor, entries[0].State.Length, entries[0].Action.Length,
                entries.Max(entry => entry.NextLegalActions?.Length ?? 0),
                entries.Max(entry => entry.Annotation?.Length ?? 0),
            ];

    private static Tensor<T> Pack<T>(IReadOnlyList<Experience<T, Vector<T>, Vector<T>>> entries, int[] layout)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        int states = layout[1], actions = layout[2], legal = layout[3];
        int notes = layout[4], notesAt = Scalars + 2 * legal;
        int width = Width(layout);
        var annotations = new Tensor<double>(
            [entries.Count, notes + 1], new Vector<double>(entries.SelectMany(entry => Annotated(entry.Annotation, notes)).ToArray())).Cast<T>().AsSpan();
        var rows = new Tensor<T>([entries.Count, width]);
        var target = rows.AsWritableSpan();
        var counts = new Tensor<double>(
            [entries.Count, 2], new Vector<double>(entries.SelectMany(entry => new[] { entry.Steps, entry.Priority }).ToArray())).Cast<T>().AsSpan();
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
            counts.Slice(2 * i, 2).CopyTo(rest.Slice(3));
            if (notes > 0) annotations.Slice(i * (notes + 1), notes + 1).CopyTo(rest.Slice(notesAt));
            if (entry.NextLegalActions is not { } mask) continue;
            for (int a = 0; a < mask.Length; a++)
            {
                rest[Scalars + a] = mask[a] ? one : zero;
                rest[Scalars + legal + a] = one;
            }
        }

        return rows;
    }

    private static List<Experience<T, Vector<T>, Vector<T>>> Unpack<T>(Tensor<T>? rows, int[] layout)
    {
        var entries = new List<Experience<T, Vector<T>, Vector<T>>>();
        if (layout.Length == 4) layout = [.. layout, 0]; // Saved before annotations existed.
        if (rows is null || layout.Length != 5 || layout[1] == 0) return entries;
        int states = layout[1], actions = layout[2], legal = layout[3];
        int notes = layout[4], notesAt = Scalars + 2 * legal;
        int width = Width(layout);
        if (rows.Rank != 2 || rows.Shape[1] != width)
            throw new InvalidDataException($"The saved replay buffer has rows of {rows.Length} values in total; {width} per row were expected.");
        var flat = rows.ToVector();
        T[] values = flat.ToArray();
        double[] numbers = rows.Cast<double>().ToVector().ToArray();
        for (int i = 0; i < rows.Shape[0]; i++)
        {
            int at = i * width, rest = at + 2 * states + actions;
            int marks = Enumerable.Range(0, legal).Count(a => numbers[rest + Scalars + legal + a] != 0.0);
            entries.Add(new Experience<T, Vector<T>, Vector<T>>(
                flat.GetSubVector(at, states), flat.GetSubVector(at + states, actions), values[rest],
                flat.GetSubVector(at + states + actions, states), numbers[rest + 1] != 0.0)
            {
                Truncated = numbers[rest + 2] != 0.0,
                Steps = (int)numbers[rest + 3],
                Priority = numbers[rest + 4],
                Annotation = notes > 0 && numbers[rest + notesAt] != 0.0
                    ? numbers.Skip(rest + notesAt + 1).Take(notes).ToArray()
                    : null,
                NextLegalActions = marks == 0
                    ? null
                    : Enumerable.Range(0, marks).Select(a => numbers[rest + Scalars + a] != 0.0).ToArray(),
            });
        }

        return entries;
    }

    // The columns of a row: the transition, its scalars, the legal-action marks and, when any row has one, a mark that
    // the annotation is present followed by its numbers.
    private static int Width(int[] layout)
        => 2 * layout[1] + layout[2] + Scalars + 2 * layout[3] + (layout[4] > 0 ? layout[4] + 1 : 0);

    private static IEnumerable<double> Annotated(double[]? annotation, int length)
        => annotation is null ? new double[length + 1] : new[] { 1.0 }.Concat(annotation);
}
