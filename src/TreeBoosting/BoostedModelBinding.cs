using System.IO;
using AiDotNet.Models;
using AiDotNet.Models.Parameters;

namespace AiDotNet.TreeBoosting;

/// <summary>Connects a fitted <see cref="BoostedTreeModel"/> to a model's saved state and parameter vector.</summary>
internal static class BoostedModelBinding
{
    private const int LayoutVersion = 1;

    /// <summary>
    /// Declares the fitted trees, the list-valued options (the generated state carries single values only) and the
    /// layout version, without which an older file would load as an untrained model.
    /// </summary>
    public static void Declare<T>(ModelStateRegistry<T> state, Type modelType,
        Func<BoostedTreeModel?> get, Action<BoostedTreeModel?> set,
        Func<int[]?> getCategorical, Action<int[]?> setCategorical,
        Func<int[]?> getMonotonic, Action<int[]?> setMonotonic,
        Func<int[][]?> getInteractions, Action<int[][]?> setInteractions)
    {
        state.DeclareLayoutVersion("boosted-trees-layout", LayoutVersion, saved =>
        {
            if (saved < LayoutVersion) throw new InvalidDataException(EarlierVersion(modelType));
        });
        state.DeclareByteVector("boosted-trees",
            () => get() is { } model ? new Vector<byte>(model.ToBytes()) : null,
            data => set(data is null ? null : BoostedTreeModel.FromBytes(data.ToArray())));
        state.Declare("categorical-features", getCategorical, setCategorical);
        state.Declare("monotonic-constraints", getMonotonic, setMonotonic);
        state.Declare("interaction-constraints",
            new Func<int[]?>(() => Flatten(getInteractions())), new Action<int[]?>(data => setInteractions(ReadInteractionGroups(data))));
    }

    /// <summary>
    /// The model's parameters: the starting scores, then every leaf value in tree order. Empty before training.
    /// </summary>
    public static IParameterSource<T> Parameters<T>(Type modelType, Func<BoostedTreeModel?> get, Action<BoostedTreeModel> set)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        double[] Values() => get()?.GetValues() ?? Array.Empty<double>();

        return new VariableLengthParameterSource<T>(
            () => Values().Length,
            () => new Vector<T>(Values().Select(ops.FromDouble)),
            parameters =>
            {
                BoostedTreeModel? model = get();
                if (model is null)
                {
                    if (parameters.Length == 0) return;
                    throw new InvalidOperationException(
                        $"This {Name(modelType)} has no trees to put {parameters.Length} values into. Train it first. " +
                        $"If this came from loading a file: {EarlierVersion(modelType)}");
                }

                double[] values = model.GetValues();
                if (parameters.Length != values.Length)
                {
                    throw new ArgumentException(
                        $"Expected {values.Length} values (starting scores and leaf values), got {parameters.Length}.",
                        nameof(parameters));
                }

                // The trees hold doubles. A value that only lost precision in T keeps its double, so writing back what
                // was read changes nothing.
                double[] given = parameters.Select(ops.ToDouble).ToArray();
                double[] stored = values.Select(ops.FromDouble).Select(ops.ToDouble).ToArray();
                bool changed = false;
                for (int i = 0; i < values.Length; i++)
                {
                    if (given[i].Equals(stored[i])) continue;
                    values[i] = given[i];
                    changed = true;
                }

                if (changed) set(model.WithValues(values));
            });
    }

    private static string Name(Type modelType) => modelType.Name.Split('`')[0];

    private static string EarlierVersion(Type modelType)
        => $"This {Name(modelType)} cannot be loaded: it was saved by an earlier AiDotNet version, whose saved format " +
            "lacks settings and split details this version needs. Train the model again and save it, or load it with the " +
            "AiDotNet version that saved it.";

    // Each group as its length followed by its features.
    private static int[]? Flatten(int[][]? groups)
        => groups?.SelectMany(group => new[] { group.Length }.Concat(group)).ToArray();

    internal static int[][]? ReadInteractionGroups(int[]? data)
    {
        if (data is null) return null;
        var groups = new List<int[]>();
        int offset = 0;
        while (offset < data.Length)
        {
            int length = data[offset++];
            if (length < 0 || length > data.Length - offset)
            {
                throw new InvalidDataException("Invalid interaction group length in the saved histogram boosting model.");
            }

            var group = new int[length];
            Array.Copy(data, offset, group, 0, length);
            groups.Add(group);
            offset += length;
        }

        return groups.ToArray();
    }
}
