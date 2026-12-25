using System.IO;
using AiDotNet.Models;
using AiDotNet.Models.Parameters;

namespace AiDotNet.TreeBoosting;

/// <summary>Connects a fitted <see cref="BoostedTreeModel"/> to a model's saved state and parameter vector.</summary>
internal static class BoostedModelBinding
{
    private const int LayoutVersion = 1;

    /// <summary>What a file of 0.236.1 or earlier holds, kept between reading its entries and building the model.</summary>
    internal sealed class EarlierForest
    {
        /// <summary>Boosting rounds in order; with more than two classes one tree per class and round.</summary>
        public List<EarlierNode>? Trees { get; set; }

        /// <summary>The bin edges of every feature.</summary>
        public double[][]? Edges { get; set; }

        /// <summary>The starting score of every output.</summary>
        public double[]? Start { get; set; }

        /// <summary>The regressor's importances, one per feature. The classifier saved none: it counted its splits.</summary>
        public double[]? Importances { get; set; }

        public void Clear()
        {
            Trees = null;
            Edges = null;
            Start = null;
            Importances = null;
        }
    }

    /// <summary>A node of those files. The classifier called its children LeftChild and RightChild, the regressor Left and Right.</summary>
    internal sealed class EarlierNode
    {
        public int FeatureIndex { get; set; }

        public int BinThreshold { get; set; }

        public double LeafValue { get; set; }

        public EarlierNode? Left { get; set; }

        public EarlierNode? Right { get; set; }

        public EarlierNode? LeftChild { get => Left; set => Left = value ?? Left; }

        public EarlierNode? RightChild { get => Right; set => Right = value ?? Right; }
    }

    /// <summary>
    /// Declares the entries of those files for reading. The binned training rows some of them hold stay unread.
    /// </summary>
    /// <param name="state">The model's registry; <see cref="Declare"/> follows, which builds the model from them.</param>
    /// <param name="modelName">The class name in front of the entries.</param>
    /// <param name="earlier">Receives the values.</param>
    /// <param name="classifier">The classifier saved its edges and starting scores in another form than the regressor.</param>
    public static void DeclareEarlier<T>(ModelStateRegistry<T> state, string modelName, EarlierForest earlier, bool classifier)
    {
        void ReadOnly(string name, Action reset)
        {
            state.ReadOnlyFromLegacyPayloads(name);
            state.ResetWhenAbsent(name, reset);
        }

        string trees = modelName + "._trees";
        state.DeclareObject<List<EarlierNode>>(trees, () => null, value =>
        {
            earlier.Trees = value;
            // The regressor's starting score follows with the parameters.
            if (!classifier) earlier.Start = null;
        });
        ReadOnly(trees, () => earlier.Trees = null);
        if (classifier)
        {
            string boundaries = modelName + "._binBoundaries", start = modelName + "._initialPrediction";
            state.DeclareObject<double[][]>(boundaries, () => null, value => earlier.Edges = value);
            ReadOnly(boundaries, () => earlier.Edges = null);
            state.Declare(start, new Func<double[]?>(() => null), new Action<double[]?>(value => earlier.Start = value));
            ReadOnly(start, () => earlier.Start = null);
            return;
        }

        var ops = MathHelper.GetNumericOperations<T>();
        string thresholds = modelName + "._binThresholds";
        state.Declare(thresholds, new Func<Vector<T>[]?>(() => null), new Action<Vector<T>[]?>(
            value => earlier.Edges = value?.Select(edges => edges.Select(ops.ToDouble).ToArray()).ToArray()));
        ReadOnly(thresholds, () => earlier.Edges = null);
        string importances = modelName + "._featureImportances";
        state.Declare(importances, new Func<Vector<T>?>(() => null), new Action<Vector<T>?>(
            value => earlier.Importances = value?.Select(ops.ToDouble).ToArray()));
        ReadOnly(importances, () => earlier.Importances = null);
    }

    // The same scores as that version: a row goes left when its value is at most the edge its split names. Past the last
    // edge every row does. Missing values went left in the classifier and right in the regressor.
    private static BoostedTreeModel? FromEarlier(EarlierForest earlier, double learningRate, bool classifier)
    {
        if (earlier.Trees is not { } trees || earlier.Edges is not { } edges || earlier.Start is not { Length: > 0 } start) return null;
        if (trees.Count % start.Length != 0)
        {
            throw Broken($"holds {trees.Count} trees for {start.Length} outputs");
        }

        static InvalidDataException Broken(string what) => new($"The saved histogram boosting model {what}.");

        BoostedTree Convert(EarlierNode? root)
        {
            var nodes = new List<BoostedTree.Node>();
            int Add(EarlierNode? node)
            {
                if (node is null) throw Broken("holds an empty tree");
                int index = nodes.Count;
                var made = new BoostedTree.Node { Feature = -1, Value = learningRate * node.LeafValue, CategorySet = -1 };
                nodes.Add(made);
                if (node.Left is null && node.Right is null) return index;
                if (node.Left is not { } left || node.Right is not { } right) throw Broken("holds a split with one side");
                if (node.FeatureIndex < 0 || node.FeatureIndex >= edges.Length || edges[node.FeatureIndex] is not { } of
                    || (!classifier && of.Length == 0)) // a missing vector is read as an empty one; the regressor never split a feature without edges
                    throw Broken($"splits on feature {node.FeatureIndex}, for which it holds no bins");
                if (node.BinThreshold < 0) throw Broken($"holds the bin threshold {node.BinThreshold}");
                bool all = node.BinThreshold >= of.Length;
                made.Feature = node.FeatureIndex;
                made.Value = all ? double.PositiveInfinity : of[node.BinThreshold];
                made.MissingGoesLeft = classifier || all;
                made.Gain = 1;
                made.Left = Add(left);
                made.Right = Add(right);
                nodes[index] = made;
                return index;
            }

            Add(root);
            return new BoostedTree(nodes.ToArray(), Array.Empty<ulong[]>());
        }

        var rounds = new List<BoostedTree[]>(trees.Count / start.Length);
        for (int t = 0; t < trees.Count; t += start.Length)
        {
            rounds.Add(trees.GetRange(t, start.Length).Select(Convert).ToArray());
        }

        if (!classifier) SpreadImportances(rounds, earlier.Importances, edges.Length);
        return new BoostedTreeModel(edges.Length, start, rounds, new double[]?[edges.Length], ColumnSpreads.Empty(edges.Length));
    }

    // Those files hold no gains. The classifier's importances were each feature's share of the splits, so a gain of 1 for
    // every split gives them back. The regressor saved its shares: each is spread over the splits on its feature.
    private static void SpreadImportances(List<BoostedTree[]> rounds, double[]? importances, int features)
    {
        if (importances is null || importances.Length != features)
            throw new InvalidDataException($"The saved histogram boosting model does not hold one importance for each of its {features} features.");

        var trees = rounds.SelectMany(round => round).ToList();
        var splits = new int[features];
        foreach (var node in trees.SelectMany(tree => tree.Nodes).Where(node => node.Feature >= 0)) splits[node.Feature]++;
        foreach (var tree in trees)
        {
            for (int i = 0; i < tree.Nodes.Length; i++)
            {
                int feature = tree.Nodes[i].Feature;
                if (feature >= 0) tree.Nodes[i].Gain = importances[feature] / splits[feature];
            }
        }
    }

    /// <summary>
    /// Declares the fitted trees, the list-valued options (the generated state carries single values only) and the
    /// layout version, without which an older file would load as an untrained model.
    /// </summary>
    public static void Declare<T>(ModelStateRegistry<T> state, Type modelType,
        Func<BoostedTreeModel?> get, Action<BoostedTreeModel?> set,
        Func<int[]?> getCategorical, Action<int[]?> setCategorical,
        Func<int[]?> getMonotonic, Action<int[]?> setMonotonic,
        Func<int[][]?> getInteractions, Action<int[][]?> setInteractions,
        EarlierForest earlier, Func<double> learningRate, Action restoredEarlier, bool classifier)
    {
        state.DeclareLayoutVersion("boosted-trees-layout", LayoutVersion, saved =>
        {
            if (saved < LayoutVersion)
            {
                set(FromEarlier(earlier, learningRate(), classifier) ?? throw new InvalidDataException(EarlierVersion(modelType)));
                restoredEarlier();
            }

            earlier.Clear();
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
    public static IParameterSource<T> Parameters<T>(Type modelType, Func<BoostedTreeModel?> get, Action<BoostedTreeModel> set,
        EarlierForest earlier)
    {
        var ops = MathHelper.GetNumericOperations<T>();
        double[] Values() => get()?.GetValues() ?? Array.Empty<double>();

        return new VariableLengthParameterSource<T>(
            () => Values().Length,
            () => new Vector<T>(Values().Select(ops.FromDouble)),
            parameters =>
            {
                // The regressor of 0.236.1 and earlier kept its starting score, and only that, among the parameters.
                if (earlier.Trees is not null && earlier.Start is null && parameters.Length == 1)
                {
                    earlier.Start = new[] { ops.ToDouble(parameters[0]) };
                    return;
                }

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
