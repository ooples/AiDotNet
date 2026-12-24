using System.IO;

namespace AiDotNet.TreeBoosting;

/// <summary>One fitted tree as an array of nodes, the root first. It reads raw feature values, not bins.</summary>
internal sealed class BoostedTree
{
    public BoostedTree(Node[] nodes, ulong[][] categorySets)
    {
        Nodes = nodes;
        CategorySets = categorySets;
    }

    public Node[] Nodes { get; }

    /// <summary>For each categorical split, the category numbers that go left, one bit each.</summary>
    public ulong[][] CategorySets { get; }

    public struct Node
    {
        /// <summary>The split feature, or -1 for a leaf.</summary>
        public int Feature;

        /// <summary>The largest value that goes left, or the leaf's value.</summary>
        public double Value;

        public int Left;

        public int Right;

        /// <summary>Index into <see cref="CategorySets"/>, or -1 for a numeric split.</summary>
        public int CategorySet;

        /// <summary>Where missing values and categories not seen in training go.</summary>
        public bool MissingGoesLeft;

        /// <summary>Loss reduction of the split.</summary>
        public double Gain;

        /// <summary>Training rows in the node.</summary>
        public int Rows;
    }

    public double Predict(double[][] columns, double[]?[] categories, int row)
    {
        Node[] nodes = Nodes;
        int index = 0;
        while (true)
        {
            ref Node node = ref nodes[index];
            if (node.Feature < 0) return node.Value;

            double value = columns[node.Feature][row];
            bool left;
            if (node.CategorySet >= 0)
            {
                left = CategoryGoesLeft(node, categories[node.Feature], value);
            }
            else
            {
                left = value <= node.Value || (double.IsNaN(value) && node.MissingGoesLeft);
            }

            index = left ? node.Left : node.Right;
        }
    }

    /// <summary>
    /// The leaf values weighted by the sigmoid gates on their paths. A categorical split stays hard, because categories
    /// have no distance to a threshold.
    /// </summary>
    public double PredictSoft(double[][] columns, double[]?[] categories, int row, GateTemperatures gates, int index = 0)
    {
        Node node = Nodes[index];
        if (node.Feature < 0) return node.Value;

        double value = columns[node.Feature][row];
        double left = node.CategorySet >= 0
            ? CategoryGoesLeft(node, categories[node.Feature], value) ? 1.0 : 0.0
            : SoftSplit.LeftWeight(node.Value, value, gates.Of(node.Feature), node.MissingGoesLeft, inclusive: true);
        double score = 0;
        if (left > 0) score += left * PredictSoft(columns, categories, row, gates, node.Left);
        if (left < 1) score += (1 - left) * PredictSoft(columns, categories, row, gates, node.Right);
        return score;
    }

    private bool CategoryGoesLeft(in Node node, double[]? known, double value)
    {
        int code = known is null || double.IsNaN(value) ? -1 : Array.BinarySearch(known, value);
        return code < 0 ? node.MissingGoesLeft : (CategorySets[node.CategorySet][code >> 6] >> (code & 63) & 1) != 0;
    }
}

/// <summary>A fitted boosted model: starting scores and, per iteration, one tree per output.</summary>
internal sealed class BoostedTreeModel
{
    private const int RowsPerBlock = 512;

    /// <param name="featureCount">Features in the training data.</param>
    /// <param name="initialScores">Starting score of each output.</param>
    /// <param name="trees"><c>trees[iteration][output]</c>.</param>
    /// <param name="categories">The known categories of each categorical feature; null for a numeric one.</param>
    /// <param name="spreads">The spread of each training column, for soft prediction.</param>
    public BoostedTreeModel(int featureCount, double[] initialScores, List<BoostedTree[]> trees, double[]?[] categories,
        ColumnSpreads spreads)
    {
        Spreads = spreads;
        FeatureCount = featureCount;
        InitialScores = initialScores;
        Trees = trees;
        Categories = categories;
    }

    public int FeatureCount { get; }

    public double[] InitialScores { get; }

    public List<BoostedTree[]> Trees { get; }

    public double[]?[] Categories { get; }

    public ColumnSpreads Spreads { get; }

    /// <summary>The raw scores, <c>[output][row]</c>.</summary>
    /// <param name="columns">The features, <c>columns[feature][row]</c>.</param>
    /// <param name="rows">The number of rows.</param>
    /// <param name="parallel">The thread limit.</param>
    /// <param name="gates">Blends the two sides of every numeric split when given; otherwise the splits are hard.</param>
    public double[][] RawScores(double[][] columns, int rows, ParallelOptions parallel, GateTemperatures? gates = null)
    {
        if (columns.Length != FeatureCount)
        {
            throw new ArgumentException($"The model was trained on {FeatureCount} features; the input has {columns.Length}.");
        }

        var raw = new double[InitialScores.Length][];
        for (int k = 0; k < raw.Length; k++) raw[k] = new double[rows];

        void Fill(int block)
        {
            int from = block * RowsPerBlock;
            int to = Math.Min(rows, from + RowsPerBlock);
            for (int k = 0; k < raw.Length; k++)
            {
                double[] scores = raw[k];
                for (int i = from; i < to; i++) scores[i] = InitialScores[k];
                foreach (BoostedTree[] iteration in Trees)
                {
                    BoostedTree tree = iteration[k];
                    if (gates is { } soft)
                    {
                        for (int i = from; i < to; i++) scores[i] += tree.PredictSoft(columns, Categories, i, soft);
                        continue;
                    }

                    for (int i = from; i < to; i++) scores[i] += tree.Predict(columns, Categories, i);
                }
            }
        }

        int blocks = (rows + RowsPerBlock - 1) / RowsPerBlock;
        WorkSharing.For(blocks, parallel, Fill);
        return raw;
    }

    /// <summary>Each feature's share of the total loss reduction; all zero when no tree split.</summary>
    public double[] Importances()
    {
        var gains = new double[FeatureCount];
        double total = 0;
        foreach (BoostedTree[] iteration in Trees)
        {
            foreach (BoostedTree tree in iteration)
            {
                foreach (BoostedTree.Node node in tree.Nodes)
                {
                    if (node.Feature < 0) continue;
                    gains[node.Feature] += node.Gain;
                    total += node.Gain;
                }
            }
        }

        if (total > 0)
        {
            for (int f = 0; f < gains.Length; f++) gains[f] /= total;
        }

        return gains;
    }

    /// <summary>The features any tree splits on, ascending.</summary>
    public int[] UsedFeatures()
        => Trees.SelectMany(iteration => iteration).SelectMany(tree => tree.Nodes)
            .Where(node => node.Feature >= 0).Select(node => node.Feature).Distinct().OrderBy(f => f).ToArray();

    /// <summary>The adjustable numbers: starting scores, then every leaf value in tree order.</summary>
    public double[] GetValues()
    {
        var values = new List<double>(InitialScores);
        foreach (BoostedTree[] iteration in Trees)
        {
            foreach (BoostedTree tree in iteration)
            {
                foreach (BoostedTree.Node node in tree.Nodes)
                {
                    if (node.Feature < 0) values.Add(node.Value);
                }
            }
        }

        return values.ToArray();
    }

    /// <summary>The same trees with the numbers of <see cref="GetValues"/> replaced; this model does not change.</summary>
    public BoostedTreeModel WithValues(double[] values)
    {
        int expected = GetValues().Length;
        if (values.Length != expected)
        {
            throw new ArgumentException($"Expected {expected} values (starting scores and leaf values), got {values.Length}.");
        }

        int next = 0;
        var scores = new double[InitialScores.Length];
        for (int k = 0; k < scores.Length; k++) scores[k] = values[next++];

        var trees = new List<BoostedTree[]>(Trees.Count);
        foreach (BoostedTree[] iteration in Trees)
        {
            var copies = new BoostedTree[iteration.Length];
            for (int k = 0; k < copies.Length; k++)
            {
                var nodes = (BoostedTree.Node[])iteration[k].Nodes.Clone();
                for (int i = 0; i < nodes.Length; i++)
                {
                    if (nodes[i].Feature < 0) nodes[i].Value = values[next++];
                }

                copies[k] = new BoostedTree(nodes, iteration[k].CategorySets);
            }

            trees.Add(copies);
        }

        return new BoostedTreeModel(FeatureCount, scores, trees, Categories, Spreads);
    }

    public byte[] ToBytes()
    {
        using var stream = new MemoryStream();
        using (var writer = new BinaryWriter(stream))
        {
            writer.Write(FeatureCount);
            WriteDoubles(writer, InitialScores);
            foreach (double[]? categories in Categories)
            {
                writer.Write(categories is not null);
                if (categories is not null) WriteDoubles(writer, categories);
            }

            Spreads.Write(writer);
            writer.Write(Trees.Count);
            foreach (BoostedTree[] iteration in Trees)
            {
                foreach (BoostedTree tree in iteration) WriteTree(writer, tree);
            }
        }

        return stream.ToArray();
    }

    public static BoostedTreeModel FromBytes(byte[] data)
    {
        using var reader = new BinaryReader(new MemoryStream(data));
        try
        {
            return ReadModel(reader);
        }
        catch (EndOfStreamException ex)
        {
            throw new InvalidDataException("Truncated boosted tree model.", ex);
        }
    }

    private const int BytesPerNode = 5 * sizeof(int) + 2 * sizeof(double) + sizeof(bool);

    private static BoostedTreeModel ReadModel(BinaryReader reader)
    {
        int featureCount = reader.ReadInt32();
        // Each feature has a category flag and two spread values, even for numeric columns.
        if (featureCount <= 0 || featureCount > (reader.BaseStream.Length - reader.BaseStream.Position)
            / (sizeof(bool) + 2 * sizeof(double)))
            throw new InvalidDataException("Invalid boosted tree feature count.");
        double[] scores = ReadDoubles(reader);
        if (scores.Length == 0) throw new InvalidDataException("Missing initial boosted tree scores.");
        var categories = new double[]?[featureCount];
        for (int f = 0; f < featureCount; f++) categories[f] = reader.ReadBoolean() ? ReadDoubles(reader) : null;

        ColumnSpreads spreads = ColumnSpreads.Read(reader, featureCount);
        int iterations = reader.ReadInt32();
        // Each score needs a tree with at least one node and two counts.
        long minimumBytes = (long)scores.Length * (BytesPerNode + 2 * sizeof(int));
        if (iterations < 0 || iterations > (reader.BaseStream.Length - reader.BaseStream.Position) / minimumBytes)
            throw new InvalidDataException("Invalid boosted tree iteration count.");
        var trees = new List<BoostedTree[]>(iterations);
        for (int i = 0; i < iterations; i++)
        {
            var iteration = new BoostedTree[scores.Length];
            for (int k = 0; k < iteration.Length; k++) iteration[k] = ReadTree(reader, categories);
            trees.Add(iteration);
        }

        return new BoostedTreeModel(featureCount, scores, trees, categories, spreads);
    }

    private static void WriteTree(BinaryWriter writer, BoostedTree tree)
    {
        writer.Write(tree.Nodes.Length);
        foreach (BoostedTree.Node node in tree.Nodes)
        {
            writer.Write(node.Feature);
            writer.Write(node.Value);
            writer.Write(node.Left);
            writer.Write(node.Right);
            writer.Write(node.CategorySet);
            writer.Write(node.MissingGoesLeft);
            writer.Write(node.Gain);
            writer.Write(node.Rows);
        }

        writer.Write(tree.CategorySets.Length);
        foreach (ulong[] set in tree.CategorySets)
        {
            writer.Write(set.Length);
            foreach (ulong bits in set) writer.Write(bits);
        }
    }

    private static BoostedTree ReadTree(BinaryReader reader, double[]?[] categories)
    {
        int count = reader.ReadInt32();
        if (count <= 0 || count > (reader.BaseStream.Length - reader.BaseStream.Position) / BytesPerNode)
            throw new InvalidDataException("Invalid boosted tree node count.");
        var nodes = new BoostedTree.Node[count];
        var reached = new bool[count];
        reached[0] = true;
        for (int i = 0; i < nodes.Length; i++)
        {
            nodes[i] = new BoostedTree.Node
            {
                Feature = reader.ReadInt32(),
                Value = reader.ReadDouble(),
                Left = reader.ReadInt32(),
                Right = reader.ReadInt32(),
                CategorySet = reader.ReadInt32(),
                MissingGoesLeft = reader.ReadBoolean(),
                Gain = reader.ReadDouble(),
                Rows = reader.ReadInt32(),
            };
            var node = nodes[i];
            if (!reached[i]) throw new InvalidDataException($"Unreachable boosted tree node {i}.");
            if (node.Feature == -1) continue;
            // The grower writes parents before children. Forward edges rule out every cycle.
            if (node.Feature < 0 || node.Feature >= categories.Length || node.Left <= i || node.Left >= count
                || node.Right <= i || node.Right >= count || node.Left == node.Right
                || reached[node.Left] || reached[node.Right])
                throw new InvalidDataException($"Invalid feature or child reference at boosted tree node {i}.");
            reached[node.Left] = reached[node.Right] = true;
        }

        int setCount = reader.ReadInt32();
        if (setCount < 0 || setCount > count)
            throw new InvalidDataException("Invalid boosted tree category set count.");
        var sets = new ulong[setCount][];
        for (int s = 0; s < sets.Length; s++)
        {
            int words = reader.ReadInt32();
            if (words < 0 || words > (reader.BaseStream.Length - reader.BaseStream.Position) / sizeof(ulong))
                throw new InvalidDataException("Invalid boosted tree category mask length.");
            sets[s] = new ulong[words];
            for (int i = 0; i < sets[s].Length; i++) sets[s][i] = reader.ReadUInt64();
        }

        foreach (var node in nodes)
        {
            if (node.Feature < 0) continue;
            if (categories[node.Feature] is not { } known)
            {
                if (node.CategorySet != -1) throw new InvalidDataException("A numeric split has a category set.");
                continue;
            }

            // The grower may reserve one extra bit for the missing bin.
            if (node.CategorySet < 0 || node.CategorySet >= sets.Length
                || sets[node.CategorySet].Length < (known.Length + 63L) / 64
                || sets[node.CategorySet].Length > (known.Length + 64L) / 64)
                throw new InvalidDataException("Invalid category set for a boosted tree split.");
        }

        return new BoostedTree(nodes, sets);
    }

    private static void WriteDoubles(BinaryWriter writer, double[] values)
    {
        writer.Write(values.Length);
        foreach (double value in values) writer.Write(value);
    }

    private static double[] ReadDoubles(BinaryReader reader)
    {
        int count = reader.ReadInt32();
        if (count < 0 || count > (reader.BaseStream.Length - reader.BaseStream.Position) / sizeof(double))
            throw new InvalidDataException("Invalid boosted tree value count.");
        var values = new double[count];
        for (int i = 0; i < values.Length; i++) values[i] = reader.ReadDouble();
        return values;
    }
}
