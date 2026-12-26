namespace AiDotNet.Regression;

/// <summary>
/// Walks over fitted trees that keep their own stack. A tree without a depth limit can be a chain of thousands of splits,
/// which overflows the thread's stack when every level is a method call; scikit-learn's DepthFirstTreeBuilder and its tree
/// walks keep an explicit stack for the same reason.
/// </summary>
internal static class TreeNodes
{
    /// <summary>Every node, a parent before its children and the left side before the right one.</summary>
    public static IEnumerable<DecisionTreeNode<T>> ParentsFirst<T>(DecisionTreeNode<T>? root)
    {
        var pending = new Stack<DecisionTreeNode<T>>();
        if (root is not null) pending.Push(root);
        while (pending.Count > 0)
        {
            var node = pending.Pop();
            yield return node;
            if (node.Right is not null) pending.Push(node.Right);
            if (node.Left is not null) pending.Push(node.Left);
        }
    }

    public static int Count<T>(DecisionTreeNode<T>? root) => ParentsFirst(root).Count();

    /// <summary>The features the tree splits on.</summary>
    public static IEnumerable<int> SplitFeatures<T>(DecisionTreeNode<T>? root) =>
        ParentsFirst(root).Where(node => !node.IsLeaf).Select(node => node.FeatureIndex);

    /// <summary>How many splits use each feature, in the order the features first appear.</summary>
    public static Dictionary<int, T> SplitCounts<T>(DecisionTreeNode<T>? root)
    {
        var counts = new Dictionary<int, double>();
        foreach (int feature in SplitFeatures(root))
        {
            counts[feature] = counts.TryGetValue(feature, out double count) ? count + 1.0 : 1.0;
        }

        int[] features = counts.Keys.ToArray();
        T[] values = ConversionsHelper.FromDoubles<T>(counts.Values.ToArray());
        var result = new Dictionary<int, T>();
        for (int i = 0; i < features.Length; i++) result[features[i]] = values[i];
        return result;
    }

    /// <summary>Whether two trees ask the same questions in the same places.</summary>
    public static bool SameSplits<T>(DecisionTreeNode<T>? first, DecisionTreeNode<T>? second)
    {
        var pending = new Stack<(DecisionTreeNode<T>? First, DecisionTreeNode<T>? Second)>();
        pending.Push((first, second));
        while (pending.Count > 0)
        {
            var (a, b) = pending.Pop();
            if (a is null || b is null)
            {
                if (a is not null || b is not null) return false;
                continue;
            }

            if (a.IsLeaf || b.IsLeaf)
            {
                if (!a.IsLeaf || !b.IsLeaf) return false;
                continue;
            }

            if (a.FeatureIndex != b.FeatureIndex || a.MissingGoesLeft != b.MissingGoesLeft
                || !EqualityComparer<T>.Default.Equals(a.SplitValue, b.SplitValue))
            {
                return false;
            }

            pending.Push((a.Right, b.Right));
            pending.Push((a.Left, b.Left));
        }

        return true;
    }

    /// <summary>A copy of the tree: its splits, predictions, missing-value sides and leaf models.</summary>
    public static DecisionTreeNode<T> Clone<T>(DecisionTreeNode<T> root)
    {
        static DecisionTreeNode<T> CopyOf(DecisionTreeNode<T> node) => new()
        {
            FeatureIndex = node.FeatureIndex,
            SplitValue = node.SplitValue,
            Prediction = node.Prediction,
            IsLeaf = node.IsLeaf,
            MissingGoesLeft = node.MissingGoesLeft,
            LinearModel = node.LinearModel // M5 tree stores linear regression at leaves
        };

        var clone = CopyOf(root);
        var pending = new Stack<(DecisionTreeNode<T> Source, DecisionTreeNode<T> Copy)>();
        pending.Push((root, clone));
        while (pending.Count > 0)
        {
            var (source, copy) = pending.Pop();
            if (source.Left is not null) pending.Push((source.Left, copy.Left = CopyOf(source.Left)));
            if (source.Right is not null) pending.Push((source.Right, copy.Right = CopyOf(source.Right)));
        }

        return clone;
    }

    /// <summary>
    /// A soft tree's answer: at every split the two sides' answers blended by <paramref name="leftShare"/>. A side without
    /// a share is not visited, and every blend goes through <paramref name="round"/>.
    /// </summary>
    public static double Blend<T>(DecisionTreeNode<T>? root, Func<DecisionTreeNode<T>, double> leftShare,
        Func<DecisionTreeNode<T>?, double> leafValue, Func<double, double> round)
    {
        var open = new Stack<(DecisionTreeNode<T>? Right, double LeftShare, double LeftValue, bool LeftDone)>();
        var node = root;
        while (true)
        {
            while (node is { IsLeaf: false })
            {
                double left = leftShare(node);
                if (left <= 0.0)
                {
                    node = node.Right;
                    continue;
                }

                if (!(left >= 1.0)) open.Push((node.Right, left, 0.0, false));
                node = node.Left;
            }

            double value = leafValue(node);
            while (true)
            {
                if (open.Count == 0) return value;
                var blend = open.Pop();
                if (!blend.LeftDone)
                {
                    open.Push((null, blend.LeftShare, value, true));
                    node = blend.Right;
                    break;
                }

                value = round((blend.LeftShare * blend.LeftValue) + ((1.0 - blend.LeftShare) * value));
            }
        }
    }

    /// <summary>
    /// Writes four values per node, parents first: split feature, split value, prediction, and 1 for a leaf, 0 for a split,
    /// 2 for a split that sends missing values left.
    /// </summary>
    public static void WriteTo<T>(DecisionTreeNode<T> root, Vector<T> parameters, ref int position)
    {
        var nodes = ParentsFirst(root).ToArray();
        T[] features = ConversionsHelper.FromDoubles<T>(nodes.Select(node => (double)node.FeatureIndex).ToArray());
        T[] kinds = ConversionsHelper.FromDoubles<T>(
            nodes.Select(node => node.IsLeaf ? 1.0 : node.MissingGoesLeft ? 2.0 : 0.0).ToArray());
        var block = new T[nodes.Length * 4];
        for (int i = 0; i < nodes.Length; i++)
        {
            block[4 * i] = features[i];
            block[(4 * i) + 1] = nodes[i].SplitValue;
            block[(4 * i) + 2] = nodes[i].Prediction;
            block[(4 * i) + 3] = kinds[i];
        }

        block.AsSpan().CopyTo(parameters.AsWritableSpan().Slice(position));
        position += block.Length;
    }

    /// <summary>Reads the tree <see cref="WriteTo{T}"/> wrote; its values must end before <paramref name="end"/>.</summary>
    public static DecisionTreeNode<T> ReadFrom<T>(Vector<T> parameters, ref int position, int end)
    {
        var numOps = MathHelper.GetNumericOperations<T>();
        var root = Next(ref position);
        var pending = new Stack<(DecisionTreeNode<T> Parent, bool Left)>();
        Expect(root);
        while (pending.Count > 0)
        {
            var (parent, left) = pending.Pop();
            var child = Next(ref position);
            if (left) parent.Left = child;
            else parent.Right = child;
            Expect(child);
        }

        return root;

        void Expect(DecisionTreeNode<T> node)
        {
            if (node.IsLeaf) return;
            pending.Push((node, false));
            pending.Push((node, true));
        }

        DecisionTreeNode<T> Next(ref int at)
        {
            if (end - at < 4) throw new ArgumentException("A split is missing a child in its tree block.", nameof(parameters));
            int feature = numOps.ToInt32(parameters[at++]);
            T splitValue = parameters[at++];
            T prediction = parameters[at++];
            int kind = numOps.ToInt32(parameters[at++]);
            if (kind is < 0 or > 2) throw new ArgumentException("Unknown tree node type.", nameof(parameters));
            return new DecisionTreeNode<T>
            {
                FeatureIndex = feature,
                SplitValue = splitValue,
                Prediction = prediction,
                IsLeaf = kind == 1,
                MissingGoesLeft = kind == 2
            };
        }
    }
}
