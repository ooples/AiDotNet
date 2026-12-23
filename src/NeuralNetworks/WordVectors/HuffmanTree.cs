namespace AiDotNet.NeuralNetworks.WordVectors;

/// <summary>
/// The binary Huffman tree of hierarchical softmax (Mikolov et al. 2013b, Sec. 2.1): each word is a path of
/// left/right decisions, and frequent words have short paths.
/// </summary>
internal sealed class HuffmanTree
{
    /// <summary>The inner nodes on the way from the root to each word; node ids run from 0 to words - 2.</summary>
    public int[][] Points { get; }

    /// <summary>The branch taken at each of those nodes.</summary>
    public bool[][] Codes { get; }

    public HuffmanTree(IReadOnlyList<double> counts)
    {
        int words = counts.Count;
        Points = new int[words][];
        Codes = new bool[words][];
        if (words == 0)
            return;

        // Leaves from the rarest to the most frequent. Merged nodes come out in increasing order of count, so the two
        // smallest open nodes are always at the front of one of the two queues.
        var leaves = Enumerable.Range(0, words).OrderBy(i => counts[i]).ThenByDescending(i => i).ToArray();
        var weight = new double[2 * words - 1];
        for (int i = 0; i < words; i++) weight[i] = counts[i];
        var parent = new int[2 * words - 1];
        var branch = new bool[2 * words - 1];
        int leaf = 0, merged = words;
        for (int node = words; node < 2 * words - 1; node++)
        {
            int Smallest(int end)
                => leaf < words && (merged >= end || weight[leaves[leaf]] < weight[merged]) ? leaves[leaf++] : merged++;

            int first = Smallest(node), second = Smallest(node);
            weight[node] = weight[first] + weight[second];
            parent[first] = parent[second] = node;
            branch[second] = true;
        }

        int root = 2 * words - 2;
        for (int word = 0; word < words; word++)
        {
            var points = new List<int>();
            var codes = new List<bool>();
            for (int node = word; node != root; node = parent[node])
            {
                points.Add(parent[node] - words);
                codes.Add(branch[node]);
            }

            points.Reverse();
            codes.Reverse();
            Points[word] = points.ToArray();
            Codes[word] = codes.ToArray();
        }
    }
}
