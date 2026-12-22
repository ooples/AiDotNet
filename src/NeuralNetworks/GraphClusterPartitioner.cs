namespace AiDotNet.NeuralNetworks;

/// <summary>
/// Divides the nodes of a graph into clusters of about equal size with few connections between them.
/// </summary>
/// <remarks>
/// The multilevel method of Karypis and Kumar (1998), on which the METIS library is built: join strongly connected nodes
/// until the graph is small, divide the small graph, then undo the joins step by step and move nodes to the cluster they are
/// most connected to. The direction and the weights of connections are not used.
/// </remarks>
internal static class GraphClusterPartitioner
{
    // METIS allows its clusters to be 3% larger than the mean.
    private const double Imbalance = 1.03;
    private const int Tries = 4;
    private const int Passes = 8;

    /// <summary>The cluster of each node. No cluster is empty when there are enough nodes.</summary>
    internal static int[] Assign(IReadOnlyList<int> targets, IReadOnlyList<int> sources, int nodes, int clusters, Random random)
    {
        if (clusters >= nodes) return Enumerable.Range(0, nodes).ToArray();
        if (clusters == 1) return new int[nodes];

        var links = Enumerable.Range(0, nodes).Select(_ => new Dictionary<int, int>()).ToArray();
        for (int i = 0; i < targets.Count; i++)
        {
            if (targets[i] == sources[i]) continue;
            links[targets[i]][sources[i]] = 1;
            links[sources[i]][targets[i]] = 1;
        }

        var levels = new List<Level> { new(links, Enumerable.Repeat(1, nodes).ToArray()) };
        var joins = new List<int[]>();
        int smallest = Math.Max(40, 8 * clusters);
        while (levels[levels.Count - 1].Count > smallest)
        {
            var (join, coarse) = Coarsen(levels[levels.Count - 1], Math.Max(1, 3 * nodes / (2 * smallest)), random);
            if (coarse.Count > 0.95 * levels[levels.Count - 1].Count) break;
            joins.Add(join);
            levels.Add(coarse);
        }

        var assigned = Enumerable.Range(0, Tries)
            .Select(_ => Refine(levels[levels.Count - 1], Grow(levels[levels.Count - 1], clusters, random), clusters, random))
            .OrderBy(levels[levels.Count - 1].Cut)
            .First();
        for (int level = joins.Count - 1; level >= 0; level--)
            assigned = Refine(levels[level], joins[level].Select(node => assigned[node]).ToArray(), clusters, random);
        return assigned;
    }

    // Joins pairs of nodes, each node with the free neighbour it is most strongly connected to.
    private static (int[] Join, Level Coarse) Coarsen(Level level, int largest, Random random)
    {
        var join = Enumerable.Repeat(-1, level.Count).ToArray();
        var sizes = new List<int>();
        // A free neighbour of a hub whose leaves would otherwise stay single: the last free leaf seen from each hub.
        var waiting = new Dictionary<int, int>();
        foreach (int node in Order(level.Count, random))
        {
            if (join[node] >= 0) continue;
            int partner = -1, strongest = 0, hub = -1, mostConnected = 0;
            foreach (var link in level.Links[node])
            {
                if (link.Value > mostConnected) (hub, mostConnected) = (link.Key, link.Value);
                if (join[link.Key] < 0 && link.Value > strongest && level.Sizes[node] + level.Sizes[link.Key] <= largest)
                    (partner, strongest) = (link.Key, link.Value);
            }

            if (partner < 0)
            {
                // Nodes that share a neighbour, or that have none, join each other.
                if (waiting.TryGetValue(hub, out int other) && join[other] < 0 && other != node
                    && level.Sizes[node] + level.Sizes[other] <= largest)
                {
                    partner = other;
                    waiting.Remove(hub);
                }
                else
                {
                    waiting[hub] = node;
                    continue;
                }
            }

            join[node] = join[partner] = sizes.Count;
            sizes.Add(level.Sizes[node] + level.Sizes[partner]);
        }

        for (int node = 0; node < level.Count; node++)
        {
            if (join[node] >= 0) continue;
            join[node] = sizes.Count;
            sizes.Add(level.Sizes[node]);
        }

        var links = sizes.Select(_ => new Dictionary<int, int>()).ToArray();
        for (int node = 0; node < level.Count; node++)
        {
            foreach (var link in level.Links[node])
            {
                if (join[node] == join[link.Key]) continue;
                links[join[node]].TryGetValue(join[link.Key], out int strength);
                links[join[node]][join[link.Key]] = strength + link.Value;
            }
        }

        return (join, new Level(links, sizes.ToArray()));
    }

    // Grows one cluster after the other from a random node, always by the free node most connected to it.
    private static int[] Grow(Level level, int clusters, Random random)
    {
        var assigned = Enumerable.Repeat(-1, level.Count).ToArray();
        var order = Order(level.Count, random);
        int next = 0, free = level.Count, left = level.Sizes.Sum();
        for (int cluster = 0; cluster < clusters - 1; cluster++)
        {
            int size = 0, goal = left / (clusters - cluster);
            var strengths = new Dictionary<int, int>();
            var candidates = new SortedSet<(int Strength, int Node)>();
            // Each cluster after this one needs a node too.
            while (free > clusters - cluster - 1 && (size == 0 || size < goal))
            {
                int node;
                if (candidates.Count > 0)
                {
                    var best = candidates.Max;
                    candidates.Remove(best);
                    node = best.Node;
                }
                else
                {
                    while (assigned[order[next]] >= 0) next++;
                    node = order[next];
                }

                assigned[node] = cluster;
                size += level.Sizes[node];
                free--;
                foreach (var link in level.Links[node])
                {
                    if (assigned[link.Key] >= 0) continue;
                    if (strengths.TryGetValue(link.Key, out int strength)) candidates.Remove((strength, link.Key));
                    strengths[link.Key] = strength + link.Value;
                    candidates.Add((strength + link.Value, link.Key));
                }
            }

            left -= size;
        }

        for (int node = 0; node < level.Count; node++)
        {
            if (assigned[node] < 0) assigned[node] = clusters - 1;
        }

        return assigned;
    }

    // Moves nodes to the cluster they are most connected to, and out of clusters that are too large.
    private static int[] Refine(Level level, int[] assigned, int clusters, Random random)
    {
        var sizes = new int[clusters];
        var counts = new int[clusters];
        for (int node = 0; node < level.Count; node++)
        {
            sizes[assigned[node]] += level.Sizes[node];
            counts[assigned[node]]++;
        }

        int total = sizes.Sum();
        int limit = Math.Max((int)(Imbalance * total / clusters), (total + clusters - 1) / clusters);

        // The connections of a node to its own cluster, and the best other cluster that has room for it.
        (int Gain, int Cluster) BestMove(int node)
        {
            var strengths = new Dictionary<int, int>();
            foreach (var link in level.Links[node])
            {
                strengths.TryGetValue(assigned[link.Key], out int strength);
                strengths[assigned[link.Key]] = strength + link.Value;
            }

            strengths.TryGetValue(assigned[node], out int own);
            var best = (Gain: int.MinValue, Cluster: -1);
            foreach (var strength in strengths.OrderBy(entry => entry.Key))
            {
                if (strength.Key == assigned[node] || sizes[strength.Key] + level.Sizes[node] > limit) continue;
                int gain = strength.Value - own;
                if (gain > best.Gain || (gain == best.Gain && sizes[strength.Key] < sizes[best.Cluster])) best = (gain, strength.Key);
            }

            return best.Cluster >= 0 ? best : (-own, -1);
        }

        void Move(int node, int cluster)
        {
            sizes[assigned[node]] -= level.Sizes[node];
            counts[assigned[node]]--;
            sizes[cluster] += level.Sizes[node];
            counts[cluster]++;
            assigned[node] = cluster;
        }

        for (int pass = 0; pass < Passes; pass++)
        {
            bool moved = false;
            if (sizes.Any(size => size > limit))
            {
                foreach (int node in Enumerable.Range(0, level.Count)
                    .Where(node => sizes[assigned[node]] > limit)
                    .OrderByDescending(node => BestMove(node).Gain)
                    .ToArray())
                {
                    if (sizes[assigned[node]] <= limit || counts[assigned[node]] == 1) continue;
                    int cluster = BestMove(node).Cluster;
                    if (cluster < 0) cluster = Array.IndexOf(sizes, sizes.Min());
                    if (cluster == assigned[node] || sizes[cluster] + level.Sizes[node] >= sizes[assigned[node]]) continue;
                    Move(node, cluster);
                    moved = true;
                }
            }

            foreach (int node in Order(level.Count, random))
            {
                if (counts[assigned[node]] == 1) continue;
                var (gain, cluster) = BestMove(node);
                if (cluster < 0 || gain < 0 || (gain == 0 && sizes[cluster] + level.Sizes[node] >= sizes[assigned[node]])) continue;
                Move(node, cluster);
                moved = true;
            }

            if (!moved) break;
        }

        return assigned;
    }

    private static int[] Order(int count, Random random)
    {
        var order = Enumerable.Range(0, count).ToArray();
        GraphSampling.Shuffle(order, random);
        return order;
    }

    // One size of the graph: the connections of each node with their strengths, and the original nodes in it.
    private sealed class Level(Dictionary<int, int>[] links, int[] sizes)
    {
        internal Dictionary<int, int>[] Links { get; } = links;

        internal int[] Sizes { get; } = sizes;

        internal int Count => Sizes.Length;

        internal long Cut(int[] assigned)
            => Enumerable.Range(0, Count).Sum(node => Links[node].Where(link => assigned[link.Key] != assigned[node]).Sum(link => (long)link.Value));
    }
}

/// <summary>What the graph samplers share.</summary>
internal static class GraphSampling
{
    /// <summary>Puts the items in a random order (Fisher and Yates).</summary>
    internal static void Shuffle(int[] items, Random random)
    {
        for (int i = items.Length - 1; i > 0; i--)
        {
            int swap = random.Next(i + 1);
            (items[i], items[swap]) = (items[swap], items[i]);
        }
    }
}
