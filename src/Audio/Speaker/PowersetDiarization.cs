namespace AiDotNet.Audio.Speaker;

/// <summary>
/// The steps of pyannote's pipeline after segmentation: count who talks in every frame, find the same speaker in different chunks, and put
/// the chunks together.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Each ten-second piece of a recording has its own "speaker 1". These steps find out which of them
/// are the same person, and lay the pieces over each other.</para>
/// </remarks>
internal static class PowersetDiarization
{
    // Clusters below this size join the nearest larger one.
    private const int SmallestCluster = 12;

    /// <summary>One stretch of one speaker's, in frames; the end is the frame after it.</summary>
    internal readonly struct Turn
    {
        internal Turn(int speaker, int start, int end, double confidence) => (Speaker, Start, End, Confidence) = (speaker, start, end, confidence);
        internal int Speaker { get; }
        internal int Start { get; }
        internal int End { get; }
        internal double Confidence { get; }
    }

    /// <summary>Gives every active speaker of every chunk a speaker of the whole recording by the similarity of their voices.</summary>
    /// <param name="embeddings">Per chunk and speaker the embedding, or null where the speaker is silent.</param>
    /// <param name="threshold">How far apart, between unit vectors, two clusters may be to become one.</param>
    /// <param name="fewest">The fewest speakers.</param>
    /// <param name="most">The most speakers.</param>
    internal static int[][] Cluster(double[]?[][] embeddings, double threshold, int fewest, int most)
    {
        var rows = embeddings.SelectMany(chunk => chunk).Where(e => e is not null).Select(e => e!).ToArray();
        fewest = Math.Max(1, Math.Min(rows.Length, fewest));
        most = Math.Max(1, Math.Min(rows.Length, most));
        if (fewest > most) throw new ArgumentException($"At least {fewest} and at most {most} speakers cannot both hold.", nameof(fewest));
        var labels = most < 2 ? new int[rows.Length] : Agglomerate(rows, threshold, fewest, most);
        var centers = Enumerable.Range(0, rows.Length == 0 ? 0 : labels.Max() + 1).Select(k => Mean(rows.Where((_, i) => labels[i] == k).ToArray())).ToArray();
        return embeddings.Select(chunk => chunk.Select(e => e is null ? -1 : Nearest(e, centers)).ToArray()).ToArray();
    }

    private static int[] Agglomerate(double[][] raw, double threshold, int fewest, int most)
    {
        int n = raw.Length;
        var rows = raw.Select(Unit).ToArray();
        int smallest = Math.Min(SmallestCluster, Math.Max(1, (int)Math.Round(0.1 * n)));
        var (merges, heights) = Link(rows);

        // The clusters of a cut, and those of them that are large enough.
        (int[] Labels, int[] Large) Cut(Func<int, bool> below)
        {
            var labels = Labels(merges, n, below);
            return (labels, labels.GroupBy(k => k).Where(g => g.Count() >= smallest).Select(g => g.Key).OrderBy(k => k).ToArray());
        }

        var (clusters, large) = Cut(merge => heights[merge] <= threshold);
        int wanted = fewest == most || large.Length < fewest ? fewest : large.Length > most ? most : large.Length;
        if (large.Length != wanted)
        {
            // The cut nearest to the threshold that gives the number wanted, or else the number closest to it.
            int best = n - 2, count = 1;
            var sizes = Sizes(merges, n);
            foreach (int merge in Enumerable.Range(0, n - 1).OrderBy(m => Math.Abs(heights[m] - threshold)))
            {
                if (sizes[merge] < smallest) continue;
                int found = Cut(m => m <= merge).Large.Length;
                if (Math.Abs(found - wanted) < Math.Abs(count - wanted)) (best, count) = (merge, found);
                if (found == wanted) break;
            }

            // The authors' search always joins at least two; with few embeddings the number wanted may need none joined.
            if (smallest == 1 && Math.Abs(n - wanted) < Math.Abs(count - wanted)) best = -1;
            (clusters, large) = Cut(m => m <= best);
        }

        if (large.Length == 0) return new int[n];
        var centers = large.Select(k => Mean(rows.Where((_, i) => clusters[i] == k).ToArray())).ToArray();
        var home = clusters.Distinct().ToDictionary(k => k, k =>
        {
            int at = Array.IndexOf(large, k);
            return at >= 0 ? at : Nearest(Mean(rows.Where((_, i) => clusters[i] == k).ToArray()), centers);
        });
        return clusters.Select(k => home[k]).ToArray();
    }

    // Joins the two clusters whose centers are closest until one is left. Rows are 0 to n - 1, and merge m makes cluster n + m.
    private static (int[][] Merges, double[] Heights) Link(double[][] rows)
    {
        int n = rows.Length;
        var squares = new double[n, n];
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++)
            {
                double[] x = rows[i], y = rows[j];
                double sum = 0;
                for (int d = 0; d < x.Length; d++) sum += (x[d] - y[d]) * (x[d] - y[d]);
                squares[i, j] = squares[j, i] = sum;
            }

        var names = Enumerable.Range(0, n).ToArray();
        var sizes = Enumerable.Repeat(1.0, n).ToArray();
        var alive = Enumerable.Range(0, n).ToList();
        // Every cluster's nearest among those after it, kept up to date, so that a merge does not compare all pairs again.
        var nearest = new int[n];
        void Seek(int i)
        {
            nearest[i] = -1;
            foreach (int j in alive)
                if (j > i && (nearest[i] < 0 || squares[i, j] < squares[i, nearest[i]])) nearest[i] = j;
        }

        for (int i = 0; i < n; i++) Seek(i);
        var merges = new int[Math.Max(0, n - 1)][];
        var heights = new double[merges.Length];
        for (int m = 0; m < merges.Length; m++)
        {
            var (a, b) = (alive[0], nearest[alive[0]]);
            foreach (int i in alive)
                if (nearest[i] >= 0 && squares[i, nearest[i]] < squares[a, b]) (a, b) = (i, nearest[i]);
            merges[m] = new[] { names[a], names[b] };
            heights[m] = Math.Sqrt(Math.Max(0, squares[a, b]));
            double all = sizes[a] + sizes[b];
            foreach (int k in alive)
            {
                if (k == a || k == b) continue;
                squares[a, k] = squares[k, a] = (((sizes[a] * squares[a, k]) + (sizes[b] * squares[b, k])) / all) - (sizes[a] * sizes[b] * squares[a, b] / (all * all));
            }

            sizes[a] = all;
            names[a] = n + m;
            alive.Remove(b);
            foreach (int i in alive)
            {
                if (i == a || nearest[i] == a || nearest[i] == b) Seek(i);
                else if (i < a && (squares[i, a] < squares[i, nearest[i]] || (squares[i, a] == squares[i, nearest[i]] && a < nearest[i]))) nearest[i] = a;
            }
        }

        return (merges, heights);
    }

    private static int[] Sizes(int[][] merges, int n)
    {
        var sizes = new int[merges.Length];
        for (int m = 0; m < merges.Length; m++) sizes[m] = merges[m].Sum(c => c < n ? 1 : sizes[c - n]);
        return sizes;
    }

    // A merge holds when it and all merges inside it are below the cut: joining centers can be shorter than the joins before it.
    private static int[] Labels(int[][] merges, int n, Func<int, bool> below)
    {
        var whole = new bool[merges.Length];
        var parent = Enumerable.Repeat(-1, n + merges.Length).ToArray();
        for (int m = 0; m < merges.Length; m++)
        {
            whole[m] = below(m) && merges[m].All(c => c < n || whole[c - n]);
            if (whole[m]) foreach (int c in merges[m]) parent[c] = n + m;
        }

        var labels = new int[n];
        var known = new Dictionary<int, int>();
        for (int i = 0; i < n; i++)
        {
            int root = i;
            while (parent[root] >= 0) root = parent[root];
            if (!known.TryGetValue(root, out labels[i])) known[root] = labels[i] = known.Count;
        }

        return labels;
    }

    private static double[] Unit(double[] x)
    {
        double length = Math.Sqrt(x.Sum(v => v * v));
        return length > 0 ? x.Select(v => v / length).ToArray() : x;
    }

    private static double[] Mean(double[][] rows)
    {
        var mean = new double[rows[0].Length];
        foreach (var row in rows)
            for (int i = 0; i < mean.Length; i++) mean[i] += row[i] / rows.Length;
        return mean;
    }

    private static int Nearest(double[] x, double[][] centers)
    {
        var unit = Unit(x);
        int best = 0;
        double most = double.NegativeInfinity;
        for (int k = 0; k < centers.Length; k++)
        {
            double cosine = unit.Zip(Unit(centers[k]), (a, b) => a * b).Sum();
            if (cosine > most) (best, most) = (k, cosine);
        }

        return best;
    }

    /// <summary>Gives every active speaker of every chunk a speaker of the whole recording by who talks at the same time where chunks overlap.</summary>
    /// <param name="active">Who talks, <c>[chunk][frame][speaker]</c>.</param>
    /// <param name="starts">The frame each chunk starts at.</param>
    /// <param name="most">The most speakers.</param>
    internal static int[][] Stitch(bool[][][] active, int[] starts, int most)
    {
        int speakers = active[0][0].Length, frames = active.Select((chunk, c) => starts[c] + chunk.Length).Max();
        var talking = new List<bool[]>();
        var last = new List<int>();   // the chunk each was heard in last
        var result = new int[active.Length][];
        for (int c = 0; c < active.Length; c++)
        {
            var chunk = active[c];
            var shared = talking.Select(known => Enumerable.Range(0, speakers)
                .Select(s => (double)chunk.Where((row, f) => row[s] && known[starts[c] + f]).Count()).ToArray()).ToArray();
            result[c] = SpeakerPowerset.Pair(shared, speakers);
            for (int s = 0; s < speakers; s++)
            {
                if (!chunk.Any(row => row[s])) continue;
                if (result[c][s] < 0)
                {
                    int free = Enumerable.Range(0, talking.Count).Where(k => !result[c].Contains(k)).OrderByDescending(k => last[k]).DefaultIfEmpty(-1).First();
                    if (talking.Count < most)
                    {
                        free = talking.Count;
                        talking.Add(new bool[frames]);
                        last.Add(c);
                    }

                    // With the most speakers heard, one of them has two of the chunk's voices: whoever talks least at the same time as this one.
                    if (free < 0)
                        free = Enumerable.Range(0, talking.Count).OrderBy(k => chunk.Count(row => row[s]
                            && Enumerable.Range(0, speakers).Any(other => other != s && row[other] && result[c][other] == k))).First();
                    result[c][s] = free;
                }

                int speaker = result[c][s];
                last[speaker] = c;
                for (int f = 0; f < chunk.Length; f++) talking[speaker][starts[c] + f] |= chunk[f][s];
            }
        }

        return result;
    }

    /// <summary>Lays the chunks over each other and lists who talks when.</summary>
    /// <param name="active">Who talks, <c>[chunk][frame][speaker]</c>.</param>
    /// <param name="starts">The frame each chunk starts at.</param>
    /// <param name="owners">The recording's speaker behind every chunk's speakers, or -1.</param>
    /// <param name="frames">Frames of the recording.</param>
    /// <param name="together">The most that may talk at once.</param>
    /// <remarks>As many speakers talk in a frame as the chunks count on average, and those that most chunks heard.</remarks>
    internal static List<Turn> Reconstruct(bool[][][] active, int[] starts, int[][] owners, int frames, int together)
    {
        int speakers = Math.Max(1, owners.Max(o => o.Max()) + 1);
        var votes = new double[frames, speakers];
        var counts = new double[frames];
        var chunks = new int[frames];
        for (int c = 0; c < active.Length; c++)
        {
            for (int f = 0; f < active[c].Length && starts[c] + f < frames; f++)
            {
                int at = starts[c] + f;
                chunks[at]++;
                counts[at] += active[c][f].Count(on => on);
                foreach (int k in owners[c].Where((k, s) => k >= 0 && active[c][f][s]).Distinct()) votes[at, k]++;
            }
        }

        var talks = new bool[frames, speakers];
        for (int f = 0; f < frames; f++)
        {
            int count = Math.Min(together, (int)Math.Round(counts[f] / Math.Max(1, chunks[f])));
            foreach (int k in Enumerable.Range(0, speakers).Where(k => votes[f, k] > 0).OrderByDescending(k => votes[f, k]).Take(count)) talks[f, k] = true;
        }

        var turns = new List<Turn>();
        for (int k = 0; k < speakers; k++)
        {
            int start = -1;
            double sum = 0;
            for (int f = 0; f <= frames; f++)
            {
                if (f < frames && talks[f, k])
                {
                    if (start < 0) (start, sum) = (f, 0);
                    sum += votes[f, k] / chunks[f];
                }
                else if (start >= 0)
                {
                    turns.Add(new Turn(k, start, f, sum / (f - start)));
                    start = -1;
                }
            }
        }

        return turns.OrderBy(t => t.Start).ThenBy(t => t.Speaker).ToList();
    }
}
