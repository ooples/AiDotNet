namespace AiDotNet.Audio.Speaker;

/// <summary>
/// The classes of powerset diarization (Plaquet and Bredin 2023, Sec. 2): nobody, every speaker alone, and every group that may talk at once.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Instead of asking three times whether speaker 1, 2 and 3 are talking, the network picks one answer from a
/// list: "nobody", "1", "2", "3", "1 and 2", "1 and 3", "2 and 3".</para>
/// </remarks>
internal sealed class SpeakerPowerset
{
    /// <summary>Lists the classes.</summary>
    /// <param name="speakers">Speakers told apart.</param>
    /// <param name="together">The most that may talk at once.</param>
    internal SpeakerPowerset(int speakers, int together = 2)
    {
        if (speakers is < 1 or > 16) throw new ArgumentOutOfRangeException(nameof(speakers), speakers, "Between 1 and 16 speakers can be told apart.");
        Speakers = speakers;
        var sets = new List<int[]>();
        for (int size = 0; size <= Math.Min(speakers, together); size++) Add(sets, new List<int>(), 0, size);
        Sets = sets;
    }

    /// <summary>Speakers told apart.</summary>
    internal int Speakers { get; }

    /// <summary>Who talks in every class.</summary>
    internal IReadOnlyList<int[]> Sets { get; }

    private void Add(List<int[]> sets, List<int> chosen, int next, int size)
    {
        if (chosen.Count == size)
        {
            sets.Add(chosen.ToArray());
            return;
        }

        for (int speaker = next; speaker < Speakers; speaker++)
        {
            chosen.Add(speaker);
            Add(sets, chosen, speaker + 1, size);
            chosen.RemoveAt(chosen.Count - 1);
        }
    }

    /// <summary>Who talks in every frame, <c>[frame][speaker]</c>, from the classes' scores, row by row.</summary>
    internal bool[][] Decode(double[] scores)
    {
        var frames = new bool[scores.Length / Sets.Count][];
        for (int f = 0; f < frames.Length; f++)
        {
            int best = 0;
            for (int c = 1; c < Sets.Count; c++)
                if (scores[(f * Sets.Count) + c] > scores[(f * Sets.Count) + best]) best = c;
            frames[f] = new bool[Speakers];
            foreach (int speaker in Sets[best]) frames[f][speaker] = true;
        }

        return frames;
    }

    /// <summary>The first class that shares the most with a frame's activity.</summary>
    internal int Encode(Func<int, double> activity)
    {
        int best = 0;
        double most = 0;
        for (int c = 1; c < Sets.Count; c++)
        {
            double shared = Sets[c].Sum(activity);
            if (shared > most) (best, most) = (c, shared);
        }

        return best;
    }

    /// <summary>Pairs columns with rows so that the gains add up to the most.</summary>
    /// <param name="gains">What a pair is worth, <c>[row][column]</c>; a pair worth nothing is not made. At most 16 columns.</param>
    /// <param name="columns">Columns.</param>
    /// <returns>The row of every column, or -1.</returns>
    internal static int[] Pair(double[][] gains, int columns)
    {
        // For every set of columns that is taken, the best worth so far and the pairs behind it.
        int states = 1 << columns;
        var worth = Enumerable.Repeat(double.NegativeInfinity, states).ToArray();
        worth[0] = 0;
        var taken = new int[gains.Length][];
        for (int row = 0; row < gains.Length; row++)
        {
            taken[row] = Enumerable.Repeat(-1, states).ToArray();
            for (int state = states - 1; state > 0; state--)
            {
                for (int column = 0; column < columns; column++)
                {
                    if ((state & (1 << column)) == 0 || !(gains[row][column] > 0)) continue;
                    double sum = worth[state ^ (1 << column)] + gains[row][column];
                    if (sum > worth[state]) (worth[state], taken[row][state]) = (sum, column);
                }
            }
        }

        int at = 0;
        for (int state = 1; state < states; state++) if (worth[state] > worth[at]) at = state;
        var result = Enumerable.Repeat(-1, columns).ToArray();
        for (int row = gains.Length - 1; row >= 0; row--)
        {
            int column = taken[row][at];
            if (column < 0) continue;
            result[column] = row;
            at ^= 1 << column;
        }

        return result;
    }
}
