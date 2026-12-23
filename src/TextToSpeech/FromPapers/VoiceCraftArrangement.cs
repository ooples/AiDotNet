namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>A run of codec frames: where it starts and how many frames it has.</summary>
internal readonly record struct FrameSpan(int Start, int Length)
{
    /// <summary>The first frame after the span.</summary>
    public int End => Start + Length;
}

/// <summary>
/// VoiceCraft's token rearrangement (Peng et al. 2024, arXiv:2403.16973, §3.1–3.2): causal masking, which moves the spans to
/// fill in to the end of the sequence, and delayed stacking, which shifts codebook k by k − 1 steps.
/// </summary>
/// <remarks>
/// <para>
/// A frame has one code per codebook, 0 … <c>codebookSize</c> − 1. Three further ids per codebook stand for the learnable
/// [empty] token, the end of a masked span (EOS) and the end of the utterance (EOU). A mask token fills a whole row; the row of
/// mask token m (counted from 0) holds −1 − m in every column.
/// </para>
/// <para>
/// §3.2 numbers the rows of a delayed span of L frames from 0 to L + K − 1. Row 0 lies before the first frame, so by the
/// paper's definition of [empty] it holds only [empty]; the first codes follow in row 1. A delayed span therefore has L + K
/// rows.
/// </para>
/// </remarks>
internal sealed class VoiceCraftArrangement
{
    /// <summary>Creates the arrangement for a codec.</summary>
    /// <param name="codebooks">K, the codebooks per frame.</param>
    /// <param name="codebookSize">The codes per codebook.</param>
    public VoiceCraftArrangement(int codebooks, int codebookSize)
    {
        if (codebooks < 1) throw new ArgumentOutOfRangeException(nameof(codebooks));
        if (codebookSize < 1) throw new ArgumentOutOfRangeException(nameof(codebookSize));
        Codebooks = codebooks;
        CodebookSize = codebookSize;
    }

    /// <summary>K, the codebooks per frame.</summary>
    public int Codebooks { get; }

    /// <summary>The codes per codebook, without the special tokens.</summary>
    public int CodebookSize { get; }

    /// <summary>The [empty] token.</summary>
    public int Empty => CodebookSize;

    /// <summary>The end of a masked span.</summary>
    public int EndOfSpan => CodebookSize + 1;

    /// <summary>The end of the utterance.</summary>
    public int EndOfUtterance => CodebookSize + 2;

    /// <summary>Ids per codebook, special tokens included.</summary>
    public int Vocabulary => CodebookSize + 3;

    /// <summary>Whether a row is a mask token.</summary>
    public static bool IsMask(int[] row) => row[0] < 0;

    /// <summary>The number, from 0, of the mask token in a row.</summary>
    public static int MaskIndex(int[] row) => -1 - row[0];

    /// <summary>The row of mask token <paramref name="index"/>, counted from 0.</summary>
    public int[] MaskRow(int index) => Row(-1 - index);

    /// <summary>
    /// Rearranges an utterance <c>[frames][codebooks]</c>: the unmasked spans with a mask token in place of each masked span,
    /// then each masked span after its mask token, every span delayed. EOU ends the last unmasked span, EOS each masked one.
    /// </summary>
    /// <param name="frames">The utterance's codes.</param>
    /// <param name="masked">The spans to move, in order and without overlap.</param>
    public List<int[]> Arrange(IReadOnlyList<int[]> frames, IReadOnlyList<FrameSpan> masked)
    {
        var rows = ArrangeContext(frames, masked);
        for (int m = 0; m < masked.Count; m++)
        {
            rows.Add(MaskRow(m));
            rows.AddRange(Delay(Slice(frames, masked[m].Start, masked[m].End).Append(Row(EndOfSpan)).ToList()));
        }
        return rows;
    }

    /// <summary>The first part of <see cref="Arrange"/>: everything the model is given when it edits, up to and including the
    /// last unmasked span.</summary>
    public List<int[]> ArrangeContext(IReadOnlyList<int[]> frames, IReadOnlyList<FrameSpan> masked)
    {
        Check(frames, masked);
        var rows = new List<int[]>();
        int position = 0;
        for (int m = 0; m < masked.Count; m++)
        {
            rows.AddRange(Delay(Slice(frames, position, masked[m].Start)));
            rows.Add(MaskRow(m));
            position = masked[m].End;
        }
        rows.AddRange(Delay(Slice(frames, position, frames.Count).Append(Row(EndOfUtterance)).ToList()));
        return rows;
    }

    /// <summary>Delays one span: row t holds code (t − k + 1) of codebook k, t = 0 … L + K − 1, both counted from 1 as in Eq. 1,
    /// and [empty] where that frame doesn't exist.</summary>
    public List<int[]> Delay(IReadOnlyList<int[]> span)
    {
        var rows = new List<int[]>();
        if (span.Count == 0) return rows;
        for (int t = 0; t < span.Count + Codebooks; t++)
        {
            var row = new int[Codebooks];
            for (int k = 1; k <= Codebooks; k++)
            {
                int frame = t - k + 1;
                row[k - 1] = frame < 1 || frame > span.Count ? Empty : span[frame - 1][k - 1];
            }
            rows.Add(row);
        }
        return rows;
    }

    /// <summary>Undoes <see cref="Delay"/>.</summary>
    public List<int[]> Undelay(IReadOnlyList<int[]> rows)
    {
        var span = new List<int[]>();
        for (int frame = 1; frame <= rows.Count - Codebooks; frame++)
        {
            var codes = new int[Codebooks];
            for (int k = 1; k <= Codebooks; k++) codes[k - 1] = rows[frame + k - 1][k - 1];
            span.Add(codes);
        }
        return span;
    }

    /// <summary>
    /// Draws the spans to mask (§3.1, §5.1): their number from Poisson(λ) truncated to
    /// [<paramref name="minimum"/>, <paramref name="maximum"/>], each length from Uniform(1, L), the places at random without
    /// overlap.
    /// </summary>
    /// <remarks>
    /// The paper doesn't say what happens when the spans don't fit into a short utterance. Here at least one frame stays between
    /// two spans, and the number and the longest length are limited to what fits.
    /// </remarks>
    public static List<FrameSpan> DrawSpans(int frames, double lambda, int minimum, int maximum, int longest, Random random)
    {
        if (frames < 1) throw new ArgumentOutOfRangeException(nameof(frames));
        if (minimum < 1 || maximum < minimum) throw new ArgumentOutOfRangeException(nameof(maximum));
        // P(n) ∝ λⁿ / n! on the allowed numbers.
        var weights = new double[maximum - minimum + 1];
        double weight = 1.0;
        for (int n = 1; n <= maximum; n++)
        {
            weight *= lambda / n;
            if (n >= minimum) weights[n - minimum] = weight;
        }
        double draw = random.NextDouble() * weights.Sum();
        int count = maximum;
        for (int i = 0; i < weights.Length; i++)
        {
            draw -= weights[i];
            if (draw >= 0.0) continue;
            count = minimum + i;
            break;
        }
        count = Math.Min(count, (frames + 1) / 2);
        int limit = Math.Min(longest, (frames - (count - 1)) / count);
        var lengths = new int[count];
        for (int i = 0; i < count; i++) lengths[i] = 1 + random.Next(limit);

        // The frames not needed by spans and separators, shared out before, between and after the spans.
        int free = frames - lengths.Sum() - (count - 1);
        var cuts = new int[count];
        for (int i = 0; i < count; i++) cuts[i] = random.Next(free + 1);
        Array.Sort(cuts);
        var spans = new List<FrameSpan>(count);
        int used = 0;
        for (int i = 0; i < count; i++)
        {
            spans.Add(new FrameSpan(cuts[i] + used, lengths[i]));
            used += lengths[i] + 1;
        }
        return spans;
    }

    private int[] Row(int value)
    {
        var row = new int[Codebooks];
        for (int k = 0; k < Codebooks; k++) row[k] = value;
        return row;
    }

    private static List<int[]> Slice(IReadOnlyList<int[]> frames, int start, int end)
    {
        var part = new List<int[]>(end - start);
        for (int f = start; f < end; f++) part.Add(frames[f]);
        return part;
    }

    private void Check(IReadOnlyList<int[]> frames, IReadOnlyList<FrameSpan> masked)
    {
        foreach (var frame in frames)
            if (frame.Length != Codebooks || frame.Any(code => code < 0 || code >= CodebookSize))
                throw new ArgumentException($"Every frame needs {Codebooks} codes from 0 to {CodebookSize - 1}.", nameof(frames));
        int position = 0;
        foreach (var span in masked)
        {
            if (span.Length < 0 || span.Start < position || span.End > frames.Count)
                throw new ArgumentException("The masked spans must be in order, without overlap and inside the utterance.", nameof(masked));
            position = span.End;
        }
    }
}
