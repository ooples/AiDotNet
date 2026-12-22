namespace AiDotNet.Audio.MusicAnalysis;

/// <summary>
/// Turns note and onset posteriorgrams into notes, as <c>output_to_notes_polyphonic</c> in Spotify's
/// <c>basic_pitch/note_creation.py</c> does.
/// </summary>
internal static class BasicPitchNoteDecoder
{
    // Frames a note may stay below the threshold before it ends.
    private const int EnergyTolerance = 11;

    /// <summary>One note: frames <c>[Start, End)</c> at a row index, with its mean activation.</summary>
    internal readonly record struct Note(int Start, int End, int Index, double Amplitude);

    /// <summary>Finds the notes.</summary>
    /// <param name="frames">Note activations, <c>count</c> rows of <c>notes</c>. Rows outside the range are zeroed.</param>
    /// <param name="onsets">Onset activations of the same shape.</param>
    /// <param name="notes">Notes per frame.</param>
    /// <param name="frameThreshold">The activation that keeps a note sounding.</param>
    /// <param name="onsetThreshold">The onset peak that starts a note.</param>
    /// <param name="minimumFrames">Notes no longer than this are dropped.</param>
    /// <param name="lowest">The first note index to keep.</param>
    /// <param name="highest">The last note index to keep.</param>
    internal static List<Note> Decode(
        double[] frames, double[] onsets, int notes, double frameThreshold, double onsetThreshold, int minimumFrames, int lowest, int highest)
    {
        int count = frames.Length / notes;
        for (int i = 0; i < frames.Length; i++)
            if (i % notes < lowest || i % notes > highest) frames[i] = onsets[i] = 0;
        onsets = WithInferredOnsets(onsets, frames, notes);
        var energy = (double[])frames.Clone();
        var found = new List<Note>();

        // Onset peaks, latest first, so that a note stops where the next one at its pitch starts.
        for (int t = count - 2; t >= 1; t--)
        {
            for (int n = notes - 1; n >= 0; n--)
            {
                double onset = onsets[(t * notes) + n];
                if (onset < onsetThreshold || onset <= onsets[((t - 1) * notes) + n] || onset <= onsets[((t + 1) * notes) + n]) continue;
                int i = t + 1, below = 0;
                for (; i < count - 1 && below < EnergyTolerance; i++) below = energy[(i * notes) + n] < frameThreshold ? below + 1 : 0;
                i -= below;
                if (i - t <= minimumFrames) continue;
                for (int s = t; s < i; s++) Silence(energy, notes, s, n);
                found.Add(new Note(t, i, n, Mean(frames, notes, t, i, n)));
            }
        }

        // What energy is left holds notes whose onsets were missed: grow each from its loudest frame ("melodia trick").
        // Energy only ever falls to zero, so one descending pass visits the maxima in order.
        var order = Enumerable.Range(0, energy.Length).Where(i => energy[i] > frameThreshold).OrderByDescending(i => energy[i]).ToArray();
        foreach (int peak in order)
        {
            if (energy[peak] <= frameThreshold) continue;
            int middle = peak / notes, n = peak % notes;
            energy[peak] = 0;
            int i = middle + 1, below = 0;
            for (; i < count - 1 && below < EnergyTolerance; i++)
            {
                below = energy[(i * notes) + n] < frameThreshold ? below + 1 : 0;
                Silence(energy, notes, i, n);
            }

            int end = i - 1 - below;
            below = 0;
            for (i = middle - 1; i > 0 && below < EnergyTolerance; i--)
            {
                below = energy[(i * notes) + n] < frameThreshold ? below + 1 : 0;
                Silence(energy, notes, i, n);
            }

            int start = i + 1 + below;
            if (end - start > minimumFrames) found.Add(new Note(start, end, n, Mean(frames, notes, start, end, n)));
        }

        return found;
    }

    // A note's energy leaks into its neighbors, so all three rows are used up with it.
    private static void Silence(double[] energy, int notes, int frame, int note)
    {
        int row = frame * notes;
        energy[row + note] = 0;
        if (note < notes - 1) energy[row + note + 1] = 0;
        if (note > 0) energy[row + note - 1] = 0;
    }

    private static double Mean(double[] frames, int notes, int start, int end, int note)
    {
        double sum = 0;
        for (int t = start; t < end; t++) sum += frames[(t * notes) + note];
        return sum / (end - start);
    }

    // Sharp rises of a note's activation count as onsets too, scaled to the strongest predicted onset.
    private static double[] WithInferredOnsets(double[] onsets, double[] frames, int notes)
    {
        var rises = new double[frames.Length];
        double largest = 0, strongest = 0;
        for (int i = 2 * notes; i < frames.Length; i++)
        {
            rises[i] = Math.Max(0, Math.Min(frames[i] - frames[i - notes], frames[i] - frames[i - (2 * notes)]));
            largest = Math.Max(largest, rises[i]);
        }

        for (int i = 0; i < onsets.Length; i++) strongest = Math.Max(strongest, onsets[i]);
        if (largest == 0) return onsets;
        for (int i = 0; i < rises.Length; i++) rises[i] = Math.Max(onsets[i], strongest * rises[i] / largest);
        return rises;
    }
}
