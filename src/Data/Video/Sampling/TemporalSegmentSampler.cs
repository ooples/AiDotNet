namespace AiDotNet.Data.Video.Sampling;

/// <summary>
/// Temporal Segment Networks (TSN) sampling: divides video into equal segments and samples one frame per segment.
/// </summary>
public class TemporalSegmentSampler : IVideoFrameSampler
{
    private readonly Random _random;

    public TemporalSegmentSampler(int? seed = null)
    {
        _random = seed.HasValue ? Tensors.Helpers.RandomHelper.CreateSeededRandom(seed.Value) : Tensors.Helpers.RandomHelper.CreateSecureRandom();
    }

    /// <inheritdoc />
    public int[] SampleFrameIndices(int totalFrames, int numFramesToSample)
    {
        if (totalFrames <= 0 || numFramesToSample <= 0)
            return Array.Empty<int>();

        var indices = new int[numFramesToSample];
        // Segment boundaries floor(i * T / n) in exact integer arithmetic: a double segment length truncates
        // products such as 11 * (30 / 22.0) to the frame before, making neighbouring segments overlap.
        for (int i = 0; i < numFramesToSample; i++)
        {
            int segStart = (int)((long)i * totalFrames / numFramesToSample);
            int segEnd = (int)((long)(i + 1) * totalFrames / numFramesToSample);
            segEnd = Math.Min(segEnd, totalFrames);
            indices[i] = segStart + _random.Next(Math.Max(1, segEnd - segStart));
        }

        return indices;
    }
}
