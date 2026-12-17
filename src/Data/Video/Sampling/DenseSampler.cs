namespace AiDotNet.Data.Video.Sampling;

/// <summary>
/// Dense sampling: uniformly samples frames at regular intervals from the video.
/// </summary>
public class DenseSampler : IVideoFrameSampler
{
    /// <inheritdoc />
    public int[] SampleFrameIndices(int totalFrames, int numFramesToSample)
    {
        if (totalFrames <= 0 || numFramesToSample <= 0)
            return Array.Empty<int>();

        var indices = new int[numFramesToSample];

        if (numFramesToSample == 1)
        {
            indices[0] = totalFrames / 2; // Sample the middle frame
            return indices;
        }

        // Exact integer arithmetic: floor(i * (T - 1) / (n - 1)). A double step truncates products such as
        // 11 * (15 / 11.0) = 14.999999999999998 to the frame before, so the last frame was often unreachable.
        for (int i = 0; i < numFramesToSample; i++)
        {
            indices[i] = (int)((long)i * (totalFrames - 1) / (numFramesToSample - 1));
        }

        return indices;
    }
}
