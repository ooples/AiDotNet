namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>A part of a recording to replace, in codec frames.</summary>
/// <remarks>
/// <para>A span of no frames inserts speech before <see cref="StartFrame"/>.</para>
/// <para><b>For Beginners:</b> a codec cuts a recording into short frames, 50 a second for VoiceCraft's. This names a run of them.
/// <see cref="SpeechEditSpan"/> does the same in seconds.</para>
/// </remarks>
public readonly struct SpeechEditFrameSpan
{
    /// <summary>Creates a span.</summary>
    /// <param name="startFrame">The first replaced frame, counted from 0.</param>
    /// <param name="frameCount">The replaced frames; 0 to insert.</param>
    public SpeechEditFrameSpan(int startFrame, int frameCount)
    {
        StartFrame = startFrame;
        FrameCount = frameCount;
    }

    /// <summary>Gets the first replaced frame, counted from 0.</summary>
    public int StartFrame { get; }

    /// <summary>Gets the number of replaced frames.</summary>
    public int FrameCount { get; }
}
