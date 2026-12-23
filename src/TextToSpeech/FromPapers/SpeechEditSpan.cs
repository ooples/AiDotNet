namespace AiDotNet.TextToSpeech.FromPapers;

/// <summary>A part of a recording to replace, in seconds.</summary>
/// <remarks>
/// <para>A span of no length (<see cref="StartSeconds"/> equal to <see cref="EndSeconds"/>) inserts speech at that time.</para>
/// <para><b>For Beginners:</b> to change a word, give the times at which it starts and ends in the recording. To add words, give
/// the moment between two words twice.</para>
/// </remarks>
public readonly struct SpeechEditSpan
{
    /// <summary>Creates a span.</summary>
    /// <param name="startSeconds">Where the replaced part starts.</param>
    /// <param name="endSeconds">Where it ends; equal to the start to insert.</param>
    public SpeechEditSpan(double startSeconds, double endSeconds)
    {
        StartSeconds = startSeconds;
        EndSeconds = endSeconds;
    }

    /// <summary>Gets where the replaced part starts.</summary>
    public double StartSeconds { get; }

    /// <summary>Gets where the replaced part ends.</summary>
    public double EndSeconds { get; }
}
