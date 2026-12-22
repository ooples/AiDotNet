namespace AiDotNet.Enums;

/// <summary>
/// How a series is brought into the [-1, 1] range that mu-law companding needs. The statistics come from the input
/// window only.
/// </summary>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> WaveNet was built for audio, whose samples already lie between -1 and 1. Other series, such as
/// sales or temperatures, have to be shrunk into that range first and stretched back afterwards. This setting picks how.
/// </para>
/// </remarks>
public enum MuLawScaling
{
    /// <summary>(value - window mean) / (range x window standard deviation).</summary>
    StandardDeviation = 0,

    /// <summary>value / (range x largest absolute value in the window).</summary>
    MaximumAbsolute = 1,

    /// <summary>The values are used as they are and must already lie in [-1, 1], as audio does.</summary>
    None = 2,
}
