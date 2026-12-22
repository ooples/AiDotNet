namespace AiDotNet.Enums;

/// <summary>
/// What a flow-matching network predicts from a noised value.
/// </summary>
/// <remarks>
/// <para><b>For Beginners:</b> Flow matching turns random noise into a forecast along a straight line. The network can
/// either name the end of the line (the forecast itself) or its direction (the forecast minus the noise). Both describe the
/// same line, but a network trained for one cannot be used as the other.</para>
/// </remarks>
public enum FlowPredictionTarget
{
    /// <summary>The clean value at the end of the path, as the released Sundial code and weights do.</summary>
    Sample = 0,

    /// <summary>The velocity of the path, the clean value minus the starting noise, as in the Sundial paper's equation 8.</summary>
    Velocity = 1
}
