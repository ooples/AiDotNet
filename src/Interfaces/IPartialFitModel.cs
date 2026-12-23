namespace AiDotNet.Interfaces;

/// <summary>A model without targets that can add rows to a finished fit.</summary>
/// <typeparam name="TInput">The input type.</typeparam>
/// <remarks>
/// <para><b>For Beginners:</b> Most models must be trained again from the start when new data arrives. These can go on from
/// where they stopped, so the old data is not needed anymore.</para>
/// </remarks>
public interface IPartialFitModel<TInput>
{
    /// <summary>Adds rows to the fit. The first call starts it.</summary>
    /// <param name="x">The new rows.</param>
    void PartialFit(TInput x);
}
