namespace AiDotNet.Data.Transforms;

/// <summary>
/// A transform of your own that a saved model can keep. Implement it next to <see cref="ITransform{TInput, TOutput}"/>.
/// </summary>
/// <remarks>
/// <para>
/// The file holds the class name and the text of <see cref="SaveSettings"/>. Loading never creates an object from that
/// name: after loading a model, create the transform yourself and hand it to <c>AiModelResult.RestoreTransform</c>, which
/// passes it the saved settings.
/// </para>
/// <para><b>For Beginners:</b> A file cannot contain your code, only the numbers your code needs. So you bring the class
/// again, and the file brings its settings.</para>
/// </remarks>
public interface ISavableTransform
{
    /// <summary>Everything the transform needs to work the same way again, as text.</summary>
    /// <returns>The settings, for example as JSON.</returns>
    string SaveSettings();

    /// <summary>Takes over settings that <see cref="SaveSettings"/> wrote.</summary>
    /// <param name="settings">The saved text.</param>
    void LoadSettings(string settings);
}
