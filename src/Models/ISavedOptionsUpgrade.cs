namespace AiDotNet.Models;

/// <summary>Options that recognise a file saved by an older release and take over the settings that release used but did not
/// store, because it had no option for them.</summary>
internal interface ISavedOptionsUpgrade
{
    /// <summary>Called after the saved settings have been applied.</summary>
    /// <param name="savedNames">The names of every setting in the file, including those that no longer exist.</param>
    void UpgradeSaved(ICollection<string> savedNames);
}
