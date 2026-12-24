namespace AiDotNet.Helpers;

/// <summary>
/// Checks a file or folder that an option names, just before it is opened.
/// </summary>
/// <remarks>
/// <para>
/// A model keeps its options when it is saved. On another computer, a path among them often names a place that does not exist
/// there. The errors of this class say which option to set, which an error from the file system cannot.
/// </para>
/// </remarks>
internal static class OptionPath
{
    /// <summary>Returns <paramref name="path"/> if it is a file on this computer.</summary>
    /// <param name="path">The value of the option.</param>
    /// <param name="option">The option, such as "LISAOptions.TokenizerPath".</param>
    /// <exception cref="FileNotFoundException">Thrown if there is no such file.</exception>
    internal static string RequireFile(string? path, string option)
    {
        string given = RequireGiven(path, option, "a file");
        return File.Exists(given) ? given : throw new FileNotFoundException(Missing(given, option, "file"), given);
    }

    /// <summary>Returns <paramref name="path"/> if it is a folder on this computer.</summary>
    /// <param name="path">The value of the option.</param>
    /// <param name="option">The option, such as "MedCLIPOptions.TokenizerDirectory".</param>
    /// <exception cref="DirectoryNotFoundException">Thrown if there is no such folder.</exception>
    internal static string RequireDirectory(string? path, string option)
    {
        string given = RequireGiven(path, option, "a folder");
        return Directory.Exists(given) ? given : throw new DirectoryNotFoundException(Missing(given, option, "folder"));
    }

    /// <summary>Returns <paramref name="path"/> if it is a file or a folder on this computer.</summary>
    /// <param name="path">The value of the option.</param>
    /// <param name="option">The option, such as "FinancialBertEncoderOptions.PretrainedModelPath".</param>
    /// <exception cref="FileNotFoundException">Thrown if there is neither.</exception>
    internal static string RequireFileOrDirectory(string? path, string option)
    {
        string given = RequireGiven(path, option, "a file or folder");
        return File.Exists(given) || Directory.Exists(given)
            ? given
            : throw new FileNotFoundException(Missing(given, option, "file or folder"), given);
    }

    private static string RequireGiven(string? path, string option, string kind) =>
        path is { } given && !string.IsNullOrWhiteSpace(given)
            ? given
            : throw new InvalidOperationException($"{option} is empty. Set it to {kind} on this computer.");

    private static string Missing(string path, string option, string kind) =>
        $"{option} is '{path}', but there is no such {kind} on this computer. Set the option to its place here. " +
        "If the model was saved on another computer, the path is the one used there.";
}
