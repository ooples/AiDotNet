using System.Text;
using System.Text.RegularExpressions;

namespace AiDotNet.Serving.Security.Secrets;

/// <summary>
/// A source of secret values, addressed from configuration as <c>secret://&lt;Scheme&gt;/&lt;name&gt;</c>.
/// </summary>
/// <remarks>
/// <para>
/// Implement this to plug in a vault (Azure Key Vault, HashiCorp Vault, AWS Secrets Manager and so on) and pass it
/// to <see cref="Program.Run"/> (or to <see cref="ServingSecretResolver"/>). Environment variables (<c>env</c>) and
/// files (<c>file</c>) are built in.
/// </para>
/// <para>
/// A provider returns <c>false</c> when it has no secret under the name; the resolver then stops the host with an
/// error naming the configuration key. A provider must never return a placeholder or an empty default instead: a
/// missing signing key has to fail closed.
/// </para>
/// </remarks>
public interface ISecretProvider
{
    /// <summary>Gets the scheme this provider answers for (the <c>&lt;Scheme&gt;</c> in a reference), lowercase.</summary>
    string Scheme { get; }

    /// <summary>Looks up the secret named <paramref name="name"/>.</summary>
    /// <param name="name">The name after the scheme in the reference.</param>
    /// <param name="value">The secret, when found.</param>
    /// <returns>Whether the secret was found.</returns>
    bool TryGetSecret(string name, out string value);
}

/// <summary>
/// Reads secrets from environment variables: <c>secret://env/STRIPE_SECRET_KEY</c>.
/// </summary>
internal sealed class EnvironmentVariableSecretProvider : ISecretProvider
{
    private static readonly Regex NamePattern = new("^[A-Za-z_][A-Za-z0-9_]*$", RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1));

    /// <inheritdoc/>
    public string Scheme => "env";

    /// <inheritdoc/>
    public bool TryGetSecret(string name, out string value)
    {
        value = string.Empty;
        if (string.IsNullOrEmpty(name) || !NamePattern.IsMatch(name))
        {
            return false;
        }

        string? found = Environment.GetEnvironmentVariable(name);
        if (string.IsNullOrEmpty(found))
        {
            return false;
        }

        value = found;
        return true;
    }
}

/// <summary>
/// Reads secrets from files in one directory: <c>secret://file/jwt-signing-key</c> reads
/// <c>&lt;directory&gt;/jwt-signing-key</c>. This is the layout of Docker and Kubernetes secrets
/// (<c>/run/secrets</c>, a mounted Secret volume).
/// </summary>
/// <remarks>
/// Names are single file names (letters, digits, <c>.</c>, <c>_</c>, <c>-</c>, not starting with <c>.</c>), so a
/// reference cannot leave the directory. One trailing line break is removed, as files written by <c>echo</c> or
/// editors end with one. Files larger than the configured limit are refused.
/// </remarks>
internal sealed class FileSecretProvider : ISecretProvider
{
    private static readonly Regex NamePattern = new("^[A-Za-z0-9_-][A-Za-z0-9._-]*$", RegexOptions.CultureInvariant, TimeSpan.FromSeconds(1));

    private readonly string _directory;
    private readonly int _maxBytes;

    /// <summary>Creates a provider for the files in <paramref name="directory"/>.</summary>
    /// <param name="directory">The directory holding one file per secret.</param>
    /// <param name="maxBytes">The largest secret file accepted, in bytes.</param>
    public FileSecretProvider(string directory, int maxBytes)
    {
        if (string.IsNullOrWhiteSpace(directory))
        {
            throw new ArgumentException("The secrets directory must be set.", nameof(directory));
        }

        if (maxBytes < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(maxBytes), "The size limit must be at least one byte.");
        }

        _directory = Path.GetFullPath(directory);
        _maxBytes = maxBytes;
    }

    /// <inheritdoc/>
    public string Scheme => "file";

    /// <inheritdoc/>
    public bool TryGetSecret(string name, out string value)
    {
        value = string.Empty;
        if (string.IsNullOrEmpty(name) || !NamePattern.IsMatch(name))
        {
            return false;
        }

        string path = Path.GetFullPath(Path.Combine(_directory, name));
        if (!string.Equals(Path.GetDirectoryName(path), _directory.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar), StringComparison.Ordinal)
            || !File.Exists(path))
        {
            return false;
        }

        var info = new FileInfo(path);
        if (info.Length > _maxBytes)
        {
            throw new InvalidOperationException(
                $"The secret file '{name}' is {info.Length} bytes; the limit (ServingSecurity:Secrets:MaxFileBytes) is {_maxBytes}.");
        }

        string text = File.ReadAllText(path, Encoding.UTF8);
        if (text.EndsWith("\r\n", StringComparison.Ordinal))
        {
            text = text.Substring(0, text.Length - 2);
        }
        else if (text.EndsWith("\n", StringComparison.Ordinal))
        {
            text = text.Substring(0, text.Length - 1);
        }

        if (text.Length == 0)
        {
            return false;
        }

        value = text;
        return true;
    }
}
