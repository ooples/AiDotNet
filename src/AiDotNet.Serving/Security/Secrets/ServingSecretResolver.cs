using AiDotNet.Serving.Configuration;
using Microsoft.Extensions.Configuration;

namespace AiDotNet.Serving.Security.Secrets;

/// <summary>
/// Replaces <c>secret://&lt;provider&gt;/&lt;name&gt;</c> references in configuration with the secrets they name.
/// </summary>
/// <remarks>
/// The host resolves once at startup and layers the resolved values over the configuration, so every consumer
/// (options binding, <c>IOptions&lt;T&gt;</c>, direct reads) sees the secret, never the reference. An unknown
/// provider, a malformed reference or a missing secret throws, naming the setting but never a secret value.
/// </remarks>
public sealed class ServingSecretResolver
{
    private readonly Dictionary<string, ISecretProvider> _providers = new(StringComparer.OrdinalIgnoreCase);
    private readonly ServingSecretsOptions _options;

    /// <summary>
    /// Creates a resolver with the built-in providers for <paramref name="options"/> (environment variables, and
    /// files when <see cref="ServingSecretsOptions.FileDirectory"/> is set) plus <paramref name="additionalProviders"/>,
    /// such as a vault. Each scheme may appear once.
    /// </summary>
    public ServingSecretResolver(ServingSecretsOptions options, IEnumerable<ISecretProvider>? additionalProviders = null)
    {
        if (options is null) throw new ArgumentNullException(nameof(options));
        options.Validate($"{ServingSecurityOptions.SectionName}:Secrets");
        _options = options;
        Add(new EnvironmentVariableSecretProvider());
        if (options.FileDirectory is { } directory)
        {
            Add(new FileSecretProvider(directory, options.MaxFileBytes));
        }

        if (additionalProviders is not null)
        {
            foreach (var provider in additionalProviders) Add(provider);
        }
    }

    private void Add(ISecretProvider provider)
    {
        if (provider is null) throw new ArgumentException("A secret provider cannot be null.");
        if (string.IsNullOrWhiteSpace(provider.Scheme))
            throw new ArgumentException("A secret provider needs a scheme.");
        if (!_providers.TryAdd(provider.Scheme, provider))
            throw new ArgumentException($"Two secret providers use the scheme '{provider.Scheme}'.");
    }

    /// <summary>
    /// Returns the resolved value of every setting in <paramref name="configuration"/> that holds a reference, keyed by
    /// its configuration path. When <see cref="ServingSecretsOptions.RequireSecretReferences"/> is on, a literal value
    /// in a secret setting throws.
    /// </summary>
    public IReadOnlyDictionary<string, string?> Resolve(IConfiguration configuration)
    {
        if (configuration is null) throw new ArgumentNullException(nameof(configuration));

        var resolved = new Dictionary<string, string?>(StringComparer.OrdinalIgnoreCase);
        foreach (var pair in configuration.AsEnumerable())
        {
            string? value = pair.Value;
            bool isReference = value is not null && value.StartsWith(ServingSecretsOptions.ReferencePrefix, StringComparison.Ordinal);
            if (isReference && value is not null)
            {
                resolved[pair.Key] = ResolveReference(pair.Key, value);
            }
            else if (_options.RequireSecretReferences && !string.IsNullOrEmpty(value) && IsSecretSetting(pair.Key))
            {
                throw new InvalidOperationException(
                    $"{pair.Key} holds a literal secret, but ServingSecurity:Secrets:RequireSecretReferences is on. " +
                    $"Use a reference such as {ServingSecretsOptions.ReferencePrefix}env/NAME.");
            }
        }

        return resolved;
    }

    private string ResolveReference(string key, string reference)
    {
        string body = reference.Substring(ServingSecretsOptions.ReferencePrefix.Length);
        int slash = body.IndexOf('/');
        if (slash <= 0 || slash == body.Length - 1)
        {
            throw new InvalidOperationException(
                $"{key} holds a malformed secret reference; the form is {ServingSecretsOptions.ReferencePrefix}<provider>/<name>.");
        }

        string scheme = body.Substring(0, slash);
        string name = body.Substring(slash + 1);
        if (!_providers.TryGetValue(scheme, out var provider))
        {
            throw new InvalidOperationException(
                $"{key} refers to the secret provider '{scheme}', which is not configured " +
                $"(available: {string.Join(", ", _providers.Keys.OrderBy(k => k, StringComparer.Ordinal))}).");
        }

        bool found;
        string secret;
        try
        {
            found = provider.TryGetSecret(name, out secret);
        }
        catch (Exception ex) when (ex is not OutOfMemoryException)
        {
            // The provider's own message names a path or a store error, never the secret; the key says which setting.
            throw new InvalidOperationException($"{key} refers to the secret '{scheme}/{name}', which could not be read: {ex.Message}", ex);
        }

        if (!found || string.IsNullOrEmpty(secret))
        {
            throw new InvalidOperationException($"{key} refers to the secret '{scheme}/{name}', which was not found.");
        }

        return secret;
    }

    private static bool IsSecretSetting(string key)
    {
        foreach (string setting in ServingSecretsOptions.SecretSettings)
        {
            if (string.Equals(key, setting, StringComparison.OrdinalIgnoreCase)
                || key.StartsWith(setting + ":", StringComparison.OrdinalIgnoreCase))
            {
                return true;
            }
        }

        return false;
    }
}
