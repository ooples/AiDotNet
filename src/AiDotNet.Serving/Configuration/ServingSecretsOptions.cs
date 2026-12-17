namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Where the serving host reads its secrets from (<c>ServingSecurity:Secrets</c>).
/// </summary>
/// <remarks>
/// <para>
/// Any configuration value may be a secret reference, <c>secret://&lt;provider&gt;/&lt;name&gt;</c>, instead of the
/// secret itself. References are resolved once at startup, before any setting is read: <c>secret://env/NAME</c>
/// reads an environment variable and <c>secret://file/name</c> reads a file in <see cref="FileDirectory"/>. A
/// reference that cannot be resolved stops the host with an error naming the setting; it never falls back to an
/// empty value.
/// </para>
/// <para>
/// <b>Rotation.</b> Every verification secret accepts a current value plus previous values that are still accepted
/// while clients move over: <c>ServingSecurity:JwtAuthentication:PreviousSigningKeys</c>,
/// <c>ServingSecurity:ApiKeys:HmacSecrets</c> (newest first) and <c>Stripe:PreviousWebhookSigningSecrets</c>. To
/// rotate, add the new secret as the current one, move the old one to the previous list, restart, and remove it from
/// the list once nothing signed with it is in flight.
/// </para>
/// </remarks>
public sealed class ServingSecretsOptions
{
    /// <summary>The reference prefix: <c>secret://</c>.</summary>
    public const string ReferencePrefix = "secret://";

    /// <summary>The settings that hold secrets, checked by <see cref="RequireSecretReferences"/>.</summary>
    public static readonly IReadOnlyList<string> SecretSettings = new[]
    {
        "ServingSecurity:JwtAuthentication:SigningKey",
        "ServingSecurity:JwtAuthentication:PreviousSigningKeys",
        "ServingSecurity:ApiKeys:HmacSecrets",
        "Stripe:SecretKey",
        "Stripe:WebhookSigningSecret",
        "Stripe:PreviousWebhookSigningSecrets"
    };

    /// <summary>
    /// Gets or sets the directory the <c>file</c> provider reads (for example <c>/run/secrets</c>). When null, the
    /// <c>file</c> provider is off and <c>secret://file/...</c> references fail.
    /// </summary>
    public string? FileDirectory { get; set; }

    /// <summary>Gets or sets the largest secret file the <c>file</c> provider accepts, in bytes (default 64 KiB).</summary>
    public int MaxFileBytes { get; set; } = 64 * 1024;

    /// <summary>
    /// Gets or sets whether every setting in <see cref="SecretSettings"/> must be a reference rather than a literal
    /// value (default <c>false</c>). Turn it on in production so a secret pasted into <c>appsettings.json</c> stops
    /// the host instead of shipping.
    /// </summary>
    public bool RequireSecretReferences { get; set; }

    /// <summary>
    /// Validates these settings and throws <see cref="InvalidOperationException"/> naming the first invalid one.
    /// </summary>
    /// <param name="configurationPath">The configuration path used in error messages.</param>
    public void Validate(string configurationPath)
    {
        if (string.IsNullOrWhiteSpace(configurationPath))
        {
            configurationPath = $"{ServingSecurityOptions.SectionName}:Secrets";
        }

        if (FileDirectory is not null && string.IsNullOrWhiteSpace(FileDirectory))
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(FileDirectory)} cannot be blank; omit it to turn the file provider off.");
        }

        if (MaxFileBytes < 1 || MaxFileBytes > 16 * 1024 * 1024)
        {
            throw new InvalidOperationException($"{configurationPath}:{nameof(MaxFileBytes)} must be between 1 and 16 MiB.");
        }
    }
}
