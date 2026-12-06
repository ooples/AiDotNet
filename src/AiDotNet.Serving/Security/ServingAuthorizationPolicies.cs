namespace AiDotNet.Serving.Security;

/// <summary>
/// Names of the serving authorization policies.
/// </summary>
/// <remarks>
/// Administrators (Admin API-key scope or the configured admin claim) pass every policy. Other API keys pass a scope
/// policy only when they carry that scope. JWT callers get the scopes of their tier, unless the token names scopes.
/// </remarks>
public static class ServingAuthorizationPolicies
{
    /// <summary>Administrative operations: API keys, licenses, loading and unloading models.</summary>
    public const string Admin = "Serving.Admin";

    /// <summary>Inference, generation, embeddings and model listing (<see cref="ApiKeyScopes.Inference"/>).</summary>
    public const string Inference = "Serving.Scope.Inference";

    /// <summary>Federated learning runs (<see cref="ApiKeyScopes.Federated"/>).</summary>
    public const string Federated = "Serving.Scope.Federated";

    /// <summary>Model and run artifact downloads (<see cref="ApiKeyScopes.ArtifactDownload"/>).</summary>
    public const string ArtifactDownload = "Serving.Scope.ArtifactDownload";

    /// <summary>Artifact decryption key release (<see cref="ApiKeyScopes.ArtifactKeyRelease"/>).</summary>
    public const string ArtifactKeyRelease = "Serving.Scope.ArtifactKeyRelease";
}
