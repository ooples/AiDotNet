namespace AiDotNet.Serving.Configuration;

/// <summary>
/// Configuration options for Stripe payment integration.
/// </summary>
public class StripeOptions
{
    /// <summary>
    /// Gets or sets the Stripe secret API key.
    /// </summary>
    public string SecretKey { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the Stripe webhook signing secret for signature verification.
    /// </summary>
    public string WebhookSigningSecret { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets webhook signing secrets that are still accepted during a rotation (Stripe lets an endpoint have
    /// an old and a new secret for a while). Events are verified against <see cref="WebhookSigningSecret"/> first.
    /// Remove a secret once Stripe stops signing with it.
    /// </summary>
    public List<string> PreviousWebhookSigningSecrets { get; set; } = new();

    /// <summary>The non-empty webhook secrets in the order they are tried: current first, then previous.</summary>
    internal IEnumerable<string> WebhookSecrets()
    {
        if (!string.IsNullOrWhiteSpace(WebhookSigningSecret))
        {
            yield return WebhookSigningSecret;
        }

        foreach (string previous in PreviousWebhookSigningSecrets ?? new List<string>())
        {
            if (!string.IsNullOrWhiteSpace(previous))
            {
                yield return previous;
            }
        }
    }

    /// <summary>
    /// Gets or sets the Stripe Price ID for Pro tier monthly subscription.
    /// </summary>
    public string ProPriceId { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the Stripe Price ID for Pro tier annual subscription.
    /// </summary>
    public string ProAnnualPriceId { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the Stripe Price ID for Enterprise tier subscription.
    /// </summary>
    public string EnterprisePriceId { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the URL to redirect to after a successful checkout.
    /// </summary>
    public string SuccessUrl { get; set; } = string.Empty;

    /// <summary>
    /// Gets or sets the URL to redirect to after a cancelled checkout.
    /// </summary>
    public string CancelUrl { get; set; } = string.Empty;
}
