namespace AiDotNet.Models.Options;

/// <summary>
/// Settings of the SAINT risk model.
/// </summary>
/// <typeparam name="T">The numeric type.</typeparam>
/// <remarks>
/// <para>
/// <b>For Beginners:</b> The risk settings are here; the network's own settings, with your categorical columns, are in
/// <see cref="Network"/>.
/// </para>
/// </remarks>
public class SAINTRiskOptions<T> : QuantileRiskOptions<T>
{
    /// <summary>Initializes the settings with their defaults.</summary>
    public SAINTRiskOptions()
    {
    }

    /// <summary>Copies every setting of another instance.</summary>
    /// <param name="other">The settings to copy.</param>
    public SAINTRiskOptions(SAINTRiskOptions<T> other) : base(other)
    {
        Network = other.Network.Clone();
    }

    /// <summary>Gets or sets the settings of the network and of its optimizer.</summary>
    /// <value>The defaults of the paper and its authors' code.</value>
    public SAINTOptions<T> Network { get; set; } = new();

    private protected override TabularNetworkOptions? NetworkSettings => Network;
}
