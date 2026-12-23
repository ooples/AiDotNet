using System.Collections.Generic;
using Newtonsoft.Json;

namespace AiDotNet.Serialization;

/// <summary>
/// What a saved result records about its live parts and its deployment settings: plain names, numbers and text.
/// </summary>
internal sealed class SavedResultComponents
{
    /// <summary>
    /// False when the result came from a file written before the parts were recorded, so <see cref="Components"/> cannot
    /// say that nothing is missing.
    /// </summary>
    [JsonProperty]
    internal bool Recorded { get; set; }

    /// <summary>Names of the live parts the result had, which the file does not contain.</summary>
    [JsonProperty]
    internal List<string>? Components { get; set; }

    /// <summary>The library's own LoRA configuration, or null.</summary>
    [JsonProperty]
    internal SavedLoRAConfiguration? LoRA { get; set; }

    /// <summary>One of the library's own fitted text vectorizers, or null.</summary>
    [JsonProperty]
    internal SavedTextVectorizer? TextVectorizer { get; set; }

    /// <summary>The deployment settings as text (<see cref="DeploymentSettingsSerializer"/>).</summary>
    [JsonProperty]
    internal string? DeploymentSettings { get; set; }

    /// <summary>Names of the settings that were left out of <see cref="DeploymentSettings"/>.</summary>
    [JsonProperty]
    internal List<string>? SettingsLeftOut { get; set; }
}

/// <summary>The settings of a <see cref="LoRA.DefaultLoRAConfiguration{T}"/>.</summary>
internal sealed class SavedLoRAConfiguration
{
    [JsonProperty]
    internal int Rank { get; set; }

    [JsonProperty]
    internal double Alpha { get; set; }

    [JsonProperty]
    internal bool FreezeBaseLayer { get; set; }

    /// <summary>A name from <see cref="LoRA.LoRAAdapterNames"/>.</summary>
    [JsonProperty]
    internal string? Adapter { get; set; }
}
