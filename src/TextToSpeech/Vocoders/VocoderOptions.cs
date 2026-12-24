using AiDotNet.Models.Options;
using AiDotNet.Onnx;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace AiDotNet.TextToSpeech.Vocoders;

/// <summary>The options every neural vocoder uses: its mel front end, its optimizer and its ONNX session.</summary>
/// <remarks>
/// <para><b>For Beginners:</b> A vocoder turns a mel spectrogram into a waveform. These settings describe the spectrogram
/// it reads and how it learns; the settings of one architecture are on that model's own options class.</para>
/// </remarks>
public class VocoderOptions : ModelOptions, AiDotNet.Models.ISavedOptionsUpgrade
{
    /// <summary>Initializes a new instance with default values.</summary>
    public VocoderOptions() { }

    /// <summary>Initializes a new instance by copying from another instance.</summary>
    /// <param name="other">The options instance to copy from.</param>
    /// <exception cref="ArgumentNullException">Thrown when other is null.</exception>
    public VocoderOptions(VocoderOptions other)
        : base(other ?? throw new ArgumentNullException(nameof(other)))
    {
        SampleRate = other.SampleRate;
        MelChannels = other.MelChannels;
        // A derived hop is the product of strides its own copy constructor restores later, so only the slot is copied.
        _hopSize = other.HopSize;
        FftSize = other.FftSize;
        LearningRate = other.LearningRate;
        WeightDecay = other.WeightDecay;
        OnnxOptions = new OnnxModelOptions(other.OnnxOptions);
    }

    /// <summary>Gets or sets the audio sample rate in Hz.</summary>
    public int SampleRate { get; set; } = 22050;

    /// <summary>Gets or sets the number of mel-spectrogram frequency channels.</summary>
    public int MelChannels { get; set; } = 80;

    /// <summary>Gets or sets the waveform samples per mel frame.</summary>
    public virtual int HopSize { get => _hopSize; set => _hopSize = value; }
    private int _hopSize = 256;

    /// <summary>Gets or sets the FFT size of the mel spectrogram.</summary>
    public int FftSize { get; set; } = 1024;

    /// <summary>Gets or sets the learning rate.</summary>
    public double LearningRate { get; set; } = 1e-4;

    /// <summary>Gets or sets the weight decay.</summary>
    public double WeightDecay { get; set; } = 0.01;

    /// <summary>Gets or sets the ONNX runtime options.</summary>
    public OnnxModelOptions OnnxOptions { get; set; } = new();

    /// <summary>The options added after release 0.236 that decide the layers, as one text, so loading can tell whether the
    /// layers built before still fit the restored options.</summary>
    internal virtual string AddedNetworkSettings => string.Empty;

    // Every vocoder's options held NumDiffusionSteps up to release 0.236, and none has held it since.
    void AiDotNet.Models.ISavedOptionsUpgrade.UpgradeSaved(ICollection<string> savedNames)
    {
        if (savedNames is null) throw new ArgumentNullException(nameof(savedNames));
        if (savedNames.Any(n => n.Equals("NumDiffusionSteps", StringComparison.OrdinalIgnoreCase)))
            UseSettingsOfOlderRelease(new HashSet<string>(savedNames, StringComparer.OrdinalIgnoreCase));
    }

    /// <summary>Sets the options added after release 0.236 to what that release did.</summary>
    /// <param name="savedNames">The settings the file holds.</param>
    private protected virtual void UseSettingsOfOlderRelease(ICollection<string> savedNames)
    {
    }
}

/// <summary>Reads vocoder options, and gives options saved by an older release the settings their network was built and
/// trained with, where a later release added an option whose default is another network.</summary>
internal sealed class SavedVocoderOptionsConverter : JsonConverter
{
    public override bool CanWrite => false;
    public override bool CanConvert(Type objectType) => typeof(VocoderOptions).IsAssignableFrom(objectType);

    /// <summary>Applies <see cref="AiDotNet.Models.ISavedOptionsUpgrade"/> for the settings the file names.</summary>
    internal static void Upgrade(object options, IEnumerable<string> names)
    {
        if (options is AiDotNet.Models.ISavedOptionsUpgrade saved) saved.UpgradeSaved(names.ToList());
    }

    public override object? ReadJson(JsonReader reader, Type objectType, object? existingValue, JsonSerializer serializer)
    {
        if (reader.TokenType == JsonToken.Null) return null;
        var data = JObject.Load(reader);
        var options = existingValue ?? serializer.ContractResolver.ResolveContract(objectType).DefaultCreator?.Invoke()
            ?? throw new JsonSerializationException($"Cannot construct {objectType.FullName} options.");
        using var saved = data.CreateReader();
        serializer.Populate(saved, options);
        Upgrade(options, data.Properties().Select(p => p.Name));
        return options;
    }

    public override void WriteJson(JsonWriter writer, object? value, JsonSerializer serializer)
        => throw new NotSupportedException("Serialization uses the default options contract.");
}
