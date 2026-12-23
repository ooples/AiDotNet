using System.Net.Http;
using System.Text;
using AiDotNet.Audio.Codecs;
using AiDotNet.Helpers;
using Newtonsoft.Json.Linq;

namespace AiDotNet.TextToSpeech.ProprietaryAPI;

/// <summary>A client of the WellSaid Labs text-to-speech API.</summary>
/// <typeparam name="T">The numeric type of the returned waveform.</typeparam>
/// <remarks>
/// <para>Sends <c>POST https://api.wellsaidlabs.com/v1/tts/stream</c> with the <c>X-Api-Key</c> header,
/// <c>Accept: audio/mpeg</c> and <c>{ text, speaker_id[, model] }</c>; the response is MP3, decoded by
/// <see cref="Mp3Decoder"/>, mixed to mono and resampled to the requested rate when needed.</para>
/// <para><b>For Beginners:</b> <c>new WellSaidLabs&lt;float&gt;(new WellSaidLabsOptions { ApiKey = "…" }).Synthesize("Hello")</c>
/// returns the spoken audio.</para>
/// </remarks>
/// <example>
/// <code>
/// // A client of the hosted API: no local model, the service does the synthesis.
/// var tts = new WellSaidLabs&lt;float&gt;(new WellSaidLabsOptions { ApiKey = "your-api-key" });
/// Tensor&lt;float&gt; audio = tts.Synthesize("Hello from WellSaid Labs!");
/// </code>
/// </example>
public class WellSaidLabs<T> : CloudTtsClientBase<T>
{
    /// <summary>Creates the client; a supplied <see cref="HttpClient"/> is used as is and not disposed.</summary>
    public WellSaidLabs(WellSaidLabsOptions? options = null, HttpClient? httpClient = null)
        : base(options ?? new WellSaidLabsOptions(), httpClient)
    {
    }

    private WellSaidLabsOptions Options => (WellSaidLabsOptions)Settings;

    /// <inheritdoc />
    public override string ProviderName => "WellSaid Labs";

    /// <inheritdoc />
    protected override void ValidateConfiguration()
    {
        RequireApiKey();
        if (!TrySpeakerId(out _)) throw new InvalidOperationException("WellSaid Labs needs a speaker id, which is a whole number.");
        RequireSampleRate(8000, 16000, 22050, 24000, 44100, 48000, 96000);
    }

    private bool TrySpeakerId(out int id)
        => int.TryParse(Options.VoiceId, System.Globalization.NumberStyles.None, System.Globalization.CultureInfo.InvariantCulture, out id);

    /// <inheritdoc />
    protected override HttpRequestMessage CreateRequest(string text)
    {
        var o = Options;
        TrySpeakerId(out int speaker);
        var body = new JObject
        {
            ["text"] = text,
            ["speaker_id"] = speaker,
            ["audio_configs"] = new JObject { ["file_format"] = "wav", ["sample_rate"] = o.SampleRate },
        };
        if (!string.IsNullOrWhiteSpace(o.Model)) body["model"] = o.Model;
        var request = new HttpRequestMessage(HttpMethod.Post, $"{BaseUrl("https://api.wellsaidlabs.com")}/v1/tts/stream")
        {
            Content = new StringContent(body.ToString(Newtonsoft.Json.Formatting.None), Encoding.UTF8, "application/json"),
        };
        request.Headers.Add("X-Api-Key", o.ApiKey);
        return request;
    }

    /// <inheritdoc />
    protected override Tensor<T> DecodeAudio(byte[] body, string? mediaType)
    {
        // The API documents only audio/mpeg as its response type, so the bytes decide, not the header.
        if (body.Length >= 4 && body[0] == (byte)'R' && body[1] == (byte)'I' && body[2] == (byte)'F' && body[3] == (byte)'F')
            return FromWav(body);
        var decoded = Mp3Decoder.Decode(body);
        int channels = decoded.Channels, n = decoded.Samples.Length / channels;
        // The decoder's interleaved float frames [n, channels] as T, averaged over the channels.
        var engine = AiDotNet.Tensors.Engines.AiDotNetEngine.Current;
        var interleaved = engine.TensorSlice(
            new Tensor<float>(decoded.Samples, new[] { decoded.Samples.Length }).Cast<T>(), new[] { 0 }, new[] { n * channels });
        var wave = engine.Reshape(
            engine.ReduceMean(engine.Reshape(interleaved, new[] { n, channels }), new[] { 1 }, keepDims: false), new[] { 1, 1, n });
        if (decoded.SampleRate != Settings.SampleRate)
            wave = AudioHelper<T>.Resample(wave, decoded.SampleRate, Settings.SampleRate);
        return Mono(wave);
    }
}
