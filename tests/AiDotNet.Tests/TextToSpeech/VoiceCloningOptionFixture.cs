using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.VoiceCloning;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Observes which reference recordings a voice-cloning model accepts.</summary>
internal static class VoiceCloningOptionFixture
{
    internal static bool Handles(string option) => option == nameof(CosyVoiceFamilyOptions.MinReferenceDurationSec);

    internal static void PrepareOptions(object options)
    {
        if (options is CosyVoiceFamilyOptions cosy) cosy.MinReferenceDurationSec = 0.1;
        if (options is SeedTTSOptions seed) seed.MinReferenceDurationSec = 0.1;
        if (options is VALLEXOptions vallEX) vallEX.MinReferenceDurationSec = 0.1;
        if (options is OpenVoiceOptions openVoice) openVoice.MinReferenceDurationSec = 0.1;
        if (options is OpenVoiceV2Options openVoice2) openVoice2.MinReferenceDurationSec = 0.1;
        if (options is MetaVoice1BOptions metaVoice) metaVoice.MinReferenceDurationSec = 0.1;
    }

    /// <summary>How many of five recordings between 0.06 and 0.21 seconds the model takes, or null for another model.</summary>
    internal static long? Observe<T>(AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network)
    {
        (int rate, Action<Tensor<T>> clone) = network switch
        {
            CosyVoiceBase<T> cosy => (((CosyVoiceFamilyOptions)cosy.GetOptions()).SampleRate, a => cosy.ExtractSpeakerEmbedding(a)),
            SeedTTS<T> seed => (((SeedTTSOptions)seed.GetOptions()).SampleRate, a => seed.ExtractSpeakerEmbedding(a)),
            OpenVoice<T> openVoice => (((OpenVoiceOptions)openVoice.GetOptions()).SampleRate, a => openVoice.ExtractSpeakerEmbedding(a)),
            OpenVoiceV2<T> openVoice2 => (((OpenVoiceV2Options)openVoice2.GetOptions()).SampleRate, a => openVoice2.ExtractSpeakerEmbedding(a)),
            MetaVoice1B<T> metaVoice => (((MetaVoice1BOptions)metaVoice.GetOptions()).ReferenceSampleRate, a => metaVoice.SynthesizeWithVoice("hello", a)),
            // Without a transcript a long enough recording fails on the transcript instead.
            VALLEX<T> vallEX => (((VALLEXOptions)vallEX.GetOptions()).SampleRate, a => vallEX.SynthesizeWithVoice("hello", " ", a)),
            _ => (0, (Action<Tensor<T>>)(_ => { })),
        };
        if (rate == 0) return null;
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        long accepted = 0;
        foreach (double seconds in new[] { 0.06, 0.09, 0.11, 0.16, 0.21 })
        {
            var audio = new Tensor<T>(new[] { (int)(seconds * rate) });
            for (int i = 0; i < audio.Length; i++) audio[i] = ops.FromDouble(0.3 * Math.Sin(i * 0.17));
            try
            {
                clone(audio);
                accepted++;
            }
            catch (ArgumentException error) when (error.ParamName == "referenceAudio") { }
            catch (ArgumentException error) when (error.ParamName == "referenceText") { accepted++; }
        }
        return accepted;
    }
}
