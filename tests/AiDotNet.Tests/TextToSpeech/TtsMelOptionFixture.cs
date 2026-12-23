using System.Reflection;
using AiDotNet.Interfaces;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech.CodecBased;
using AiDotNet.TextToSpeech.FlowDiffusion;
using AiDotNet.TextToSpeech.StyleEmotion;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Observes the options that shape the mel spectrogram a model derives from a recording. The probe's own input is
/// token ids and a finished mel, which these options don't touch.</summary>
internal static class TtsMelOptionFixture
{
    internal static bool Handles<T>(INeuralNetworkModel<T> network, string option) => network switch
    {
        GradTTS<T> or CoMoSpeech<T> or MatchaTTS<T> => option is "MelMinFrequency" or "MelMaxFrequency" or "FftSize",
        F5TTS<T> or E2TTS<T> => option is "MelSpectrogramType" or "FftSize",
        NonAttentiveTacotron<T> => option is "MelMinFrequency" or "MelMaxFrequency" or "MelLogOffset",
        DiTToTTS<T> or CosyVoice2<T> => option is "MelMaxFrequency",
        StyleTTS<T> => option is "MelFilterSampleRate" or "WavePadding",
        StyleTTS2<T> or StyleTTSZS<T> => option is "MelFilterSampleRate",
        _ => false,
    };

    internal static double[] Observe<T>(INeuralNetworkModel<T> network, string option)
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var recording = new Tensor<T>(new[] { 9000 });
        for (int i = 0; i < recording.Length; i++)
            recording[i] = ops.FromDouble(0.4 * Math.Sin(0.02 * i + 1e-4 * i * i) + 0.1 * ((17 * i % 997) / 997.0 - 0.5));
        var sample = new TtsTrainingSample<T> { Tokens = new Tensor<T>(new[] { 1 }), Audio = recording };
        var mel = network switch
        {
            StyleTTS<T> style when option == "WavePadding" => Call<Tensor<T>>(typeof(StyleTTS<T>), "MelOf", style, sample),
            StyleTTS<T> style => style.ComputeMel(recording),
            StyleTTS2<T> style => style.ComputeMel(recording),
            StyleTTSZS<T> style => style.ComputeMel(recording),
            DiTToTTS<T> dit => dit.ComputeMel(recording),
            CosyVoice2<T> cosy => cosy.MelSpectrogram(recording),
            _ => Call<AcousticTargets<T>>(typeof(TtsModelBase<T>), "DeriveAcousticTargets", network, sample).Mel,
        };
        return mel.Shape.ToArray().Select(d => (double)d).Concat(mel.ToArray().Select(ops.ToDouble)).ToArray();
    }

    private static TResult Call<TResult>(Type type, string name, object owner, object argument)
    {
        var method = type.GetMethod(name, BindingFlags.Instance | BindingFlags.NonPublic) ?? throw new MissingMethodException(type.Name, name);
        return method.Invoke(owner, new[] { argument }) is TResult result ? result
            : throw new InvalidOperationException($"{type.Name}.{name} returned nothing.");
    }
}
