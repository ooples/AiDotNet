using System;
using System.Linq;

namespace AiDotNet.Tests.TextToSpeech;

/// <summary>Symbol tables for test models whose text embedding is smaller than the official one.</summary>
internal static class TinyTextTable
{
    private const string Characters = " abcdefghijklmnopqrstuvwxyz.,!?'";

    /// <summary>A table of <paramref name="count"/> symbols: the space, letters and punctuation, then symbols no text has.</summary>
    internal static string[] Letters(int count) => Enumerable.Range(0, count)
        .Select(i => i < Characters.Length ? Characters[i].ToString() : $"<{i}>").ToArray();

    /// <summary>Keeps a test's own table as long as its embedding, and the embedding as long as the blank needs.</summary>
    internal static void Reconcile(object options, string option)
    {
        if (options is not AiDotNet.TextToSpeech.TtsModelOptions tts) return;
        var symbols = options.GetType().GetProperty("TextSymbols");
        if (option == "VocabSize" && tts.VocabSize > 0 && symbols?.GetValue(options) is string[] table && table.Length != tts.VocabSize)
            symbols.SetValue(options, Letters(tts.VocabSize));
        if (option == "AddBlank" && options is AiDotNet.TextToSpeech.Classic.GlowTTSOptions or AiDotNet.TextToSpeech.Classic.GradTTSOptions
            or AiDotNet.TextToSpeech.FlowDiffusion.CoMoSpeechOptions)
            tts.VocabSize += options.GetType().GetProperty(option)?.GetValue(options) is true ? 1 : -1;
    }
}
