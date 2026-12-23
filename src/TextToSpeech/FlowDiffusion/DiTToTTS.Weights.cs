using AiDotNet.ModelLoading;

namespace AiDotNet.TextToSpeech.FlowDiffusion;

/// <summary>
/// Files used to assemble DiTTo-TTS. SpeechT5 and BigVGAN are public upstream checkpoints. The DiTTo authors did not
/// release their DiT, length predictor, or privately obtained CLaM-TTS Mel-VAE; those three paths therefore name
/// safetensors converted to the stable AiDotNet names described by each module's loader.
/// </summary>
public sealed class DiTToCheckpointPaths
{
    /// <summary>The public SpeechT5 checkpoint that supplies the text encoder.</summary>
    public required string SpeechT5 { get; init; }
    /// <summary>The CLaM-TTS Mel-VAE weights, converted to AiDotNet tensor names.</summary>
    public required string MelVae { get; init; }
    /// <summary>The DiTTo diffusion transformer weights, converted to AiDotNet tensor names.</summary>
    public required string DiffusionTransformer { get; init; }
    /// <summary>The latent-length predictor weights, converted to AiDotNet tensor names.</summary>
    public required string LengthPredictor { get; init; }
    /// <summary>The public BigVGAN vocoder checkpoint.</summary>
    public required string BigVgan { get; init; }
}

public partial class DiTToTTS<T>
{
    // Saved with the model, so that a reloaded model still knows whether its frozen parts have trained weights.
    private bool _textEncoderLoaded;
    private bool _melVaeReady;
    [AiDotNet.Attributes.Scratch] private bool _toldOfRandomParts;

    // The diffusion and length stages read the frozen SpeechT5 encoder and Mel-VAE (both pretrained in the paper).
    private void TellOfRandomFrozenParts()
    {
        if (_toldOfRandomParts) return;
        _toldOfRandomParts = true;
        if (!_textEncoderLoaded)
            FrontEnd.FrozenTextEncoder.WarnOfRandomWeights("DiTTo-TTS", "SpeechT5 text encoder", nameof(LoadConvertedWeights), null);
        if (!_melVaeReady)
            FrontEnd.FrozenTextEncoder.WarnOfRandomWeights("DiTTo-TTS", "Mel-VAE", nameof(LoadConvertedWeights),
                $"train it at {nameof(DiTToTrainingStage)}.{nameof(DiTToTrainingStage.MelVaePretraining)}");
    }

    /// <summary>
    /// Loads the public SpeechT5/BigVGAN state and AiDotNet-converted DiTTo/CLaM tensors. This deliberately does not call
    /// the converted files "official": as of the paper publication there is no author-released DiTTo repository or model.
    /// </summary>
    public void LoadConvertedWeights(DiTToCheckpointPaths checkpoints)
    {
        Validation.Guard.NotNull(checkpoints); ThrowIfDisposed(); RequirePaperModel();
        WithWeights(checkpoints.SpeechT5, source => TextEncoder!.LoadHuggingFace(source));
        _textEncoderLoaded = true;
        WithWeights(checkpoints.MelVae, source => MelVae!.Load(source, ""));
        _melVaeReady = true;
        WithWeights(checkpoints.DiffusionTransformer, source => DiffusionTransformer!.Load(source, ""));
        WithWeights(checkpoints.LengthPredictor, source => LengthPredictor!.Load(source, ""));
        WithWeights(checkpoints.BigVgan, source =>
            BigVgan!.LoadTorch(source.WithNames(name => source.Contains(name) ? name : "generator." + name)));
    }

    // A file, or a directory whose *.safetensors files are one state (a later file's tensor wins a shared name), streamed
    // into the component and closed.
    private static void WithWeights(string path, Action<TorchTensorSource> load)
    {
        if (string.IsNullOrWhiteSpace(path)) throw new ArgumentException("A checkpoint path is required.", nameof(path));
        string[] files;
        if (Directory.Exists(path))
        {
            files = Directory.GetFiles(path, "*.safetensors").OrderBy(p => p, StringComparer.Ordinal).ToArray();
            if (files.Length == 0) throw new FileNotFoundException($"No safetensors files were found in {path}.", path);
        }
        else
        {
            if (!File.Exists(path)) throw new FileNotFoundException($"Checkpoint not found: {path}", path);
            files = new[] { path };
        }
        var opened = new List<TorchCheckpointFile>();
        try
        {
            foreach (string file in files) opened.Add(TorchCheckpointFile.Open(file));
            TorchTensorSource source = opened[opened.Count - 1];
            for (int i = opened.Count - 2; i >= 0; i--) source = source.Or(opened[i]);
            load(source);
        }
        finally
        {
            foreach (var file in opened) file.Dispose();
        }
    }
}
