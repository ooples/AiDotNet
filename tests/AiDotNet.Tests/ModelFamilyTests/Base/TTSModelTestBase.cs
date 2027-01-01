using System;
using AiDotNet.Interfaces;
using AiDotNet.Tensors;
using Xunit;
using System.Threading.Tasks;
using AiDotNet.Tensors.Helpers;
using AiDotNet.TextToSpeech.Interfaces;

namespace AiDotNet.Tests.ModelFamilyTests.Base;

/// <summary>
/// Base test class for text-to-speech models (acoustic models, vocoders, end-to-end TTS).
/// Inherits all NN invariant tests and adds TTS-specific invariants: different input produces
/// different output, output is non-empty and bounded, and repeated synthesis is identical.
/// </summary>
/// <remarks>
/// The inherited invariants drive <c>Predict</c>, which runs the layer stack front to back. A text-to-speech
/// model's public entry point is <see cref="ITtsModel{T}.Synthesize"/>, which splits that stack into an
/// encoder and a decoder around the model's own variance or alignment logic. The two paths share no
/// code past the layers, so the <c>Synthesize</c> invariants below are what catch a broken split: all
/// thirteen classic acoustic models threw on every call to it (#2091) while every <c>Predict</c>
/// invariant passed.
/// </remarks>
public abstract class TTSModelTestBase<T> : NeuralNetworkModelTestBase<T>
{
    /// <summary>Creates the model under test.</summary>
    protected abstract INeuralNetworkModel<T> CreateTtsNetwork();

    /// <summary>
    /// Creates the model and, when its paper synthesizes in a given voice (AdaSpeech reads a speaker and a reference
    /// recording, Chen et al. 2021 §3), gives it one: speaker 0, language 0, a smooth reference mel spectrogram and a
    /// one-second reference waveform. Every
    /// inherited invariant then exercises the model's real inference path instead of a voice-less refusal.
    /// </summary>
    protected sealed override INeuralNetworkModel<T> CreateNetwork()
    {
        var network = CreateTtsNetwork();
        PrepareVoice(network);
        return network;
    }

    protected override void PrepareRebuiltNetwork(INeuralNetworkModel<T> network)
    {
        base.PrepareRebuiltNetwork(network);
        PrepareVoice(network);
    }

    private void PrepareVoice(INeuralNetworkModel<T> network)
    {
        if (network is AiDotNet.TextToSpeech.TtsModelBase<T> tts
            && (tts.SynthesisVoiceRequirement != AiDotNet.TextToSpeech.TtsSupervision.None
                || network is AiDotNet.TextToSpeech.Latest.KaniTTS2<T>)
            && tts.Voice is null)
        {
            int melChannels = tts.MelChannels;
            int referenceFrames = VoiceReferenceFrames;
            var reference = new Tensor<T>(new[] { referenceFrames, melChannels });
            var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
            for (int f = 0; f < referenceFrames; f++)
                for (int c = 0; c < melChannels; c++)
                    reference[f, c] = ops.FromDouble(Math.Sin(0.37 * f + 0.21 * c));
            // A second of a two-tone waveform at the model's rate, for models whose speaker encoder reads audio (YourTTS).
            int samples = Math.Max(1, tts.SampleRate);
            var recording = new Tensor<T>(new[] { samples });
            for (int i = 0; i < samples; i++)
                recording[i] = ops.FromDouble(0.4 * Math.Sin(2 * Math.PI * 180.0 * i / samples) + 0.2 * Math.Sin(2 * Math.PI * 470.0 * i / samples));
            tts.Voice = new AiDotNet.TextToSpeech.TtsVoice<T>
            {
                SpeakerId = 0,
                Reference = reference,
                ReferenceAudio = recording,
                LanguageId = 0,
                Description = SyntheticDescription(),
            };
        }
    }

    /// <summary>Frames of the voice's reference mel spectrogram (12; a style encoder that pools by 16 needs more).</summary>
    protected virtual int VoiceReferenceFrames => 12;

    /// <inheritdoc />
    protected override bool UsesPlainTensorPairTraining(INeuralNetworkModel<T> network)
        => network is not AiDotNet.TextToSpeech.TtsModelBase<T> { TrainsOnSampleObjective: true };

    /// <inheritdoc />
    protected override async Task<bool> TryCheckSampleObjectiveModelThroughBuilderAsync(
        AiDotNet.NeuralNetworks.NeuralNetworkBase<T> created, Random rng, string testMethod)
    {
        if (created is not AiDotNet.TextToSpeech.TtsModelBase<T> tts || !tts.TrainsOnSampleObjective)
            return false;

        int[] inputShape = EffectiveInputShape;
        int[] outputShape = ShapeCheckedOutputShape;
        var probe = CreateRandomTensor(inputShape, rng);
        const int sampleCount = 2;
        var samples = new AiDotNet.TextToSpeech.TtsTrainingSample<T>[sampleCount];
        for (int i = 0; i < sampleCount; i++)
        {
            var input = i == 0 ? probe : CreateRandomTensor(inputShape, rng);
            var target = CreateLossCompatibleTarget(created, outputShape, rng);
            samples[i] = SyntheticSupervision(input, target, tts);
        }

        await ModelLifecycleGate.CheckSampleObjectiveModelThroughBuilderAsync(
            GetType(), testMethod, () => (AiDotNet.NeuralNetworks.NeuralNetworkBase<T>)CreateNetwork(), samples, probe);
        return true;
    }

    /// <summary>
    /// Trains a model whose paper needs supervision a token/mel pair does not carry (FastSpeech 2's forced-alignment
    /// durations) through its typed entry point, with synthetic supervision consistent with the fixture's target:
    /// durations spread evenly so they sum to the target's frame count, a smooth pitch contour in the speaking range,
    /// and the frame energy of the target spectrogram.
    /// </summary>
    protected override void TrainOn(INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> target)
    {
        if (network is AiDotNet.TextToSpeech.TtsModelBase<T> tts
            && tts.TrainsOnSampleObjective)
        {
            tts.Train(SyntheticSupervision(input, target, tts));
            return;
        }
        base.TrainOn(network, input, target);
    }

    /// <summary>
    /// Measures a model trained through its typed entry point on the objective it was trained on, with the same
    /// synthetic supervision <see cref="TrainOn"/> gives it. Its prediction length follows its own predicted durations,
    /// so comparing a prediction with a fixed-length target would measure nothing.
    /// </summary>
    protected override double MeasureLoss(INeuralNetworkModel<T> network, Tensor<T> input, Tensor<T> output, Tensor<T> target)
    {
        if (network is AiDotNet.TextToSpeech.TtsModelBase<T> tts
            && tts.TrainsOnSampleObjective)
            return ConvertToDouble(tts.EvaluateTrainingObjective(SyntheticSupervision(input, target, tts)));
        return base.MeasureLoss(network, input, output, target);
    }

    /// <inheritdoc />
    /// <remarks>A model measured on its typed objective (<see cref="MeasureLoss"/>) re-estimates its BatchNorm statistics on
    /// that objective's forward pass, over the same synthetic supervision.</remarks>
    protected override void RunRecalibrationPass(AiDotNet.NeuralNetworks.NeuralNetworkBase<T> network, Tensor<T> input, Tensor<T>? target)
    {
        if (target is not null && network is AiDotNet.TextToSpeech.TtsModelBase<T> tts
            && tts.TrainsOnSampleObjective)
        {
            tts.EvaluateTrainingObjective(SyntheticSupervision(input, target, tts));
            return;
        }
        base.RunRecalibrationPass(network, input, target);
    }

    /// <summary>A short description as token ids, small enough for any description vocabulary (Parler-TTS's Flan-T5).</summary>
    private static Tensor<T> SyntheticDescription()
    {
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        var description = new Tensor<T>(new[] { 6 });
        for (int i = 0; i < 6; i++) description[i] = ops.FromDouble(2 + 3 * i % 7);
        return description;
    }

    /// <summary>
    /// A waveform target long enough for every token to own a frame. The target is often the untrained model's own
    /// prediction, whose length follows predicted durations that may total fewer frames than the text has tokens (a
    /// NaturalSpeech durator rounds the summed continuous durations), which alignment search cannot align; the waveform
    /// is repeated until it reaches one hop per token.
    /// </summary>
    private static Tensor<T> AtLeastOneHopPerToken(Tensor<T> audio, int tokenCount, int hop)
    {
        int needed = tokenCount * Math.Max(1, hop);
        if (audio.Length >= needed || audio.Length == 0) return audio;
        var longer = new Tensor<T>(new[] { needed });
        for (int i = 0; i < needed; i++) longer[i] = audio[i % audio.Length];
        return longer;
    }

    /// <summary>Aligned acoustic/codec frames represented by a waveform target.</summary>
    protected virtual int WaveformSupervisionFrameCount(AiDotNet.TextToSpeech.TtsModelBase<T> network, Tensor<T> recording)
        => Math.Max(1, recording.Length / Math.Max(1, network.HopSize));

    protected virtual AiDotNet.TextToSpeech.TtsTrainingSample<T> SyntheticSupervision(Tensor<T> tokens, Tensor<T> target,
        AiDotNet.TextToSpeech.TtsModelBase<T>? network = null)
    {
        int frames = target.Rank >= 2 ? target.Shape[target.Rank - 2] : target.Length;
        int channels = target.Rank >= 2 ? target.Shape[target.Rank - 1] : 1;
        int tokenCount = tokens.Length;
        var mel = new Tensor<T>(new[] { frames, channels }, target.ToVector());
        int minRequiredFrames = network?.GetOptions() is AiDotNet.TextToSpeech.StyleEmotion.StyleTtsBaseOptions styleOpts
            ? Math.Max(0, styleOpts.MinTrainingFrames + 2)
            : 0;
        if (target.Rank >= 2 && frames > 0 && network is not null
            && ((frames < tokenCount && (network.TrainingSupervision & AiDotNet.TextToSpeech.TtsSupervision.Durations) != 0)
                || frames < minRequiredFrames))
        {
            // An untrained duration predictor can emit a single mel frame for a whole utterance, and StyleTTS
            // skips utterances shorter than MinTrainingFrames. Repeat the supplied frames so every synthetic
            // sample reaches the model's training step.
            frames = Math.Max(frames, Math.Max(tokenCount, minRequiredFrames));
            mel = new Tensor<T>(new[] { frames, channels });
            for (int i = 0; i < mel.Length; i++)
                mel[i] = target[i % target.Length];
        }
        int minTokensOrFrames = Math.Max(tokenCount, minRequiredFrames);
        var recording = network is not null && target.Rank == 1
            ? AtLeastOneHopPerToken(target, minTokensOrFrames, network.HopSize) : null;

        // A model that reads codec tokens and durations of a waveform target (NaturalSpeech 2) counts its durations and
        // pitch in codec frames, one per hop, not in samples.
        int alignedFrames = recording is not null && network is not null
            ? WaveformSupervisionFrameCount(network, recording) : frames;
        var durations = new int[tokenCount];
        for (int i = 0; i < tokenCount; i++) durations[i] = alignedFrames / tokenCount + (i < alignedFrames % tokenCount ? 1 : 0);

        var pitch = new double[alignedFrames];
        for (int f = 0; f < alignedFrames; f++) pitch[f] = 150.0 + 50.0 * Math.Sin(2 * Math.PI * f / Math.Max(1, alignedFrames));
        var energy = new double[frames];
        // A log-magnitude linear spectrogram for models whose post-net predicts one (Tacotron): smooth in frequency,
        // following the target's frame-to-frame changes through its mean.
        AiDotNet.Tensors.LinearAlgebra.Tensor<T>? linear = null;
        if (network is not null && (network.TrainingSupervision & AiDotNet.TextToSpeech.TtsSupervision.Recording) != 0)
        {
            int bins = network.LinearSpectrogramBins;
            linear = new AiDotNet.Tensors.LinearAlgebra.Tensor<T>(new[] { frames, bins });
            var linOps = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
            for (int f = 0; f < frames; f++)
            {
                double level = 0;
                for (int c = 0; c < channels; c++) level += linOps.ToDouble(mel[f, c]) / channels;
                for (int k = 0; k < bins; k++) linear[f, k] = linOps.FromDouble(level - 2.0 * k / bins);
            }
        }
        var ops = AiDotNet.Tensors.Helpers.MathHelper.GetNumericOperations<T>();
        for (int f = 0; f < frames; f++)
        {
            double sum = 0;
            for (int c = 0; c < channels; c++)
            {
                double magnitude = Math.Exp(Math.Min(5.0, ops.ToDouble(mel[f, c])));
                sum += magnitude * magnitude;
            }
            energy[f] = Math.Min(Math.Sqrt(sum), 600.0);
        }

        // Codec tokens for models that generate them (Pheme): one code per codebook per frame, a deterministic function of
        // the target so a memorization task has something consistent to learn.
        Tensor<T>? codecTokens = null;
        Tensor<T>? speakerRecording = null;
        Tensor<T>? promptCodecTokens = null;
        if (network is not null && (network.TrainingSupervision & AiDotNet.TextToSpeech.TtsSupervision.CodecTokens) != 0)
        {
            int codebooks = network.CodecTokenCodebooks, vocabulary = network.CodecTokenVocabulary;
            // A waveform target [samples] holds one codec frame per hop; a frame-shaped target one per row.
            int codecFrames = target.Rank >= 2 ? frames : Math.Max(1, target.Length / Math.Max(1, network.HopSize));
            bool repeatedCodecFrames = network is AiDotNet.TextToSpeech.Latest.KaniTTSBase<T>;
            if (repeatedCodecFrames) codecFrames = Math.Max(2, codecFrames);
            codecTokens = new Tensor<T>(new[] { codecFrames, codebooks });
            for (int f = 0; f < codecFrames; f++)
            {
                // Kani's training pipeline removes repeated frames; exercise that policy with adjacent duplicates.
                int patternFrame = repeatedCodecFrames ? f / 2 : f;
                double level = 0;
                for (int c = 0; c < channels; c++) level += Math.Abs(ops.ToDouble(mel[patternFrame, c]));
                for (int q = 0; q < codebooks; q++)
                    codecTokens[f, q] = ops.FromDouble(((int)(level * 997) + 31 * q + 7 * patternFrame) % vocabulary);
            }
        }
        if (network is not null && (network.TrainingSupervision & AiDotNet.TextToSpeech.TtsSupervision.PromptCodecTokens) != 0)
        {
            // Another "utterance of the same speaker": half as many frames, a different deterministic code pattern.
            int codebooks = network.CodecTokenCodebooks, vocabulary = network.CodecTokenVocabulary;
            // Sized from the codec tokens (a waveform target counts samples, not frames).
            int promptFrames = Math.Max(2, (codecTokens?.Shape[0] ?? frames) / 2);
            promptCodecTokens = new Tensor<T>(new[] { promptFrames, codebooks });
            for (int f = 0; f < promptFrames; f++)
                for (int q = 0; q < codebooks; q++)
                    promptCodecTokens[f, q] = ops.FromDouble((13 * f + 5 * q + 3) % vocabulary);
        }
        if (network is not null && ((network.TrainingSupervision & AiDotNet.TextToSpeech.TtsSupervision.ReferenceRecording) != 0
            || network is AiDotNet.TextToSpeech.Latest.KaniTTS2<T>))
        {
            // The same one-second two-tone waveform CreateNetwork gives as the voice.
            int samples = Math.Max(1, network.SampleRate);
            speakerRecording = new Tensor<T>(new[] { samples });
            for (int i = 0; i < samples; i++)
                speakerRecording[i] = ops.FromDouble(0.4 * Math.Sin(2 * Math.PI * 180.0 * i / samples) + 0.2 * Math.Sin(2 * Math.PI * 470.0 * i / samples));
        }

        return new AiDotNet.TextToSpeech.TtsTrainingSample<T>
        {
            Tokens = tokens.Rank == 1 ? tokens : new Tensor<T>(new[] { tokenCount }, tokens.ToVector()),
            // A waveform is not a one-channel mel. Let each model derive its own
            // paper frontend from Audio when the target is a recording.
            Mel = target.Rank == 1 ? null : mel,
            // A model that reconstructs the recording (StyleTTS 2) and outputs a waveform trains on the target itself.
            Audio = recording,
            Durations = durations,
            Pitch = new Tensor<double>(new[] { pitch.Length }, new Vector<double>(pitch)).Cast<T>(),
            Energy = new Tensor<double>(new[] { energy.Length }, new Vector<double>(energy)).Cast<T>(),
            SpeakerId = 0,
            LanguageId = 0,
            LinearSpectrogram = linear,
            CodecTokens = codecTokens,
            SpeakerReference = speakerRecording,
            PromptCodecTokens = promptCodecTokens,
            Description = network is not null && (network.TrainingSupervision & AiDotNet.TextToSpeech.TtsSupervision.Description) != 0
                ? SyntheticDescription() : null,
            // A model that reads the sentence itself (MeloTTS's front end and BERT) gets a short one.
            Text = network is not null && (network.TrainingSupervision & AiDotNet.TextToSpeech.TtsSupervision.Text) != 0
                ? "Hello world." : null,
        };
    }

    // =====================================================
    // TTS INVARIANT: Different Text → Different Audio
    // Different text inputs must produce different mel/audio output.
    // A TTS model ignoring its text conditioning is broken.
    // =====================================================

    [ScaledFact(120000)]
    public virtual async Task DifferentText_DifferentAudio()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var network = CreateNetwork();
        WarmUpForInputSensitivity(network);

        var text1 = CreateConstantTensor(EffectiveInputShape, 0.2);
        var text2 = CreateConstantTensor(EffectiveInputShape, 0.8);

        var audio1 = network.Predict(text1);
        var audio2 = network.Predict(text2);

        bool anyDifferent = false;
        int minLen = Math.Min(audio1.Length, audio2.Length);
        for (int i = 0; i < minLen; i++)
        {
            if (Math.Abs(ConvertToDouble(audio1[i]) - ConvertToDouble(audio2[i])) > 1e-10)
            {
                anyDifferent = true;
                break;
            }
        }
        Assert.True(anyDifferent,
            "TTS model produces identical audio for different text inputs — text conditioning is broken.");
    }

    // =====================================================
    // TTS INVARIANT: Output Should Be Non-Empty
    // TTS models must produce audio output of positive length.
    // =====================================================

    [ScaledFact(120000)]
    public async Task Output_ShouldBeNonEmpty()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        var output = network.Predict(input);
        Assert.True(output.Length > 0,
            "TTS model produced empty audio output.");
    }

    // =====================================================
    // TTS INVARIANT: Output Values Should Be Bounded
    // Audio/mel values should be in a reasonable range.
    // Extreme values produce clipping or distortion.
    // =====================================================

    [ScaledFact(120000)]
    public async Task OutputValues_ShouldBeBounded()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        var output = network.Predict(input);
        for (int i = 0; i < output.Length; i++)
        {
            Assert.False(double.IsNaN(ConvertToDouble(output[i])),
                $"TTS output[{i}] is NaN — numerical instability in synthesis.");
            Assert.False(double.IsInfinity(ConvertToDouble(output[i])),
                $"TTS output[{i}] is Infinity — overflow in synthesis.");
            Assert.True(Math.Abs(ConvertToDouble(output[i])) < 1e6,
                $"TTS output[{i}] = {ConvertToDouble(output[i]):E4} is out of reasonable range.");
        }
    }

    // =====================================================
    // TTS INVARIANT: Speaker Consistency
    // Same text input twice should produce similar spectral output.
    // A TTS model with high variance is unstable.
    // =====================================================

    [ScaledFact(120000)]
    public async Task SpeakerConsistency()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var rng = ModelTestHelpers.CreateSeededRandom();
        var network = CreateNetwork();
        var input = CreateRandomTensor(EffectiveInputShape, rng);

        var out1 = network.Predict(input);
        var out2 = network.Predict(input);

        // Should be deterministic (identical)
        Assert.Equal(out1.Length, out2.Length);
        for (int i = 0; i < out1.Length; i++)
            Assert.Equal(out1[i], out2[i]);
    }

    // =====================================================
    // TTS ENTRY PATH: Synthesize (#2091)
    // The text-in, audio-out call a user makes. Exercised separately because it does not go
    // through Predict.
    // =====================================================

    private const string SynthesisText = "the quick brown fox";

    /// <summary>
    /// Why this fixture's model cannot turn text into tokens on this machine — a front end it calls is not installed
    /// (MaskGCT phonemizes English with the user's eSpeak NG) — or null when it can. The text-in tests skip with it.
    /// </summary>
    protected virtual string? SynthesisUnavailableReason => null;

    /// <summary>Whether this fixture's model has no text conversion in this version, so that <c>Synthesize</c> must say so
    /// with a <see cref="NotSupportedException"/>.</summary>
    protected virtual bool SynthesisNeedsUnavailableText => false;

    private static void AssertSynthesisIsRefused(ITtsModel<T> tts, string text)
    {
        var error = Assert.Throws<NotSupportedException>(() => tts.Synthesize(text));
        Assert.Contains("is not available in this version", error.Message);
    }

    /// <summary>Whether the model reads token ids only; text must then give a clear error instead of made-up tokens.</summary>
    protected virtual bool ReadsTokenIdsOnly => false;

    private ITtsModel<T> RequireTtsModel(object network)
    {
        Skip.IfNot(network is ITtsModel<T>, "This fixture's model does not implement ITtsModel, so it has no Synthesize entry point.");
        string? unavailable = SynthesisUnavailableReason;
        Skip.If(unavailable is not null, unavailable);
        return (ITtsModel<T>)network;
    }

    [ScaledSkippableFact(BaseTimeoutMilliseconds = 120000)]
    public async Task Synthesize_ShouldProduceFiniteNonEmptyOutput()
    {
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var tts = RequireTtsModel(CreateNetwork());
        if (SynthesisNeedsUnavailableText)
        {
            AssertSynthesisIsRefused(tts, SynthesisText);
            return;
        }

        if (ReadsTokenIdsOnly)
        {
            Assert.Throws<NotSupportedException>(() => tts.Synthesize(SynthesisText));
            return;
        }

        var output = tts.Synthesize(SynthesisText);

        Assert.True(output.Length > 0, "Synthesize produced empty output.");
        for (int i = 0; i < output.Length; i++)
        {
            double v = ConvertToDouble(output[i]);
            Assert.False(double.IsNaN(v) || double.IsInfinity(v), $"Synthesize output[{i}] is {v}.");
        }
    }

    [ScaledSkippableFact(BaseTimeoutMilliseconds = 120000)]
    public async Task Synthesize_IsDeterministic()
    {
        Skip.If(ReadsTokenIdsOnly, "This model accepts token IDs, so the text synthesis invariant does not apply.");
        await Task.Yield();
        using var _arena = TensorArena.Create();
        var tts = RequireTtsModel(CreateNetwork());
        if (SynthesisNeedsUnavailableText)
        {
            // A refusal must not leave state behind that lets the next call through.
            AssertSynthesisIsRefused(tts, SynthesisText);
            AssertSynthesisIsRefused(tts, SynthesisText);
            return;
        }

        var first = tts.Synthesize(SynthesisText);
        var second = tts.Synthesize(SynthesisText);

        Assert.Equal(first.Shape.ToArray(), second.Shape.ToArray());
        for (int i = 0; i < first.Length; i++)
            Assert.Equal(first[i], second[i]);
    }

    [ScaledSkippableFact(BaseTimeoutMilliseconds = 120000)]
    public virtual async Task Synthesize_DifferentText_DifferentOutput()
    {
        Skip.If(ReadsTokenIdsOnly, "This model accepts token IDs, so the text synthesis invariant does not apply.");
        await Task.Yield();
        const string otherText = "a completely different sentence";
        using var _arena = TensorArena.Create();
        var tts = RequireTtsModel(CreateNetwork());
        if (SynthesisNeedsUnavailableText)
        {
            AssertSynthesisIsRefused(tts, otherText);
            return;
        }

        var a = tts.Synthesize(SynthesisText);
        var b = tts.Synthesize(otherText);

        bool differs = a.Length != b.Length;
        for (int i = 0; !differs && i < a.Length; i++)
            differs = Math.Abs(ConvertToDouble(a[i]) - ConvertToDouble(b[i])) > 1e-10;
        Assert.True(differs, "Synthesize returned identical output for different text: the text never reaches the output.");
    }
}

/// <summary>Double-precision default for <see cref="TTSModelTestBase{T}"/>.</summary>
public abstract class TTSModelTestBase : TTSModelTestBase<double> { }
