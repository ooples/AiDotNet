using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Audio;
using AiDotNet.Enums;
using AiDotNet.NeuralNetworks;
using AiDotNet.TextToSpeech;
using AiDotNet.TextToSpeech.Classic;
using AiDotNet.TextToSpeech.Vocoders;
using Xunit;

namespace AiDotNetTests.IntegrationTests.Data.Audio;

/// <summary>The sound file loader reads what a file holds, at the rate that was asked for.</summary>
public sealed class AudioFileDatasetTests : IDisposable
{
    private const int Rate = 8000;
    private const int Tone = 440;

    private readonly string _folder = Path.Combine(Path.GetTempPath(), "sound-" + Guid.NewGuid().ToString("N"));

    public AudioFileDatasetTests() => Directory.CreateDirectory(_folder);

    public void Dispose() => Directory.Delete(_folder, recursive: true);

    private AudioFileDatasetOptions Options(double seconds = 0.5) => new()
    {
        RootDirectory = _folder, UseDirectoryLabels = false, SampleRate = Rate, DurationSeconds = seconds,
    };

    private static double Sine(int sample, int rate) => 0.5 * Math.Sin(2 * Math.PI * Tone * sample / rate);

    // One second of the tone. Format 1 is PCM, 3 is floating point; the extensible header wraps either.
    private void WriteWav(string name, int rate, short format, short bits, short channels = 1, bool extensible = false, double seconds = 1)
    {
        int data = (int)(rate * seconds) * channels * bits / 8, header = extensible ? 40 : 16;
        using var writer = new BinaryWriter(File.Create(Path.Combine(_folder, name)));
        writer.Write("RIFF".ToCharArray());
        writer.Write(20 + header + data);
        writer.Write("WAVEfmt ".ToCharArray());
        writer.Write(header);
        writer.Write(extensible ? unchecked((short)0xFFFE) : format);
        writer.Write(channels);
        writer.Write(rate);
        writer.Write(rate * channels * bits / 8);
        writer.Write((short)(channels * bits / 8));
        writer.Write(bits);
        if (extensible)
        {
            writer.Write((short)22);
            writer.Write(bits);
            writer.Write(0);
            writer.Write(format);
            writer.Write(new byte[] { 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71 });
        }

        writer.Write("data".ToCharArray());
        writer.Write(data);
        for (int i = 0; i < (int)(rate * seconds) * channels; i++)
        {
            double value = Sine(i / channels, rate);
            if (format == 3 && bits == 32) writer.Write((float)value);
            else if (format == 3) writer.Write(value);
            else writer.Write((short)Math.Round(value * 32767));
        }
    }

    private async Task<double[]> Load()
    {
        var dataset = new AudioFileDataset<double>(Options());
        await dataset.LoadAsync();
        Assert.Equal(new[] { 1, Rate / 2 }, dataset.Features.Shape.ToArray());
        return dataset.Features.ToArray();
    }

    // The first samples lack the ones before them that the resampler's filter reads.
    private static void AssertTone(double[] samples, double tolerance)
    {
        for (int i = 100; i < samples.Length; i++) Assert.InRange(samples[i], Sine(i, Rate) - tolerance, Sine(i, Rate) + tolerance);
    }

    [Theory]
    [InlineData(8000, 1, 16, 1, false)]
    [InlineData(44100, 1, 16, 1, false)]
    [InlineData(16000, 1, 16, 2, false)]
    [InlineData(4000, 1, 16, 1, false)]
    [InlineData(8000, 3, 32, 1, false)]
    [InlineData(8000, 3, 64, 1, false)]
    [InlineData(16000, 3, 32, 1, true)]
    [InlineData(8000, 1, 16, 1, true)]
    public async Task AToneKeepsItsPitch(int rate, int format, int bits, int channels, bool extensible)
    {
        WriteWav("tone.wav", rate, (short)format, (short)bits, (short)channels, extensible);
        AssertTone(await Load(), 2e-3);
    }

    [Theory]
    [InlineData(1, 16)]
    [InlineData(3, 32)]
    public void OnlyTheWantedStartOfAFile_IsRead(int format, int bits)
    {
        WriteWav("tone.wav", 8000, (short)format, (short)bits, channels: 2);
        byte[] bytes = File.ReadAllBytes(Path.Combine(_folder, "tone.wav"));
        double[] whole = AiDotNet.Helpers.AudioHelper<double>.DecodeWav(bytes).Audio.ToArray();
        using var file = new CountingStream(bytes);
        var start = AiDotNet.Helpers.AudioHelper<double>.LoadWavStart(file, true, rate => rate / 100);

        Assert.Equal(new[] { 1, 2, 80 }, start.Audio.Shape.ToArray());
        Assert.Equal(whole.Take(80).Concat(whole.Skip(8000).Take(80)), start.Audio.ToArray());
        Assert.InRange(file.BytesRead, 80 * 2 * bits / 8, 80 * 2 * bits / 8 + 44);
    }

    private sealed class CountingStream(byte[] bytes) : MemoryStream(bytes, writable: false)
    {
        public long BytesRead { get; private set; }

        public override int Read(byte[] buffer, int offset, int count)
        {
            int read = base.Read(buffer, offset, count);
            BytesRead += read;
            return read;
        }
    }

    [Fact]
    public async Task FloatingPointSoundOfSixteenBits_IsRefused()
    {
        WriteWav("tone.wav", Rate, format: 3, bits: 16);
        var dataset = new AudioFileDataset<double>(Options());
        Assert.Contains("32 or 64 bits", (await Assert.ThrowsAsync<InvalidDataException>(() => dataset.LoadAsync())).Message);
    }

    [Fact]
    public async Task AFileWithoutAHeader_IsTakenToHaveTheRateOfTheOptions()
    {
        using (var writer = new BinaryWriter(File.Create(Path.Combine(_folder, "tone.pcm"))))
            for (int i = 0; i < Rate; i++) writer.Write((short)Math.Round(Sine(i, Rate) * 32767));
        AssertTone(await Load(), 1e-3);
    }

    [Theory]
    [InlineData(".mp3")]
    [InlineData("flac")]
    public void AnExtensionItCannotDecode_IsRefused(string extension)
    {
        var options = Options();
        options.Extensions = new[] { ".wav", extension };
        Assert.Contains(extension, Assert.Throws<ArgumentException>(() => new AudioFileDataset<double>(options)).Message);
    }

    [Fact]
    public async Task AFileThatIsNoWav_IsNamedInTheError()
    {
        File.WriteAllBytes(Path.Combine(_folder, "music.wav"), Enumerable.Repeat((byte)0xFF, 100).ToArray());
        var dataset = new AudioFileDataset<double>(Options());
        Assert.Contains("music.wav", (await Assert.ThrowsAsync<InvalidDataException>(() => dataset.LoadAsync())).Message);
    }

    // ---------------------------------------------------------------- recordings with their texts

    private static NeuralNetworkArchitecture<double> SpeechArchitecture() =>
        new(InputType.OneDimensional, NeuralNetworkTaskType.Regression, inputSize: 8, outputSize: 8);

    // Reads letters, at the rate of the recordings of this class.
    private static GlowTTS<double> Voice(int maxTextLength = 512) => new(SpeechArchitecture(), new GlowTTSOptions
    {
        EncoderDim = 16, HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, FilterChannels = 16, NumFlowBlocks = 2,
        DurationPredictorFilterChannels = 16, DecoderHiddenChannels = 16, CouplingLayers = 1, MelChannels = 8,
        SampleRate = Rate, HopSize = 64, FftSize = 256, UsePronunciationDictionary = false, MaxTextLength = maxTextLength,
    });

    private void WriteTexts(params string[] lines) => File.WriteAllLines(Path.Combine(_folder, "metadata.csv"), lines);

    [Fact]
    public void RecordingsWithTexts_AreReadAtTheModelsRate_WithTheModelsOwnSymbols()
    {
        WriteWav("one.wav", 16000, 1, 16, channels: 2);
        Directory.CreateDirectory(Path.Combine(_folder, "wavs"));
        WriteWav(Path.Combine("wavs", "two.wav"), Rate, 3, 32);
        WriteTexts("one|a cat", "", "two.wav|2 cats|two cats");
        using var model = Voice();
        var samples = new SpeechFolder<double>(model, _folder);

        Assert.Equal(2, samples.Count);
        Assert.Equal(new[] { "a cat", "two cats" }, samples.Select(sample => sample.Text));
        for (int i = 0; i < samples.Count; i++)
        {
            var audio = Assert.IsType<AiDotNet.Tensors.LinearAlgebra.Tensor<double>>(samples[i].Audio);
            Assert.Equal(new[] { Rate }, audio.Shape.ToArray());
            // The last samples lack the ones behind them that the resampler's filter reads.
            AssertTone(audio.ToArray().Take(Rate - 100).ToArray(), 2e-3);
            Assert.Equal(model.TextToTokens(samples[i].Text ?? string.Empty).ToArray(), samples[i].Tokens.ToArray());
        }
    }

    [Fact]
    public void ARecording_IsOnlyReadWhenItIsAskedFor()
    {
        WriteWav("one.wav", Rate, 1, 16);
        WriteTexts("one|a cat");
        using var model = Voice();
        var samples = new SpeechFolder<double>(model, _folder);
        File.Delete(Path.Combine(_folder, "one.wav"));
        Assert.Throws<FileNotFoundException>(() => samples[0]);
    }

    [Theory]
    [InlineData("one", "file name|text")]
    [InlineData("one|", "no text")]
    [InlineData("one|a|b|c", "file name|text")]
    [InlineData("|a cat", "names no recording")]
    [InlineData("../one|a cat", "not the name of a file")]
    [InlineData("wavs/|a cat", "not the name of a file")]
    [InlineData("C:one|a cat", "not the name of a file")]
    [InlineData("music.mp3|a cat", "Convert the recording to WAV")]
    [InlineData("", "names no recordings")]
    public void AWrongLine_IsRefusedByNumber(string line, string message)
    {
        WriteWav("one.wav", Rate, 1, 16);
        File.WriteAllBytes(Path.Combine(_folder, "music.mp3"), new byte[] { 1 });
        WriteTexts(line);
        using var model = Voice();
        Assert.Contains(message, Assert.Throws<InvalidDataException>(() => new SpeechFolder<double>(model, _folder)).Message);
    }

    [Fact]
    public void AMissingFileAndARepeatedName_AreRefused()
    {
        using var model = Voice();
        Assert.Throws<FileNotFoundException>(() => new SpeechFolder<double>(model, _folder));
        Assert.Throws<DirectoryNotFoundException>(() => new SpeechFolder<double>(model, Path.Combine(_folder, "none")));
        WriteWav("one.wav", Rate, 1, 16);
        WriteTexts("one|a cat", "two|a cat");
        Assert.Contains("two", Assert.Throws<FileNotFoundException>(() => new SpeechFolder<double>(model, _folder)).Message);
        WriteTexts("one|a cat", "one.wav|a dog");
        Assert.Contains("second time", Assert.Throws<InvalidDataException>(() => new SpeechFolder<double>(model, _folder)).Message);
    }

    [Fact]
    public void AnUnusableRecording_IsRefusedByName()
    {
        File.WriteAllBytes(Path.Combine(_folder, "broken.wav"), Enumerable.Repeat((byte)0xFF, 100).ToArray());
        AiDotNet.Helpers.AudioHelper<double>.SaveWav(new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 1, 1, Rate }),
            Path.Combine(_folder, "silent.wav"), Rate);
        WriteWav("short.wav", Rate, 1, 16);
        WriteTexts("broken|a cat", "silent|a cat", "short|" + string.Join(" ", Enumerable.Repeat("a cat sat on the mat", 8)));
        using var model = Voice();
        var samples = new SpeechFolder<double>(model, _folder);

        string Refusal(int index) => Assert.Throws<InvalidDataException>(() => samples[index]).Message;
        Assert.Contains("'broken' cannot be read as a WAV file", Refusal(0));
        Assert.Contains("'silent' is silent", Refusal(1));
        Assert.Contains("'short' is too short for its text", Refusal(2));
    }

    [Fact]
    public void ATextTheModelWouldCutOff_IsRefused()
    {
        WriteWav("one.wav", Rate, 1, 16);
        WriteTexts("one|a cat sat");
        using var model = Voice(maxTextLength: 4);
        var samples = new SpeechFolder<double>(model, _folder);
        Assert.Contains("longer than the 4 symbols", Assert.Throws<InvalidDataException>(() => samples[0]).Message);
    }

    [Fact]
    public void ATextOfExactlyTheLongestLength_IsRead()
    {
        WriteWav("one.wav", Rate, 1, 16);
        WriteTexts("one|cats");
        using var model = Voice(maxTextLength: 4);
        Assert.Equal(4, new SpeechFolder<double>(model, _folder)[0].Tokens.Length);
    }

    /// <summary>A text may have a symbol for every frame of the model's own mel: GlowTTS centers it, Grad-TTS uses HiFi-GAN's.</summary>
    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void ATextMayFillTheFramesOfTheVoice(bool centered)
    {
        WriteWav("one.wav", Rate, 1, 16);
        using TtsModelBase<double> model = centered ? Voice() : new GradTTS<double>(SpeechArchitecture(), new GradTTSOptions
        { SampleRate = Rate, HopSize = 64, FftSize = 256, MelChannels = 8, UsePronunciationDictionary = false });
        int frames = model.TargetFrames(Rate);
        Assert.Equal(centered ? 1 + Rate / 64 : Rate / 64, frames);
        var derive = typeof(TtsModelBase<double>).GetMethod("DeriveAcousticTargets", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic);
        var audio = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { Rate });
        var targets = Assert.IsType<AcousticTargets<double>>(derive?.Invoke(model, new object[]
        { new TtsTrainingSample<double> { Tokens = new AiDotNet.Tensors.LinearAlgebra.Tensor<double>(new[] { 1 }), Audio = audio } }));
        Assert.Equal(targets.Mel.Shape[0], frames);

        int symbols = model.TextToTokens(new string('a', 10)).Length, each = model.TextToTokens(new string('a', 11)).Length - symbols;
        string Letters(int tokens) => new('a', 10 + (tokens - symbols) / each);
        int last = symbols + (frames - symbols) / each * each;
        WriteTexts("one|" + Letters(last));
        Assert.Equal(last, new SpeechFolder<double>(model, _folder)[0].Tokens.Length);
        WriteTexts("one|" + Letters(last + each));
        Assert.Contains("too short", Assert.Throws<InvalidDataException>(() => new SpeechFolder<double>(model, _folder)[0]).Message);
    }

    /// <summary>A model with fewer outputs than its vocabulary refuses a text it has no output for when the text is read.</summary>
    [Fact]
    public void ATextWithoutAnOutput_IsRefusedByName()
    {
        WriteWav("one.wav", 16000, 1, 16);
        using var model = new AiDotNet.SpeechRecognition.CTCVariants.InterCTC<double>(SpeechArchitecture(), new AiDotNet.SpeechRecognition.CTCVariants.InterCTCOptions
        { EncoderDim = 16, NumEncoderLayers = 2, NumAttentionHeads = 2, NumMels = 16, IntermediateCtcLayers = new[] { 1 }, SampleRate = 16000, VocabSize = 8 });
        WriteTexts("one|z");
        string message = Assert.Throws<InvalidDataException>(() => new SpeechFolder<double>(model, _folder)[0]).Message;
        Assert.Contains("'one'", message);
        Assert.Contains("8 outputs and none for 'z'", message);
    }

    /// <summary>Half a second gives InterCTC 51 mel frames at 16 kHz and 26 at 8 kHz with the same hop: 12 and 5 encoder frames.</summary>
    [Theory]
    [InlineData(16000, "abcdefghijkl", 12)]
    [InlineData(8000, "abcde", 5)]
    public void ATextNeedsTheFramesOfTheEncoder(int rate, string fits, int frames)
    {
        WriteWav("one.wav", rate, 1, 16, seconds: 0.5);
        using var model = new AiDotNet.SpeechRecognition.CTCVariants.InterCTC<double>(SpeechArchitecture(), new AiDotNet.SpeechRecognition.CTCVariants.InterCTCOptions
        { EncoderDim = 16, NumEncoderLayers = 2, NumAttentionHeads = 2, NumMels = 16, IntermediateCtcLayers = new[] { 1 }, SampleRate = rate });
        WriteTexts("one|" + fits);
        var sample = new SpeechFolder<double>(model, _folder)[0];
        Assert.Equal(frames, model.Predict(sample.Audio ?? throw new InvalidOperationException("no recording")).Shape[0]);
        Assert.Equal(frames, sample.Tokens.Length);
        WriteTexts("one|" + fits + "z");
        Assert.Contains("too short", Assert.Throws<InvalidDataException>(() => new SpeechFolder<double>(model, _folder)[0]).Message);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OnlyCtcNeedsAFrameForEveryLabel(bool ctc)
    {
        WriteWav("one.wav", Rate, 1, 16);
        WriteTexts("one|" + new string('a', 60));
        using NeuralNetworkBase<double> model = ctc
            ? new AiDotNet.SpeechRecognition.CTCVariants.InterCTC<double>(SpeechArchitecture(), new AiDotNet.SpeechRecognition.CTCVariants.InterCTCOptions
            { EncoderDim = 16, NumEncoderLayers = 2, NumAttentionHeads = 2, NumMels = 16, IntermediateCtcLayers = new[] { 1 } })
            : new AiDotNet.SpeechRecognition.Streaming.EmformerRNNT<double>(SpeechArchitecture(), new AiDotNet.SpeechRecognition.Streaming.EmformerRNNTOptions
            {
                TimeReductionInputDim = 16, NumEncoderLayers = 1, NumAttentionHeads = 2, FeedForwardDim = 32, EncodingDim = 16,
                SymbolEmbeddingDim = 16, NumLstmLayers = 1, NumMels = 16,
            });
        var samples = new SpeechFolder<double>(model, _folder);
        if (ctc) Assert.Contains("too short", Assert.Throws<InvalidDataException>(() => samples[0]).Message);
        else Assert.Equal(60, samples[0].Tokens.Length);
    }

    [Fact]
    public void AVocoderNeedsNoSymbols_AndAModelThatNeedsDurationsSaysSo()
    {
        WriteWav("one.wav", Rate, 1, 16);
        WriteTexts("one|1 € für 你好");
        using var vocoder = new MelGAN<double>(SpeechArchitecture(), new MelGANOptions
        {
            Ngf = 4, UpsampleRates = [4, 4], DiscriminatorWidthDivisor = 16, MelChannels = 8, FftSize = 64, WindowSize = 64,
            HopSize = 16, SampleRate = 4000, SegmentSize = 512,
        });
        Assert.Equal(4000, new SpeechFolder<double>(vocoder, _folder)[0].Audio?.Length);

        using var aligned = new FastSpeech2<double>(SpeechArchitecture(), new FastSpeech2Options
        {
            EncoderDim = 16, HiddenDim = 16, NumHeads = 2, NumEncoderLayers = 1, NumDecoderLayers = 1, FftFilterSize = 16,
            VariancePredictorFilterSize = 16,
        });
        Assert.Contains("Durations", Assert.Throws<NotSupportedException>(() => new SpeechFolder<double>(aligned, _folder)).Message);
    }
}
