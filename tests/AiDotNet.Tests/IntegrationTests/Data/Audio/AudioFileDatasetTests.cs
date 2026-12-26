using System;
using System.IO;
using System.Linq;
using System.Threading.Tasks;
using AiDotNet.Data.Audio;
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
    private void WriteWav(string name, int rate, short format, short bits, short channels = 1, bool extensible = false)
    {
        int data = rate * channels * bits / 8, header = extensible ? 40 : 16;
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
        for (int i = 0; i < rate * channels; i++)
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
}
