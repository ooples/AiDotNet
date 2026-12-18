using System;
using AiDotNet.Audio.Features;
using AiDotNet.Tensors.LinearAlgebra;
using Xunit;
using System.Threading.Tasks;

namespace AiDotNet.Tests.Audio.Features
{
    public class MfccExtractorTests
    {
        private static Tensor<float> CreateTestAudio(int sampleRate = 16000, double durationSeconds = 1.0)
        {
            int numSamples = (int)(sampleRate * durationSeconds);
            var audio = new Tensor<float>([numSamples]);

            // Create a simple sine wave at 440 Hz (A4)
            for (int i = 0; i < numSamples; i++)
            {
                double t = (double)i / sampleRate;
                audio[i] = (float)Math.Sin(2 * Math.PI * 440 * t);
            }

            return audio;
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_DefaultOptions_ExtractsCorrectDimension()
        {
            // Arrange
            var options = new MfccOptions
            {
                SampleRate = 16000,
                NumCoefficients = 13,
                NumMels = 40
            };
            var extractor = new MfccExtractor<float>(options);
            var audio = CreateTestAudio();

            // Act
            var mfccs = extractor.Extract(audio);

            // Assert
            Assert.Equal(13, mfccs.Shape[1]);
            Assert.True(mfccs.Shape[0] > 0, "Should have at least one frame");
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_WithDelta_DoublesDimension()
        {
            // Arrange
            var options = new MfccOptions
            {
                SampleRate = 16000,
                NumCoefficients = 13,
                AppendDelta = true
            };
            var extractor = new MfccExtractor<float>(options);
            var audio = CreateTestAudio();

            // Act
            var mfccs = extractor.Extract(audio);

            // Assert
            Assert.Equal(26, mfccs.Shape[1]); // 13 MFCC + 13 delta
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_WithDeltaDelta_TriplesDimension()
        {
            // Arrange
            var options = new MfccOptions
            {
                SampleRate = 16000,
                NumCoefficients = 13,
                AppendDelta = true,
                AppendDeltaDelta = true
            };
            var extractor = new MfccExtractor<float>(options);
            var audio = CreateTestAudio();

            // Act
            var mfccs = extractor.Extract(audio);

            // Assert
            Assert.Equal(39, mfccs.Shape[1]); // 13 MFCC + 13 delta + 13 delta-delta
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_Name_IsMFCC()
        {
            // Arrange
            var extractor = new MfccExtractor<float>();

            // Assert
            Assert.Equal("MFCC", extractor.Name);
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_FeatureDimension_MatchesCoefficients()
        {
            // Arrange
            var options = new MfccOptions { NumCoefficients = 20 };
            var extractor = new MfccExtractor<float>(options);

            // Assert
            Assert.Equal(20, extractor.FeatureDimension);
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_OutputValues_AreFinite()
        {
            // Arrange
            var extractor = new MfccExtractor<float>();
            var audio = CreateTestAudio();

            // Act
            var mfccs = extractor.Extract(audio);

            // Assert
            for (int frame = 0; frame < mfccs.Shape[0]; frame++)
            {
                for (int coef = 0; coef < mfccs.Shape[1]; coef++)
                {
                    float value = mfccs[frame, coef];
                    Assert.False(float.IsNaN(value), $"MFCC[{frame},{coef}] is NaN");
                    Assert.False(float.IsInfinity(value), $"MFCC[{frame},{coef}] is Infinity");
                }
            }
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_DifferentFrequencies_ProduceDifferentMFCCs()
        {
            // Arrange
            var extractor = new MfccExtractor<float>(new MfccOptions { SampleRate = 16000 });

            // Create two sine waves at different frequencies
            int numSamples = 16000;
            var audio1 = new Tensor<float>([numSamples]);
            var audio2 = new Tensor<float>([numSamples]);

            for (int i = 0; i < numSamples; i++)
            {
                double t = (double)i / 16000;
                audio1[i] = (float)Math.Sin(2 * Math.PI * 440 * t);  // 440 Hz
                audio2[i] = (float)Math.Sin(2 * Math.PI * 880 * t);  // 880 Hz
            }

            // Act
            var mfcc1 = extractor.Extract(audio1);
            var mfcc2 = extractor.Extract(audio2);

            // Assert - MFCCs should differ between different frequencies
            bool anyDifferent = false;
            for (int coef = 0; coef < Math.Min(mfcc1.Shape[1], 5); coef++)
            {
                if (Math.Abs(mfcc1[0, coef] - mfcc2[0, coef]) > 0.1)
                {
                    anyDifferent = true;
                    break;
                }
            }
            Assert.True(anyDifferent, "MFCCs should differ for different frequencies");
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_EnergyWithoutCoefficients_RejectedAtConstruction()
        {
            await Task.Yield();
            var options = new MfccOptions { IncludeEnergy = true, NumCoefficients = 0 };
            Assert.Throws<ArgumentException>(() => new MfccExtractor<float>(options));
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_NegativeCoefficients_RejectedAtConstruction()
        {
            await Task.Yield();
            var options = new MfccOptions { NumCoefficients = -1 };
            Assert.Throws<ArgumentOutOfRangeException>(() => new MfccExtractor<float>(options));
        }

        [Fact(Timeout = 60000)]
        public async Task CreateHammingWindow_MatchesNumPyReference()
        {
            await Task.Yield();
            var probe = new HammingProbe();
            // numpy.hamming(1) == [1.0]; the 0/0 of the closed formula is not the window.
            Assert.Equal(new[] { 1.0 }, probe.Window(1));
            Assert.Empty(probe.Window(0));
            // numpy.hamming(5) == [0.08, 0.54, 1.0, 0.54, 0.08]
            var five = probe.Window(5);
            double[] expected = { 0.08, 0.54, 1.0, 0.54, 0.08 };
            Assert.Equal(expected.Length, five.Length);
            for (int i = 0; i < expected.Length; i++)
                Assert.Equal(expected[i], five[i], 12);
        }

        private sealed class HammingProbe : AudioFeatureExtractorBase<double>
        {
            public override string Name => "HammingProbe";
            public override int FeatureDimension => 0;
            public override Tensor<double> Extract(Tensor<double> audio) => audio;
            public double[] Window(int length) => CreateHammingWindow(length);
        }

        // Issue #3077: CenterPad and WindowLength must reach the STFT. Reference: librosa 1.0.1
        // melspectrogram(y, sr=16000, n_fft=512, hop_length=160, win_length, window="hann", center, pad_mode="reflect",
        // power=2, n_mels, htk=True, norm="slaney"), then scipy.fft.dct(10 log10(M + 1e-10), norm="ortho")[:13].
        private static Tensor<double> Issue3077Signal()
        {
            const int sr = 16000, n = 4000;
            var x = new Tensor<double>([n]);
            for (int i = 0; i < n; i++)
            {
                double t = (double)i / sr;
                double hash = Math.Sin(i * 12.9898) * 43758.5453;
                x[i] = 0.5 * Math.Sin(2 * Math.PI * 440 * t) + 0.3 * Math.Sin(2 * Math.PI * 1250 * t)
                    + 0.2 * Math.Sin(2 * Math.PI * (200 * t + 1500 * t * t)) + 0.05 * Math.Sin(0.37 * i * i / n)
                    + 0.02 * (hash - Math.Truncate(hash));
            }

            return x;
        }

        private static void AssertRow(Tensor<double> mfcc, int frame, double[] expected)
        {
            for (int c = 0; c < expected.Length; c++)
                Assert.True(Math.Abs(mfcc[frame, c] - expected[c]) < 1e-5,
                    $"frame {frame}, c{c}: {mfcc[frame, c]} vs librosa {expected[c]}");
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_CenterPadFalse_MatchesLibrosaUncenteredStft()
        {
            await Task.Yield();
            var mfcc = new MfccExtractor<double>(new MfccOptions
            {
                SampleRate = 16000, FftSize = 512, HopLength = 160, NumMels = 40, IncludeEnergy = false, CenterPad = false
            }).Extract(Issue3077Signal());

            // librosa stft(center=False): 1 + (4000 - 512) / 160 = 22 frames (was 26, the centered count).
            Assert.Equal(22, mfcc.Shape[0]);
            Assert.Equal(13, mfcc.Shape[1]);
            AssertRow(mfcc, 0, new[] { -154.1948180650176, 79.1044561606007, 33.29671582526984, 11.924994557910004, 7.73297497597372, 4.543353040215355, -19.553521892714862, -43.00867299441913, -36.343728823475985, 3.53666369446843, 27.061594356502773, 28.96909314811959, -2.854321694550691 });
            AssertRow(mfcc, 5, new[] { -173.75953691617227, 49.02686108377606, 0.7651497189152716, -23.982827814266948, -22.124959530756477, -16.036520975714453, -24.91480168981901, -37.81607961844395, -23.76288271435947, 17.500816514217725, 39.78539337363316, 33.914777581794525, 1.9339216602974625 });
            AssertRow(mfcc, 21, new[] { -157.56797327193416, 50.01077695887014, -34.42910028905182, -56.13941917907928, -20.823422816272846, -0.4161159057389412, -12.363271065292722, -24.03566363821081, -9.067827618725048, 5.292005598470719, 6.827937785090212, 28.506886823509383, 33.104782256388155 });
        }

        [Fact(Timeout = 60000)]
        public async Task MfccExtractor_WindowLength_MatchesLibrosaZeroPaddedWindow()
        {
            await Task.Yield();
            var mfcc = new MfccExtractor<double>(new MfccOptions
            {
                SampleRate = 16000, FftSize = 512, HopLength = 160, WindowLength = 400, NumMels = 26, IncludeEnergy = false
            }).Extract(Issue3077Signal());

            // librosa stft(n_fft=512, win_length=400): a 400-sample periodic Hann zero-padded (centered) to 512.
            Assert.Equal(26, mfcc.Shape[0]);
            Assert.Equal(13, mfcc.Shape[1]);
            AssertRow(mfcc, 0, new[] { -54.12340937230858, 71.6364828332753, -2.6477769725696163, -0.9580670304442978, 7.695048918623641, 3.2244177407216945, -8.41329209775852, -14.745121992476077, -3.7617007490454313, 7.889900079713633, 11.7485782512595, 6.050149134701047, -3.8454949982119055 });
            AssertRow(mfcc, 5, new[] { -126.23894696154349, 51.283014818254685, -1.8336513054880443, -24.166631339351454, -12.024984593441443, -4.041013684104521, -23.788596718798857, -46.830894105396595, -31.505168244548784, 9.111277322799399, 22.57384894332528, 17.507906291142007, -0.9363219018387938 });
            AssertRow(mfcc, 25, new[] { -64.12770245106029, 81.9537314724484, -14.437145662064971, -16.229667230853053, -4.59778707576239, -0.7191074676773004, -6.615328279822559, -8.05426994413115, -4.832218698800884, -1.0450259092382432, 5.8780038559679415, 7.515580515866832, -0.27703714934682155 });
        }
    }
}
