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
        // |stft(y, n_fft=512, hop_length=160, win_length, window="hann", center, pad_mode="reflect")|^2 through
        // filters.mel(sr=16000, n_fft=512, n_mels, htk=True, norm=None) with each filter scaled to unit sum (MelSpectrogram's
        // normalization), then scipy.fft.dct(10 log10(M + 1e-10), norm="ortho")[:13].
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
            AssertRow(mfcc, 0, new[] { -59.60363620774417, 79.1717816892316, 33.363883825420245, 11.991040729903595, 7.801451018979797, 4.614800136016428, -19.476810102149567, -42.93236997295136, -36.26937194452731, 3.6077087248241875, 27.12524861432886, 29.017716307392753, -2.8121523074499946 });
            AssertRow(mfcc, 5, new[] { -79.16835322831218, 49.09418758295082, 0.8323167247320202, -23.916785700612493, -22.05648676404277, -15.965076041423373, -24.838088541187616, -37.73977461699364, -23.68852359097602, 17.571861456765546, 39.84904685414873, 33.96339781976924, 1.9760896447145426 });
            AssertRow(mfcc, 21, new[] { -62.9767907838637, 50.0781025602916, -34.361936603178876, -56.07338160091122, -20.75495166776945, -0.3446705140413915, -12.28655880175484, -23.959360541786626, -8.993467606824886, 5.363050751979822, 6.8915874316460055, 28.5555056841843, 33.14695264494357 });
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
            AssertRow(mfcc, 0, new[] { 22.112460244228412, 71.65471371144719, -2.629421549823156, -0.9403527387215623, 7.712713207782979, 3.2425052854383027, -8.394353626774619, -14.727341346195576, -3.747226561842173, 7.89955700674691, 11.762937240300108, 6.06463368232984, -3.843703149313579 });
            AssertRow(mfcc, 5, new[] { -50.00308311939469, 51.30124804725948, -1.8152954077521688, -24.14891887226729, -12.007320660327284, -4.022926060234835, -23.769658732056932, -46.813115376466484, -31.490695279430035, 9.120935047659488, 22.588207148425727, 17.52239182944485, -0.9345300093638924 });
            AssertRow(mfcc, 25, new[] { 12.108165894392322, 81.97196391740951, -14.41879144121174, -16.211952233435476, -4.580123224166361, -0.7010196942607587, -6.596389930948711, -8.036489219337916, -4.817744491334546, -1.0353689808964983, 5.892362899693591, 7.530065096280308, -0.27524527231063045 });
        }
    }
}
