namespace AiDotNet.Audio.VoiceActivity;

/// <summary>
/// WebRTC's voice activity detector in its fixed-point arithmetic, so that its decisions are those of the C code
/// (<c>common_audio/vad</c>, copyright the WebRTC project authors, BSD license).
/// </summary>
/// <remarks>
/// <para>A tree of half-band filters splits every frame into six frequency bands. Two Gaussians per band describe the bands' log energies for noise,
/// and two for speech. A frame is speech when one band or their weighted sum is much likelier under the speech Gaussians, and the
/// Gaussians then move towards what was decided.</para>
/// <para><b>For Beginners:</b> The detector knows roughly how loud silence and speech are at low, middle and high tones. It compares every
/// short frame with both, and corrects its idea of the background noise as it listens.</para>
/// </remarks>
internal sealed class WebRtcVadCore
{
    /// <summary>Frequency bands.</summary>
    internal const int Bands = 6;
    /// <summary>All bands' first Gaussian, then all bands' second.</summary>
    internal const int Table = 12;
    private const int MinEnergy = 10;
    private const int MaxSpeechFrames = 6;
    private const short MinDeviation = 384;

    internal static readonly short[] SpectrumWeights = { 6, 8, 10, 12, 14, 16 };
    internal static readonly short[] NoiseWeights = { 34, 62, 72, 66, 53, 25, 94, 66, 56, 62, 75, 103 };
    internal static readonly short[] SpeechWeights = { 48, 82, 45, 87, 50, 47, 80, 46, 83, 41, 78, 81 };
    // Means and deviations in units of 1/128 of the features' decibels.
    internal static readonly short[] NoiseMeans = { 6738, 4892, 7065, 6715, 6771, 3369, 7646, 3863, 7820, 7266, 5020, 4362 };
    internal static readonly short[] SpeechMeans = { 8306, 10085, 10078, 11823, 11843, 6309, 9473, 9571, 10879, 7581, 8180, 7483 };
    internal static readonly short[] NoiseDeviations = { 378, 1064, 493, 582, 688, 593, 474, 697, 475, 688, 421, 455 };
    internal static readonly short[] SpeechDeviations = { 555, 505, 567, 524, 585, 1231, 509, 828, 492, 1540, 1079, 850 };
    // Per mode, for frames of 10, 20 and 30 ms: what the weighted sum of the log ratios must reach.
    internal static readonly int[][] TotalThresholds = { new[] { 57, 48, 57 }, new[] { 100, 80, 100 }, new[] { 285, 260, 285 }, new[] { 1100, 1050, 1100 } };
    private static readonly int[][] BandThresholds = { new[] { 24, 21, 24 }, new[] { 37, 32, 37 }, new[] { 82, 78, 82 }, new[] { 94, 94, 94 } };
    private static readonly short[][] ShortHangover = { new short[] { 8, 4, 3 }, new short[] { 8, 4, 3 }, new short[] { 6, 3, 2 }, new short[] { 6, 3, 2 } };
    private static readonly short[][] LongHangover = { new short[] { 14, 7, 5 }, new short[] { 14, 7, 5 }, new short[] { 9, 5, 3 }, new short[] { 9, 5, 3 } };

    private static readonly short[] MinimumDifference = { 544, 544, 576, 576, 576, 576 };
    private static readonly short[] MaximumSpeech = { 11392, 11392, 11520, 11520, 11520, 11520 };
    private static readonly short[] MaximumNoise = { 9216, 9088, 8960, 8832, 8704, 8576 };
    private static readonly short[] MinimumMean = { 640, 768 };
    private static readonly short[] BandOffsets = { 368, 368, 272, 176, 176, 176 };
    private static readonly int[][] AllPass = { new[] { 821, 6110, 12382 }, new[] { 3050, 9368, 15063 } };
    private static readonly int[][] ThreeToTwo =
    {
        new[] { 778, -2050, 1087, 23285, 12903, -3783, 441, 222 },
        new[] { 222, 441, -3783, 12903, 23285, 1087, -2050, 778 },
    };

    private readonly int _mode;
    private readonly short[] _noiseMeans;
    private readonly short[] _speechMeans;
    private readonly short[] _noiseDeviations;
    private readonly short[] _speechDeviations;
    private readonly int[] _halving = new int[4];
    private readonly int[] _state48To24 = new int[8];
    private readonly int[] _state24 = new int[16];
    private readonly int[] _state24To16 = new int[8];
    private readonly int[] _state16To8 = new int[8];
    private readonly short[] _upper = new short[5];
    private readonly short[] _lower = new short[5];
    private readonly short[] _highPass = new short[4];
    private readonly short[] _ages = new short[16 * Bands];
    private readonly short[] _lowest = new short[16 * Bands];
    private readonly short[] _floor = new short[Bands];
    private int _frames;
    private short _hangover;
    private short _speechFrames;

    /// <summary>Creates a detector with WebRTC's Gaussians.</summary>
    /// <param name="mode">Aggressiveness from 0 to 3: how much evidence speech takes.</param>
    internal WebRtcVadCore(int mode)
        : this(mode, NoiseMeans, SpeechMeans, NoiseDeviations, SpeechDeviations)
    {
    }

    /// <summary>Creates a detector that starts from other Gaussians.</summary>
    internal WebRtcVadCore(int mode, short[] noiseMeans, short[] speechMeans, short[] noiseDeviations, short[] speechDeviations)
    {
        if (mode is < 0 or > 3) throw new ArgumentOutOfRangeException(nameof(mode), mode, "The aggressiveness is 0, 1, 2 or 3.");
        _mode = mode;
        _noiseMeans = (short[])noiseMeans.Clone();
        _speechMeans = (short[])speechMeans.Clone();
        _noiseDeviations = (short[])noiseDeviations.Clone();
        _speechDeviations = (short[])speechDeviations.Clone();
        for (int i = 0; i < _lowest.Length; i++) _lowest[i] = 10000;
        for (int i = 0; i < Bands; i++) _floor[i] = 1600;
    }

    /// <summary>Whether WebRTC takes frames of this many milliseconds at this sample rate.</summary>
    internal static bool Takes(int sampleRate, int milliseconds)
        => sampleRate is 8000 or 16000 or 32000 or 48000 && milliseconds is 10 or 20 or 30;

    /// <summary>Decides whether the next frame is speech.</summary>
    internal bool Process(short[] frame, int sampleRate)
    {
        var features = Features(frame, sampleRate, out short power, out int length);
        return Decide(features, power, (length / 80) - 1);
    }

    /// <summary>The next frame's energy per band, in sixteenths of a decibel.</summary>
    internal short[] Features(short[] frame, int sampleRate, out short power)
        => Features(frame, sampleRate, out power, out _);

    private short[] Features(short[] frame, int sampleRate, out short power, out int length)
    {
        if (sampleRate <= 0 || !Takes(sampleRate, frame.Length * 1000 / sampleRate) || frame.Length % (sampleRate / 100) != 0)
            throw new ArgumentException($"WebRTC's detector takes 10, 20 or 30 ms at 8, 16, 32 or 48 kHz, not {frame.Length} samples at {sampleRate} Hz.", nameof(frame));
        var x = frame;
        if (sampleRate == 48000) x = SixthRate(frame);
        if (sampleRate == 32000) x = HalfRate(x, 2);
        if (sampleRate is 32000 or 16000) x = HalfRate(x, 0);
        length = x.Length;

        var features = new short[Bands];
        int total = 0;
        var (high, low) = Split(x, x.Length, 0);
        var (highHigh, highLow) = Split(high, high.Length, 1);
        features[5] = Energy(highHigh, 5, ref total);
        features[4] = Energy(highLow, 4, ref total);
        (high, low) = Split(low, low.Length, 2);
        features[3] = Energy(high, 3, ref total);
        (high, low) = Split(low, low.Length, 3);
        features[2] = Energy(high, 2, ref total);
        (high, low) = Split(low, low.Length, 4);
        features[1] = Energy(high, 1, ref total);
        features[0] = Energy(HighPass(low), 0, ref total);
        power = unchecked((short)total);
        return features;
    }

    // 48 kHz to 8 kHz. WebRTC resamples a frame's first 10 ms again for each of its 10 ms, and so does this.
    private short[] SixthRate(short[] frame)
    {
        var result = new short[frame.Length / 6];
        for (int start = 0; start < result.Length; start += 80)
        {
            var half = new int[240];
            for (int i = 0; i < 240; i++) half[i] = AllPassStep(_state48To24, 0, 1, (frame[2 * i] * (1 << 15)) + (1 << 14)) >> 1;
            for (int i = 0; i < 240; i++) half[i] = unchecked(half[i] + (AllPassStep(_state48To24, 4, 0, (frame[(2 * i) + 1] * (1 << 15)) + (1 << 14)) >> 1));

            var smooth = new int[248];   // the last eight of the frame before come first
            Array.Copy(_state24To16, smooth, 8);
            int delayed = _state24[12];
            for (int i = 0; i < 120; i++)
            {
                smooth[8 + (2 * i)] = AllPassStep(_state24, 0, 1, delayed) >> 1;
                delayed = half[(2 * i) + 1];
            }

            for (int i = 0; i < 120; i++) smooth[8 + (2 * i)] = unchecked(smooth[8 + (2 * i)] + (AllPassStep(_state24, 4, 0, half[2 * i]) >> 1)) >> 15;
            for (int i = 0; i < 120; i++) smooth[9 + (2 * i)] = AllPassStep(_state24, 8, 1, half[2 * i]) >> 1;
            for (int i = 0; i < 120; i++) smooth[9 + (2 * i)] = unchecked(smooth[9 + (2 * i)] + (AllPassStep(_state24, 12, 0, half[(2 * i) + 1]) >> 1)) >> 15;
            Array.Copy(smooth, 240, _state24To16, 0, 8);

            var wide = new int[160];
            for (int m = 0; m < 80; m++)
            {
                for (int phase = 0; phase < 2; phase++)
                {
                    int sum = 1 << 14;
                    for (int k = 0; k < 8; k++) sum = unchecked(sum + (ThreeToTwo[phase][k] * smooth[(3 * m) + phase + k]));
                    wide[(2 * m) + phase] = sum;
                }
            }

            for (int i = 0; i < 80; i++) wide[2 * i] = AllPassStep(_state16To8, 0, 1, wide[2 * i]) >> 1;
            for (int i = 0; i < 80; i++) wide[(2 * i) + 1] = AllPassStep(_state16To8, 4, 0, wide[(2 * i) + 1]) >> 1;
            for (int i = 0; i < 80; i++)
                result[start + i] = (short)Math.Max(short.MinValue, Math.Min(short.MaxValue, unchecked(wide[2 * i] + wide[(2 * i) + 1]) >> 15));
        }

        return result;
    }

    // Three all-pass sections in a row over four numbers of state.
    private static int AllPassStep(int[] state, int at, int branch, int x)
    {
        unchecked
        {
            var c = AllPass[branch];
            int first = state[at] + (((x - state[at + 1] + (1 << 13)) >> 14) * c[0]);
            state[at] = x;
            int difference = (first - state[at + 2]) >> 14;
            if (difference < 0) difference++;
            int second = state[at + 1] + (difference * c[1]);
            state[at + 1] = first;
            difference = (second - state[at + 3]) >> 14;
            if (difference < 0) difference++;
            state[at + 3] = state[at + 2] + (difference * c[2]);
            state[at + 2] = second;
            return state[at + 3];
        }
    }

    private short[] HalfRate(short[] x, int at)
    {
        var result = new short[x.Length / 2];
        int upper = _halving[at], lower = _halving[at + 1];
        for (int i = 0; i < result.Length; i++)
        {
            short a = unchecked((short)((upper >> 1) + ((5243 * x[2 * i]) >> 14)));
            upper = x[2 * i] - ((5243 * a) >> 12);
            short b = unchecked((short)((lower >> 1) + ((1392 * x[(2 * i) + 1]) >> 14)));
            lower = x[(2 * i) + 1] - ((1392 * b) >> 12);
            result[i] = unchecked((short)(a + b));
        }

        _halving[at] = upper;
        _halving[at + 1] = lower;
        return result;
    }

    // The upper and the lower half of the frequencies, each at half the rate.
    private (short[] High, short[] Low) Split(short[] x, int length, int filter)
    {
        var a = AllPassFilter(x, 0, length / 2, 20972, ref _upper[filter]);
        var b = AllPassFilter(x, 1, length / 2, 5571, ref _lower[filter]);
        for (int i = 0; i < a.Length; i++)
        {
            short sum = unchecked((short)(b[i] + a[i]));
            a[i] = unchecked((short)(a[i] - b[i]));
            b[i] = sum;
        }

        return (a, b);
    }

    private static short[] AllPassFilter(short[] x, int first, int count, int coefficient, ref short state)
    {
        unchecked
        {
            var y = new short[count];
            int held = state * (1 << 16);
            for (int i = 0; i < count; i++)
            {
                int value = x[first + (2 * i)];
                y[i] = (short)((held + (coefficient * value)) >> 16);
                held = ((value * (1 << 14)) - (coefficient * y[i])) * 2;
            }

            state = (short)(held >> 16);
            return y;
        }
    }

    // Takes out what is below 80 Hz.
    private short[] HighPass(short[] x)
    {
        var y = new short[x.Length];
        var s = _highPass;
        for (int i = 0; i < x.Length; i++)
        {
            int value = unchecked((6631 * x[i]) - (13262 * s[0]) + (6631 * s[1]) + (7756 * s[2]) - (5620 * s[3]));
            s[1] = s[0];
            s[0] = x[i];
            s[3] = s[2];
            s[2] = y[i] = unchecked((short)(value >> 14));
        }

        return y;
    }

    private static short Energy(short[] x, int band, ref int total)
    {
        unchecked
        {
            short largest = -1;
            foreach (short v in x) largest = Math.Max(largest, (short)Math.Abs((int)v));
            int room = Shifts(largest * largest), bits = 32 - LeadingZeros((uint)x.Length);
            int shifts = largest == 0 || room > bits ? 0 : bits - room;
            int sum = 0;
            foreach (short v in x) sum += (v * v) >> shifts;
            uint energy = (uint)sum;
            if (energy == 0) return BandOffsets[band];

            // Fifteen bits of the energy, whose logarithm is close to linear between powers of two.
            int over = 17 - LeadingZeros(energy);
            shifts += over;
            energy = over < 0 ? energy << -over : energy >> over;
            short log2 = (short)(14336 + (short)((energy & 0x3FFF) >> 4));
            short level = Math.Max((short)0, (short)(((24660 * log2) >> 19) + ((shifts * 24660) >> 9)));
            if (total <= MinEnergy) total = (short)(total + (shifts >= 0 ? MinEnergy + 1 : (short)(energy >> -shifts)));
            return (short)(level + BandOffsets[band]);
        }
    }

    private static int LeadingZeros(uint x)
    {
        int count = 32;
        for (; x != 0; x >>= 1) count--;
        return count;
    }

    // How far a number can be shifted left before it overflows.
    private static int Shifts(int x) => x == 0 ? 0 : LeadingZeros((uint)(x < 0 ? ~x : x)) - 1;

    // A normal density in units of 2^-20, and the distance from the mean over the variance in units of 2^-11.
    private static int Density(short x, short mean, short deviation, out short pull)
    {
        unchecked
        {
            short inverse = (short)((131072 + (deviation >> 1)) / deviation);
            short coarse = (short)(inverse >> 2);
            short precision = (short)((coarse * coarse) >> 2);
            short distance = (short)((short)(x << 3) - mean);
            pull = (short)((precision * distance) >> 10);
            int exponent = (pull * distance) >> 9;
            if (exponent >= 22005) return 0;
            short power = (short)-(short)((5909 * exponent) >> 12);
            short value = (short)(0x0400 | (power & 0x03FF));
            short shift = (short)(((short)(power ^ 0xFFFF) >> 10) + 1);
            return inverse * (value >> shift);
        }
    }

    private static int WeightedMean(short[] means, int band, int offset, short[] weights)
    {
        unchecked
        {
            means[band] = (short)(means[band] + offset);
            means[band + Bands] = (short)(means[band + Bands] + offset);
            return (means[band] * weights[band]) + (means[band + Bands] * weights[band + Bands]);
        }
    }

    // The first Gaussian's part of a mixture, in units of 2^-14.
    private static short FirstShare(int first, int all) => unchecked((short)((int)((first & 0xFFFFF000) << 2) / all));

    private bool Decide(short[] features, short power, int size)
    {
        bool speech = false;
        if (power > MinEnergy)
        {
            unchecked
            {
                short[] noisePull = new short[Table], speechPull = new short[Table], noiseShare = new short[Table], speechShare = new short[Table];
                int sum = 0;
                for (int band = 0; band < Bands; band++)
                {
                    int second = band + Bands;
                    int noise = NoiseWeights[band] * Density(features[band], _noiseMeans[band], _noiseDeviations[band], out noisePull[band]);
                    int noises = noise + (NoiseWeights[second] * Density(features[band], _noiseMeans[second], _noiseDeviations[second], out noisePull[second]));
                    int voice = SpeechWeights[band] * Density(features[band], _speechMeans[band], _speechDeviations[band], out speechPull[band]);
                    int voices = voice + (SpeechWeights[second] * Density(features[band], _speechMeans[second], _speechDeviations[second], out speechPull[second]));

                    // The difference of the binary logarithms, to whole numbers.
                    int ratio = (noises == 0 ? 31 : Shifts(noises)) - (voices == 0 ? 31 : Shifts(voices));
                    sum += ratio * SpectrumWeights[band];
                    if (ratio * 4 > BandThresholds[_mode][size]) speech = true;

                    short likely = (short)(noises >> 12);
                    noiseShare[band] = 16384;
                    if (likely > 0)
                    {
                        noiseShare[band] = FirstShare(noise, likely);
                        noiseShare[second] = (short)(16384 - noiseShare[band]);
                    }

                    likely = (short)(voices >> 12);
                    if (likely > 0)
                    {
                        speechShare[band] = FirstShare(voice, likely);
                        speechShare[second] = (short)(16384 - speechShare[band]);
                    }
                }

                speech |= sum >= TotalThresholds[_mode][size];
                for (int band = 0; band < Bands; band++)
                {
                    short lowest = Lowest(features[band], band);
                    short middle = (short)(WeightedMean(_noiseMeans, band, 0, NoiseWeights) >> 6);
                    for (int k = 0; k < 2; k++)
                    {
                        int at = band + (k * Bands);
                        MoveNoiseMean(at, k, band, speech, noiseShare[at], noisePull[at], (short)((lowest << 4) - middle), out short before);
                        if (speech) MoveSpeech(at, k, band, features[band], speechShare[at], speechPull[at]);
                        else MoveNoiseDeviation(at, before, features[band], noiseShare[at], noisePull[at]);
                    }

                    KeepApart(band);
                }

                _frames++;
            }
        }

        if (speech)
        {
            _speechFrames++;
            _hangover = _speechFrames > MaxSpeechFrames ? LongHangover[_mode][size] : ShortHangover[_mode][size];
            _speechFrames = Math.Min(_speechFrames, (short)MaxSpeechFrames);
            return true;
        }

        _speechFrames = 0;
        if (_hangover <= 0) return false;
        _hangover--;
        return true;
    }

    private void MoveNoiseMean(int at, int k, int band, bool speech, short share, short pull, short drift, out short before)
    {
        unchecked
        {
            before = _noiseMeans[at];
            short mean = before;
            if (!speech) mean = (short)(mean + (short)(((short)((share * pull) >> 11) * 655) >> 22));
            // The noise follows the lowest level of the last hundred frames.
            mean = (short)(mean + (short)((drift * 154) >> 9));
            mean = Math.Max(mean, (short)((k + 5) << 7));
            _noiseMeans[at] = Math.Min(mean, (short)((72 + k - band) << 7));
        }
    }

    private void MoveSpeech(int at, int k, int band, short feature, short share, short pull)
    {
        unchecked
        {
            short before = _speechMeans[at], deviation = _speechDeviations[at];
            short step = (short)(((short)((share * pull) >> 11) * 6554) >> 21);
            short mean = (short)(before + ((step + 1) >> 1));
            // The C code's limit is the one of the band before.
            short limit = (short)((band == 0 ? 12800 : MaximumSpeech[band - 1]) + 640);
            _speechMeans[at] = Math.Min(Math.Max(mean, MinimumMean[k]), limit);

            short distance = (short)(feature - (short)((before + 4) >> 3));
            int change = ((short)(share >> 2) * (((pull * distance) >> 3) - 4096)) >> 4;
            short scaled = change > 0 ? (short)(change / (short)(deviation * 10)) : (short)-(short)(-change / (short)(deviation * 10));
            _speechDeviations[at] = Math.Max((short)(deviation + ((short)(scaled + 128) >> 8)), MinDeviation);
        }
    }

    private void MoveNoiseDeviation(int at, short mean, short feature, short share, short pull)
    {
        unchecked
        {
            short deviation = _noiseDeviations[at], distance = (short)(feature - (mean >> 3));
            int change = ((short)((share + 2) >> 2) * (((pull * distance) >> 3) - 4096)) >> 14;
            short scaled = change > 0 ? (short)(change / deviation) : (short)-(short)(-change / deviation);
            _noiseDeviations[at] = Math.Max((short)(deviation + ((short)(scaled + 32) >> 6)), MinDeviation);
        }
    }

    // Moves the two models apart when they come close, and back when they go too high.
    private void KeepApart(int band)
    {
        unchecked
        {
            int noise = WeightedMean(_noiseMeans, band, 0, NoiseWeights), speech = WeightedMean(_speechMeans, band, 0, SpeechWeights);
            short difference = (short)((short)(speech >> 9) - (short)(noise >> 9));
            if (difference < MinimumDifference[band])
            {
                short missing = (short)(MinimumDifference[band] - difference);
                speech = WeightedMean(_speechMeans, band, (short)((13 * missing) >> 2), SpeechWeights);
                noise = WeightedMean(_noiseMeans, band, -(short)((3 * missing) >> 2), NoiseWeights);
            }

            short over = (short)((short)(speech >> 7) - MaximumSpeech[band]);
            if (over > 0) WeightedMean(_speechMeans, band, -over, SpeechWeights);
            over = (short)((short)(noise >> 7) - MaximumNoise[band]);
            if (over > 0) WeightedMean(_noiseMeans, band, -over, NoiseWeights);
        }
    }

    /// <summary>Follows the band's lowest levels of the last hundred frames.</summary>
    private short Lowest(short feature, int band)
    {
        int first = band * 16, last = first + 15;
        for (int i = first; i <= last; i++)
        {
            if (_ages[i] != 100)
            {
                _ages[i]++;
                continue;
            }

            for (int j = i; j < last; j++)
            {
                _lowest[j] = _lowest[j + 1];
                _ages[j] = _ages[j + 1];
            }

            _ages[last] = 101;
            _lowest[last] = 10000;
        }

        int position = first;
        while (position <= last && feature >= _lowest[position]) position++;
        if (position <= last)
        {
            for (int i = last; i > position; i--)
            {
                _lowest[i] = _lowest[i - 1];
                _ages[i] = _ages[i - 1];
            }

            _lowest[position] = feature;
            _ages[position] = 1;
        }

        short median = _frames > 2 ? _lowest[first + 2] : _frames > 0 ? _lowest[first] : (short)1600;
        int keep = _frames == 0 ? 0 : median < _floor[band] ? 6553 : 32439;
        _floor[band] = unchecked((short)((((keep + 1) * _floor[band]) + ((32767 - keep) * median) + 16384) >> 15));
        return _floor[band];
    }
}
