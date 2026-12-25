using AiDotNet.Audio.Features;
using AiDotNet.Helpers;
using AiDotNet.Tensors.Engines.Autodiff;
using AiDotNet.TextToSpeech.Vocoders;

namespace AiDotNet.TextToSpeech.StyleEmotion;

/// <summary>
/// The text and audio front end StyleTTS and StyleTTS 2 share (yl4579/StyleTTS <c>text_utils.py</c> and
/// <c>meldataset.py</c>): the 178-symbol phoneme table and the normalized log-mel spectrogram.
/// </summary>
internal sealed class StyleTtsFrontEnd<T>
{
    private static readonly INumericOperations<T> NumOps = MathHelper.GetNumericOperations<T>();
    private readonly IEngine _constructionEngine;
    private IEngine _engine => AiDotNet.Engines.ModelEngineLease.Current?.Engine ?? _constructionEngine;
    private readonly StyleTtsBaseOptions _options;
    private CenteredComplexStft<T>? _stft;
    private Tensor<T>? _melBasis;
    private int _melBasisRate;

    public StyleTtsFrontEnd(IEngine engine, StyleTtsBaseOptions options)
    {
        _constructionEngine = engine;
        _options = options;
        if (options.MelFilterSampleRate <= 0)
            throw new ArgumentOutOfRangeException(nameof(options), $"{nameof(options.MelFilterSampleRate)} must be positive.");
    }

    // The released symbol table (text_utils.py): pad, punctuation, letters, IPA. A repeated symbol keeps its last index,
    // as the reference's dictionary does.
    internal static readonly IReadOnlyDictionary<char, int> SymbolIds = BuildSymbols();

    private static Dictionary<char, int> BuildSymbols()
    {
        const string pad = "$";
        const string punctuation = ";:,.!?¡¿—…\"«»“” ";
        const string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        const string ipa = "ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘'̩'ᵻ";
        var symbols = pad + punctuation + letters + ipa;
        var ids = new Dictionary<char, int>();
        for (int i = 0; i < symbols.Length; i++) ids[symbols[i]] = i;
        return ids;
    }

    /// <summary>The number of entries in the released symbol table (178).</summary>
    public const int SymbolCount = 178;

    /// <summary>The symbol ids of IPA phonemes framed by the pad symbol; characters outside the table are skipped, as the
    /// reference skips them.</summary>
    public static int[] EncodePhonemes(string phonemes)
    {
        if (phonemes is null) throw new ArgumentNullException(nameof(phonemes));
        var ids = new List<int> { 0 };
        foreach (char c in phonemes)
            if (SymbolIds.TryGetValue(c, out int id)) ids.Add(id);
        ids.Add(0);
        return ids.ToArray();
    }

    /// <summary>The normalized log-mel spectrogram <c>[mels, frames]</c> of a waveform (torchaudio's centred, periodic-Hann,
    /// power-2, HTK-scale <c>MelSpectrogram</c>, then <c>(log(1e-5 + mel) − mean) / std</c>).</summary>
    public Tensor<T> ComputeMel(Tensor<T> audio)
    {
        if (audio is null) throw new ArgumentNullException(nameof(audio));
        var o = _options;
        _stft ??= new CenteredComplexStft<T>(_constructionEngine, o.FftSize, o.HopSize, o.WindowLength);
        // Loading a file can change the rate after the filters were made.
        if (_melBasis is null || _melBasisRate != o.MelFilterSampleRate)
        {
            int rate = o.MelFilterSampleRate;
            var basis = MelFilterbanks.Htk(rate, o.FftSize, o.MelChannels, 0.0, Math.Floor(rate / 2.0));
            // The filterbank is [mels, fft / 2 + 1], row-major like the tensor.
            var flat = new double[o.MelChannels * (o.FftSize / 2 + 1)];
            Buffer.BlockCopy(basis, 0, flat, 0, flat.Length * sizeof(double));
            _melBasis = new Tensor<T>(ConversionsHelper.FromDoubles<T>(flat), new[] { o.MelChannels, o.FftSize / 2 + 1 });
            _melBasisRate = rate;
        }
        using var _ = new NoGradScope<T>();
        var (re, im) = _stft.Forward(_engine.Reshape(audio, new[] { audio.Length }));
        int bins = re.Shape[1], frames = re.Shape[2];
        var power = _engine.TensorAdd(_engine.TensorMultiply(re, re), _engine.TensorMultiply(im, im));
        var mel = _engine.TensorMatMul(_melBasis, _engine.Reshape(power, new[] { bins, frames }));
        var values = ConversionsHelper.ToDoubles<T>(mel.ToArray());
        for (int i = 0; i < values.Length; i++) values[i] = (Math.Log(1e-5 + values[i]) - o.MelMean) / o.MelStd;
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(values), new[] { o.MelChannels, frames });
    }

    /// <summary>The energy of each frame of a normalized mel spectrogram <c>[mels, frames]</c>: the log of the L2 norm of
    /// the de-normalized mel magnitudes (the reference's <c>log_norm</c>).</summary>
    internal Tensor<T> LogNorm(Tensor<T> mel)
    {
        int mels = mel.Shape[0], frames = mel.Shape[1];
        var values = ConversionsHelper.ToDoubles<T>(mel.ToArray());
        var norms = new double[frames];
        for (int f = 0; f < frames; f++)
        {
            double sum = 0;
            for (int m = 0; m < mels; m++)
            {
                double v = Math.Exp(values[m * frames + f] * _options.MelStd + _options.MelMean);
                sum += v * v;
            }
            norms[f] = Math.Log(Math.Sqrt(sum));
        }
        return new Tensor<T>(ConversionsHelper.FromDoubles<T>(norms), new[] { 1, frames });
    }
}
