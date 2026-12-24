namespace AiDotNet.TextToSpeech.FrontEnd;

/// <summary>The symbol tables the official implementations train with; a symbol's id is its position.</summary>
/// <remarks>Sources: keithito/tacotron, jaywalnut310/vits, as-ideas/ForwardTacotron and rhasspy/piper-phonemize (MIT);
/// NVIDIA/tacotron2 and janvainer/speedyspeech (BSD-3-Clause). The notices are in NOTICE.</remarks>
internal static class TextSymbolTables
{
    private const string Letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    private static readonly string[] Vowels = "AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".Split(' ');

    /// <summary>ARPAbet in alphabetical order, each vowel bare and with its three stresses, marked with "@".</summary>
    private static readonly string[] MarkedArpabet = Vowels.SelectMany(v => new[] { v, v + "0", v + "1", v + "2" })
        .Concat("B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".Split(' '))
        .OrderBy(p => p, StringComparer.Ordinal).Select(p => "@" + p).ToArray();

    /// <summary>keithito/tacotron: Tacotron, Deep Voice 3 (r9y9) and Transformer TTS (soobinseo). 149 symbols, "~" ends a text.</summary>
    internal static readonly string[] Tacotron = Characters("_~" + Letters + "!'(),-.:;? ").Concat(MarkedArpabet).ToArray();

    /// <summary>NVIDIA/tacotron2: Tacotron 2, Glow-TTS, Grad-TTS, CoMoSpeech. 148 symbols.</summary>
    internal static readonly string[] Tacotron2 = Characters("_-!'(),.:;? " + Letters).Concat(MarkedArpabet).ToArray();

    /// <summary>janvainer/speedyspeech: g2p_en's phones. 78 symbols; its last one is written "\-", which no phone equals.</summary>
    internal static readonly string[] SpeedySpeech = new[] { "<pad>", "<unk>" }
        .Concat(MarkedArpabet.Select(p => p.Substring(1)).Where(p => p == "UW" || !Vowels.Contains(p)))
        .Concat(new[] { " ", ".", ",", "?", "!", @"\-" }).ToArray();

    /// <summary>NATSpeech/NATSpeech and Rongjiehuang/ProDiff: every phone their English processor writes. 81 symbols.</summary>
    internal static readonly string[] NatSpeech = NatSpeechFrontEnd.Vocabulary(NatSpeechFrontEnd.EnglishPhones());

    /// <summary>jaywalnut310/vits and shivammehta25/Matcha-TTS: punctuation, letters and the IPA. 178 symbols; the apostrophe
    /// is there twice and reads as its later id.</summary>
    internal static readonly string[] Vits = Characters("_;:,.!?\u00A1\u00BF\u2014\u2026\"\u00AB\u00BB\u201C\u201D " + Letters
        + "\u0251\u0250\u0252\u00E6\u0253\u0299\u03B2\u0254\u0255\u00E7\u0257\u0256\u00F0\u02A4\u0259\u0258\u025A\u025B\u025C\u025D\u025E\u025F\u0284\u0261\u0260\u0262\u029B\u0266\u0267\u0127\u0265\u029C\u0268\u026A\u029D\u026D\u026C\u026B\u026E\u029F\u0271\u026F\u0270\u014B\u0273\u0272\u0274\u00F8\u0275\u0278\u03B8\u0153\u0276\u0298\u0279\u027A\u027E\u027B\u0280\u0281\u027D\u0282\u0283\u0288\u02A7\u0289\u028A\u028B\u2C71\u028C\u0263\u0264\u028D\u03C7\u028E\u028F\u0291\u0290\u0292\u0294\u02A1\u0295\u02A2\u01C0\u01C1\u01C2\u01C3\u02C8\u02CC\u02D0\u02D1\u02BC\u02B4\u02B0\u02B1\u02B2\u02B7\u02E0\u02E4\u02DE\u2193\u2191\u2192\u2197\u2198'\u0329'\u1D7B").ToArray();

    /// <summary>as-ideas/ForwardTacotron: punctuation and the IPA.</summary>
    internal static readonly string[] ForwardTacotron = Characters("_!'(),.:;? -iy\u0268\u0289\u026Fu\u026A\u028F\u028Ae\u00F8\u0258\u0259\u0275\u0264o\u025B\u0153\u025C\u025E\u028C\u0254\u00E6\u0250a\u0276\u0251\u0252\u1D7B\u0298\u0253\u01C0\u0257\u01C3\u0284\u01C2\u0260\u01C1\u029Bpbtd\u0288\u0256c\u025Fk\u0261q\u0262\u0294\u0274\u014B\u0272\u0273n\u0271m\u0299r\u0280\u2C71\u027E\u027D\u0278\u03B2fv\u03B8\u00F0sz\u0283\u0292\u0282\u0290\u00E7\u029Dx\u0263\u03C7\u0281\u0127\u0295h\u0266\u026C\u026E\u028B\u0279\u027Bj\u0270l\u026D\u028E\u029F\u02C8\u02CC\u02D0\u02D1\u028Dw\u0265\u029C\u02A2\u02A1\u0255\u0291\u027A\u0267\u025A\u02DE\u026Bg\u025D\u0303\u030D\u0325\u0329\u032F\u0361").ToArray();

    /// <summary>rhasspy/piper-phonemize's <c>DEFAULT_PHONEME_ID_MAP</c> (eSpeak's phonemes, decomposed).</summary>
    internal static readonly string[] Piper = Characters("_^$ !'(),-.:;?abcdefhijklmnopqrstuvwxyz\u00E6\u00E7\u00F0\u00F8\u0127\u014B\u0153\u01C0\u01C1\u01C2\u01C3\u0250\u0251\u0252\u0253\u0254\u0255\u0256\u0257\u0258\u0259\u025A\u025B\u025C\u025E\u025F\u0260\u0261\u0262\u0263\u0264\u0265\u0266\u0267\u0268\u026A\u026B\u026C\u026D\u026E\u026F\u0270\u0271\u0272\u0273\u0274\u0275\u0276\u0278\u0279\u027A\u027B\u027D\u027E\u0280\u0281\u0282\u0283\u0284\u0288\u0289\u028A\u028B\u028C\u028D\u028E\u028F\u0290\u0291\u0292\u0294\u0295\u0298\u0299\u029B\u029C\u029D\u029F\u02A1\u02A2\u02B2\u02C8\u02CC\u02D0\u02D1\u02DE\u03B2\u03B8\u03C7\u1D7B\u2C710123456789\u0327\u0303\u032A\u032F\u0329\u02B0\u02E4\u03B5\u2193#\"\u2191\u033A\u033Bg\u02A6X\u031D\u030A").ToArray();

    private static IEnumerable<string> Characters(string symbols) => symbols.Select(c => c.ToString());
}
