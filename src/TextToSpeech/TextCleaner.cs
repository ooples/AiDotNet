namespace AiDotNet.TextToSpeech;

/// <summary>How a character-reading text-to-speech model prepares text before it looks its symbols up.</summary>
/// <remarks>
/// <para>These are the cleaners of the Tacotron implementations (keithito/tacotron, MIT). The two that convert to ASCII
/// accept only ASCII text in this version: any other character, such as an accented letter or a curly quote, gives a
/// <see cref="NotSupportedException"/>. Write the text in ASCII, or use <see cref="Basic"/> if the model's symbols hold it.</para>
/// <para><b>For Beginners:</b> A model knows only the symbols it was trained on. A cleaner rewrites text such as "Dr. Smith
/// paid $5" as "doctor smith paid five dollars" so that nothing is lost. Use the cleaner the model was trained with.</para>
/// </remarks>
public enum TextCleaner
{
    /// <summary>The text as it is.</summary>
    None = 0,

    /// <summary>Lower case, with every run of white space as one space.</summary>
    Basic = 1,

    /// <summary>Conversion to ASCII, then <see cref="Basic"/>. For languages other than English.</summary>
    Transliteration = 2,

    /// <summary>Conversion to ASCII, lower case, English numbers and abbreviations in words, single spaces.</summary>
    English = 3,
}
