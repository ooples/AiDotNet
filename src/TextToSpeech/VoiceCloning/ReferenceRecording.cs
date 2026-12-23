namespace AiDotNet.TextToSpeech.VoiceCloning;

/// <summary>Checks shared by the models that clone a voice from a reference recording.</summary>
internal static class ReferenceRecording
{
    /// <summary>Throws unless <paramref name="recording"/> lasts at least <paramref name="seconds"/>.</summary>
    internal static void RequireDuration<T>(Tensor<T> recording, double seconds, int sampleRate, string model)
    {
        if (recording is null) throw new ArgumentNullException("referenceAudio");
        int samples = checked((int)Math.Ceiling(seconds * sampleRate));
        if (recording.Length < samples)
            throw new ArgumentException($"{model} voice cloning needs at least {seconds:0.###} seconds of reference audio "
                + $"({samples} samples at {sampleRate} Hz), but the recording has {recording.Length}.", "referenceAudio");
    }

    /// <summary>Returns <paramref name="seconds"/> when it is a usable minimum duration.</summary>
    internal static double MinimumSeconds(double seconds, string name)
        => seconds >= 0.0 && !double.IsInfinity(seconds) ? seconds
            : throw new ArgumentOutOfRangeException(name, seconds, "The minimum duration must be zero or more seconds.");
}
